"""The A* family on an 8-connected grid: Dijkstra, A*, greedy best-first and
weighted A*. One search, different weights of g and h in f."""

from __future__ import annotations

import heapq
import math
import time
from typing import Any, Callable, Sequence

import numpy as np

from swarmpathfinding.core.belief import BeliefMap
from swarmpathfinding.core.capabilities import Fit, Rating, adapted, designed
from swarmpathfinding.core.geom import Cell, Vec2
from swarmpathfinding.core.plan_grid import plan_grid
from swarmpathfinding.core.protocols import BasePathfinder
from swarmpathfinding.core.registry import register
from swarmpathfinding.core.results import Budget, PathResult
from swarmpathfinding.core.trace import EXPAND, PUSH, SearchTrace

SQRT2 = math.sqrt(2.0)
_MOVES = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, SQRT2),
    (1, -1, SQRT2),
    (-1, 1, SQRT2),
    (-1, -1, SQRT2),
)


class GridBestFirst(BasePathfinder):
    """Shared plumbing for the A* family: plans on the last-seen map
    (continuous worlds on an inflated raster) with `best_first_search`.
    Subclasses only choose the weights of g and h."""

    uses_weight = False
    # Continuous worlds: stop at a clear straight line to the goal, and share
    # found routes with the fleet (FleetRoutes). Weighted A* only, so the
    # textbook planners keep their textbook searches.
    fleet = False
    traffic = False  # fleet traffic bookings in pinches (weighted A*, continuous worlds)
    _stop = None
    _toll = None
    records_trace = True  # fills Budget.record_trace requests (step-through replay)
    # Continuous worlds: unblock the start cell when inflation swallowed it. Planners
    # that share work between agents (flow fields) keep one map and step out instead.
    frees_start = True
    overlays = ("open / closed sets", "current cell", "parent arrows", "g / h / f heatmap", "step-through replay", "cell inspector")
    capabilities = {
        ("world", "grid"): designed(),
        ("world", "continuous"): adapted("searches a 0.5-unit raster with obstacles inflated by the agent radius"),
        ("knowledge", "full"): designed(),
        ("knowledge", "fog"): adapted("unknown cells count as free; replans from scratch when a seen wall blocks the route"),
        ("changes", "static"): designed(),
        ("changes", "slow_edit"): adapted("replans from scratch after the edit"),
        ("changes", "movers"): adapted("moving obstacles are frozen where they were last seen"),
        ("agents", "single"): designed(),
        ("agents", "crowd"): adapted("one search per agent (shared by agents in the same half-cell)"),
    }

    def __init__(self, weight: float = 1.0, agent_radius: float = 0.35, resolution: float = 0.5):
        self.weight = weight
        self.agent_radius = agent_radius
        self.resolution = resolution

    def weights(self, budget: Budget | None) -> tuple[float, float]:
        """(weight of g, weight of h) in f."""
        return 1.0, 1.0

    def debug_extra(self) -> dict:
        """Planner-specific data for its debug overlay (see `draw_overlay`)."""
        extra, self._debug = getattr(self, "_debug", {}), {}
        return extra

    def _traffic_setup(self, belief: BeliefMap, grid: Any, budget: Budget | None) -> _Traffic | None:
        me = getattr(budget, "agent_id", None)
        if me is None:
            return None
        if not hasattr(self, "_booked"):
            self._booked: dict = {}
            self._swept = -math.inf
        now = float(getattr(budget, "now", 0.0) or 0.0)
        traffic = belief.derived.setdefault("cell_traffic", {})
        held = set(_release(traffic, self._booked, me, now, self))
        keys, lanes_of = cached_pinch_map(belief, grid)
        return _Traffic(traffic, keys, lanes_of, me, now, held, grid, self._booked)

    def search(
        self,
        blocked: np.ndarray,
        start: Cell,
        goal: Cell,
        budget: Budget | None,
        max_expansions: int | None,
        trace: SearchTrace | None,
    ) -> tuple[list[Cell] | None, int, np.ndarray]:
        """Cells of the route (consecutive cells may be far apart, the segments
        between them are free), expansions, and the closed mask."""
        gw, hw = self.weights(budget)
        return best_first_search(blocked, start, goal, gw, hw, max_expansions, trace, getattr(self, "_stop", None),
                                 getattr(self, "_toll", None))

    def plan(
        self,
        belief: Any,
        starts: Sequence[Vec2],
        goal: Vec2,
        budget: Budget | None = None,
    ) -> PathResult:
        if not starts or not isinstance(belief, BeliefMap):
            return PathResult(success=False)
        t0 = time.perf_counter()
        grid = plan_grid(belief, self.agent_radius, self.resolution)
        start = starts[0]
        s_cell = grid.to_cell(start)
        g_cell = grid.to_cell(goal)
        blocked = grid.blocked
        if belief.kind == "continuous":
            # Inflation can swallow a start/goal hugging a wall; let the search leave/enter it.
            blocked = blocked.copy()
            if self.frees_start:
                blocked[s_cell.y, s_cell.x] = False
            blocked[g_cell.y, g_cell.x] = False
        elif blocked[g_cell.y, g_cell.x]:
            return PathResult(path=(start,), success=False, runtime_ms=_ms(t0))
        max_exp = budget.max_expansions if budget is not None else None
        trace = SearchTrace(cell_size=grid.cell_size) if budget is not None and budget.record_trace else None
        gw, hw = self.weights(budget)
        extra: dict[str, Any] = {"closed": None, "cell_size": grid.cell_size, "weight": hw, "g_weight": gw}
        fleet = self.fleet and belief.kind == "continuous"
        how: dict[str, Any] = {}
        tr = None
        if fleet:
            routes = fleet_routes(belief, self.agent_radius, self.resolution)
            routes.sync(grid.blocked)
            gkey = (round(goal.x, 2), round(goal.y, 2))
            extra["fleet"] = (routes, gkey)
            end = grid.cell_size * 1.5  # a start or goal hugging a rock sits in its grown margin
            if not grid.segment_blocked(start, goal, end, end):
                # Nothing the fleet knows is in the way (unseen space is open): no search.
                extra["closed"] = np.zeros_like(grid.blocked)
                extra["direct"] = True
                return PathResult(path=(start, goal), cost=start.dist(goal), success=True, runtime_ms=_ms(t0), extra=extra)
            # A goal (or start) shut in by rocks makes the search flood every open
            # cell of the map before it gives up: ~25k cells and ~90 ms on a
            # sparse 96x64 field, for every ship heading there, every replan. A
            # drifting rock passing over the goal does exactly that. Probe both
            # ends first (a few hundred cells at most).
            pocket = _pocket(blocked, g_cell, POCKET_PROBE)
            if pocket is not None and (s_cell.x, s_cell.y) not in pocket:
                near = _nearest_outside(blocked, g_cell, pocket)
                if near is None:
                    return PathResult(path=(start,), success=False, runtime_ms=_ms(t0), extra=extra)
                # Head for the nearest open cell outside the pocket instead; a
                # later replan reaches the goal once it is open again.
                extra["retarget"] = (goal, grid.center(near))
                g_cell, goal = near, grid.center(near)
                gkey = (round(goal.x, 2), round(goal.y, 2))
                extra["fleet"] = (routes, gkey)
            elif pocket is None and (spocket := _pocket(blocked, s_cell, POCKET_PROBE)) is not None:
                near = _nearest_outside(blocked, s_cell, spocket) if len(spocket) <= ESCAPE_CELLS else None
                if near is None:
                    extra["shut_in"] = True  # the ship itself is boxed in: no way out to search for
                    return PathResult(path=(start,), success=False, runtime_ms=_ms(t0), extra=extra)
                # Only a few cells: the ship stands inside a grown margin (pressed
                # against a rock, or in a jam marked round it). Step out to the
                # nearest open cell first, then plan from there.
                out = self.plan(belief, [grid.center(near)], goal, budget)
                if out.success:
                    out.path = (start, *out.path)
                    out.cost += start.dist(grid.center(near))
                    out.extra["escaped"] = grid.center(near)
                out.runtime_ms = _ms(t0)
                return out
            index = routes.index(gkey)
            width = grid.width
            tr = self._traffic_setup(belief, grid, budget) if self.traffic else None
            refused: set[int] = set()  # fleet routes with a queue ahead

            def stop(cur: int, n: int) -> bool:
                hit = index.get(cur) if index else None
                if hit is not None and id(hit[0]) not in refused:
                    route, pos = hit
                    c = Cell(cur % width, cur // width)
                    if route[pos][1] != LINE or not grid.segment_blocked(grid.center(c), goal, 0.0, end):
                        if tr is not None and tr.queue_on(route, pos, start.dist(grid.center(c))):
                            refused.add(id(route))  # crowded ahead: find another way
                        else:
                            how["join"] = (route, pos)
                            return True
                if n == 1 or (n & (n - 1) == 0 and n >= 8) or n % LOS_EVERY == 0:
                    c = Cell(cur % width, cur // width)
                    a = start if n == 1 else grid.center(c)
                    if not grid.segment_blocked(a, goal, end if n == 1 else 0.0, end):
                        how["line"] = True
                        return True
                return False

            self._stop = stop
            if tr is not None:
                self._toll = tr.toll
        try:
            cells, expansions, closed = self.search(blocked, s_cell, g_cell, budget, max_exp, trace)
        finally:
            self._stop = None
            self._toll = None
        extra["closed"] = closed
        extra.update(self.debug_extra())
        if trace is not None:
            extra["trace"] = trace
        if cells is None:
            return PathResult(
                path=(start,), success=False, expansions=expansions, runtime_ms=_ms(t0), extra=extra
            )
        if "join" in how:
            # Follow the fleet route from the cell where this search met it.
            route, pos = how["join"]
            rest = [grid.center(Cell(c % grid.width, c // grid.width)) for c, kind in route[pos + 1 :] if kind == KNOT]
            pts = [start] + [grid.center(c) for c in cells[1:]] + rest + [goal]
            extra["joined"] = grid.center(cells[-1])
        elif "line" in how:
            # The goal is in clear straight view from here: no more search.
            pts = [start] + [grid.center(c) for c in cells[1:]] + [goal]
            extra["line_from"] = grid.center(cells[-1])
        else:
            pts = [start] + [grid.center(c) for c in cells[1:-1]] + [goal]
        if fleet:
            entries = route_cells(cells, grid.width, grid.blocked, goal if "line" in how else None, grid)
            if "join" in how:
                route, pos = how["join"]
                have = {c for c, _ in entries}
                entries += [e for e in route[pos:] if e[0] not in have]
            if tr is None or not tr.jammed:
                # met no queue: the route is the cheapest for the map, so others may follow it
                routes.add(gkey, entries)
            if tr is not None:
                tr.book(entries, start)
        if len(pts) > 2 and grid.segment_blocked(start, pts[1], ignore_a=grid.cell_size * 0.25):
            # An off-centre start would clip a wall corner on the way to the next
            # cell; go via the centre of the start cell first.
            pts.insert(1, grid.center(s_cell))
        cost = sum(a.dist(b) for a, b in zip(pts, pts[1:]))
        return PathResult(
            path=tuple(pts),
            cost=cost,
            success=True,
            expansions=expansions,
            runtime_ms=_ms(t0),
            extra=extra,
        )




POCKET_PROBE = 128  # cells: an open region smaller than this round the goal or start counts as shut in
ESCAPE_CELLS = 4  # a start pocket this small is a ship inside a grown margin: it steps out instead of failing


def _pocket(blocked: np.ndarray, cell: Cell, limit: int) -> set | None:
    """The open cells 4-connected to `cell`, if fewer than `limit` (a pocket
    shut in by rocks); None when the region is bigger (open to the map)."""
    h, w = blocked.shape
    if not blocked[max(0, cell.y - 2) : cell.y + 3, max(0, cell.x - 2) : cell.x + 3].any():
        return None  # nothing close by: open (the common case, checked in one numpy call)
    seen = {(cell.x, cell.y)}
    stack = [(cell.x, cell.y)]
    while stack:
        x, y = stack.pop()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < w and 0 <= ny < h and not blocked[ny, nx] and (nx, ny) not in seen:
                seen.add((nx, ny))
                if len(seen) >= limit:
                    return None
                stack.append((nx, ny))
    return seen


def _nearest_outside(blocked: np.ndarray, cell: Cell, pocket: set) -> Cell | None:
    """The open cell nearest to `cell` (rings of growing radius) that lies
    outside `pocket` and in a region open to the map."""
    h, w = blocked.shape
    ys, xs = np.nonzero(~blocked)
    if not len(xs):
        return None
    d2 = (xs - cell.x) ** 2 + (ys - cell.y) ** 2
    for k in np.argsort(d2, kind="stable")[: 4 * POCKET_PROBE].tolist():
        c = (int(xs[k]), int(ys[k]))
        if c in pocket:
            continue
        if _pocket(blocked, Cell(*c), POCKET_PROBE) is None:
            return Cell(*c)
    return None


@register("dijkstra")
class DijkstraPlanner(GridBestFirst):
    """Uniform-cost search: f = g. Optimal, explores in rings around the start."""

    label = "Dijkstra"
    summary = "Expands cells in order of distance from the start (f = g, no heuristic). Optimal, but searches in every direction."
    capabilities = {**GridBestFirst.capabilities, ("agents", "single"): Rating(Fit.OK)}

    def weights(self, budget: Budget | None) -> tuple[float, float]:
        return 1.0, 0.0


@register("a_star")
class AStarPlanner(GridBestFirst):
    """A*: f = g + h with the admissible octile heuristic. Optimal."""

    label = "A*"
    summary = "Expands the cell with the lowest f = g + h (octile distance to the goal). Optimal, and aims the search at the goal."


@register("greedy_best_first")
class GreedyBestFirstPlanner(GridBestFirst):
    """Greedy best-first: f = h. Fast, not optimal, can be lured into dead ends."""

    label = "greedy best-first"
    summary = "Always expands the cell that looks closest to the goal (f = h, ignores the cost so far). Very fast in open maps, paths can be long."

    def weights(self, budget: Budget | None) -> tuple[float, float]:
        return 0.0, 1.0


@register("weighted_a_star")
class WeightedAStarPlanner(GridBestFirst):
    """f = g + w * h. w = 1 is A*; w > 1 expands fewer cells and returns a path
    at most w times the optimum."""

    uses_weight = True
    fleet = True
    traffic = False  # fleet traffic in pinches (see pinch_map): off, it costs 1.5-4.7x planning for little gain (docs/08)
    params = (("w", "heuristic weight", 1.0, 3.0),)
    label = "weighted A*"
    summary = (
        "Best-first grid search on f = g + w*h. w = 1 is optimal A*; larger w is faster but up to w times longer. "
        "In continuous worlds it stops as soon as the goal is in clear straight view (open and unseen space cost "
        "nothing), and found routes are shared with the fleet: a later search that touches one follows it."
    )
    overlays = GridBestFirst.overlays + ("fleet routes to this goal (magenta)", "where this search stopped")
    capabilities = {
        **GridBestFirst.capabilities,
        ("knowledge", "fog"): adapted("unknown cells count as free; the route ends in a straight line once the goal is in clear view"),
        ("agents", "crowd"): adapted("shared fleet routes per goal: a search that touches one follows it; a map change cuts only the part near the change"),
    }

    @staticmethod
    def draw_overlay(surface, camera, result, blocked=None) -> None:
        """Fleet routes to the focus ship's goal (magenta), and where its own
        search stopped: joining a fleet route (magenta ring) or with the goal
        in clear view (cyan ring, straight line from there)."""
        import pygame

        fleet = result.extra.get("fleet")
        if fleet is None:
            return
        routes, gkey = fleet
        cs = result.extra.get("cell_size", 0.5)
        width = None
        if routes.blocked is not None:
            width = routes.blocked.shape[1]
        layer = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        if width:
            goal = camera.local(Vec2(*gkey))
            for route in routes.routes(gkey):
                # its path cells, then (if it ends in a straight line) straight to the goal
                pts = [camera.local(Vec2((c % width + 0.5) * cs, (c // width + 0.5) * cs)) for c, kind in route if kind == KNOT]
                if not pts:  # only a straight stretch is left of it
                    c = route[0][0]
                    pts = [camera.local(Vec2((c % width + 0.5) * cs, (c // width + 0.5) * cs))]
                pts.append(goal)
                pygame.draw.lines(layer, (235, 90, 220, 110), False, pts, 2)
        surface.blit(layer, (0, 0))
        if "joined" in result.extra:
            pygame.draw.circle(surface, (235, 90, 220), camera.local(result.extra["joined"]), 7, 2)
        if "line_from" in result.extra:
            pygame.draw.circle(surface, (90, 230, 255), camera.local(result.extra["line_from"]), 7, 2)
        if not pygame.font.get_init():
            pygame.font.init()
        font = pygame.font.Font(None, 20)
        how = ("no search: goal in clear view" if result.extra.get("direct") else
               "joined a fleet route" if "joined" in result.extra else
               "stopped: goal in clear view" if "line_from" in result.extra else "searched to the goal")
        txt = f"fleet routes: {len(routes.routes(gkey))}  |  this search: {result.expansions} cells, {how}  |  kept / cut on map changes: {routes.kept} / {routes.cut}"
        surface.blit(font.render(txt, True, (235, 90, 220)), (10, 36))  # below the pause banner

    def weights(self, budget: Budget | None) -> tuple[float, float]:
        return 1.0, max(1.0, budget.weight if budget is not None else self.weight)


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def best_first_search(
    blocked: np.ndarray,
    start: Cell,
    goal: Cell,
    g_weight: float,
    h_weight: float,
    max_expansions: int | None,
    trace: SearchTrace | None = None,
    stop: Callable[[int, int], bool] | None = None,
    toll: tuple | None = None,
) -> tuple[list[Cell] | None, int, np.ndarray]:
    """8-connected best-first search ordered by f = g_weight * g + h_weight * h
    (octile h, no corner cutting, closed cells are never reopened).

    (1, 0) Dijkstra, (1, 1) A*, (1, w) weighted A*, (0, 1) greedy best-first.
    Ties on f go to the larger g (deeper first), then to insertion order.

    `stop(cell index, expansions)`, if given, is asked about every expanded
    cell; when it says True the search ends there, with the route to that
    cell (the caller knows how to go on from it).

    `toll` = (key per flat cell or -1, booked keys, cost(cell, key, g)): extra
    cost, added to g, of entering a cell whose key is booked (fleet traffic)."""
    h, width = blocked.shape
    flat_blocked = blocked.ravel().tolist()
    n = h * width
    inf = float("inf")
    g = [inf] * n
    parent = [-1] * n
    closed = bytearray(n)
    s = start.y * width + start.x
    t = goal.y * width + goal.x
    gx, gy = goal.x, goal.y
    k = SQRT2 - 1.0
    tkeys, tbooked, tcost = toll if toll is not None else (None, None, None)

    def octile(x: int, y: int) -> float:
        dx = abs(x - gx)
        dy = abs(y - gy)
        return max(dx, dy) + k * min(dx, dy)

    g[s] = 0.0
    h0 = octile(start.x, start.y)
    heap = [(h_weight * h0, 0.0, 0, s)]
    counter = 1
    if trace is not None:
        trace.add(PUSH, start.x, start.y, 0.0, heap[0][0], h0)
    expansions = 0
    found = False
    while heap:
        fc, neg_g, _, cur = heapq.heappop(heap)
        gc = g[cur]
        if closed[cur]:
            continue
        closed[cur] = 1
        expansions += 1
        if trace is not None:
            trace.add(EXPAND, cur % width, cur // width, gc, fc, octile(cur % width, cur // width), *_xy(parent[cur], width))
        if cur == t:
            found = True
            break
        if stop is not None and stop(cur, expansions):
            found = True
            t = cur
            break
        if max_expansions is not None and expansions >= max_expansions:
            break
        cy, cx = divmod(cur, width)
        for dx, dy, c in _MOVES:
            nx = cx + dx
            ny = cy + dy
            if nx < 0 or ny < 0 or nx >= width or ny >= h:
                continue
            nb = ny * width + nx
            if flat_blocked[nb] or closed[nb]:
                continue
            if dx and dy and (flat_blocked[cy * width + nx] or flat_blocked[ny * width + cx]):
                continue
            ng = gc + c
            if tkeys is not None:
                pk = tkeys[nb]
                if pk >= 0 and pk in tbooked:
                    ng += tcost(nb, pk, ng)
            if ng < g[nb]:
                g[nb] = ng
                parent[nb] = cur
                ddx = nx - gx if nx > gx else gx - nx
                ddy = ny - gy if ny > gy else gy - ny
                hn = ddx + k * ddy if ddx > ddy else ddy + k * ddx
                fn = g_weight * ng + h_weight * hn
                heapq.heappush(heap, (fn, -ng, counter, nb))
                counter += 1
                if trace is not None:
                    trace.add(PUSH, nx, ny, ng, fn, hn, cx, cy)
    closed_mask = np.frombuffer(bytes(closed), dtype=np.uint8).reshape(h, width).astype(bool)
    if not found:
        return None, expansions, closed_mask
    out: list[Cell] = []
    cur = t
    while cur != -1:
        cy, cx = divmod(cur, width)
        out.append(Cell(cx, cy))
        cur = parent[cur]
    out.reverse()
    return out, expansions, closed_mask


def _xy(index: int, width: int) -> tuple[int, int]:
    if index < 0:
        return -1, -1
    return index % width, index // width


# ------------------------------------------------------------ fleet routes

LOS_EVERY = 32  # weighted A* checks for a clear straight line to the goal after 1, 8, 16 expansions, then every 32
ROUTES_PER_GOAL = 48
KNOT, LINK, LINE = 0, 1, 2  # route cell kinds: a path cell / a corner cell beside a diagonal step / on the straight tail


class FleetRoutes:
    """Routes weighted A* has found, per goal, shared by every ship heading
    there (fleet reuse). A search that reaches any cell of one stops and
    follows it. Each route is a list of (flat cell index, kind): the path's
    cells (KNOT), the corner cells beside its diagonal steps (LINK, so a
    crossing search cannot slip through between two diagonal cells), and the
    cells along its final straight line to the goal (LINE).

    When the map changes, every route cell within REACH cells of a cell that
    changed is cut, and the part of the route before the cut is forgotten.
    The part after the cut is kept: it runs through map nobody changed, and
    a ship that has to go round the new rock rejoins it there (Stan: unseen
    or unchanged parts never need planning again)."""

    REACH = 2

    def __init__(self):
        self.blocked: np.ndarray | None = None  # the plan grid the routes were checked against
        self.goals: dict[tuple, tuple[list, dict]] = {}  # goal key -> (routes, index: cell -> (route, pos))
        self.cut = 0  # route cells forgotten because the map changed near them
        self.kept = 0  # route cells kept across map changes

    def sync(self, blocked: np.ndarray) -> None:
        """Cut routes where the plan grid changed since the last call."""
        old = self.blocked
        self.blocked = blocked
        if old is None or old is blocked or not self.goals:
            return
        if old.shape != blocked.shape:
            self.goals.clear()
            return
        diff = old ^ blocked
        if not diff.any():
            return
        near = diff.copy()
        for _ in range(self.REACH):  # grow by one cell (8-neighbourhood) per pass
            g = near.copy()
            g[1:, :] |= near[:-1, :]
            g[:-1, :] |= near[1:, :]
            g[:, 1:] |= near[:, :-1]
            g[:, :-1] |= near[:, 1:]
            near = g
            g = near.copy()
            g[1:, 1:] |= near[:-1, :-1]
            g[:-1, :-1] |= near[1:, 1:]
            g[1:, :-1] |= near[:-1, 1:]
            g[:-1, 1:] |= near[1:, :-1]
            near = g
        flat_near = near.ravel()
        for key in list(self.goals):
            routes, _ = self.goals[key]
            kept = []
            for r in routes:
                cells = np.fromiter((c for c, _ in r), dtype=np.int64, count=len(r))
                hit = np.flatnonzero(flat_near[cells])
                if not len(hit):
                    kept.append(r)
                    continue
                rest = r[int(hit[-1]) + 1 :]
                self.cut += len(r) - len(rest)
                if len(rest) >= 2:
                    kept.append(rest)
                    self.kept += len(rest)
            self._reindex(key, kept)

    def _reindex(self, key, routes: list) -> None:
        if not routes:
            self.goals.pop(key, None)
            return
        index: dict[int, tuple] = {}
        for r in routes:
            for pos, (c, _) in enumerate(r):
                index[c] = (r, pos)
        self.goals[key] = (routes, index)

    def index(self, key) -> dict | None:
        hit = self.goals.get(key)
        return hit[1] if hit is not None else None

    def routes(self, key) -> list:
        hit = self.goals.get(key)
        return hit[0] if hit is not None else []

    def add(self, key, route: list) -> None:
        if len(route) < 2:
            return
        routes, index = self.goals.get(key, ([], {}))
        routes.append(route)
        for pos, (c, _) in enumerate(route):
            index[c] = (route, pos)
        if len(routes) > ROUTES_PER_GOAL:
            old = routes.pop(0)
            for c, _ in old:
                if index.get(c, (None,))[0] is old:
                    del index[c]
        self.goals[key] = (routes, index)


def fleet_routes(belief: BeliefMap, radius: float, resolution: float) -> FleetRoutes:
    key = ("fleet_routes", radius, resolution)
    hit = belief.derived.get(key)
    if hit is None:
        hit = belief.derived[key] = FleetRoutes()
    return hit


def route_cells(cells: list[Cell], width: int, blocked: np.ndarray, tail_to: Vec2 | None, grid) -> list:
    """(flat index, kind) entries for a found path (see FleetRoutes)."""
    out: list = []
    seen: set[int] = set()

    def put(x: int, y: int, kind: int) -> None:
        i = y * width + x
        if i not in seen and not blocked[y, x]:
            seen.add(i)
            out.append((i, kind))

    for k, c in enumerate(cells):
        if k:
            p = cells[k - 1]
            if p.x != c.x and p.y != c.y and abs(p.x - c.x) == 1 and abs(p.y - c.y) == 1:
                put(c.x, p.y, LINK)
                put(p.x, c.y, LINK)
        put(c.x, c.y, KNOT)
    if tail_to is not None and cells:
        a = grid.center(cells[-1])
        n = max(2, int(math.ceil(a.dist(tail_to) / (grid.cell_size * 0.5))) + 1)
        prev = cells[-1]
        for t in np.linspace(0.0, 1.0, n)[1:]:
            c = grid.to_cell(Vec2(a.x + (tail_to.x - a.x) * t, a.y + (tail_to.y - a.y) * t))
            if c == prev:
                continue
            if c.x != prev.x and c.y != prev.y:
                put(c.x, prev.y, LINE)
                put(prev.x, c.y, LINE)
            put(c.x, c.y, LINE)
            prev = c
    return out


# ------------------------------------------------------------ fleet traffic

# Weighted A* with traffic (Stan, 2026-12-21: "we consider how many ships pass
# through a gap at a similar time; shouldn't we also do this for A*?"). The
# gap graph books every gap a route passes. A grid has no gaps, so narrow
# passages are found on the grid itself: a free cell whose free run across it
# (along a row, a column or a diagonal, whichever is shortest) is narrower
# than PINCH_W is in a pinch. Pinch cells are grouped into PINCH_BLOCK-cell
# squares, and each square is booked like a gap: when a ship's route passes
# it, at CRUISE. A later ship pays the time it would wait in the queue there
# (gap_graph.gap_delay, with lanes from the pinch width), so crowds spread
# over neighbouring passages.
PINCH_W = 3.6  # world units of free width (after inflation): passages narrower than this are booked
PINCH_BLOCK = 4  # cells per side of one booked square


def _runs(free: np.ndarray) -> np.ndarray:
    """Length of the run of free cells along axis 1 that each cell is in (0 for blocked)."""
    h, w = free.shape
    idx = np.broadcast_to(np.arange(w), (h, w))
    prev = np.maximum.accumulate(np.where(free, -1, idx), axis=1)  # last blocked at or before
    nxt = np.minimum.accumulate(np.where(free, w, idx)[:, ::-1], axis=1)[:, ::-1]  # first blocked at or after
    return np.where(free, nxt - prev - 1, 0)


def _sheared(a: np.ndarray, sign: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """a with row y shifted by sign*y, so diagonals become columns (padded with blocked)."""
    h, w = a.shape
    cols = np.arange(w)[None, :] + (np.arange(h)[:, None] * sign) + (h if sign < 0 else 0)
    out = np.zeros((h, w + h), dtype=a.dtype)
    rows = np.broadcast_to(np.arange(h)[:, None], (h, w))
    out[rows, cols] = a
    return out, rows, cols


def pinch_map(grid: Any) -> tuple[np.ndarray, np.ndarray]:
    """(booking key per flat cell, -1 outside pinches; lanes per flat cell)."""
    free = ~grid.blocked
    h, w = free.shape
    width = np.minimum(_runs(free), _runs(free.T).T).astype(float)
    for sign in (1, -1):
        sh, rows, cols = _sheared(free, sign)
        run = _runs(sh.T).T  # down the sheared columns = along a diagonal
        width = np.minimum(width, run[rows, cols] * SQRT2)
    width_w = width * grid.cell_size
    pinch = free & (width_w < PINCH_W)
    bw = (w + PINCH_BLOCK - 1) // PINCH_BLOCK
    ys, xs = np.mgrid[0:h, 0:w]
    keys = np.where(pinch, (ys // PINCH_BLOCK) * bw + xs // PINCH_BLOCK, -1).ravel()
    lanes_of = (1 + (width_w / _gg().LANE).astype(int)).ravel()
    return keys, lanes_of


def _gg():
    from swarmpathfinding.planners import gap_graph

    return gap_graph


def cached_pinch_map(belief: BeliefMap, grid: Any) -> tuple[list, np.ndarray]:
    hit = belief.derived.get("pinch_map")
    if hit is not None and (hit[0] is grid.blocked or (hit[0].shape == grid.blocked.shape and np.array_equal(hit[0], grid.blocked))):
        return hit[1]
    keys, lanes_of = pinch_map(grid)
    out = (keys.tolist(), lanes_of)
    belief.derived["pinch_map"] = (grid.blocked, out)
    return out


def _release(traffic: dict, booked: dict, me, now: float, owner) -> tuple:
    """Forget this ship's earlier bookings (returned), and bookings long past."""
    gg = _gg()
    mine = booked.pop(me, ())
    for key in mine:
        due = traffic.get(key)
        if due is not None:
            due.pop(me, None)
    if now - owner._swept > 2.0:
        owner._swept = now
        for key in list(traffic):
            due = traffic[key]
            for who in [w for w, t in due.items() if t < now - gg.TRAFFIC_WINDOW]:
                del due[who]
            if not due:
                del traffic[key]
    return mine


class _Traffic:
    """One weighted A* search's view of fleet traffic in pinches (see pinch_map)."""

    def __init__(self, traffic, keys, lanes_of, me, now, held, grid, booked):
        gg = _gg()
        self.traffic, self.me, self.now, self.held, self.grid, self.booked = traffic, me, now, held, grid, booked
        self.keys, self.lanes_of = keys, lanes_of
        self.klist = keys.tolist() if not isinstance(keys, list) else keys
        self.cs = grid.cell_size
        self.cruise, self.headway, self.window, self.delay = gg.CRUISE, gg.HEADWAY, gg.TRAFFIC_WINDOW, gg.gap_delay
        self.jammed = False
        self.toll = (self.klist, traffic, self.cost)

    def wait(self, key: int, lanes: int, dist: float) -> float:
        """Distance-equivalent of the wait in pinch `key` for a ship there after `dist` (world units)."""
        due = self.traffic.get(key)
        if not due:
            return 0.0
        t = self.now + dist / self.cruise
        last = t if key in self.held else t + self.headway
        ahead = [tt for who, tt in due.items() if who != self.me and t - self.window < tt <= last]
        d = self.delay(ahead, t, lanes) * self.cruise
        if d > 0.0:
            self.jammed = True
        return d

    def cost(self, cell: int, key: int, g: float) -> float:
        return self.wait(key, int(self.lanes_of[cell]), g * self.cs) / self.cs

    def queue_on(self, route: list, pos: int, dist: float) -> bool:
        """Would a ship joining `route` at `pos`, `dist` from here, queue anywhere on it?"""
        seen = set()
        w = self.grid.width
        prev = None
        for c, _kind in route[pos:]:
            if prev is not None:
                dist += math.hypot(c % w - prev % w, c // w - prev // w) * self.cs
            prev = c
            key = self.klist[c]
            if key >= 0 and key not in seen:
                seen.add(key)
                if self.wait(key, int(self.lanes_of[c]), dist) > 0.0:
                    return True
        return False

    def book(self, entries: list, start: Vec2) -> None:
        """Tell the fleet when this ship gets to each pinch on its route (distance at CRUISE)."""
        w = self.grid.width
        keys = []
        dist = 0.0
        prev = None
        for c, _kind in entries:
            if prev is None:
                dist = start.dist(self.grid.center(Cell(c % w, c // w)))
            else:
                dist += math.hypot(c % w - prev % w, c // w - prev // w) * self.cs
            prev = c
            key = self.klist[c]
            if key >= 0 and key not in keys:
                self.traffic.setdefault(key, {})[self.me] = self.now + dist / self.cruise
                keys.append(key)
        self.booked[self.me] = keys

"""Gap graph: plan which gaps between rocks to pass, not which corners to touch.

Built for sparse fields of convex rocks (docs/07-ship-swarm-architecture.md).

1. Every remembered rock is coasted to "now" along its last velocity, grown
   by its age uncertainty and by the ship radius (plus a little clearance).
2. One site per rock (its centroid) plus sites every BORDER_STEP along the
   map border are triangulated (Delaunay). Each triangle edge between two
   sites is a **gap**: the free part of that edge once the two grown shapes
   are cut away. Its identity is the pair of site ids, which survives the
   rocks drifting, so it can be cached and tracked.
3. A* runs over gaps (portal midpoints), from the triangle the start is in to
   the one the goal is in. A gap that is closed (the shapes touch), blocked
   by a third rock (checked lazily, only when the search reaches it) or
   predicted to have closed by the time the ship gets there is skipped.
   Narrow gaps cost a bit extra, so crowds prefer wide ones.
4. **Lazy and partial**: the search only looks at gaps within HORIZON of the
   start. The first gap beyond it that the search pops is the best frontier
   (A* pops in order of g + straight-line-to-goal), and the route ends with
   "then head straight at the goal".
5. **Shared**: every full route fills a next-gap table for its goal cell
   (gap -> next gap, cost to go) on the current graph version. Another ship
   or group whose search touches a gap in that table stops there and reuses
   the rest. Hits are counted.

The result's path goes through portal midpoints; `extra["portals"]` has the
gap segments (and the rocks' velocities) so the simulation can steer each
ship to its own slot across each gap, tracking the gap as the rocks drift.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, Point

from swarmpathfinding.core.belief import BeliefMap, planning_polygon
from swarmpathfinding.core.capabilities import adapted, cannot, designed
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.core.protocols import BasePathfinder, EmptyDebugLayer
from swarmpathfinding.core.registry import register
from swarmpathfinding.core.results import Budget, PathResult

CLEAR = 0.15  # clearance beyond the ship radius
BORDER_STEP = 8.0  # spacing of the border sites
REBUILD_S = 0.5  # drifting rocks: rebuild the graph at least this often
HORIZON = 30.0  # only gaps this close to the start are searched
CRUISE = 6.0  # ship speed used to predict when a gap is reached
WIDE = 3.0  # gaps narrower than this cost extra (crowds prefer wide gaps)
NARROW_COST = 2.0
GOAL_CELL = 4.0  # goals this close share a next-gap table
GOAL = -1  # node id of the goal in the search


@dataclass(slots=True)
class Gap:
    a: int  # site indices
    b: int
    faces: list[int] = field(default_factory=list)
    p: np.ndarray | None = None  # portal end on a's side (None = closed or not built yet)
    q: np.ndarray | None = None
    width: float = 0.0
    built: bool = False  # geometry is worked out lazily, when a search first reaches the gap
    checked: bool = False  # lazily checked against third rocks

    @property
    def open(self) -> bool:
        return self.p is not None

    @property
    def mid(self) -> np.ndarray:
        return (self.p + self.q) * 0.5


class GapGraph:
    """Triangulation of rocks + border, and its gaps, for one map version."""

    def __init__(self, belief: BeliefMap, radius: float, now: float):
        self.now = now
        self.radius = radius
        w, h = float(belief.width), float(belief.height)
        self.width, self.height = w, h
        ids: list[str] = []
        shapes: list = []
        vels: list[tuple[float, float]] = []
        for rec in belief.obstacles.values():
            if len(rec.vertices) < 3:
                continue
            poly = planning_polygon(rec, now).buffer(radius + CLEAR, quad_segs=2)
            if poly.is_empty:
                continue
            ids.append(rec.id)
            shapes.append(poly)
            vels.append((rec.velocity.x, rec.velocity.y))
        self.n_rocks = len(shapes)
        sites = [(s.centroid.x, s.centroid.y) for s in shapes]
        # border sites (no shape): corners plus every BORDER_STEP
        for x0, y0, x1, y1 in ((0, 0, w, 0), (w, 0, w, h), (w, h, 0, h), (0, h, 0, 0)):
            n = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / BORDER_STEP)))
            for k in range(n):
                t = k / n
                sites.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
                ids.append(f"border{len(sites) - len(shapes)}")  # stable while the map size is
                vels.append((0.0, 0.0))
        self.ids = ids
        self.shapes = shapes
        self.vels = np.array(vels, dtype=float).reshape(-1, 2)
        self.sites = np.array(sites, dtype=float)
        shapely.prepare(shapes)
        self.tree = shapely.STRtree(shapes) if shapes else None
        # triangulate; map triangle corners back to site indices
        lookup = {(round(x, 6), round(y, 6)): i for i, (x, y) in enumerate(sites)}
        tris = shapely.delaunay_triangles(MultiPoint(sites))
        self.faces: list[tuple[int, int, int]] = []
        self.face_polys = []
        self.gaps: list[Gap] = []
        self.face_gaps: list[list[int]] = []
        edge_of: dict[tuple[int, int], int] = {}
        for tri in getattr(tris, "geoms", []):
            corners = list(tri.exterior.coords)[:3]
            idx = [lookup.get((round(x, 6), round(y, 6))) for x, y in corners]
            if any(i is None for i in idx):
                continue
            f = len(self.faces)
            self.faces.append(tuple(idx))
            self.face_polys.append(tri)
            mine = []
            for u, v in ((idx[0], idx[1]), (idx[1], idx[2]), (idx[2], idx[0])):
                key = (min(u, v), max(u, v))
                g = edge_of.get(key)
                if g is None:
                    g = len(self.gaps)
                    edge_of[key] = g
                    self.gaps.append(Gap(*key))
                self.gaps[g].faces.append(f)
                mine.append(g)
            self.face_gaps.append(mine)
        self.face_tree = shapely.STRtree(self.face_polys) if self.face_polys else None
        self.edge_of = edge_of
        # Gap identity that survives rebuilds: the ids of the two rocks (or border
        # posts) it lies between. The shared next-gap tables are keyed by it.
        self.key_of = [(ids[g.a], ids[g.b]) if ids[g.a] <= ids[g.b] else (ids[g.b], ids[g.a]) for g in self.gaps]
        self.index_of = {k: g for g, k in enumerate(self.key_of)}

    def _build(self, gap: Gap) -> Gap:
        gap.built = True
        a, b = gap.a, gap.b
        rock_a, rock_b = a < self.n_rocks, b < self.n_rocks
        if not rock_a and not rock_b and self._same_side(a, b):
            return gap  # along the map edge: a wall
        seg = LineString([self.sites[a], self.sites[b]])
        cut = [self.shapes[i] for i in (a, b) if i < self.n_rocks]
        free = seg.difference(shapely.union_all(cut)) if cut else seg
        if free.is_empty:
            return gap  # the two grown rocks touch: closed
        pieces = list(getattr(free, "geoms", [free]))
        piece = max(pieces, key=lambda g: g.length)
        if piece.length < 1e-3:
            return gap
        c = np.asarray(piece.coords)
        p, q = c[0], c[-1]
        # orient: p on a's side
        if np.linalg.norm(p - self.sites[a]) > np.linalg.norm(q - self.sites[a]):
            p, q = q, p
        gap.p, gap.q = p, q
        width = piece.length
        if rock_a and rock_b:
            width = min(width, float(self.shapes[a].distance(self.shapes[b])))
        gap.width = width
        return gap

    def _same_side(self, a: int, b: int) -> bool:
        (xa, ya), (xb, yb) = self.sites[a], self.sites[b]
        w, h = self.width, self.height
        return any(
            abs(u - edge) < 1e-6 and abs(v - edge) < 1e-6
            for u, v, edge in ((xa, xb, 0.0), (xa, xb, w), (ya, yb, 0.0), (ya, yb, h))
        )

    # ---------------------------------------------------------------- queries

    def locate(self, pt: np.ndarray) -> int | None:
        if self.face_tree is None:
            return None
        hits = self.face_tree.query(Point(pt), predicate="intersects")
        return int(hits[0]) if len(hits) else None

    def passable(self, g: int) -> bool:
        """Open, and not crossed by a third rock (checked once, lazily)."""
        gap = self.gaps[g]
        if not gap.built:
            self._build(gap)
        if not gap.open:
            return False
        if not gap.checked:
            gap.checked = True
            if self.tree is not None:
                seg = LineString([gap.p, gap.q])
                for i in self.tree.query(seg, predicate="intersects"):
                    if int(i) not in (gap.a, gap.b):
                        gap.p = gap.q = None
                        return False
        return True

    def width_at(self, g: int, t: float) -> float:
        """Predicted width when a ship gets there at time t (rocks drift)."""
        gap = self.gaps[g]
        dt = t - self.now
        if dt <= 0.25:
            return gap.width
        va, vb = self.vels[gap.a], self.vels[gap.b]
        if not (va.any() or vb.any()):
            return gap.width
        if gap.a < self.n_rocks and gap.b < self.n_rocks:
            from shapely.affinity import translate

            sa = translate(self.shapes[gap.a], *(va * dt))
            sb = translate(self.shapes[gap.b], *(vb * dt))
            return float(sa.distance(sb))
        # rock against the border: it closes the gap by however far it drifts towards the border site
        rock = gap.a if gap.a < self.n_rocks else gap.b
        border = gap.b if rock == gap.a else gap.a
        towards = self.sites[border] - self.sites[rock]
        towards /= np.linalg.norm(towards) or 1.0
        return max(0.0, gap.width - max(0.0, float(np.dot(self.vels[rock] * dt, towards))))


_GRAPHS: dict[int, tuple[tuple, GapGraph]] = {}


def gap_graph(belief: BeliefMap, radius: float, now: float) -> GapGraph:
    """One graph shared by every planner instance and every ship.

    It is rebuilt when a rock is discovered or forgotten, or every REBUILD_S
    seconds so drifting rocks are followed. A rock seen slightly off its
    predicted track (which bumps the belief many times a second in fog) waits
    for the next scheduled rebuild: rebuilding on every bump made most frames
    that planned pay ~20 ms for a fresh graph plus re-measuring its gaps."""
    key = (len(belief.obstacles), hash(tuple(belief.obstacles)), int(now / REBUILD_S), radius)
    hit = belief.derived.get("gap_graph")
    if hit is not None and hit[0] == key:
        return hit[1]
    graph = GapGraph(belief, radius, now)
    belief.derived["gap_graph"] = (key, graph)
    return graph


@register("gap_graph")
class GapGraphPlanner(BasePathfinder):
    name = "gap_graph"
    label = "gap graph"
    summary = (
        "A* over the gaps between rocks (Delaunay edges between their centres), only within a horizon, then "
        "straight at the goal. Gaps keep their identity while rocks drift, are judged by their width when the "
        "ship will get there, and are shared between groups through a next-gap table. Ships aim at their own "
        "slot across each gap."
    )
    overlays = ("gaps by width (red = closed)", "chosen gaps", "search horizon", "shared next-gap table (magenta)")
    frees_start = False
    capabilities = {
        ("world", "continuous"): designed("sparse convex rocks: a route is the list of gaps to pass"),
        ("world", "grid"): cannot("merged grid walls are concave masses, not rocks; use a grid planner"),
        ("knowledge", "fog"): designed("unknown space is open; only the horizon is searched, then straight at the goal"),
        ("changes", "slow_edit"): adapted("the graph is rebuilt after the edit"),
        ("changes", "movers"): designed("gaps follow their drifting rocks and are judged at arrival time"),
        ("agents", "crowd"): designed("one shared graph and next-gap table; each ship gets its own slot in a gap"),
    }

    def __init__(self, agent_radius: float = 0.35, horizon: float = HORIZON):
        self.agent_radius = agent_radius
        self.horizon = horizon
        self.table_hits = 0
        self.table_misses = 0

    def debug_layer(self):
        return EmptyDebugLayer()

    def plan(self, belief: Any, starts: Sequence[Vec2], goal: Vec2, budget: Budget | None = None) -> PathResult:
        if not starts or not isinstance(belief, BeliefMap) or belief.kind != "continuous":
            return PathResult(success=False)
        t0 = time.perf_counter()
        now = float(getattr(budget, "now", 0.0) or 0.0)
        start = starts[0]
        graph = gap_graph(belief, self.agent_radius, now)
        s = np.array([start.x, start.y])
        gl = np.array([goal.x, goal.y])
        fs, fg = graph.locate(s), graph.locate(gl)
        extra: dict[str, Any] = {"graph": graph, "horizon": (start, self.horizon), "portals": [], "t_plan": now}
        if fs is None or fg is None or fs == fg:
            return self._result([], start, goal, graph, extra, 0, t0, truncated=False)
        # goal cell -> {gap key: (next gap key or GOAL, cost to go)}; kept across rebuilds
        tables = belief.derived.setdefault("gap_tables", {})
        table = tables.setdefault((int(goal.x // GOAL_CELL), int(goal.y // GOAL_CELL)), {})
        key_of, index_of = graph.key_of, graph.index_of
        extra["table"] = table
        extra["fleet_table"] = self
        # A* over gaps. Node = gap index; GOAL = reached the goal's triangle.
        gcost: dict[int, float] = {}
        parent: dict[int, int] = {}
        came_face: dict[int, int] = {}  # face we entered the gap from
        heap: list[tuple[float, float, int]] = []
        best_goal = math.inf
        goal_via = None  # (gap, from_table)
        for g in graph.face_gaps[fs]:
            if not graph.passable(g):
                continue
            c = float(np.linalg.norm(graph.gaps[g].mid - s)) + self._narrow(graph, g)
            if c < gcost.get(g, math.inf):
                gcost[g], parent[g], came_face[g] = c, -2, fs
                heapq.heappush(heap, (c + float(np.linalg.norm(gl - graph.gaps[g].mid)), c, g))
        expansions = 0
        frontier = None
        # Only a goal beyond the horizon may be approached through a frontier gap;
        # a near goal that cannot be reached (e.g. a rock drifted onto it) fails,
        # and the ship just edges towards it, instead of wandering off.
        far_goal = float(np.linalg.norm(gl - s)) > self.horizon
        closed: set[int] = set()
        while heap:
            f, c, g = heapq.heappop(heap)
            if g in closed or c > gcost.get(g, math.inf) + 1e-9:
                continue
            if f >= best_goal:
                break
            closed.add(g)
            expansions += 1
            gap = graph.gaps[g]
            mid = gap.mid
            if key_of[g] in table:  # someone already solved the rest from here
                nxt, to_go = table[key_of[g]]
                if c + to_go < best_goal:
                    best_goal, goal_via = c + to_go, (g, True)
                continue
            if far_goal and float(np.linalg.norm(mid - s)) > self.horizon:
                frontier = g  # best gap just past the horizon: stop and head on from here
                break
            for face in gap.faces:
                if face == came_face[g]:
                    continue
                if face == fg:
                    tot = c + float(np.linalg.norm(gl - mid))
                    if tot < best_goal:
                        best_goal, goal_via = tot, (g, False)
                    continue
                for g2 in graph.face_gaps[face]:
                    if g2 == g or g2 in closed or not graph.passable(g2):
                        continue
                    gap2 = graph.gaps[g2]
                    step = float(np.linalg.norm(gap2.mid - mid))
                    c2 = c + step + self._narrow(graph, g2)
                    if graph.width_at(g2, now + c2 / CRUISE) < 2e-2:
                        continue  # will have closed by the time we get there
                    if c2 < gcost.get(g2, math.inf):
                        gcost[g2], parent[g2], came_face[g2] = c2, g, face
                        heapq.heappush(heap, (c2 + float(np.linalg.norm(gl - gap2.mid)), c2, g2))
        if goal_via is None and frontier is None:
            if not heap and not closed:
                extra["blocked"] = True
            return PathResult(path=(start,), success=False, expansions=expansions,
                              runtime_ms=(time.perf_counter() - t0) * 1000, extra=extra)
        end, from_table = goal_via if goal_via is not None else (frontier, False)
        chain = [end]
        while parent.get(chain[-1], -2) != -2:
            chain.append(parent[chain[-1]])
        chain.reverse()
        truncated = goal_via is None
        if from_table:
            self.table_hits += 1
            extra["table_hit"] = True
            seen = set(chain)
            nxt = table[key_of[end]][0]
            # follow the remembered gaps while they still exist and are open
            while nxt != GOAL and nxt in index_of and index_of[nxt] not in seen and nxt in table:
                g2 = index_of[nxt]
                if not graph.passable(g2):
                    break
                chain.append(g2)
                seen.add(g2)
                nxt = table[nxt][0]
        else:
            self.table_misses += 1
        if not truncated:
            # remember the rest of this route for anyone else heading to this goal cell
            pts = [graph.gaps[g].mid for g in chain] + [gl]
            to_go = 0.0
            for k in range(len(chain) - 1, -1, -1):
                to_go += float(np.linalg.norm(pts[k + 1] - pts[k]))
                table[key_of[chain[k]]] = (key_of[chain[k + 1]] if k + 1 < len(chain) else GOAL, to_go)
        extra["table_size"] = len(table)
        return self._result(chain, start, goal, graph, extra, expansions, t0, truncated)

    @staticmethod
    def _narrow(graph: GapGraph, g: int) -> float:
        w = graph.gaps[g].width
        return NARROW_COST * max(0.0, WIDE - w) / WIDE

    def _result(self, chain, start, goal, graph, extra, expansions, t0, truncated) -> PathResult:
        portals = []
        for g in chain:
            gap = graph.gaps[g]
            portals.append((gap.p.copy(), gap.q.copy(), graph.vels[gap.a].copy(), graph.vels[gap.b].copy(), gap.width))
        extra["portals"] = portals
        extra["chain"] = list(chain)
        extra["truncated"] = truncated
        path = tuple([start] + [Vec2(*((p + q) * 0.5)) for p, q, *_ in portals] + [goal])
        return PathResult(
            path=path,
            cost=sum(a.dist(b) for a, b in zip(path, path[1:])),
            success=True,
            expansions=expansions,
            runtime_ms=(time.perf_counter() - t0) * 1000,
            extra=extra,
        )

    @staticmethod
    def draw_overlay(surface, camera, result, blocked=None) -> None:
        import pygame

        ex = result.extra
        graph: GapGraph | None = ex.get("graph")
        if graph is None:
            return
        layer = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        for gap in graph.gaps:
            if gap.a >= graph.n_rocks and gap.b >= graph.n_rocks and graph._same_side(gap.a, gap.b):
                continue  # along the map edge
            a, b = graph.sites[gap.a], graph.sites[gap.b]
            if not gap.built:  # never looked at: the triangulation edge, faint
                pygame.draw.line(layer, (150, 160, 190, 35), camera.local(Vec2(*a)), camera.local(Vec2(*b)), 1)
                continue
            if gap.p is None:  # closed or blocked
                pygame.draw.line(layer, (220, 80, 80, 90), camera.local(Vec2(*a)), camera.local(Vec2(*b)), 1)
                continue
            t = min(1.0, gap.width / WIDE)
            color = (int(235 - 135 * t), int(120 + 100 * t), 90, 150)
            pygame.draw.line(layer, color, camera.local(Vec2(*gap.p)), camera.local(Vec2(*gap.q)), 2)
        surface.blit(layer, (0, 0))
        for p, q, *_ in ex.get("portals", []):
            pygame.draw.line(surface, (90, 230, 255), camera.local(Vec2(*p)), camera.local(Vec2(*q)), 4)
        hz = ex.get("horizon")
        if hz is not None:
            c, r = hz
            pygame.draw.circle(surface, (90, 230, 255), camera.local(c), max(2, int(r * camera.zoom)), 1)
        GapGraphPlanner._draw_table(surface, camera, ex, graph)

    @staticmethod
    def _draw_table(surface, camera, ex, graph) -> None:
        """The shared next-gap table for this ship's goal: every gap someone has
        already solved, with an arrow to the gap it leads to (magenta). A ship
        whose search reaches any of them stops searching and follows the arrows."""
        import pygame

        table = ex.get("table")
        if table is None:
            return
        col = (235, 90, 220)

        def mid(g):
            gap = graph.gaps[g]
            if gap.p is not None:
                return gap.mid
            return (graph.sites[gap.a] + graph.sites[gap.b]) * 0.5  # not measured (or closed) in this graph

        for key, (nxt, _) in table.items():
            g = graph.index_of.get(key)
            if g is None:
                continue
            a = camera.local(Vec2(*mid(g)))
            pygame.draw.circle(surface, col, a, 3)
            if nxt == GOAL:
                continue
            g2 = graph.index_of.get(nxt)
            if g2 is None:
                continue
            b = camera.local(Vec2(*mid(g2)))
            pygame.draw.line(surface, col, a, b, 1)
        owner = ex.get("fleet_table")
        hits = getattr(owner, "table_hits", 0)
        misses = getattr(owner, "table_misses", 0)
        if not pygame.font.get_init():
            pygame.font.init()
        font = pygame.font.Font(None, 20)
        this = "reused the table" if ex.get("table_hit") else "searched itself"
        rate = f"{hits / (hits + misses):.0%}" if hits + misses else "-"
        txt = f"shared gap table for this goal: {len(table)} gaps  |  this route {this}  |  fleet reuse {rate} ({hits}/{hits + misses})"
        img = font.render(txt, True, col)
        surface.blit(img, (10, 10))

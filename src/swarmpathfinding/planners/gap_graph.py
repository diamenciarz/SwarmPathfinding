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
   A gap costs extra only when more ships are due through it at about the
   same time than it has lanes (fleet traffic), so a few ships take the
   shortest gap however narrow, and a crowd spreads by gap width.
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
WIDE = 3.0  # drawing only: gaps this wide or wider are drawn fully green
# Traffic: a gap is free while fewer ships are due through it (around the same
# time) than it has lanes; each ship beyond that costs PASS_COST / lanes extra,
# so a crowd spreads over neighbouring gaps in proportion to their widths.
LANE = 1.2  # width one lane of ships needs (2 radii + spacing)
PASS_COST = 1.0  # extra cost (distance units) per ship queued ahead in a full gap: about one ship spacing
SAME_TIME = 0.5  # a newcomer queues behind ships due this much later than itself, too
TRAFFIC_WINDOW = 4.0  # ships due within this many seconds of each other share a gap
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


def _rock_shapes(belief: BeliefMap, radius: float, now: float):
    """(ids, shapes, velocities, signatures) of every remembered rock at `now`,
    grown by the ship radius + CLEAR (and by its age uncertainty).

    The grown outline of a record is cached and only translated along its
    drift at later times, so a rebuild does not re-buffer a hundred polygons.
    A record's signature changes when the rock is seen somewhere new, and its
    uncertainty bucket when it has been out of sight for another 0.25 s."""
    cache = belief.derived.setdefault("gap_shapes", {})
    ids, shapes, vels, sigs = [], [], [], []
    for rec in belief.obstacles.values():
        if len(rec.vertices) < 3:
            continue
        # The signature names the rock's whole predicted track (where it would be
        # at t = 0, its velocity, its size), so seeing a drifting rock exactly
        # where the fleet expected it does not count as a change.
        vx, vy = rec.velocity.x, rec.velocity.y
        t0 = rec.last_seen_time
        sig = (round(rec.position.x - vx * t0, 3), round(rec.position.y - vy * t0, 3), vx, vy, len(rec.vertices))
        hit = cache.get(rec.id)
        if hit is None or hit[0] != sig or hit[1] != radius:
            base = planning_polygon(rec, t0, coast=False).buffer(radius + CLEAR, quad_segs=2)
            hit = (sig, radius, base, t0)
            cache[rec.id] = hit
        base, t_ref = hit[2], hit[3]
        if base.is_empty:
            continue
        dt = now - t_ref
        shape = shapely.transform(base, lambda c, d=(vx * dt, vy * dt): c + d) if (vx or vy) and dt != 0 else base
        grow = rec.uncertainty(now)
        bucket = round(grow * 4) / 4
        if bucket > 0:
            shape = shape.buffer(bucket, quad_segs=1)
        ids.append(rec.id)
        shapes.append(shape)
        vels.append((vx, vy))
        sigs.append((sig, bucket))
    return ids, shapes, vels, sigs


class GapGraph:
    """Triangulation of rocks + border, and its gaps, for one map version."""

    def __init__(self, belief: BeliefMap, radius: float, now: float, prev: GapGraph | None = None):
        self.now = now
        self.radius = radius
        w, h = float(belief.width), float(belief.height)
        self.width, self.height = w, h
        ids, shapes, vels, sigs = _rock_shapes(belief, radius, now)
        self.sig = dict(zip(ids, sigs))  # rock id -> (record signature, uncertainty bucket)
        self.n_rocks = len(shapes)
        sites = [tuple(c) for c in shapely.get_coordinates(shapely.centroid(shapes))] if shapes else []
        # border sites (no shape): corners plus every BORDER_STEP
        k_border = 0
        for x0, y0, x1, y1 in ((0, 0, w, 0), (w, 0, w, h), (w, h, 0, h), (0, h, 0, 0)):
            n = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / BORDER_STEP)))
            for k in range(n):
                t = k / n
                sites.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
                ids.append(f"border{k_border}")  # stable while the map size is
                k_border += 1
                vels.append((0.0, 0.0))
        self.ids = ids
        self.shapes = shapes
        self.vels = np.array(vels, dtype=float).reshape(-1, 2)
        self.sites = np.array(sites, dtype=float)
        if shapes:
            shapely.prepare(shapes)
        self.tree = shapely.STRtree(shapes) if shapes else None
        # triangulate; map triangle corners back to site indices (vectorised)
        lookup = {(round(x, 6), round(y, 6)): i for i, (x, y) in enumerate(sites)}
        tris = shapely.get_parts(shapely.delaunay_triangles(MultiPoint(sites)))
        corners = np.round(shapely.get_coordinates(tris), 6).reshape(-1, 4, 2)[:, :3, :] if len(tris) else np.zeros((0, 3, 2))
        self.faces: list[tuple[int, int, int]] = []
        keep = []
        self.gaps: list[Gap] = []
        self.face_gaps: list[list[int]] = []
        edge_of: dict[tuple[int, int], int] = {}
        for t, tri in enumerate(corners.tolist()):
            idx = [lookup.get((x, y)) for x, y in tri]
            if any(i is None for i in idx):
                continue
            f = len(self.faces)
            self.faces.append(tuple(idx))
            keep.append(t)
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
        self.face_polys = list(tris[keep]) if keep else []
        self.face_tree = shapely.STRtree(self.face_polys) if self.face_polys else None
        self.edge_of = edge_of
        # Gap identity that survives rebuilds: the ids of the two rocks (or border
        # posts) it lies between. The shared next-gap tables are keyed by it.
        self.key_of = [(ids[g.a], ids[g.b]) if ids[g.a] <= ids[g.b] else (ids[g.b], ids[g.a]) for g in self.gaps]
        self.index_of = {k: g for g, k in enumerate(self.key_of)}
        self.inherited = 0
        self._cores: dict = {}
        self._split: dict = {}
        if prev is not None:
            self._inherit(prev)

    def _inherit(self, prev: GapGraph) -> None:
        """Only re-measure what changed: a gap whose two rocks are the same
        records as in the previous graph keeps its measured portal, moved along
        with the rocks' drift. Gaps next to a new, lost or re-sighted rock (and
        all new triangle edges) are measured again lazily, when a search needs
        them. The third-rock check is redone for every gap (it is cheap)."""
        dt = self.now - prev.now
        for g, key in enumerate(self.key_of):
            og = prev.index_of.get(key)
            if og is None:
                continue
            old = prev.gaps[og]
            if not old.built:
                continue
            ia, ib = self.ids[self.gaps[g].a], self.ids[self.gaps[g].b]
            if self.sig.get(ia) != prev.sig.get(ia) or self.sig.get(ib) != prev.sig.get(ib):
                continue  # one of its rocks changed: measure again
            gap = self.gaps[g]
            gap.built = True
            self.inherited += 1
            if old.p is None:
                if self.vels[gap.a].any() or self.vels[gap.b].any():
                    gap.built = False  # closed but drifting: it may have opened
                    self.inherited -= 1
                continue
            p, q = (old.p, old.q) if prev.ids[old.a] == ia else (old.q, old.p)
            p2 = p + self.vels[gap.a] * dt
            q2 = q + self.vels[gap.b] * dt
            gap.p, gap.q = p2, q2
            gap.width = max(0.0, old.width + float(np.linalg.norm(q2 - p2) - np.linalg.norm(q - p)))
            if gap.width < 1e-3:
                gap.p = gap.q = None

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

    def line_clear(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Can a ship fly straight from a to b without touching a remembered
        rock? Tested against the rocks grown by the ship radius only (the CLEAR
        margin is shaved off again), so a ship that has drifted into a rock's
        margin, or a goal parked close to a rock, still counts as clear."""
        if self.tree is None:
            return True
        line = LineString([a, b])
        return not any(self.core(int(i)).intersects(line) for i in self.tree.query(line, predicate="intersects"))

    def core(self, i: int):
        """Rock i grown by the ship radius only (its CLEAR margin shaved off)."""
        hit = self._cores.get(i)
        if hit is None:
            hit = self._cores[i] = self.shapes[i].buffer(-(CLEAR + 0.05), quad_segs=1)
        return hit

    def crossable(self, face: int, g: int, g2: int) -> bool:
        """Can a ship cross triangle `face` from gap g to gap g2? The two gaps
        share one corner X; the way between them runs round X, between X and
        the triangle's third edge. If X's grown outline reaches that edge (a
        rock against the map border, or a long rock lying across the
        triangle), it splits the triangle and the way is shut."""
        ga, gb = self.gaps[g], self.gaps[g2]
        shared = {ga.a, ga.b} & {gb.a, gb.b}
        if len(shared) != 1:
            return True
        x = shared.pop()
        if x >= self.n_rocks:
            return True
        key = (face, x)
        hit = self._split.get(key)
        if hit is None:
            y, z = [v for v in self.faces[face] if v != x][:2]
            hit = self._split[key] = not self.shapes[x].intersects(LineString([self.sites[y], self.sites[z]]))
        return hit

    def faces_near(self, pt: np.ndarray, reach: float) -> list[int]:
        if self.face_tree is None:
            return []
        return [int(i) for i in self.face_tree.query(Point(pt).buffer(reach, quad_segs=2), predicate="intersects")]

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
                others = [self.shapes[int(i)] for i in self.tree.query(seg, predicate="intersects") if int(i) not in (gap.a, gap.b)]
                if others:
                    # A third rock lies across the gap: keep the widest stretch it
                    # leaves free. Closing the whole gap instead sealed off long
                    # rock-to-border edges that a placed wall only partly covered.
                    free = seg.difference(shapely.union_all(others))
                    pieces = [p for p in getattr(free, "geoms", [free]) if not p.is_empty]
                    piece = max(pieces, key=lambda p: p.length) if pieces else None
                    if piece is None or piece.length < 2 * CLEAR:
                        gap.p = gap.q = None
                        gap.width = 0.0
                        return False
                    c = np.asarray(piece.coords)
                    p, q = c[0], c[-1]
                    if np.linalg.norm(p - gap.p) > np.linalg.norm(q - gap.p):
                        p, q = q, p
                    gap.p, gap.q = p, q
                    gap.width = min(gap.width, float(piece.length))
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


def _closest(gap: Gap, x: np.ndarray) -> np.ndarray:
    """Point of the gap's free part (kept a little off its ends) nearest to x."""
    p, q = gap.p, gap.q
    d = q - p
    n2 = float(d @ d)
    if n2 < 1e-12:
        return p.copy()
    u = min(0.9, max(0.1, float((x - p) @ d) / n2))
    return p + d * u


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
    prev = hit[1] if hit is not None and hit[1].radius == radius else None
    graph = GapGraph(belief, radius, now, prev)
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
    overlays = ("gaps by width (red = closed)", "chosen gaps", "search horizon", "shared next-gap table (magenta)", "gap traffic: ships due / lanes (orange = over)")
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
        self._booked: dict = {}  # ship -> gap keys it has booked in the fleet traffic
        self._swept = -math.inf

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
        # A clear straight line needs no gaps. Without this a ship that has
        # crossed a Delaunay edge where a rock's margin covers it is sent back
        # to that edge's free part, often behind it (measured: trips 1.24x the
        # straight distance even with avoidance off).
        if float(np.linalg.norm(gl - s)) <= self.horizon and graph.line_clear(s, gl):
            extra["direct"] = True
            return self._result([], start, goal, graph, extra, 0, t0, truncated=False)
        # goal cell -> {gap key: (next gap key or GOAL, cost to go)}; kept across rebuilds
        tables = belief.derived.setdefault("gap_tables", {})
        table = tables.setdefault((int(goal.x // GOAL_CELL), int(goal.y // GOAL_CELL)), {})
        key_of, index_of = graph.key_of, graph.index_of
        extra["table"] = table
        extra["fleet_table"] = self
        # Fleet traffic: gap key -> {ship: time it is due through the gap}.
        traffic = belief.derived.setdefault("gap_traffic", {})
        me = getattr(budget, "agent_id", None)
        held = set(self._release(traffic, me, now))
        extra["traffic"] = traffic


        def jam(g: int, dist: float) -> float:
            """Extra cost of gap g for a ship that gets there after `dist`.

            Only ships due through the gap before this one count: they are the
            queue it would wait in. A ship that already held the gap keeps its
            place; a newcomer also queues behind ships due at about the same
            time (SAME_TIME). Counting ships due after it too made pairs of
            ships push each other off a gap on every replan, in turn (measured:
            trips 1.20x the straight distance against 1.12x)."""
            due = traffic.get(key_of[g])
            if not due:
                return 0.0
            t = now + dist / CRUISE
            last = t if key_of[g] in held else t + SAME_TIME
            load = sum(1 for who, tt in due.items() if who != me and t - TRAFFIC_WINDOW < tt <= last)
            lanes = max(1.0, graph.gaps[g].width / LANE)
            extra_cost = PASS_COST * max(0.0, load + 1 - lanes) / lanes
            return extra_cost
        # A ship pinned against a rock can sit in a sliver triangle whose gaps
        # lead nowhere; if the search from its own triangle fails, it starts
        # again from every triangle within a ship's reach.
        expansions = 0
        for attempt in range(2):
            start_faces = [fs] if attempt == 0 else graph.faces_near(s, self.agent_radius + CLEAR + 0.5)
            # A* over gaps. Node = gap index; GOAL = reached the goal's triangle.
            gcost: dict[int, float] = {}
            parent: dict[int, int] = {}
            came_face: dict[int, int] = {}  # face we entered the gap from
            heap: list[tuple[float, float, int]] = []
            best_goal = math.inf
            goal_via = None  # (gap, from_table)
            # Where the route crosses each gap: the point of its free part closest to
            # where the ship crossed the gap before. Measuring between gap midpoints
            # instead made a long Delaunay edge (rock to map border) look far off the
            # way and sent routes round a nearby opening.
            at: dict[int, np.ndarray] = {}
            table_rest: dict[int, list[int]] = {}  # gap -> remembered gaps after it, checked
            for f0, g in [(f0, g) for f0 in start_faces for g in graph.face_gaps[f0]]:
                if not graph.passable(g):
                    continue
                pt = _closest(graph.gaps[g], s)
                d = float(np.linalg.norm(pt - s))
                c = d + jam(g, d)
                if c < gcost.get(g, math.inf):
                    gcost[g], parent[g], came_face[g], at[g] = c, -2, f0, pt
                    heapq.heappush(heap, (c + float(np.linalg.norm(gl - pt)), c, g))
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
                mid = at[g]
                rest = self._table_route(table, g, graph, fg) if key_of[g] in table else None
                if rest is not None:  # someone already solved the rest from here, and it still holds
                    table_rest[g] = rest
                    nxt, to_go = table[key_of[g]]
                    busy = self._route_jam(table, key_of[g], index_of, c, jam)
                    if c + to_go + busy < best_goal:
                        best_goal, goal_via = c + to_go + busy, (g, True)
                    if busy <= 0.0:
                        continue  # free: take it and stop; jammed: also look for a way round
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
                        pt2 = _closest(graph.gaps[g2], mid)
                        if not graph.crossable(face, g, g2):
                            continue  # their shared rock is in the way
                        step = float(np.linalg.norm(pt2 - mid))
                        c2 = c + step + jam(g2, c + step)
                        if graph.width_at(g2, now + c2 / CRUISE) < 2e-2:
                            continue  # will have closed by the time we get there
                        if c2 < gcost.get(g2, math.inf):
                            gcost[g2], parent[g2], came_face[g2], at[g2] = c2, g, face, pt2
                            heapq.heappush(heap, (c2 + float(np.linalg.norm(gl - pt2)), c2, g2))
            if goal_via is not None or frontier is not None:
                break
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
            for g2 in table_rest[end]:
                if g2 in seen:
                    break
                chain.append(g2)
                seen.add(g2)
        else:
            self.table_misses += 1
        if not truncated:
            # remember the rest of this route for anyone else heading to this goal cell
            # (also when traffic bent it: leaving those out cut reuse from ~50% to
            # ~11% in a 12-ship run and got fewer ships home, 49/66 against 55/66)
            pts = [graph.gaps[g].mid for g in chain] + [gl]
            to_go = 0.0
            for k in range(len(chain) - 1, -1, -1):
                to_go += float(np.linalg.norm(pts[k + 1] - pts[k]))
                table[key_of[chain[k]]] = (key_of[chain[k + 1]] if k + 1 < len(chain) else GOAL, to_go)
        extra["table_size"] = len(table)
        self._book(traffic, me, chain, key_of, graph, s, now)
        return self._result(chain, start, goal, graph, extra, expansions, t0, truncated)

    def _release(self, traffic: dict, me, now: float) -> tuple:
        """Forget this ship's earlier bookings (returned), and bookings long past."""
        mine = self._booked.pop(me, ())
        for key in mine:
            due = traffic.get(key)
            if due is not None:
                due.pop(me, None)
        if now - self._swept > 2.0:
            self._swept = now
            for key in list(traffic):
                due = traffic[key]
                for who in [w for w, t in due.items() if t < now - TRAFFIC_WINDOW]:
                    del due[who]
                if not due:
                    del traffic[key]
        return mine

    def _book(self, traffic: dict, me, chain, key_of, graph, s, now: float) -> None:
        """Tell the fleet when this ship will pass each gap of its route."""
        if me is None:
            return
        dist, prev, keys = 0.0, s, []
        for g in chain:
            mid = _closest(graph.gaps[g], prev) if graph.gaps[g].p is not None else prev
            dist += float(np.linalg.norm(mid - prev))
            prev = mid
            traffic.setdefault(key_of[g], {})[me] = now + dist / CRUISE
            keys.append(key_of[g])
        self._booked[me] = keys

    @staticmethod
    def _table_route(table, g: int, graph: GapGraph, fg: int) -> list[int] | None:
        """The remembered gaps after gap g, if that route still holds on this
        graph: each gap still exists, is open, and shares a triangle with the
        one before, and the last one borders the goal's triangle. A rock found
        since (or a wall placed on the route) breaks it; the broken entries
        are dropped so nobody follows them into the rock."""
        key_of, index_of = graph.key_of, graph.index_of
        walked, rest, cur = [key_of[g]], [], g
        while True:
            nxt = table[walked[-1]][0]
            if nxt == GOAL:
                if fg in graph.gaps[cur].faces:
                    return rest
                break
            g2 = index_of.get(nxt)
            if g2 is None or nxt not in table or nxt in walked or not graph.passable(g2):
                break
            if not set(graph.gaps[cur].faces) & set(graph.gaps[g2].faces):
                break
            walked.append(nxt)
            rest.append(g2)
            cur = g2
        for key in walked:
            table.pop(key, None)
        return None

    @staticmethod
    def _route_jam(table, key, index_of, c, jam) -> float:
        """Traffic along a remembered route (it was stored without traffic)."""
        total, seen, dist = 0.0, set(), c
        while key != GOAL and key in table and key not in seen:
            seen.add(key)
            g = index_of.get(key)
            if g is not None:
                total += jam(g, dist)
            nxt, to_go = table[key]
            nxt_to_go = table[nxt][1] if nxt in table else 0.0
            dist += max(0.0, to_go - nxt_to_go)
            key = nxt
        return total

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
        GapGraphPlanner._draw_traffic(surface, camera, ex, graph)

    @staticmethod
    def _draw_traffic(surface, camera, ex, graph) -> None:
        """Fleet traffic: for every gap some ship has booked, how many ships are
        due through it / how many lanes it has. Orange when it is over capacity
        (those ships pay extra, so the next ones look for another gap)."""
        import pygame

        traffic = ex.get("traffic")
        if not traffic:
            return
        if not pygame.font.get_init():
            pygame.font.init()
        font = pygame.font.Font(None, 16)
        for key, due in traffic.items():
            g = graph.index_of.get(key)
            if g is None or not due:
                continue
            gap = graph.gaps[g]
            if gap.p is None:
                continue
            lanes = max(1, int(gap.width / LANE))
            n = len(due)
            over = n > lanes
            col = (255, 160, 60) if over else (200, 200, 210)
            if over:
                pygame.draw.line(surface, col, camera.local(Vec2(*gap.p)), camera.local(Vec2(*gap.q)), 3)
            img = font.render(f"{n}/{lanes}", True, col)
            c = camera.local(Vec2(*gap.mid))
            surface.blit(img, (c[0] + 4, c[1] - 12))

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

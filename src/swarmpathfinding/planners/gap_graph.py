"""Gap graph: plan which gaps between rocks to pass, not which corners to touch.

Built for sparse fields of convex rocks (docs/07-ship-swarm-architecture.md).
Concave rocks (a U, an S, a cave, a tunnelled giant) are seen as their convex
hull, and the free space between hull and rock gets a small triangle mesh whose
edges are gaps too, so routes lead into bays and down tunnels
(docs/09-concave-rocks.md).

1. Every remembered rock is coasted to "now" along its last velocity, grown
   by its age uncertainty and by the ship radius (plus a little clearance).
2. One site per rock (its centroid) plus sites every BORDER_STEP along the
   map border are triangulated (Delaunay). Each triangle edge between two
   sites is a **gap**: the free part of that edge once the two grown shapes
   are cut away. Its identity is the pair of site ids, which survives the
   rocks drifting, so it can be cached and tracked.
3. **Goal fields** ("highways"): for each goal, a backward Dijkstra from the
   goal's triangle over the gaps gives the exact cost to go from every gap it
   settles, and the next gap towards the goal. It is shared by every ship and
   group heading there, grown only as far as some ship needs it, and resumed
   when a ship starts beyond it. A ship then just walks down the field: no
   search when it starts on settled ground, and every route is optimal for
   the map the fleet knows. A gap that is closed (the shapes touch) or
   blocked by a third rock (checked lazily) is skipped. The fields live on
   the graph, which is rebuilt when a rock is found or forgotten (and every
   REBUILD_S while rocks drift), so routes made worse by new information are
   never reused.
4. **Traffic**: while walking down the field, a gap costs extra only when more
   ships are due through it at about the same time than it has lanes, so a
   few ships take the shortest gap however narrow, and a crowd spreads by gap
   width, leaving the highway where a way round is nearly as short.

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
from swarmpathfinding.core.convex import is_convex
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.core.protocols import BasePathfinder, EmptyDebugLayer
from swarmpathfinding.core.registry import register
from swarmpathfinding.core.results import Budget, PathResult
from swarmpathfinding.sim.portal import _threads

MARGIN = 0.03  # rocks are grown by the ship radius + this: any gap wider is open
COMFORT = 0.24  # gaps with less free width than this are tight: open, but cost extra
SQUEEZE = 4.0  # extra cost (distance units) of a gap with no room to spare, less for roomier ones
BORDER_STEP = 8.0  # spacing of the border sites
REBUILD_S = 0.5  # drifting rocks: rebuild the graph at least this often
DIRECT = 30.0  # a goal this close in a clear straight line needs no gaps
CRUISE = 6.0  # ship speed used to predict when a gap is reached
WIDE = 3.0  # drawing only: gaps this wide or wider are drawn fully green
# Traffic: each gap is a queue with `lanes(width)` lanes, each lane passing one
# ship every HEADWAY. Ships booked one behind another never wait; ships that
# arrive together beyond the lane count wait, and that wait (as distance) is
# the extra cost, so a wide crowd spreads over neighbouring gaps by width.
LANE = 1.2  # extra free width each further ship side by side needs (2 radii + spacing)
HEADWAY = LANE / CRUISE  # seconds one ship occupies a lane of a gap (~0.2 s)
TRAFFIC_WINDOW = 4.0  # bookings older than this (relative to a ship's own time) are ignored
GOAL = -1  # node id of the goal in the search
DELAUNAY, POCKET, MOUTH = 0, 1, 2  # Gap.kind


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
    kind: int = 0  # DELAUNAY, POCKET (an edge inside a concave rock's pocket) or MOUTH (pocket to outside)
    out: np.ndarray | None = None  # MOUTH: unit normal pointing out of the rock's hull

    @property
    def open(self) -> bool:
        return self.p is not None

    @property
    def mid(self) -> np.ndarray:
        return (self.p + self.q) * 0.5


def _rock_shapes(belief: BeliefMap, radius: float, now: float):
    """(ids, shapes, velocities, signatures, solids, pockets) of every remembered
    rock at `now`, grown by the ship radius + MARGIN (and by its age uncertainty).

    `shapes` are what the triangulation sees: the grown rock itself, or for a
    concave rock its convex hull (docs/09-concave-rocks.md). `solids` are the
    grown rocks themselves (the same object for convex rocks) and `pockets`,
    per rock, the free space between hull and rock as triangles ((k, 3, 2)
    arrays, one per pocket; empty for convex rocks).

    The grown outline of a record (and a concave rock's hull and pocket
    triangles) is cached and only translated along its drift at later times,
    so a rebuild does not re-buffer a hundred polygons or re-mesh a pocket.
    A record's signature changes when the rock is seen somewhere new, and its
    uncertainty bucket when it has been out of sight for another 0.25 s."""
    cache = belief.derived.setdefault("gap_shapes", {})
    ids, shapes, vels, sigs, solids, pockets = [], [], [], [], [], []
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
            base = planning_polygon(rec, t0, coast=False).buffer(radius + MARGIN, quad_segs=2)
            concave = not is_convex(np.array([(v.x, v.y) for v in rec.vertices]))
            hull, tris = (base, []) if not concave or base.is_empty else _hull_and_pockets(base)
            hit = (sig, radius, base, t0, hull, tris)
            cache[rec.id] = hit
        base, t_ref, hull, tris = hit[2], hit[3], hit[4], hit[5]
        if base.is_empty:
            continue
        dt = now - t_ref
        moved = (vx or vy) and dt != 0
        d = (vx * dt, vy * dt)
        solid = shapely.transform(base, lambda c, d=d: c + d) if moved else base
        shape = solid if hull is base else (shapely.transform(hull, lambda c, d=d: c + d) if moved else hull)
        tris = [t + np.array(d) for t in tris] if moved else tris
        grow = rec.uncertainty(now)
        bucket = round(grow * 4) / 4
        if bucket > 0:
            if shape is solid:
                shape = solid = solid.buffer(bucket, quad_segs=1)
            else:
                solid = solid.buffer(bucket, quad_segs=1)
                shape, tris = _hull_and_pockets(solid)
        ids.append(rec.id)
        shapes.append(shape)
        vels.append((vx, vy))
        sigs.append((sig, bucket))
        solids.append(solid)
        pockets.append(tris)
    return ids, shapes, vels, sigs, solids, pockets


def _cluster_concave(shapes: list, solids: list, pockets: list) -> set[int]:
    """Rocks that overlap a concave rock's hull (a pebble in its bay, or the
    other half of an asteroid cut by a tunnel) form one cluster with it: every
    member's shape becomes the hull of all their rocks, and the cluster's
    pockets (that hull minus all of them) go to its first member. Without
    this, two overlapping hulls each claimed the tunnel between them and
    neither pocket led anywhere. Changes the lists in place; returns the
    indices of rocks in clusters of two or more."""
    concave = [i for i, t in enumerate(pockets) if shapes[i] is not solids[i]]
    if not concave:
        return set()
    tree = shapely.STRtree(shapes)
    parent = list(range(len(shapes)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in concave:
        for j in tree.query(shapes[i], predicate="intersects"):
            j = int(j)
            if j != i and shapes[j].intersection(shapes[i]).area > 1e-6:
                parent[root(j)] = root(i)
    groups: dict[int, list[int]] = {}
    for i in range(len(shapes)):
        groups.setdefault(root(i), []).append(i)
    out: set[int] = set()
    for members in groups.values():
        if len(members) < 2:
            continue
        hull, tris = _hull_and_pockets(shapely.union_all([solids[m] for m in members]))
        for m in members:
            shapes[m] = hull
            pockets[m] = []
        pockets[members[0]] = tris
        out.update(members)
    return out


POCKET_MIN_AREA = 0.05  # bays smaller than this (in grown space) are ignored


def _hull_and_pockets(solid):
    """A grown concave rock's convex hull, and the free space between the two
    (its bays and tunnels) as constrained-Delaunay triangles, one (k, 3, 2)
    array per pocket. A bay narrower than a ship has already vanished: the
    rock is grown by the ship radius."""
    hull = solid.convex_hull
    out = []
    for part in shapely.get_parts(hull.difference(solid)):
        if part.geom_type != "Polygon" or part.area < POCKET_MIN_AREA:
            continue
        tris = shapely.get_parts(shapely.constrained_delaunay_triangles(part))
        arr = np.array([np.asarray(t.exterior.coords)[:3] for t in tris if t.area > 1e-9], dtype=float)
        if len(arr):
            out.append(arr)
    return hull, out


class GapGraph:
    """Triangulation of rocks + border, and its gaps, for one map version."""

    def __init__(self, belief: BeliefMap, radius: float, now: float, prev: GapGraph | None = None):
        self.now = now
        self.radius = radius
        w, h = float(belief.width), float(belief.height)
        self.width, self.height = w, h
        ids, shapes, vels, sigs, solids, pockets = _rock_shapes(belief, radius, now)
        self.solids = solids  # the grown rocks themselves (shapes are hulls for concave rocks)
        self.sig = dict(zip(ids, sigs))  # rock id -> (record signature, uncertainty bucket)
        self.n_rocks = len(shapes)
        clustered = _cluster_concave(shapes, solids, pockets)
        sites = [tuple(c) for c in shapely.get_coordinates(shapely.centroid(shapes))] if shapes else []
        for i in clustered:  # members share one hull: give each its own site, inside its rock
            sites[i] = tuple(shapely.get_coordinates(solids[i].representative_point())[0])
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
        # posts) it lies between. Traffic bookings are keyed by it.
        self.key_of = [(ids[g.a], ids[g.b]) if ids[g.a] <= ids[g.b] else (ids[g.b], ids[g.a]) for g in self.gaps]
        self.index_of = {k: g for g, k in enumerate(self.key_of)}
        self.inherited = 0
        self._cores: dict = {}
        self.fields: dict = {}  # goal -> GoalField, valid for this graph only
        self._split: dict = {}
        self.n_tri = len(self.faces)  # Delaunay triangles; pocket triangles come after
        if prev is not None:
            self._inherit(prev)
        self.pocket_tris: list[np.ndarray] = []  # for drawing: every pocket's triangles
        if any(len(t) for t in pockets):
            self._add_pockets(pockets)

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

    def _add_pockets(self, pockets: list) -> None:
        """Hook each concave rock's pockets into the graph (docs/09). Every
        pocket triangle becomes a face; an edge two pocket triangles share is
        a POCKET gap, and an edge on the hull (where the pocket opens to the
        outside) is a MOUTH gap, which also belongs to the Delaunay triangles
        just outside it. Goal fields, traffic and portal steering then run
        through bays and tunnels exactly as through gaps between rocks. Gap
        ids are (rock id, "pocket k edge ..."), stable while the rock's shape is."""
        outside = self.face_tree
        for i, tris_list in enumerate(pockets):
            if not tris_list:
                continue
            hull_ring = self.shapes[i].exterior
            solid = self.solids[i]
            rock = self.ids[i]
            for k, tris in enumerate(tris_list):
                self.pocket_tris.append(tris)
                first = len(self.faces)
                edges: dict = {}
                for t, tri in enumerate(tris):
                    f = first + t
                    self.faces.append((i, i, i))
                    self.face_gaps.append([])
                    self.face_polys.append(shapely.Polygon(tri))
                    for u, v in ((0, 1), (1, 2), (2, 0)):
                        a, b = tuple(np.round(tri[u], 6)), tuple(np.round(tri[v], 6))
                        edges.setdefault((min(a, b), max(a, b)), []).append((f, tri[u], tri[v], tri[3 - u - v]))
                for n_edge, (key, owners) in enumerate(sorted(edges.items())):
                    f, p, q, third = owners[0]
                    mid = (p + q) * 0.5
                    if len(owners) == 2:
                        kind = POCKET
                    elif hull_ring.distance(shapely.Point(mid)) < 1e-6:
                        kind = MOUTH
                    else:
                        continue  # against the rock: a wall
                    g = len(self.gaps)
                    gap = Gap(i, i, kind=kind, built=True)
                    gap.p, gap.q = np.array(p, float), np.array(q, float)
                    gap.width = min(float(np.linalg.norm(q - p)), 2.0 * float(solid.distance(shapely.Point(mid))))
                    if gap.width < 1e-3:
                        gap.p = gap.q = None
                    gap.faces = [o[0] for o in owners]
                    for o in owners:
                        self.face_gaps[o[0]].append(g)
                    if kind == MOUTH:
                        e = q - p
                        out_dir = np.array([e[1], -e[0]]) / max(float(np.linalg.norm(e)), 1e-9)
                        if float(out_dir @ (third - mid)) > 0:
                            out_dir = -out_dir  # away from the pocket triangle
                        gap.out = out_dir
                    if kind == MOUTH and outside is not None:
                        # the Delaunay triangles just outside the mouth also lead through it
                        probes = [shapely.Point(*(p + (q - p) * u + out_dir * 0.05)) for u in (0.2, 0.5, 0.8)]
                        for hit in sorted({int(h) for pt in probes for h in outside.query(pt, predicate="intersects")}):
                            gap.faces.append(hit)
                            self.face_gaps[hit].append(g)
                    self.gaps.append(gap)
                    tag = (rock, f"pocket{k}:{n_edge}")
                    self.key_of.append(tag)
                    self.index_of[tag] = g
        self.face_tree = shapely.STRtree(self.face_polys)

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
        """The face holding pt: a pocket triangle if pt is in a concave rock's
        bay or tunnel (Delaunay triangles cover the rock's hull too)."""
        if self.face_tree is None:
            return None
        hits = self.face_tree.query(Point(pt), predicate="intersects")
        if not len(hits):
            return None
        return int(max(hits)) if int(max(hits)) >= self.n_tri else int(hits[0])

    def line_clear(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Can a ship fly straight from a to b without touching a remembered
        rock? Tested against the rocks grown by the ship radius only (the MARGIN
        margin is shaved off again), so a ship that has drifted into a rock's
        margin, or a goal parked close to a rock, still counts as clear."""
        if self.tree is None:
            return True
        line = LineString([a, b])
        return not any(self.core(int(i)).intersects(line) for i in self.tree.query(line, predicate="intersects"))

    def core(self, i: int):
        """Rock i grown by a little less than the ship radius (MARGIN shaved off, and 0.05)."""
        hit = self._cores.get(i)
        if hit is None:
            hit = self._cores[i] = self.solids[i].buffer(-(MARGIN + 0.05), quad_segs=1)
        return hit

    def crossable(self, face: int, g: int, g2: int) -> bool:
        """Can a ship cross triangle `face` from gap g to gap g2? The two gaps
        share one corner X; the way between them runs round X, between X and
        the triangle's third edge. If X's grown outline reaches that edge (a
        rock against the map border, or a long rock lying across the
        triangle), it splits the triangle and the way is shut."""
        ga, gb = self.gaps[g], self.gaps[g2]
        if face >= self.n_tri or ga.kind or gb.kind:
            return True  # pocket triangles hold no rock corner; a mouth is entered from outside the hull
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
                # A pocket edge is tested against the rocks themselves: the hull
                # of its own cluster covers it by design.
                pool = self.solids if gap.kind else self.shapes
                others = [pool[int(i)] for i in self.tree.query(seg, predicate="intersects") if int(i) not in (gap.a, gap.b)]
                others = [o for o in others if o.intersection(seg).length > 1e-6] if gap.kind else others
                if others:
                    # A third rock lies across the gap: keep the widest stretch it
                    # leaves free. Closing the whole gap instead sealed off long
                    # rock-to-border edges that a placed wall only partly covered.
                    free = seg.difference(shapely.union_all(others))
                    pieces = [p for p in getattr(free, "geoms", [free]) if not p.is_empty]
                    piece = max(pieces, key=lambda p: p.length) if pieces else None
                    if piece is None or piece.length < 0.02:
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

    def squeeze(self, g: int) -> float:
        """Extra cost of passing gap g: SQUEEZE for a gap the ship only just
        fits through, falling to 0 at COMFORT free width. Tight gaps stay
        open, so a ship still squeezes through when the way round is long, and
        takes a roomier gap when the detour is short."""
        w = self.gaps[g].width
        return SQUEEZE * (1.0 - w / COMFORT) if w < COMFORT else 0.0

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


def lanes(width: float) -> int:
    """Ships that fit side by side through a gap. `width` is the free width
    left once both rocks are grown by a ship radius (+ MARGIN), so one ship
    fits in any open gap and each further LANE of width fits another."""
    return 1 + int(width / LANE)


def gap_delay(ahead: list[float], t: float, n_lanes: int) -> float:
    """How long a ship due at time t waits at a gap with n_lanes lanes, behind
    the ships due before it (their due times). Each ship holds a lane for
    HEADWAY; ships one behind another never wait, only ships that arrive at
    the same moment as more others than there are lanes do."""
    if len(ahead) < n_lanes:
        return 0.0
    free = [-math.inf] * n_lanes  # when each lane is next free
    for tt in sorted(ahead):
        lane = heapq.heappop(free)
        heapq.heappush(free, max(tt, lane) + HEADWAY)
    return max(0.0, free[0] - t)


def _closest(gap: Gap, x: np.ndarray) -> np.ndarray:
    """Point of the gap's free part (kept a little off its ends) nearest to x."""
    p, q = gap.p, gap.q
    d = q - p
    n2 = float(d @ d)
    if n2 < 1e-12:
        return p.copy()
    u = min(0.9, max(0.1, float((x - p) @ d) / n2))
    return p + d * u


def _drop_slivers(graph: GapGraph, chain: list[int]) -> list[int]:
    """Pocket meshes have fans of thin triangles where a rounded rock corner
    meets a mouth: the route then crosses several nearly identical edges in a
    row, and a ship can't tell which side of each it is on. Keep only the last
    of a run of pocket edges whose ends are all within SLIVER of the next one's."""
    if not any(graph.gaps[g].kind for g in chain):
        return chain
    out: list[int] = []
    for k, g in enumerate(chain):
        gap = graph.gaps[g]
        if gap.kind == POCKET and k + 1 < len(chain) and graph.gaps[chain[k + 1]].kind:
            nxt = graph.gaps[chain[k + 1]]
            ends = (gap.p, gap.q)
            if all(min(float(np.linalg.norm(e - nxt.p)), float(np.linalg.norm(e - nxt.q))) < SLIVER for e in ends):
                continue
        out.append(g)
    return out


SLIVER = 0.8  # pocket edges whose both ends are this close to the next edge's are merged into it


_GRAPHS: dict[int, tuple[tuple, GapGraph]] = {}


def gap_graph(belief: BeliefMap, radius: float, now: float) -> GapGraph:
    """One graph shared by every planner instance and every ship.

    It is rebuilt when a rock is discovered or forgotten, and while any known
    rock drifts also every REBUILD_S seconds so the drift is followed (the
    goal fields go with it). A still field keeps its graph and fields. A rock seen slightly off its
    predicted track (which bumps the belief many times a second in fog) waits
    for the next scheduled rebuild: rebuilding on every bump made most frames
    that planned pay ~20 ms for a fresh graph plus re-measuring its gaps."""
    moving = any(rec.velocity.x or rec.velocity.y for rec in belief.obstacles.values())
    key = (len(belief.obstacles), hash(tuple(belief.obstacles)), int(now / REBUILD_S) if moving else 0, radius)
    hit = belief.derived.get("gap_graph")
    if hit is not None and hit[0] == key:
        return hit[1]
    prev = hit[1] if hit is not None and hit[1].radius == radius else None
    graph = GapGraph(belief, radius, now, prev)
    belief.derived["gap_graph"] = (key, graph)
    return graph


class GoalField:
    """Cost to go from each gap to one goal: a backward Dijkstra from the goal's
    triangle over the gap graph, run only as far as ships need it and resumed
    when a ship starts somewhere it has not reached yet (like Silver's
    Reverse Resumable A*).

    A settled gap's cost is exact for the map as the fleet knows it, so every
    ship that starts on or reaches the field follows an optimal route without
    searching. The field belongs to one graph: when a rock is discovered or
    forgotten the graph is rebuilt and the field with it, so a route that new
    information made worse is never reused."""

    def __init__(self, graph: GapGraph, goal: np.ndarray, fg: int):
        self.graph = graph
        self.goal = goal
        self.togo: dict[int, float] = {}  # tentative until settled
        self.nxt: dict[int, int] = {}  # gap -> next gap towards the goal (GOAL: straight to it)
        self.at: dict[int, np.ndarray] = {}  # where the route crosses the gap
        self.exit: dict[int, int] = {}  # triangle the route enters after crossing the gap
        self.settled: set[int] = set()
        self.heap: list[tuple[float, int]] = []
        self.expanded = 0
        for g in graph.face_gaps[fg]:
            if graph.passable(g):
                pt = _closest(graph.gaps[g], goal)
                c = float(np.linalg.norm(goal - pt)) + graph.squeeze(g)
                if c < self.togo.get(g, math.inf):
                    self.togo[g], self.nxt[g], self.at[g], self.exit[g] = c, GOAL, pt, fg
                    heapq.heappush(self.heap, (c, g))

    def settle(self, targets: set[int]) -> int:
        """Grow the field until every target gap is settled (or unreachable).
        Returns how many gaps had to be expanded (0: pure reuse)."""
        graph, n = self.graph, 0
        todo = {g for g in targets if g not in self.settled}
        while todo and self.heap:
            c, g = heapq.heappop(self.heap)
            if g in self.settled or c > self.togo.get(g, math.inf) + 1e-9:
                continue
            self.settled.add(g)
            todo.discard(g)
            n += 1
            at = self.at[g]
            for face in graph.gaps[g].faces:
                if face == self.exit[g]:
                    continue  # a route crosses g: it reaches g from the other triangle
                for g2 in graph.face_gaps[face]:
                    if g2 == g or g2 in self.settled or not graph.passable(g2):
                        continue
                    if not graph.crossable(face, g2, g):
                        continue
                    pt2 = _closest(graph.gaps[g2], at)
                    c2 = c + float(np.linalg.norm(pt2 - at)) + graph.squeeze(g2)
                    nxt = g
                    # Any-angle (as in Theta*): if a straight line from g2 to the
                    # point after g still threads g, go there directly. Without
                    # this, a long rock-to-border gap's crossing point, fixed for
                    # its own successor, bent every route through it and made a
                    # tight opening look 50% further than it is.
                    j = self.nxt[g]
                    target = self.goal if j == GOAL else self.at[j]
                    pj = _closest(graph.gaps[g2], target)
                    gap = graph.gaps[g]
                    if _threads(pj, target, gap.p, gap.q, 0.05):
                        cj = (0.0 if j == GOAL else self.togo[j]) + float(np.linalg.norm(target - pj))
                        cj += graph.squeeze(g) + graph.squeeze(g2)
                        if cj < c2:
                            c2, pt2 = cj, pj
                    if c2 < self.togo.get(g2, math.inf) - 1e-9:
                        self.togo[g2], self.nxt[g2], self.at[g2], self.exit[g2] = c2, nxt, pt2, face
                        heapq.heappush(self.heap, (c2, g2))
        self.expanded += n
        return n


@register("gap_graph")
class GapGraphPlanner(BasePathfinder):
    name = "gap_graph"
    label = "gap graph"
    summary = (
        "Routes through the gaps between rocks (Delaunay edges between their centres). Each goal gets a shared "
        "field of exact costs to go (a resumable backward Dijkstra over the gaps), so ships heading the same way "
        "reuse optimal 'highways' instead of searching. Crowded gaps cost extra, so a crowd spreads by gap "
        "width. Ships aim at their own slot across each gap."
    )
    overlays = ("gaps by width (red = closed)", "chosen gaps", "goal field: optimal next gap from every settled gap (magenta)", "gap traffic: ships due / lanes (orange = over)")
    frees_start = False
    capabilities = {
        ("world", "continuous"): designed("sparse rocks: a route is the list of gaps to pass; concave rocks' bays and tunnels are meshed"),
        ("world", "grid"): cannot("merged grid walls are concave masses, not rocks; use a grid planner"),
        ("knowledge", "fog"): designed("unknown space is open; the field is rebuilt as rocks are discovered"),
        ("changes", "slow_edit"): adapted("the graph is rebuilt after the edit"),
        ("changes", "movers"): designed("gaps follow their drifting rocks and are judged at arrival time"),
        ("agents", "crowd"): designed("one shared graph and one field per goal; each ship gets its own slot in a gap"),
    }

    def __init__(self, agent_radius: float = 0.35, horizon: float = DIRECT):
        self.agent_radius = agent_radius
        self.horizon = horizon  # straight-line shortcut range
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
        extra: dict[str, Any] = {"graph": graph, "portals": [], "t_plan": now}
        if fs is None or fg is None or fs == fg:
            return self._result([], start, goal, graph, extra, 0, t0, truncated=False)
        # A clear straight line needs no gaps. Without this a ship that has
        # crossed a Delaunay edge where a rock's margin covers it is sent back
        # to that edge's free part, often behind it (measured: trips 1.24x the
        # straight distance even with avoidance off).
        if float(np.linalg.norm(gl - s)) <= self.horizon and graph.line_clear(s, gl):
            extra["direct"] = True
            return self._result([], start, goal, graph, extra, 0, t0, truncated=False)
        key_of = graph.key_of
        # The goal's field: exact cost to go from every gap it has settled so far,
        # shared by every ship heading to this goal on this graph (see GoalField).
        fkey = (fg, round(goal.x * 2), round(goal.y * 2))
        field = graph.fields.get(fkey)
        if field is None:
            field = graph.fields[fkey] = GoalField(graph, gl, fg)
        extra["field"] = field
        extra["fleet_table"] = self
        # Fleet traffic: gap key -> {ship: time it is due through the gap}.
        traffic = belief.derived.setdefault("gap_traffic", {})
        me = getattr(budget, "agent_id", None)
        held = set(self._release(traffic, me, now))
        extra["traffic"] = traffic


        def jam(g: int, dist: float) -> float:
            """Extra cost of gap g for a ship that gets there after `dist`: the
            time it would wait in the gap's queue, as distance (see gap_delay).
            Only ships due before this one count. A ship that already held the
            gap keeps its place; a newcomer also queues behind ships due at the
            same moment. Counting ships due after it too made pairs of ships
            push each other off a gap on every replan, in turn."""
            due = traffic.get(key_of[g])
            if not due:
                return 0.0
            t = now + dist / CRUISE
            last = t if key_of[g] in held else t + HEADWAY
            ahead = [tt for who, tt in due.items() if who != me and t - TRAFFIC_WINDOW < tt <= last]
            return gap_delay(ahead, t, lanes(graph.gaps[g].width)) * CRUISE

        # A ship pinned against a rock can sit in a sliver triangle whose gaps
        # lead nowhere; if its own triangle has no way out, it starts from every
        # triangle within a ship's reach.
        expansions = 0
        firsts: list[tuple[int, int]] = []  # (gap, the start triangle it leaves)
        for attempt in range(2):
            start_faces = [fs] if attempt == 0 else graph.faces_near(s, self.agent_radius + MARGIN + 0.6)
            firsts = [(g, f0) for f0 in start_faces for g in graph.face_gaps[f0] if graph.passable(g)]
            expansions += field.settle({g for g, _ in firsts})
            firsts = [(g, f0) for g, f0 in firsts if g in field.togo]
            if firsts:
                break
        if not firsts:
            extra["blocked"] = not field.togo
            self.table_misses += 1
            return PathResult(path=(start,), success=False, expansions=expansions,
                              runtime_ms=(time.perf_counter() - t0) * 1000, extra=extra)
        if expansions:
            self.table_misses += 1
        else:
            self.table_hits += 1
            extra["table_hit"] = True
        extra["expanded_now"] = expansions
        chain = self._follow(graph, field, s, fg, firsts, jam)
        if not chain:
            return PathResult(path=(start,), success=False, expansions=expansions,
                              runtime_ms=(time.perf_counter() - t0) * 1000, extra=extra)
        self._book(traffic, me, chain, key_of, graph, s, now)
        return self._result(chain, start, goal, graph, extra, expansions, t0, False)

    @staticmethod
    def _follow(graph: GapGraph, field: GoalField, s: np.ndarray, fg: int, firsts, jam) -> list[int]:
        """The ship's gaps: A* from s with the field's exact cost to go as the
        heuristic. With no traffic the heuristic is perfect, so the search walks
        straight down the field (one expansion per gap on the route). Traffic
        only adds cost, so the search leaves the field's highway exactly where
        a way round a crowded gap becomes cheaper, and nowhere else."""
        togo = field.togo
        cost: dict[int, float] = {}
        parent: dict[int, int] = {}
        came: dict[int, int] = {}
        at: dict[int, np.ndarray] = {}
        heap: list[tuple[float, float, int]] = []
        for g, f0 in firsts:
            pt = _closest(graph.gaps[g], s)
            d = float(np.linalg.norm(pt - s))
            c = d + jam(g, d) + graph.squeeze(g)
            if c < cost.get(g, math.inf):
                cost[g], parent[g], came[g], at[g] = c, -2, f0, pt
                heapq.heappush(heap, (c + togo[g], c, g))
        closed: set[int] = set()
        end = None
        while heap:
            _, c, g = heapq.heappop(heap)
            if g in closed or c > cost[g] + 1e-9:
                continue
            closed.add(g)
            if field.nxt.get(g) == GOAL:
                end = g  # its triangle holds the goal: straight there
                break
            for face in graph.gaps[g].faces:
                if face == came[g]:
                    continue
                for g2 in graph.face_gaps[face]:
                    if g2 == g or g2 in closed or g2 not in togo or not graph.crossable(face, g, g2):
                        continue
                    pt2 = _closest(graph.gaps[g2], at[g])
                    step = float(np.linalg.norm(pt2 - at[g]))
                    c2 = c + step + jam(g2, c + step) + graph.squeeze(g2)
                    if c2 < cost.get(g2, math.inf) - 1e-9:
                        cost[g2], parent[g2], came[g2], at[g2] = c2, g, face, pt2
                        heapq.heappush(heap, (c2 + togo[g2], c2, g2))
        if end is None:
            return []
        chain = [end]
        while parent[chain[-1]] != -2:
            chain.append(parent[chain[-1]])
        chain.reverse()
        return chain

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

    def _result(self, chain, start, goal, graph, extra, expansions, t0, truncated) -> PathResult:
        portals = []
        fg = graph.locate(np.array([goal.x, goal.y]))
        chain = _drop_slivers(graph, chain)
        for k, g in enumerate(chain):
            gap = graph.gaps[g]
            far = None
            if gap.kind:
                # Pocket and mouth gaps: which side is "through" can't be read off
                # the next target (round a bay's corner the next gap lies on the
                # near side of the mouth's line), so name a point on the far side.
                nxt = set(graph.gaps[chain[k + 1]].faces) if k + 1 < len(chain) else {fg}
                entered = [f for f in gap.faces if f in nxt]
                mid = (gap.p + gap.q) * 0.5
                if gap.kind == MOUTH:
                    inward = bool(entered) and entered[0] >= graph.n_tri
                    far = mid + gap.out * (-0.5 if inward else 0.5)
                elif entered:
                    far = np.asarray(graph.face_polys[entered[0]].centroid.coords[0], float)
            portals.append((gap.p.copy(), gap.q.copy(), graph.vels[gap.a].copy(), graph.vels[gap.b].copy(), gap.width, far))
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
        # Concave rocks (docs/09): the hull the triangulation sees (yellow) and
        # the pocket meshes inside it (purple); mouths are drawn thicker below.
        for i in range(graph.n_rocks):
            if graph.shapes[i] is not graph.solids[i] and graph.shapes[i].geom_type == "Polygon":
                ring = [camera.local(Vec2(float(x), float(y))) for x, y in graph.shapes[i].exterior.coords]
                pygame.draw.lines(layer, (255, 209, 102, 110), True, ring, 1)
        for tris in graph.pocket_tris:
            for tri in tris:
                pts = [camera.local(Vec2(float(x), float(y))) for x, y in tri]
                pygame.draw.lines(layer, (199, 125, 255, 70), True, pts, 1)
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
            if gap.kind == POCKET:
                color = (199, 125, 255, 120)
            pygame.draw.line(layer, color, camera.local(Vec2(*gap.p)), camera.local(Vec2(*gap.q)), 4 if gap.kind == MOUTH else 2)
        surface.blit(layer, (0, 0))
        for p, q, *_ in ex.get("portals", []):
            pygame.draw.line(surface, (90, 230, 255), camera.local(Vec2(*p)), camera.local(Vec2(*q)), 4)
        GapGraphPlanner._draw_field(surface, camera, ex, graph)
        GapGraphPlanner._draw_traffic(surface, camera, ex, graph)

    @staticmethod
    def _draw_traffic(surface, camera, ex, graph) -> None:
        """Fleet traffic: for every gap some ship has booked, the most ships due
        through it at the same moment (within one HEADWAY) / how many lanes it
        has. Orange when ships have to queue there (they pay extra, so the next
        ones look for another gap)."""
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
            n_lanes = lanes(gap.width)
            times = sorted(due.values())
            peak = max(sum(1 for u in times if t <= u < t + HEADWAY) for t in times)
            wait = gap_delay(times[:-1], times[-1], n_lanes) if len(times) > 1 else 0.0
            over = peak > n_lanes or wait > 0.0
            col = (255, 160, 60) if over else (200, 200, 210)
            if over:
                pygame.draw.line(surface, col, camera.local(Vec2(*gap.p)), camera.local(Vec2(*gap.q)), 3)
            img = font.render(f"{peak}/{n_lanes}", True, col)  # most ships due together / lanes
            c = camera.local(Vec2(*gap.mid))
            surface.blit(img, (c[0] + 4, c[1] - 12))

    @staticmethod
    def _draw_field(surface, camera, ex, graph) -> None:
        """The goal field ("highways"): every gap it has settled, with a line to
        the gap it leads to (magenta). Any ship that starts next to these
        follows them without searching; the lines are optimal routes for the
        map as the fleet knows it."""
        import pygame

        field: GoalField | None = ex.get("field")
        if field is None or field.graph is not graph:
            return
        col = (235, 90, 220)
        for g in field.settled:
            a = camera.local(Vec2(*field.at[g]))
            pygame.draw.circle(surface, col, a, 2)
            nxt = field.nxt.get(g, GOAL)
            if nxt == GOAL or nxt not in field.at:
                continue
            pygame.draw.line(surface, col, a, camera.local(Vec2(*field.at[nxt])), 1)
        owner = ex.get("fleet_table")
        hits = getattr(owner, "table_hits", 0)
        misses = getattr(owner, "table_misses", 0)
        if not pygame.font.get_init():
            pygame.font.init()
        font = pygame.font.Font(None, 20)
        n = ex.get("expanded_now", 0)
        this = "reused it as is" if not n else f"grew it by {n} gaps"
        rate = f"{hits / (hits + misses):.0%}" if hits + misses else "-"
        txt = f"goal field: {len(field.settled)} gaps settled  |  this route {this}  |  fleet reuse {rate} ({hits}/{hits + misses})"
        img = font.render(txt, True, col)
        surface.blit(img, (10, 10))

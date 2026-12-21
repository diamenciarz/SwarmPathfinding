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
3. **Local search, straight lines, highways**: a ship searches forward over
   the gaps from where it is (A*, straight-line distance to the goal as h)
   and stops at the first gap from which the goal is in clear straight view.
   Open or unseen space has nothing the fleet knows of in it, so there the
   route is that straight line and no gaps are measured. A route found
   without traffic is optimal for the known map and becomes a **highway**
   (per goal, shared by every ship and group heading there, see GoalField):
   a later ship that reaches it joins it without searching further. When the
   graph is rebuilt (a rock found, or drift every REBUILD_S), the highways
   are carried over and re-measured; where new information cut one, the part
   beyond the cut is kept, since nothing changed there. A gap that is closed
   (the shapes touch) or blocked by a third rock (checked lazily) is skipped.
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

from swarmpathfinding.core.belief import BeliefMap, is_jam, planning_polygon
from swarmpathfinding.core.capabilities import adapted, cannot, designed
from swarmpathfinding.core.convex import is_convex
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.core.protocols import BasePathfinder, EmptyDebugLayer
from swarmpathfinding.core.registry import register
from swarmpathfinding.core.results import Budget, PathResult
from swarmpathfinding.sim.portal import _threads

MARGIN = 0.03  # rocks are grown by the ship radius + this: any gap wider is open
COMFORT = 0.24  # gaps with less free width than this are tight: open, but cost extra
JAM_SHUT = 1.5  # a gap at a jam (sim marks a stuck pass) narrower than this is shut: ships plan round it
SQUEEZE = 4.0  # extra cost (distance units) of a gap with no room to spare, less for roomier ones
BORDER_STEP = 8.0  # spacing of the border sites
REBUILD_S = 1.0  # drifting rocks: rebuild the graph at least this often (0.5 cost 4-13% more planning for the same arrivals)
DIRECT = math.inf  # a goal this close in a clear straight line needs no gaps (any distance)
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
CROWD_EXP = 48  # gaps a search may expand while dodging queues before it gives up dodging
CROWDED = object()  # _search result: gave up dodging queues
JOIN_SLACK = 0.1  # a ship joins a highway at once when it is within 10% of a lower bound on any route
DELAUNAY, POCKET, MOUTH = 0, 1, 2  # Gap.kind
LOCAL_MAX = 12  # more rocks found or forgotten at once than this: rebuild the whole graph
LOCAL_UPDATES = True  # still fields: add and remove rocks in place instead of rebuilding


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
    todo: list = []  # convex rocks: (index, cached outline, drift offset or None, uncertainty bucket)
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
            hit = (sig, radius, base, t0, hull, tris, base.is_empty)
            cache[rec.id] = hit
        base, t_ref, hull, tris = hit[2], hit[3], hit[4], hit[5]
        if hit[6]:
            continue
        dt = now - t_ref
        moved = bool((vx or vy) and dt != 0)
        d = (vx * dt, vy * dt)
        bucket = round(rec.uncertainty(now) * 4) / 4
        if hull is base:  # convex: moved and grown below, all at once
            todo.append((len(ids), base, d if moved else None, bucket))
            solid = shape = base
        else:
            solid = shapely.transform(base, lambda c, d=d: c + d) if moved else base
            shape = shapely.transform(hull, lambda c, d=d: c + d) if moved else hull
            tris = [t + np.array(d) for t in tris] if moved else tris
            if bucket > 0:
                solid = solid.buffer(bucket, quad_segs=1)
                shape, tris = _hull_and_pockets(solid)
        ids.append(rec.id)
        shapes.append(shape)
        vels.append((vx, vy))
        sigs.append((sig, bucket))
        solids.append(solid)
        pockets.append(tris)
    # Convex rocks (nearly all): translate every drifting one along its drift in
    # one call, then grow the ones out of sight by their uncertainty in another.
    mv = [t for t in todo if t[2] is not None]
    if mv:
        geoms = np.array([t[1] for t in mv], dtype=object)
        off = np.repeat(np.array([t[2] for t in mv], dtype=float), shapely.get_num_coordinates(geoms), axis=0)
        for (k, *_), g in zip(mv, shapely.transform(geoms, lambda c: c + off).tolist()):
            shapes[k] = solids[k] = g
    gr = [t for t in todo if t[3] > 0]
    if gr:
        geoms = np.array([shapes[t[0]] for t in gr], dtype=object)
        for (k, *_), g in zip(gr, shapely.buffer(geoms, np.array([t[3] for t in gr]), quad_segs=1).tolist()):
            shapes[k] = solids[k] = g
    return ids, shapes, vels, sigs, solids, pockets


def _cluster_concave(shapes: list, solids: list, pockets: list, loose: set[int] = frozenset()) -> set[int]:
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
            if j != i and j not in loose and shapes[j].intersection(shapes[i]).area > 1e-6:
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


WALL_REACH = 1.0  # a point this close to a pocket, but in its wall's margin, counts as in the pocket
POCKET_MIN_AREA = 0.05  # bays smaller than this (in grown space) are ignored


def _corner_sites(sites: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Site index of every triangle corner (coordinates rounded alike), and
    which triangles have all three corners at sites (the rest are dropped)."""
    if not len(corners):
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)
    key = sites[:, 0] + 1j * sites[:, 1]
    order = np.argsort(key, kind="stable")
    sk = key[order]
    ck = (corners[..., 0] + 1j * corners[..., 1]).reshape(-1)
    pos = np.clip(np.searchsorted(sk, ck), 0, len(sk) - 1)
    # the first site with exactly these coordinates (as a dict lookup would give the last; sites are distinct)
    found = sk[pos] == ck
    idx = order[pos].reshape(-1, 3)
    ok = found.reshape(-1, 3).all(axis=1)
    return idx[ok], np.nonzero(ok)[0]


def _orient(a, b, c) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _in_circle(sites: np.ndarray, tri, p: np.ndarray) -> bool:
    """Is p strictly inside the circumcircle of triangle `tri` (site indices)?"""
    a, b, c = sites[tri[0]], sites[tri[1]], sites[tri[2]]
    if _orient(a, b, c) < 0:
        b, c = c, b
    ax, ay = a[0] - p[0], a[1] - p[1]
    bx, by = b[0] - p[0], b[1] - p[1]
    cx, cy = c[0] - p[0], c[1] - p[1]
    det = (ax * ax + ay * ay) * (bx * cy - cx * by) - (bx * bx + by * by) * (ax * cy - cx * ay) + (cx * cx + cy * cy) * (ax * by - bx * ay)
    return det > 1e-9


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
        # Jams (temporary blocked spots, sim/simulation.py) never join a concave
        # rock's cluster: that would re-mesh its pockets on every rebuild. A jam
        # in a bay still closes the pocket gaps it lies across (third-rock check).
        clustered = _cluster_concave(shapes, solids, pockets, {k for k, rid in enumerate(ids) if is_jam(rid)})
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
        self.rock = [True] * self.n_rocks + [False] * k_border  # site i is a rock (else a border post)
        self.shapes = shapes
        self.vels = np.array(vels, dtype=float).reshape(-1, 2)
        self.sites = np.array(sites, dtype=float).reshape(-1, 2)
        if shapes:
            shapely.prepare(shapes)
        self.tree = shapely.STRtree(shapes) if shapes else None
        # triangulate; map triangle corners back to site indices (vectorised)
        tris = shapely.get_parts(shapely.delaunay_triangles(shapely.multipoints(self.sites)))
        corners = np.round(shapely.get_coordinates(tris), 6).reshape(-1, 4, 2)[:, :3, :] if len(tris) else np.zeros((0, 3, 2))
        idx_arr, keep = _corner_sites(np.round(self.sites, 6), corners)
        self.faces: list[tuple[int, int, int]] = [tuple(t) for t in idx_arr.tolist()]
        self.gaps: list[Gap] = []
        self.face_gaps: list[list[int]] = []
        edge_of: dict[tuple[int, int], int] = {}
        if len(idx_arr):
            # every triangle's three edges (u-v, v-w, w-u), numbered by first appearance
            e = np.stack([idx_arr, np.roll(idx_arr, -1, axis=1)], axis=2).reshape(-1, 2)
            e.sort(axis=1)
            code = e[:, 0].astype(np.int64) * (len(self.sites) + 1) + e[:, 1]
            _, first, inv = np.unique(code, return_index=True, return_inverse=True)
            order = np.argsort(first, kind="stable")
            rank = np.empty(len(order), dtype=np.int64)
            rank[order] = np.arange(len(order))
            gid = rank[inv.reshape(-1)]
            ends = e[first[order]].tolist()
            self.gaps = [Gap(u, v) for u, v in ends]
            edge_of = {(u, v): g for g, (u, v) in enumerate(ends)}
            fg = gid.reshape(-1, 3).tolist()
            self.face_gaps = fg
            gaps = self.gaps
            for f, mine in enumerate(fg):
                for g in mine:
                    gaps[g].faces.append(f)
        keep = keep.tolist()
        self.face_polys = list(tris[keep]) if keep else []
        self.face_tree = shapely.STRtree(self.face_polys) if self.face_polys else None
        self.edge_of = edge_of
        # Gap identity that survives rebuilds: the ids of the two rocks (or border
        # posts) it lies between. Traffic bookings are keyed by it.
        self.key_of = [(ids[g.a], ids[g.b]) if ids[g.a] <= ids[g.b] else (ids[g.b], ids[g.a]) for g in self.gaps]
        self.index_of = {k: g for g, k in enumerate(self.key_of)}
        self.inherited = 0
        self._cores: dict = {}
        self.fields: dict = {}  # goal -> GoalField on this graph
        # the previous graph's fields, carried over (re-measured) when first used
        self.old_fields: dict = {}
        if prev is not None:
            self.old_fields = dict(list({**prev.old_fields, **prev.fields}.items())[-32:])
            prev.old_fields = {}  # (so old graphs are not kept alive in a chain)
        self._split: dict = {}
        self.n_tri = len(self.faces)  # Delaunay triangles; pocket triangles come after (in a fresh graph)
        self.is_pocket = [False] * self.n_tri
        self.local_updates = 0  # rocks added or removed in place since the graph was built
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
        moving = self.vels.any(axis=1).tolist()
        vels = self.vels.tolist()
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
                if moving[gap.a] or moving[gap.b]:
                    gap.built = False  # closed but drifting: it may have opened
                    self.inherited -= 1
                continue
            p, q = (old.p, old.q) if prev.ids[old.a] == ia else (old.q, old.p)
            if moving[gap.a] or moving[gap.b]:
                (vax, vay), (vbx, vby) = vels[gap.a], vels[gap.b]
                p2 = np.array([p[0] + vax * dt, p[1] + vay * dt])
                q2 = np.array([q[0] + vbx * dt, q[1] + vby * dt])
                dx2, dy2 = q2[0] - p2[0], q2[1] - p2[1]
                dx, dy = q[0] - p[0], q[1] - p[1]
                width = max(0.0, old.width + (math.sqrt(dx2 * dx2 + dy2 * dy2) - math.sqrt(dx * dx + dy * dy)))
            else:
                p2, q2, width = p.copy(), q.copy(), old.width
            gap.p, gap.q = p2, q2
            gap.width = width
            if gap.width < 1e-3:
                gap.p = gap.q = None

    # ------------------------------------------------------- local updates

    def update(self, belief: BeliefMap, now: float) -> bool:
        """Change the graph in place for rocks the fleet has just found or
        forgotten, when no known rock drifts: each new rock's site is inserted
        into the triangulation (only the triangles whose circumcircle holds it
        are redone) and each forgotten one is taken out (only its own
        triangles are redone). Every other triangle and gap keeps its index
        and measurement, and the highways keep every part that is still
        provably the best way (see `_prune_fields`). Returns False, changing
        nothing, when the change is not local enough (concave rocks involved,
        many rocks at once); the caller then rebuilds the whole graph."""
        ids, shapes, vels, sigs, solids, _pockets = _rock_shapes(belief, self.radius, now)
        if any(v[0] or v[1] for v in vels):
            return False
        new_sig = dict(zip(ids, sigs))
        if len(self.shapes) < len(self.ids):  # shapes and solids are per site from here on (border posts: None)
            self.shapes = self.shapes + [None] * (len(self.ids) - len(self.shapes))
            self.solids = self.solids + [None] * (len(self.ids) - len(self.solids))
        index = {rid: i for i, rid in enumerate(self.ids) if self.rock[i] and self.shapes[i] is not None}
        gone = [rid for rid in index if new_sig.get(rid) != self.sig.get(rid)]
        added = [k for k, rid in enumerate(ids) if rid not in index or new_sig[rid] != self.sig.get(rid)]
        if not gone and not added:
            self.now = now
            return True
        if len(gone) + len(added) > LOCAL_MAX:
            return False
        concave = [i for i in range(len(self.shapes)) if self.shapes[i] is not None and self.shapes[i] is not self.solids[i]]
        hulls = [self.shapes[i] for i in concave]
        for k in added:
            if shapes[k] is not solids[k] or any(shapes[k].intersects(hl) for hl in hulls):
                return False  # a concave rock, or a rock in a concave rock's bay: its cluster changes
            x, y = shapely.get_coordinates(shapely.centroid(shapes[k]))[0]
            if not (0.0 < x < self.width and 0.0 < y < self.height):
                return False
        for rid in gone:
            if index[rid] in concave or self._near_pocket(self.shapes[index[rid]]):
                return False
        # Work on a copy of the triangulation's bookkeeping, so a failed step
        # leaves the graph untouched.
        saved = (list(self.faces), list(self.face_gaps), list(self.face_polys), list(self.is_pocket), dict(self.edge_of),
                 [(g.faces[:], g.p, g.q, g.width, g.built, g.checked) for g in self.gaps], len(self.gaps),
                 list(self.sites), list(self.ids), list(self.rock), list(self.shapes), list(self.solids), dict(self.index_of),
                 len(self.key_of), self.vels)
        changed_shapes = []
        removed = []
        ok = True
        for rid in gone:
            i = index[rid]
            changed_shapes.append(self.shapes[i])
            removed.append(self.shapes[i])
            if not self._remove_site(i):
                ok = False
                break
        if ok:
            for k in added:
                if not self._insert_site(ids[k], shapes[k]):
                    ok = False
                    break
                changed_shapes.append(shapes[k])
        if not ok:
            (self.faces, self.face_gaps, self.face_polys, self.is_pocket, self.edge_of, gstate, n_gaps,
             self.sites, self.ids, self.rock, self.shapes, self.solids, self.index_of, n_keys, self.vels) = saved
            del self.gaps[n_gaps:]
            del self.key_of[n_keys:]
            for g, (fs, p, q, w, b, c) in zip(self.gaps, gstate):
                g.faces, g.p, g.q, g.width, g.built, g.checked = fs, p, q, w, b, c
            self.sites = np.array(self.sites, dtype=float).reshape(-1, 2)
            return False
        self.sig = new_sig
        self.now = now
        live = [g for g in self.shapes if g is not None]
        self.tree = shapely.STRtree(self.shapes) if live else None
        self.face_tree = shapely.STRtree(self.face_polys)
        # Gaps whose measurement a changed rock can touch are measured again lazily.
        touched_faces: set[int] = set()
        for shp in changed_shapes:
            touched_faces.update(int(f) for f in self.face_tree.query(shp, predicate="intersects"))
        reset: set[int] = set()
        for f in touched_faces:
            for g in self.face_gaps[f]:
                gap = self.gaps[g]
                if gap.kind == DELAUNAY and gap.built:
                    gap.built = gap.checked = False
                    gap.p = gap.q = None
                    gap.width = 0.0
                    reset.add(g)
        self._prune_fields(reset, [s for k, s in enumerate(shapes) if k in set(added)], removed)
        self.local_updates += len(gone) + len(added)
        return True

    def _near_pocket(self, shape) -> bool:
        """Does `shape` touch a triangle next to a pocket (a mouth's outside)?"""
        for f in self.face_tree.query(shape, predicate="intersects"):
            if any(self.gaps[g].kind for g in self.face_gaps[int(f)]):
                return True
        return False

    def _new_gap(self, u: int, v: int) -> int:
        key = (min(u, v), max(u, v))
        g = self.edge_of.get(key)
        if g is None:
            g = len(self.gaps)
            self.edge_of[key] = g
            self.gaps.append(Gap(*key))
            a, b = self.ids[key[0]], self.ids[key[1]]
            tag = (a, b) if a <= b else (b, a)
            self.key_of.append(tag)
            self.index_of[tag] = g
        return g

    def _add_face(self, tri: tuple[int, int, int]) -> int:
        f = len(self.faces)
        self.faces.append(tri)
        self.is_pocket.append(False)
        self.face_polys.append(shapely.Polygon(self.sites[list(tri)]))
        mine = []
        for u, v in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            g = self._new_gap(u, v)
            self.gaps[g].faces.append(f)
            mine.append(g)
        self.face_gaps.append(mine)
        return f

    def _kill_faces(self, dead: set[int]) -> None:
        for f in dead:
            for g in self.face_gaps[f]:
                gap = self.gaps[g]
                gap.faces = [o for o in gap.faces if o != f]
                if not gap.faces:  # inside the redone region: gone
                    gap.p = gap.q = None
                    gap.width = 0.0
                    gap.built = gap.checked = True
                    key = (min(gap.a, gap.b), max(gap.a, gap.b))
                    if self.edge_of.get(key) == g:
                        del self.edge_of[key]
                    tag = self.key_of[g]
                    if self.index_of.get(tag) == g:
                        del self.index_of[tag]
            self.faces[f] = None
            self.face_polys[f] = None
            self.face_gaps[f] = []

    def _insert_site(self, rid: str, shape) -> bool:
        """Bowyer-Watson: add a rock's site, redoing only the triangles whose
        circumcircle holds it (the rest of a Delaunay triangulation stays)."""
        p = np.asarray(shapely.get_coordinates(shapely.centroid(shape))[0], dtype=float)
        hits = [int(f) for f in self.face_tree.query(Point(p), predicate="intersects") if not self.is_pocket[int(f)]]
        if not hits:
            return False
        live = np.array([not (r and shp is None) for r, shp in zip(self.rock, self.shapes)], dtype=bool)
        if float(np.min(np.linalg.norm(self.sites[live] - p, axis=1))) < 1e-6:
            return False  # on top of another site
        cavity = {hits[0]}
        stack = [hits[0]]
        while stack:
            f = stack.pop()
            for g in self.face_gaps[f]:
                gap = self.gaps[g]
                if gap.kind:
                    return False  # next to a pocket mouth
                for o in gap.faces:
                    if o not in cavity and not self.is_pocket[o] and _in_circle(self.sites, self.faces[o], p):
                        cavity.add(o)
                        stack.append(o)
        boundary = []
        for f in cavity:
            for g in self.face_gaps[f]:
                gap = self.gaps[g]
                if gap.kind:
                    return False
                if not any(o in cavity for o in gap.faces if o != f):
                    boundary.append((gap.a, gap.b))
        k = len(self.ids)
        self.ids.append(rid)
        self.rock.append(True)
        self.shapes.append(shape)
        self.solids.append(shape)
        self.sites = np.vstack([self.sites, p[None, :]])
        self.vels = np.vstack([self.vels, np.zeros((1, 2))])
        shapely.prepare(shape)
        self._kill_faces(cavity)
        for u, v in boundary:
            if abs(_orient(self.sites[u], self.sites[v], p)) < 1e-12:
                return False  # degenerate (the site on a hull edge)
            self._add_face((u, v, k))
        return True

    def _remove_site(self, i: int) -> bool:
        """Take a forgotten rock's site out: its triangles are replaced by the
        Delaunay triangles of their outer corners that lie in the hole."""
        star = {f for f, tri in enumerate(self.faces) if tri is not None and i in tri}
        if not star or any(self.is_pocket[f] for f in star):
            return False
        if any(self.gaps[g].kind for f in star for g in self.face_gaps[f]):
            return False
        hole = shapely.union_all([self.face_polys[f] for f in star])
        link = sorted({v for f in star for v in self.faces[f] if v != i})
        pts = self.sites[link]
        tris = shapely.get_parts(shapely.delaunay_triangles(MultiPoint(pts)))
        lookup = {(round(float(x), 6), round(float(y), 6)): v for v, (x, y) in zip(link, pts.tolist())}
        new = []
        area = 0.0
        inner = hole.buffer(1e-7)
        for t in tris:
            if not inner.contains(t.representative_point()):
                continue
            corners = np.round(np.asarray(t.exterior.coords)[:3], 6).tolist()
            idx = [lookup.get((x, y)) for x, y in corners]
            if any(v is None for v in idx):
                return False
            new.append(tuple(idx))
            area += t.area
        if abs(area - hole.area) > 1e-6 * max(1.0, hole.area):
            return False  # the hole is not covered exactly (degenerate corners)
        self._kill_faces(star)
        self.shapes[i] = None
        self.solids[i] = None
        for tri in new:
            self._add_face(tri)
        return True

    def _prune_fields(self, reset: set[int], added: list, removed: list) -> None:
        """Keep the parts of every highway that are still provably the best
        way after rocks were added or removed in place. A new rock only makes
        other ways longer, so a highway stretch survives unless it crosses a
        gap that was redone or re-measured, or the new rock lies on its line.
        A forgotten rock can open a shortcut: a stretch survives only if its
        cost to go is no more than the shortest way through the freed space
        could be (straight to the rock's bounding circle and on to the goal).
        A stretch whose onward part is dropped is dropped too."""
        if not self.fields:
            return
        circles = []
        for shp in removed:
            x0, y0, x1, y1 = shp.bounds
            c = np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5])
            circles.append((c, 0.5 * math.hypot(x1 - x0, y1 - y0)))
        for fld in self.fields.values():
            if not fld.togo:
                continue
            keys = list(fld.togo)
            bad = set()
            for g in keys:
                gap = self.gaps[g]
                if g in reset or not gap.faces or self.faces[fld.exit[g]] is None:
                    bad.add(g)
                    continue
                for c, r in circles:
                    lb = float(np.linalg.norm(fld.at[g] - c)) + float(np.linalg.norm(fld.goal - c)) - 2.0 * r
                    if fld.togo[g] > lb + 1e-9:
                        bad.add(g)
                        break
            if added:
                rest = [g for g in keys if g not in bad]
                if rest:
                    ends = [fld.goal if fld.nxt[g] == GOAL else fld.at[fld.nxt[g]] for g in rest]
                    legs = shapely.linestrings([[fld.at[g], e] for g, e in zip(rest, ends)])
                    hit = np.zeros(len(rest), dtype=bool)
                    for shp in added:
                        hit |= shapely.intersects(legs, shp)
                    bad.update(g for g, h in zip(rest, hit.tolist()) if h)
            if not bad:
                continue
            memo: dict[int, bool] = {}
            for g in keys:
                # a stretch survives only if the whole highway after it does
                walk = []
                x = g
                while x not in memo and x != GOAL and x in fld.togo:
                    memo[x] = False  # (guards against loops)
                    walk.append(x)
                    x = fld.nxt[x]
                good = x == GOAL or memo.get(x, False)
                for y in reversed(walk):
                    good = good and y not in bad
                    memo[y] = good
            for g in keys:
                if not memo[g]:
                    del fld.togo[g], fld.nxt[g], fld.at[g], fld.exit[g]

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
                    self.is_pocket.append(True)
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
        rock_a, rock_b = self.rock[a], self.rock[b]
        if not rock_a and not rock_b and self._same_side(a, b):
            return gap  # along the map edge: a wall
        seg = LineString([self.sites[a], self.sites[b]])
        cut = [self.shapes[i] for i in (a, b) if self.rock[i]]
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
        if width < JAM_SHUT and (is_jam(self.ids[a]) or is_jam(self.ids[b])):
            gap.p = gap.q = None  # a jam shuts the narrow pass it sits in (no squeezing past it)
            return gap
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
        pockets = [int(f) for f in hits if self.is_pocket[int(f)]]
        if pockets:
            return max(pockets)
        if self.pocket_tris and self.tree is not None:
            # In the margin of a concave rock's wall: no pocket triangle holds
            # the point, but the triangle under the hull it falls in leads
            # straight through rock. It belongs to the pocket beside it.
            hulls = [int(i) for i in self.tree.query(Point(pt), predicate="intersects")]
            if any(self.shapes[i] is not self.solids[i] for i in hulls):
                near = [(self.face_polys[f].distance(Point(pt)), f) for f in self.faces_near(pt, WALL_REACH) if self.is_pocket[f]]
                if near:
                    return min(near)[1]
        return int(hits[0])

    def line_clear(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Can a ship fly straight from a to b without touching a remembered
        rock? Tested against the rocks grown by the ship radius only (the MARGIN
        margin is shaved off again), so a ship that has drifted into a rock's
        margin, or a goal parked close to a rock, still counts as clear."""
        if self.tree is None:
            return True
        line = LineString(np.array([a, b], dtype=float))
        hits = self.tree.query(line)  # bounding boxes only: a core lies inside its rock's box
        if not len(hits):
            return True
        return not shapely.intersects(np.array([self.core(int(i)) for i in hits], dtype=object), line).any()

    def core(self, i: int):
        """Rock i grown by a little less than the ship radius (MARGIN shaved off, and 0.05)."""
        hit = self._cores.get(i)
        if hit is None:
            hit = self._cores[i] = self.solids[i].buffer(-(MARGIN + 0.05), quad_segs=1)
            shapely.prepare(hit)
        return hit

    def crossable(self, face: int, g: int, g2: int) -> bool:
        """Can a ship cross triangle `face` from gap g to gap g2? The two gaps
        share one corner X; the way between them runs round X, between X and
        the triangle's third edge. If X's grown outline reaches that edge (a
        rock against the map border, or a long rock lying across the
        triangle), it splits the triangle and the way is shut."""
        ga, gb = self.gaps[g], self.gaps[g2]
        if self.is_pocket[face] or ga.kind or gb.kind:
            return True  # pocket triangles hold no rock corner; a mouth is entered from outside the hull
        shared = {ga.a, ga.b} & {gb.a, gb.b}
        if len(shared) != 1:
            return True
        x = shared.pop()
        if not self.rock[x]:
            return True
        key = (face, x)
        hit = self._split.get(key)
        if hit is None:
            y, z = [v for v in self.faces[face] if v != x][:2]
            hit = self._split[key] = not self.shapes[x].intersects(LineString([self.sites[y], self.sites[z]]))
        return hit

    def side_face(self, g: int, pt: np.ndarray) -> int | None:
        """The triangle of gap g on pt's side of it."""
        gap = self.gaps[g]
        if gap.kind != DELAUNAY:
            return None  # pocket and mouth gaps: carried highways stop there
        a, b = self.sites[gap.a], self.sites[gap.b]
        e = b - a
        want = e[0] * (pt[1] - a[1]) - e[1] * (pt[0] - a[0])
        for f in gap.faces:
            if self.is_pocket[f]:
                continue
            third = next((v for v in self.faces[f] if v not in (gap.a, gap.b)), None)
            if third is None:
                continue
            o = self.sites[third]
            side = e[0] * (o[1] - a[1]) - e[1] * (o[0] - a[0])
            if side * want > 0:
                return f
        return None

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
        if self.rock[gap.a] and self.rock[gap.b]:
            from shapely.affinity import translate

            sa = translate(self.shapes[gap.a], *(va * dt))
            sb = translate(self.shapes[gap.b], *(vb * dt))
            return float(sa.distance(sb))
        # rock against the border: it closes the gap by however far it drifts towards the border site
        rock = gap.a if self.rock[gap.a] else gap.b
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


def graph_field(graph: GapGraph, goal: np.ndarray, fg: int, horizon: float) -> GoalField:
    """The highways to `goal` on this graph: shared by every ship heading
    there, and carried over from the previous graph when it was rebuilt."""
    key = (round(float(goal[0]) * 2), round(float(goal[1]) * 2))
    field = graph.fields.get(key)
    if field is None:
        old = graph.old_fields.pop(key, None)
        field = old.carry(graph, fg, horizon) if old is not None else GoalField(graph, goal)
        graph.fields[key] = field
    return field


def gap_graph(belief: BeliefMap, radius: float, now: float) -> GapGraph:
    """One graph shared by every planner instance and every ship.

    When a rock is discovered or forgotten in a still field, the graph is
    changed in place round it (`GapGraph.update`). It is rebuilt when that is
    not possible, and while any known rock drifts also every REBUILD_S seconds
    so the drift is followed (the highways are carried over to it). A still field keeps its graph and fields. A rock seen slightly off its
    predicted track (which bumps the belief many times a second in fog) waits
    for the next scheduled rebuild: rebuilding on every bump made most frames
    that planned pay ~20 ms for a fresh graph plus re-measuring its gaps."""
    moving = any(rec.velocity.x or rec.velocity.y for rec in belief.obstacles.values())
    key = (len(belief.obstacles), hash(tuple(belief.obstacles)), int(now / REBUILD_S) if moving else 0, radius)
    hit = belief.derived.get("gap_graph")
    if hit is not None and hit[0] == key:
        return hit[1]
    prev = hit[1] if hit is not None and hit[1].radius == radius else None
    if LOCAL_UPDATES and prev is not None and not moving and hit[0][2] == 0 and prev.update(belief, now):
        belief.derived["gap_graph"] = (key, prev)
        return prev
    graph = GapGraph(belief, radius, now, prev)
    belief.derived["gap_graph"] = (key, graph)
    return graph


class GoalField:
    """Highways to one goal: routes ships have already found, stored gap by gap
    as (exact cost to go, next gap, where the route crosses the gap).

    Ships search forward from where they are (see `GapGraphPlanner._search`)
    and stop as soon as they reach a gap on a highway, or a gap from which the
    goal is in clear straight view. A search that met no traffic is optimal
    for the map the fleet knows, so its route is added here, and every later
    ship that reaches it follows it without searching further.

    Nothing is worked out ahead of need: no gaps are measured over open or
    unseen space, where the route is a straight line. When the graph is
    rebuilt (a rock found, or drift), the highways are carried over: every
    gap that still exists, is still open and still leads to the next one keeps
    its place, re-measured; a highway cut by new information keeps the part
    beyond the cut, because nothing there changed."""

    def __init__(self, graph: GapGraph, goal: np.ndarray):
        self.graph = graph
        self.goal = goal
        self.togo: dict[int, float] = {}
        self.nxt: dict[int, int] = {}  # gap -> next gap towards the goal (GOAL: straight to it)
        self.at: dict[int, np.ndarray] = {}  # where the highway crosses the gap
        self.exit: dict[int, int] = {}  # triangle the highway enters after crossing the gap
        self.expanded = 0
        self.carried = 0  # highway gaps that survived the last rebuild

    @property
    def settled(self):
        return self.togo.keys()

    def add(self, chain: list[int], ats: list[np.ndarray], exits: list[int], togo: list[float], n: int | None = None) -> None:
        """Store the first n gaps of a route (all by default). Each points at
        the next gap of the whole chain, and the chain's last gap at the goal."""
        for i, g in enumerate(chain[: len(chain) if n is None else n]):
            if g in self.togo and self.togo[g] <= togo[i] + 1e-9:
                continue
            self.togo[g] = togo[i]
            self.nxt[g] = chain[i + 1] if i + 1 < len(chain) else GOAL
            self.at[g] = ats[i]
            self.exit[g] = exits[i]

    def suffix(self, g: int) -> list[int]:
        out = [g]
        while self.nxt[out[-1]] != GOAL and len(out) < 10_000:
            out.append(self.nxt[out[-1]])
        return out

    def carry(self, graph: GapGraph, fg: int | None, horizon: float) -> GoalField:
        """This field moved onto a rebuilt graph (see the class docstring)."""
        new = GoalField(graph, self.goal)
        old = self.graph
        if any(rid not in graph.sig for rid in old.sig):
            return new  # a rock was forgotten: a highway round it may no longer be the best way
        memo: dict[int, int | None] = {}  # old gap -> new gap, or None when the highway breaks there

        def walk(g: int) -> int | None:
            if g in memo:
                return memo[g]
            memo[g] = None  # (guards against loops)
            ng = graph.index_of.get(old.key_of[g])
            if ng is None or not graph.passable(ng):
                return None
            j = self.nxt[g]
            if j == GOAL:
                at = _closest(graph.gaps[ng], self.goal)
                if fg in graph.gaps[ng].faces:
                    exit_face = fg
                else:
                    if not (float(np.linalg.norm(self.goal - at)) <= horizon and graph.line_clear(at, self.goal)):
                        return None
                    exit_face = graph.side_face(ng, self.goal)
                    if exit_face is None:
                        return None
                c = float(np.linalg.norm(self.goal - at))
            else:
                nj = walk(j)
                if nj is None:
                    return None
                # the next gap must border the triangle this one leads into
                shared = [f for f in graph.gaps[ng].faces if nj in graph.face_gaps[f]]
                if not shared or not graph.crossable(shared[0], ng, nj):
                    return None
                exit_face = shared[0]
                at = _closest(graph.gaps[ng], new.at[nj])
                c = new.togo[nj] + float(np.linalg.norm(new.at[nj] - at)) + graph.squeeze(nj)
            new.togo[ng], new.nxt[ng], new.at[ng], new.exit[ng] = c, (GOAL if j == GOAL else memo[j]), at, exit_face
            memo[g] = ng
            return ng

        for g in list(self.togo):
            walk(g)
        new.carried = len(new.togo)
        return new


@register("gap_graph")
class GapGraphPlanner(BasePathfinder):
    name = "gap_graph"
    label = "gap graph"
    summary = (
        "Routes through the gaps between rocks (Delaunay edges between their centres). Each ship searches "
        "forward from where it is and stops at the first gap from which the goal is in clear straight view, so "
        "open and unseen space costs nothing. Found routes become shared 'highways' that later ships join "
        "without searching. Crowded gaps cost extra, so a crowd spreads by gap width."
    )
    overlays = ("gaps by width (red = closed; only gaps a search looked at)", "chosen gaps", "highways: routes found so far, reused by later ships (magenta)", "this search: gaps it looked at (white dots)", "gap traffic: ships due / lanes (orange = over)")
    frees_start = False
    traffic = True  # fleet traffic bookings: crowds spread over gaps by width
    capabilities = {
        ("world", "continuous"): designed("sparse rocks: a route is the list of gaps to pass; concave rocks' bays and tunnels are meshed"),
        ("world", "grid"): cannot("merged grid walls are concave masses, not rocks; use a grid planner"),
        ("knowledge", "fog"): designed("unknown space is open: once the goal is in clear view the route is a straight line"),
        ("changes", "slow_edit"): adapted("the graph is rebuilt after the edit; highways keep their unchanged parts"),
        ("changes", "movers"): designed("gaps follow their drifting rocks and are judged at arrival time"),
        ("agents", "crowd"): designed("one shared graph and shared highways per goal; each ship gets its own slot in a gap"),
    }

    def __init__(self, agent_radius: float = 0.35, horizon: float = DIRECT):
        self.agent_radius = agent_radius
        # Straight-line range: a goal in clear view within this distance needs
        # no more gaps (inf: any distance; 0: always route to the goal's triangle).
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
        extra: dict[str, Any] = {"graph": graph, "portals": [], "t_plan": now}
        if fs is None or fg is None or fs == fg:
            return self._result([], start, goal, graph, extra, 0, t0, truncated=False)
        # A clear straight line needs no gaps, however long: nothing the fleet
        # knows is in the way, and unseen space is open.
        if float(np.linalg.norm(gl - s)) <= self.horizon and graph.line_clear(s, gl):
            extra["direct"] = True
            return self._result([], start, goal, graph, extra, 0, t0, truncated=False)
        key_of = graph.key_of
        field = graph_field(graph, gl, fg, self.horizon)
        extra["field"] = field
        extra["fleet_table"] = self
        # Fleet traffic: gap key -> {ship: time it is due through the gap}.
        traffic = belief.derived.setdefault("gap_traffic", {})
        # (with traffic off no ship books, so every gap is free of queues)
        me = getattr(budget, "agent_id", None) if self.traffic else None
        held = set(self._release(traffic, me, now))
        extra["traffic"] = traffic
        jammed = [False]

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
            d = gap_delay(ahead, t, lanes(graph.gaps[g].width)) * CRUISE
            if d > 0.0:
                jammed[0] = True
            return d

        # A ship pinned against a rock can sit in a sliver triangle whose gaps
        # lead nowhere; if its own triangle has no way out, it starts from every
        # triangle within a ship's reach.
        expansions = 0
        found = None
        searched: list[int] = []
        for attempt in range(2):
            start_faces = [fs] if attempt == 0 else graph.faces_near(s, self.agent_radius + MARGIN + 0.6)
            found, n = self._search(graph, field, s, gl, fg, start_faces, jam, searched, crowded=lambda: jammed[0])
            expansions += n
            if found is CROWDED:
                # Queues everywhere (a big order through a dense field): looking
                # for a free way round costs hundreds of gaps, so take the way
                # that ignores the queues; the ship waits its turn in the gaps.
                found, n = self._search(graph, field, s, gl, fg, start_faces, lambda g, d: 0.0, searched)
                expansions += n
                extra["crowded"] = True
                jammed[0] = False  # that route is the best one for the map: later ships may follow it
            if found is not None:
                break
        extra["searched"] = searched
        if found is None:
            extra["blocked"] = True
            self.table_misses += 1
            return PathResult(path=(start,), success=False, expansions=expansions,
                              runtime_ms=(time.perf_counter() - t0) * 1000, extra=extra)
        chain, ats, exits, costs, total, joined, due = found
        if joined is not None and expansions <= 1:
            self.table_hits += 1
            extra["table_hit"] = True
        else:
            self.table_misses += 1
        extra["joined"] = joined
        extra["expanded_now"] = expansions
        field.expanded += extra["expanded_now"]
        if not jammed[0]:
            # Met no traffic: the route is optimal for the map the fleet knows,
            # so later ships may join it as a highway.
            # (a joined highway is already stored; only the new part before it is added,
            # pointing on into the highway)
            n_new = len(chain) if joined is None else chain.index(joined)
            field.add(chain, ats, exits, [total - c for c in costs], n_new)
        self._book(traffic, me, chain, due, key_of, now)
        extra["booking"] = (list(chain), list(due), ats[0], key_of)
        return self._result(chain, start, goal, graph, extra, expansions, t0, False)

    def route_rocks(self, belief: Any, pts: Sequence[Vec2], now: float) -> frozenset:
        """Ids of the known rocks whose cores the polyline pts (a ship, its slot
        points, its goal) touches. A gap route is a corridor of gaps, not that
        polyline: legs between slot points round a rock corner, and the last
        one starts at the gap where the goal came into view, so most fresh
        routes touch a few rocks. The simulation keeps the set from plan time
        and replans only when a rock outside it appears on the route."""
        if not isinstance(belief, BeliefMap) or belief.kind != "continuous":
            return frozenset()
        graph = gap_graph(belief, self.agent_radius, now)
        if graph.tree is None or len(pts) < 2:
            return frozenset()
        xy = np.array([(p.x, p.y) for p in pts], dtype=float)
        legs = shapely.linestrings(np.stack([xy[:-1], xy[1:]], axis=1))
        # leg-by-leg against the grown rocks (a core lies inside its rock), then the cores
        which, rocks = graph.tree.query(legs, predicate="intersects")
        out = set()
        for k, i in zip(which.tolist(), rocks.tolist()):
            rid = graph.ids[i]
            if rid not in out and graph.core(i).intersects(legs[k]):
                out.add(rid)
        return frozenset(out)

    def _search(self, graph: GapGraph, field: GoalField, s: np.ndarray, gl: np.ndarray, fg: int, start_faces, jam, searched,
                crowded=None):
        """A* over gaps from the ship. h = a highway's cost to go where the gap
        is on one, else the straight distance to the goal. It stops at the
        first gap it takes off the heap that is on a highway (and the highway
        ahead has no traffic), that opens into the goal's triangle, or from
        which the goal is in clear straight view: there the rest of the route
        is known exactly, and h is a lower bound everywhere else, so the route
        is the cheapest one (for the map the fleet knows).

        Returns ((chain, crossing points, exit triangles, cost so far at each
        gap, total cost, highway gap joined or None), expansions)."""
        cost: dict[int, float] = {}
        parent: dict[int, int] = {}
        came: dict[int, int] = {}
        at: dict[int, np.ndarray] = {}
        prev_pt: dict[int, np.ndarray] = {}
        pure: dict[int, float] = {}  # cost so far without traffic waits (when the ship gets there)
        heap: list[tuple[float, float, int]] = []
        togo = field.togo

        def h(g: int) -> float:
            """Lower bound of the cost to go from g: exact on a highway; else the
            straight distance, or (triangle inequality) a neighbouring highway
            gap's cost to go less the distance to it, whichever is larger."""
            t = togo.get(g)
            if t is not None:
                return t
            x = at[g]
            best_h = float(np.linalg.norm(gl - x))
            if togo:
                for f in graph.gaps[g].faces:
                    for k in graph.face_gaps[f]:
                        tk = togo.get(k)
                        if tk is not None and tk > best_h:
                            best_h = max(best_h, tk - float(np.linalg.norm(field.at[k] - x)))
            return best_h

        for f0 in start_faces:
            for g in graph.face_gaps[f0]:
                if not graph.passable(g):
                    continue
                pt = _closest(graph.gaps[g], s)
                d = float(np.linalg.norm(pt - s))
                c = d + jam(g, d) + graph.squeeze(g)
                if c < cost.get(g, math.inf) - 1e-9:
                    cost[g], parent[g], came[g], at[g], prev_pt[g] = c, -2, f0, pt, s
                    pure[g] = d + graph.squeeze(g)
                    heapq.heappush(heap, (c + h(g), c, g))
        n = 0
        tried_tail: set[int] = set()
        best: list = [math.inf, None]  # cheapest highway join seen so far (total, gap)

        def into_of(g: int) -> int | None:
            return next((f for f in graph.gaps[g].faces if f != came[g]), None)

        waits: dict[int, float] = {}  # highway gap -> queueing ahead on the highway from it (distance)

        def offer(g: int) -> None:
            """g was just reached: if it is on a highway (crossed the same way), note the join."""
            if g in togo and field.exit.get(g) == into_of(g):
                total = cost[g] + togo[g] + waits.get(g, 0.0)
                if total < best[0]:
                    best[0], best[1] = total, g

        def wait_ahead(g: int) -> float:
            """Queueing on the highway after g, as distance (0: no ship queues there)."""
            dist, prev, wait = cost[g], at[g], 0.0
            for j in field.suffix(g)[1:]:
                dist += float(np.linalg.norm(field.at[j] - prev))
                prev = field.at[j]
                wait += jam(j, dist + wait)
            return wait

        def finish(g: int, end_total: float, joined: int | None):
            chain = [g]
            while parent[chain[-1]] != -2:
                chain.append(parent[chain[-1]])
            chain.reverse()
            ats = [at[x] for x in chain]
            exits = [next((f for f in graph.gaps[x].faces if f != came[x]), came[x]) for x in chain]
            costs = [cost[x] for x in chain]
            due = [pure[x] for x in chain]
            if joined is not None:
                rest = field.suffix(joined)[1:]
                chain += rest
                ats += [field.at[x] for x in rest]
                exits += [field.exit[x] for x in rest]
                costs += [end_total - togo[x] for x in rest]
                due += [pure[joined] + togo[joined] - togo[x] for x in rest]
            return (chain, ats, exits, costs, end_total, joined, due), n

        for _, _, g in heap:
            offer(g)
        while heap:
            f, c, g = heapq.heappop(heap)
            if c > cost[g] + 1e-9:
                continue
            # A highway join within JOIN_SLACK of a lower bound on any route
            # is taken at once: a ship next to a highway does not search every
            # way round first just to prove it is a few % shorter.
            while best[1] is not None and best[0] <= f * (1.0 + JOIN_SLACK):
                gj = best[1]
                best[0], best[1] = math.inf, None
                total = cost[gj] + togo[gj]
                if field.exit.get(gj) != into_of(gj):
                    continue
                if gj not in waits:
                    # A queue on the highway is a cost, not a wall: the join is
                    # re-offered with the wait added, and taken once it is still
                    # within JOIN_SLACK of every other way. (Refusing any queued
                    # highway made a ship in a group order search hundreds of gaps.)
                    waits[gj] = wait_ahead(gj)
                    if waits[gj] > 0.0:
                        offer(gj)
                        continue
                return finish(gj, total, gj)
            n += 1
            if crowded is not None and n > CROWD_EXP and crowded():
                return CROWDED, n
            searched.append(g)
            gap = graph.gaps[g]
            into = into_of(g)
            if into is None:
                continue  # an edge of the map
            if g in togo and field.exit.get(g) == into:
                if g not in waits:
                    waits[g] = wait_ahead(g)
                if waits[g] == 0.0:
                    return finish(g, c + togo[g], g)
                offer(g)  # queued ahead: a join at its cost with the wait
            if g not in tried_tail:
                tried_tail.add(g)
                d_goal = float(np.linalg.norm(gl - at[g]))
                if into == fg or (d_goal <= self.horizon and graph.line_clear(at[g], gl)):
                    return finish(g, c + d_goal, None)
            for g2 in graph.face_gaps[into]:
                if g2 == g or not graph.passable(g2) or not graph.crossable(into, g, g2):
                    continue
                gap2 = graph.gaps[g2]
                pt2 = _closest(gap2, at[g])
                base = c
                pbase = pure[g]
                src = at[g]
                # Any-angle (as in Theta*): if the line from the point before g
                # to g2 still threads g, skip g's crossing point.
                pp = prev_pt[g]
                pj = _closest(gap2, pp)
                if _threads(pp, pj, gap.p, gap.q, 0.05):
                    alt = c - float(np.linalg.norm(at[g] - pp)) + float(np.linalg.norm(pj - pp))
                    if alt < c + float(np.linalg.norm(pt2 - at[g])):
                        cut = float(np.linalg.norm(at[g] - pp))
                        pt2, base, pbase, src = pj, c - cut, pure[g] - cut, pp
                step = float(np.linalg.norm(pt2 - src))
                c2 = base + step + jam(g2, base + step) + graph.squeeze(g2)
                if c2 < cost.get(g2, math.inf) - 1e-9:
                    cost[g2], parent[g2], came[g2], at[g2], prev_pt[g2] = c2, g, into, pt2, src
                    pure[g2] = pbase + step + graph.squeeze(g2)
                    heapq.heappush(heap, (c2 + h(g2), c2, g2))
                    offer(g2)
        gj = best[1]
        if gj is not None and field.exit.get(gj) == into_of(gj):
            return finish(gj, cost[gj] + togo[gj], gj)
        return None, n


    def forget(self, belief: Any, ships, now: float) -> None:
        """Drop the bookings of ships that were just given a new order."""
        traffic = belief.derived.get("gap_traffic")
        if traffic is not None:
            for me in ships:
                self._release(traffic, me, now)

    def adopt(self, belief: Any, result: PathResult, me, pos: Vec2, now: float) -> None:
        """Ship `me` at `pos` takes `result`, a route just planned for a ship
        next to it (a group order, see Simulation._plan_dirty): book its own
        place in the route's gaps, due by its own distance to the first one."""
        if not self.traffic or me is None or "booking" not in result.extra:
            return
        chain, due, at0, key_of = result.extra["booking"]
        traffic = belief.derived.setdefault("gap_traffic", {})
        self._release(traffic, me, now)
        shift = math.hypot(at0[0] - pos.x, at0[1] - pos.y) - due[0]
        self._book(traffic, me, chain, [d + shift for d in due], key_of, now)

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

    def _book(self, traffic: dict, me, chain, costs, key_of, now: float) -> None:
        """Tell the fleet when this ship gets to each gap of its route: the
        search's own distance there (waits left out, as in `jam`) at CRUISE,
        so the next ship compares its arrival with the same yardstick."""
        if me is None:
            return
        keys = []
        for g, c in zip(chain, costs):
            traffic.setdefault(key_of[g], {})[me] = now + c / CRUISE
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
                    inward = bool(entered) and graph.is_pocket[entered[0]]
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
        for i in range(len(graph.shapes)):
            if graph.shapes[i] is not None and graph.shapes[i] is not graph.solids[i] and graph.shapes[i].geom_type == "Polygon":
                ring = [camera.local(Vec2(float(x), float(y))) for x, y in graph.shapes[i].exterior.coords]
                pygame.draw.lines(layer, (255, 209, 102, 110), True, ring, 1)
        for tris in graph.pocket_tris:
            for tri in tris:
                pts = [camera.local(Vec2(float(x), float(y))) for x, y in tri]
                pygame.draw.lines(layer, (199, 125, 255, 70), True, pts, 1)
        for gap in graph.gaps:
            if not gap.faces or (not graph.rock[gap.a] and not graph.rock[gap.b] and graph._same_side(gap.a, gap.b)):
                continue  # along the map edge
            a, b = graph.sites[gap.a], graph.sites[gap.b]
            if not gap.built:
                continue  # never looked at (open or unseen space the routes cross in a straight line): not drawn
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
        """Highways (magenta): every gap on a route some ship already found to
        this goal, with a line to the gap it leads to, or a thin line straight
        to the goal where the goal is in clear view. A ship that reaches one
        follows it without searching. White dots: the gaps this ship's own
        search looked at (few, because it stops once the goal is in view)."""
        import pygame

        field: GoalField | None = ex.get("field")
        if field is None or field.graph is not graph:
            return
        col = (235, 90, 220)
        goal = camera.local(Vec2(*field.goal))
        for g in field.settled:
            a = camera.local(Vec2(*field.at[g]))
            pygame.draw.circle(surface, col, a, 2)
            nxt = field.nxt.get(g, GOAL)
            if nxt == GOAL:
                pygame.draw.line(surface, (150, 70, 140), a, goal, 1)
            elif nxt in field.at:
                pygame.draw.line(surface, col, a, camera.local(Vec2(*field.at[nxt])), 1)
        for g in ex.get("searched", ()):
            gap = graph.gaps[g]
            if gap.p is not None:
                pygame.draw.circle(surface, (240, 240, 240), camera.local(Vec2(*gap.mid)), 3, 1)
        owner = ex.get("fleet_table")
        hits = getattr(owner, "table_hits", 0)
        misses = getattr(owner, "table_misses", 0)
        if not pygame.font.get_init():
            pygame.font.init()
        font = pygame.font.Font(None, 20)
        n = len(ex.get("searched", ()))
        how = "joined a highway" if ex.get("joined") is not None else "then straight to the goal"
        rate = f"{hits / (hits + misses):.0%}" if hits + misses else "-"
        kept = f" ({field.carried} kept from the last map)" if field.carried else ""
        txt = f"highways: {len(field.settled)} gaps{kept}  |  this route: searched {n} gaps, {how}  |  fleet reuse {rate} ({hits}/{hits + misses})"
        img = font.render(txt, True, col)
        surface.blit(img, (10, 36))  # below the pause banner

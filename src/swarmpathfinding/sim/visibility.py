"""Visibility for the live lab: which cells the swarm sees right now."""

from __future__ import annotations

import math
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import shapely

from swarmpathfinding.physics.bodies import Agent
from swarmpathfinding.vision.shapes import ConeVision, cone_points
from swarmpathfinding.worlds.grid import GridWorld

# Shapely's array functions release the GIL, so big batches of independent
# GEOS operations (one per eye) run on a few threads. Each row is still the
# same GEOS call on the same inputs, so the results do not change. Benchmark
# worker processes already fill every core and stay single-threaded.
MIN_PARALLEL = 16  # rows below which threading is not worth its overhead
_POOL: ThreadPoolExecutor | None = None


def _threads() -> int:
    forced = os.environ.get("SWARMPATHFINDING_VISION_THREADS")
    if forced:
        return max(1, int(forced))
    if multiprocessing.parent_process() is not None:
        return 1
    return max(1, min(8, (os.cpu_count() or 1)))


def par_rows(fn, *arrays, groups: np.ndarray | None = None):
    """fn(*arrays) computed in row chunks on worker threads (same result as one
    call: every chunk is fn on a slice). Returns a numpy array.

    GEOS geometries are not safe to use from two threads at once (prepared
    shapes build their indexes lazily), so every geometry must sit in one
    chunk only: pass `groups` (sorted, one key per row, equal for rows that
    share a geometry) and chunks are cut only between groups."""
    n = len(arrays[0])
    k = _threads()
    if k <= 1 or n < MIN_PARALLEL:
        return fn(*arrays)
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=k, thread_name_prefix="vision")
    cuts = np.linspace(0, n, k + 1).astype(int)
    if groups is not None:
        # move each cut forward to the start of the next group
        starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
        cuts = np.r_[starts, n][np.searchsorted(starts, cuts)]
    cuts = np.unique(cuts)
    futures = [_POOL.submit(fn, *(a[i:j] for a in arrays)) for i, j in zip(cuts[:-1], cuts[1:])]
    return np.concatenate([f.result() for f in futures])


@dataclass(slots=True)
class GridVisionCache:
    """Per-agent visible-cell lists, recomputed only when an agent changes cell,
    turns noticeably, or the map changes. LOS ray casts are the expensive part."""

    entries: dict[int, tuple[tuple, np.ndarray, np.ndarray]] = field(default_factory=dict)

    def clear(self) -> None:
        self.entries.clear()

    def visible_mask(self, world: GridWorld, agents: list[Agent], require_los: bool) -> np.ndarray:
        visible = np.zeros((world.height, world.width), dtype=bool)
        for agent in agents:
            cell = world.world_to_cell(agent.pos)
            heading_key = round(agent.heading / math.radians(5)) if agent.vision.name == "cone" else 0
            key = (cell, heading_key, world.generation, require_los, id(agent.vision))
            hit = self.entries.get(agent.id)
            if hit is None or hit[0] != key:
                cells = list(agent.vision.visible_cells(agent.pos, agent.heading, world, require_los=require_los))
                xs = np.fromiter((c.x for c in cells), dtype=np.int64, count=len(cells))
                ys = np.fromiter((c.y for c in cells), dtype=np.int64, count=len(cells))
                hit = (key, xs, ys)
                self.entries[agent.id] = hit
            visible[hit[2], hit[1]] = True
        return visible


@dataclass(slots=True)
class _Eye:
    pos: object
    heading: float
    vision: object


class VisionView:
    """What the swarm sees right now, as each eye's own visible shape.

    The simulation only asks point / near-rock questions, which the pieces
    answer directly through an STRtree, so the costly union of every shape is
    built only when something draws it (once per look, then cached). The union
    is the same shapely call on the same shapes as before."""

    __slots__ = ("_make", "_pieces", "_tree", "_union")

    def __init__(self, pieces: list | None = None, make=None) -> None:
        self._pieces = pieces
        self._make = make  # builds the pieces on first use (`lazy`)
        self._tree = None
        self._union = None

    @classmethod
    def lazy(cls, agents: list[Agent], blockers: list | None) -> VisionView:
        """A view whose shapes are only clipped if something asks (drawing):
        the eyes are copied now, so the shapes are those of this moment."""
        eyes = [_Eye(a.pos, a.heading, a.vision) for a in agents]
        return cls(make=lambda: vision_pieces(eyes, blockers))

    @property
    def pieces(self) -> list:
        if self._pieces is None:
            self._pieces = self._make() if self._make is not None else []
            self._make = None
        return self._pieces

    @classmethod
    def fixed(cls, union) -> VisionView:
        view = cls([] if union is None or union.is_empty else [union])
        view._union = union
        return view

    @property
    def empty(self) -> bool:
        return not self.pieces

    @property
    def union(self):
        """For drawing only: the same area as one `union_all` of the pieces,
        unioned in chunks on threads and then merged."""
        if self._union is None and self.pieces:
            arr = np.asarray(self.pieces, dtype=object)
            if _threads() > 1 and len(arr) >= MIN_PARALLEL:
                parts = par_rows(lambda a: np.array([shapely.union_all(a)], dtype=object), arr)
                self._union = shapely.union_all(parts)
            else:
                self._union = shapely.union_all(arr)
        return self._union

    @property
    def tree(self) -> shapely.STRtree:
        if self._tree is None:
            shapely.prepare(self.pieces)
            self._tree = shapely.STRtree(self.pieces)
        return self._tree

    def raster(self, width: int, height: int, cell_size: float = 1.0) -> np.ndarray:
        """Cells whose centre lies inside some eye's shape (what
        `raster_visible(union)` gives), testing only the cells under each shape."""
        out = np.zeros((height, width), dtype=bool)
        if not self.pieces:
            return out
        b = shapely.bounds(np.asarray(self.pieces, dtype=object))
        x0 = np.clip(np.floor(b[:, 0] / cell_size - 0.5), 0, width).astype(int)
        x1 = np.clip(np.ceil(b[:, 2] / cell_size - 0.5) + 1, 0, width).astype(int)
        y0 = np.clip(np.floor(b[:, 1] / cell_size - 0.5), 0, height).astype(int)
        y1 = np.clip(np.ceil(b[:, 3] / cell_size - 0.5) + 1, 0, height).astype(int)
        w = np.maximum(x1 - x0, 0)
        cnt = w * np.maximum(y1 - y0, 0)
        if not cnt.sum():
            return out
        gi = np.repeat(np.arange(len(cnt)), cnt)
        local = np.arange(len(gi)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        cx = x0[gi] + local % w[gi]
        cy = y0[gi] + local // w[gi]
        shapely.prepare(self.pieces)
        geoms = np.asarray(self.pieces, dtype=object)[gi]
        hit = par_rows(shapely.contains_xy, geoms, (cx + 0.5) * cell_size, (cy + 0.5) * cell_size, groups=gi).astype(bool)
        out[cy[hit], cx[hit]] = True
        return out

    def near(self, geoms: list, distance: float) -> np.ndarray:
        """Which of `geoms` lie within `distance` of the seen area."""
        hit = np.zeros(len(geoms), dtype=bool)
        if self.pieces and len(geoms):
            # Bounding boxes first, then the exact predicate per candidate pair
            # (the same GEOS test a dwithin tree query runs).
            b = shapely.bounds(np.asarray(geoms, dtype=object))
            gi, pi = self.tree.query(shapely.box(b[:, 0] - distance, b[:, 1] - distance, b[:, 2] + distance, b[:, 3] + distance))
            if len(gi):
                ok = shapely.dwithin(np.asarray(geoms, dtype=object)[gi], np.asarray(self.pieces, dtype=object)[pi], distance)
                hit[gi[ok]] = True
        return hit

    def contains_xy(self, xs, ys) -> np.ndarray:
        hit = np.zeros(len(xs), dtype=bool)
        if self.pieces and len(xs):
            gi = self.tree.query(shapely.points(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)), predicate="within")[0]
            hit[gi] = True
        return hit


def vision_pieces(agents: list[Agent], blockers: list | None = None) -> list:
    """Every eye's vision shape, minus the shadows `blockers` (convex shapely
    polygons) cast, so a rock hides whatever is behind it. Empty shapes dropped."""
    seeing = [a for a in agents if getattr(a.vision, "radius", 0.0) > 0]
    if not seeing:
        return []
    feet = footprints(seeing)
    if blockers:
        feet = clip_by_shadows(seeing, feet, blockers)
    return [f for f in feet if not f.is_empty]


def vision_union(agents: list[Agent], blockers: list | None = None):
    """Union of every agent's vision shape (see `vision_pieces`)."""
    feet = vision_pieces(agents, blockers)
    return shapely.union_all(feet) if feet else None


def footprints(agents: list[Agent]) -> list:
    """Each agent's vision shape. Cones (the common case) are built in one
    shapely call from the same corner coordinates `footprint_polygon` uses."""
    out: list = [None] * len(agents)
    cones: dict[tuple, list[int]] = {}
    for k, a in enumerate(agents):
        v = a.vision
        if type(v) is ConeVision:
            cones.setdefault((v.radius, v.half_angle), []).append(k)
        else:
            out[k] = v.footprint_polygon(a.pos, a.heading)
    for (radius, half), ks in cones.items():
        coords = np.array([cone_points(agents[k].pos, agents[k].heading, radius, half) for k in ks])
        for k, g in zip(ks, shapely.polygons(coords)):
            out[k] = g
    return out


def shadow_points(origin: np.ndarray, corners: np.ndarray, reach: float) -> np.ndarray:
    """Corners of a convex polygon plus their projections away from the eye.
    Their convex hull is what the polygon hides: itself and everything behind
    it, out past `reach` (far enough that the hull's outer edge clears the
    vision arc even for a rock right in front of the eye)."""
    d = corners - origin
    n = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.vstack([corners, origin + d / n * (10.0 * reach)])


def clip_by_shadows(agents: list[Agent], feet: list, blockers: list) -> list:
    """Each vision shape minus the shadows of the rocks it overlaps.

    Every step is one vectorised shapely/numpy call over all (eye, rock) pairs:
    shadow points, convex hulls, the per-eye union of its shadows (rows of a
    padded array) and the differences. Same GEOS operations on the same inputs
    as the old per-pair loop, so the shapes come out identical."""
    tree = shapely.STRtree(blockers)
    fi, bi = tree.query(feet, predicate="intersects")
    if len(fi) == 0:
        return feet
    eyes = np.array([(a.pos.x, a.pos.y) for a in agents])
    rocks = np.asarray(blockers, dtype=object)
    # A rock the eye is pressed against (or inside) hides nothing sensible.
    keep = shapely.distance(rocks[bi], shapely.points(eyes[fi])) >= 1e-6
    fi, bi = fi[keep], bi[keep]
    if len(fi) == 0:
        return feet
    # Corners of every rock some eye sees, as one flat array (closing point dropped).
    used, inv = np.unique(bi, return_inverse=True)
    rings = shapely.get_exterior_ring(rocks[used])
    coords = shapely.get_coordinates(rings)
    n_ring = shapely.get_num_coordinates(rings)
    ring_start = np.concatenate(([0], np.cumsum(n_ring)[:-1]))
    k = (n_ring - 1)[inv]  # corners per pair
    pair = np.repeat(np.arange(len(fi)), k)
    first = np.concatenate(([0], np.cumsum(k)[:-1]))
    j = np.arange(len(pair)) - first[pair]  # corner number within its pair
    corners = coords[ring_start[inv][pair] + j]
    origin = eyes[fi][pair]
    reach = np.array([a.vision.radius for a in agents], dtype=float)[fi][pair]
    d = corners - origin
    n = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    far = origin + d / n * (10.0 * reach)[:, None]
    # Per pair: its corners, then their projections (the order shadow_points uses).
    pts = np.empty((2 * len(pair), 2))
    base = 2 * first[pair] + j
    pts[base] = corners
    pts[base + k[pair]] = far
    hulls = shapely.convex_hull(shapely.multipoints(pts, indices=np.repeat(np.arange(len(fi)), 2 * k)))
    # Union each eye's shadows: one row per eye, padded with None (ignored).
    eyes_hit, row, count = np.unique(fi, return_inverse=True, return_counts=True)
    col = np.arange(len(fi)) - np.concatenate(([0], np.cumsum(count)[:-1]))[row]
    grid = np.full((len(eyes_hit), int(count.max())), None, dtype=object)
    grid[row, col] = hulls
    out = list(feet)
    cut = par_rows(_minus_union, np.asarray(feet, dtype=object)[eyes_hit], grid)
    for f, g in zip(eyes_hit.tolist(), cut):
        out[f] = g
    return out


def _minus_union(feet: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Each foot minus the union of its row of shadows (None = no shadow)."""
    return shapely.difference(feet, shapely.union_all(grid, axis=1))


def raster_visible(union, width: int, height: int, cell_size: float = 1.0) -> np.ndarray:
    """Cells whose centre lies inside the vision union (vectorised)."""
    if union is None or union.is_empty:
        return np.zeros((height, width), dtype=bool)
    xs = (np.arange(width) + 0.5) * cell_size
    ys = (np.arange(height) + 0.5) * cell_size
    gx, gy = np.meshgrid(xs, ys)
    return shapely.contains_xy(union, gx, gy)


# ---------------------------------------------------------------- sampled check
# The host's cheap answer to "which rocks / points can the fleet see?" without
# clipping any vision shape: a rock is seen when a sample point just in front
# of one of its eye-facing edges is inside some eye's cone and the segment from
# that eye to it crosses no rock. Points (ghost centroids) use the same test.
# It can miss a rock that only peeks out between two samples (a sliver thinner
# than SAMPLE_SPACING), about 2% of sightings, and never reports a hidden one.

SAMPLE_SPACING = 0.5  # distance between samples along a rock edge
SAMPLE_LIFT = 0.02  # samples sit this far in front of the edge (inside the 0.05 "seen" reach)


class RockOutlines:
    """Convex rock outlines as padded half-planes (a point p is inside rock r when
    nrm[r] . p <= off[r] for every edge) plus edge samples, built for all rocks
    in a handful of numpy calls."""

    __slots__ = ("n", "geoms", "tree", "nrm", "off", "center", "radius", "samples", "sample_nrm", "sample_rock", "sample_start", "sample_count")

    def __init__(self, polygons: list) -> None:
        self.n = len(polygons)
        self.geoms = np.asarray(polygons, dtype=object)
        self.tree = shapely.STRtree(self.geoms) if self.n else None
        if not self.n:
            self.nrm = np.zeros((0, 3, 2))
            self.off = np.zeros((0, 3))
            self.center = np.zeros((0, 2))
            self.radius = np.zeros(0)
            self.samples = self.sample_nrm = np.zeros((0, 2))
            self.sample_rock = self.sample_start = self.sample_count = np.zeros(0, dtype=int)
            return
        rings = shapely.get_exterior_ring(self.geoms)
        coords, ring = shapely.get_coordinates(rings, return_index=True)
        counts = np.bincount(ring, minlength=self.n)
        first = np.r_[0, np.cumsum(counts)[:-1]]
        keep = np.ones(len(coords), dtype=bool)
        keep[first + counts - 1] = False  # drop each ring's closing point
        c, rock = coords[keep], ring[keep]
        k = counts - 1
        start = np.r_[0, np.cumsum(k)[:-1]]
        j = np.arange(len(c)) - start[rock]
        nxt = c[start[rock] + (j + 1) % k[rock]]
        # make every ring counter-clockwise (shoelace sign per rock)
        area = np.bincount(rock, weights=c[:, 0] * nxt[:, 1] - nxt[:, 0] * c[:, 1], minlength=self.n)
        cw = area[rock] < 0
        if cw.any():
            c, nxt = np.where(cw[:, None], nxt, c), np.where(cw[:, None], c, nxt)  # reverse the edge direction
        e = nxt - c
        length = np.linalg.norm(e, axis=1)
        u = e / np.maximum(length, 1e-12)[:, None]
        nrm = np.stack([u[:, 1], -u[:, 0]], axis=1)  # outward for CCW
        width = int(k.max())
        self.nrm = np.zeros((self.n, width, 2))
        self.off = np.full((self.n, width), np.inf)  # padding never separates
        self.nrm[rock, j] = nrm
        self.off[rock, j] = (nrm * c).sum(1)
        self.center = np.stack([np.bincount(rock, c[:, 0], self.n), np.bincount(rock, c[:, 1], self.n)], 1) / k[:, None]
        self.radius = np.zeros(self.n)
        np.maximum.at(self.radius, rock, np.linalg.norm(c - self.center[rock], axis=1))
        # samples: each edge from its start corner, every SAMPLE_SPACING
        per = np.maximum(1, np.ceil(length / SAMPLE_SPACING).astype(int))
        edge = np.repeat(np.arange(len(c)), per)
        t = (np.arange(per.sum()) - np.repeat(np.cumsum(per) - per, per)) / per[edge]
        sn = nrm[edge].copy()
        corner = t == 0.0
        # a corner faces along both of its edges: the previous edge of the same rock
        prev = np.where(j == 0, start[rock] + k[rock] - 1, np.arange(len(c)) - 1)
        prev = np.where(cw, start[rock] + (j + 1) % k[rock], prev)  # reversed rings run the other way
        bis = nrm[edge[corner]] + nrm[prev[edge[corner]]]
        sn[corner] = bis / np.maximum(np.linalg.norm(bis, axis=1, keepdims=True), 1e-12)
        self.samples = c[edge] + e[edge] * t[:, None] + sn * SAMPLE_LIFT
        self.sample_nrm = sn
        self.sample_rock = rock[edge]
        self.sample_count = np.bincount(self.sample_rock, minlength=self.n)
        self.sample_start = np.r_[0, np.cumsum(self.sample_count)[:-1]]


def _fast_footprints(agents: list[Agent]) -> list:
    """Like `footprints`, with the cone corners computed by numpy (same shape up
    to the last bit; the sampled check does not need the exact one)."""
    cones = [k for k, a in enumerate(agents) if type(a.vision) is ConeVision]
    out = footprints([a for a in agents if type(a.vision) is not ConeVision]) if len(cones) < len(agents) else []
    if not cones:
        return out
    full: list = [None] * len(agents)
    rest = iter(out)
    for k, a in enumerate(agents):
        if type(a.vision) is not ConeVision:
            full[k] = next(rest)
    steps = 12
    pos = np.array([(agents[k].pos.x, agents[k].pos.y) for k in cones])
    head = np.array([agents[k].heading for k in cones])
    half = np.array([agents[k].vision.half_angle for k in cones])
    rad = np.array([agents[k].vision.radius for k in cones])
    ang = (head - half)[:, None] + (2 * half)[:, None] * (np.arange(steps + 1) / steps)[None]
    arc = pos[:, None, :] + rad[:, None, None] * np.stack([np.cos(ang), np.sin(ang)], axis=2)
    coords = np.concatenate([pos[:, None, :], arc], axis=1)
    for k, g in zip(cones, shapely.polygons(coords)):
        full[k] = g
    return full


def _segments_cross(a: np.ndarray, b: np.ndarray, nrm: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Whether each segment a->b meets its convex polygon (Cyrus-Beck clipping)."""
    d = b - a
    num = off - np.einsum("mvk,mk->mv", nrm, a)
    den = np.einsum("mvk,mk->mv", nrm, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = num / den
    lo = np.maximum(np.where(den < 0, t, -np.inf).max(1), 0.0)
    hi = np.minimum(np.where(den > 0, t, np.inf).min(1), 1.0)
    outside = ((den == 0) & (num < 0)).any(1)  # parallel to an edge and outside it
    return (lo <= hi) & ~outside


def points_in_view(eyes: list, rocks: RockOutlines, points: np.ndarray) -> np.ndarray:
    """The points half of `sampled_in_view`, without looking for rocks."""
    return sampled_in_view(eyes, rocks, points, sight_rocks=False)[1]


def sampled_in_view(agents: list[Agent], rocks: RockOutlines, points=None, reach: float = 0.05, sight_rocks: bool = True):
    """(rock seen?, point in view?) for every rock and point (see the notes above)."""
    seen = np.zeros(rocks.n, dtype=bool)
    pts = np.zeros((0, 2)) if points is None or not len(points) else np.asarray(points, dtype=float).reshape(-1, 2)
    in_view = np.zeros(len(pts), dtype=bool)
    seeing = [a for a in agents if getattr(a.vision, "radius", 0.0) > 0]
    if not seeing:
        return seen, in_view
    feet = np.asarray(_fast_footprints(seeing), dtype=object)
    shapely.prepare(feet)
    eyes = np.array([(a.pos.x, a.pos.y) for a in seeing])
    fe = fr = np.zeros(0, dtype=int)
    if rocks.n:
        # Rocks whose box comes within `reach` of an eye's cone box (a superset
        # of the rocks touching the cone: samples are tested against the cone).
        b = shapely.bounds(feet)
        fe, fr = rocks.tree.query(shapely.box(b[:, 0] - reach, b[:, 1] - reach, b[:, 2] + reach, b[:, 3] + reach))
        # An eye pressed against (or inside) a rock sees it, and that rock hides nothing.
        gap = (np.einsum("pvk,pk->pv", rocks.nrm[fr], eyes[fe]) - rocks.off[fr]).max(1)
        pressed = gap <= 1e-6
        seen[fr[pressed]] = True
        fe, fr = fe[~pressed], fr[~pressed]
        order = np.argsort(fe, kind="stable")
        fe, fr = fe[order], fr[order]
    per_eye = np.bincount(fe, minlength=len(seeing))
    eye_start = np.r_[0, np.cumsum(per_eye)[:-1]]
    eye_of, xy, what = [], [], []
    if len(fe) and sight_rocks:
        k = rocks.sample_count[fr]
        se = np.repeat(fe, k)
        sr = np.repeat(fr, k)
        idx = np.repeat(rocks.sample_start[fr], k) + np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)
        p = rocks.samples[idx]
        facing = ((eyes[se] - p) * rocks.sample_nrm[idx]).sum(1) > 0
        eye_of.append(se[facing])
        xy.append(p[facing])
        what.append(sr[facing])
    if len(pts):
        qi, qf = shapely.STRtree(feet).query(shapely.points(pts), predicate="within")
        eye_of.append(qf)
        xy.append(pts[qi])
        what.append(-1 - qi)
    if not eye_of or not sum(len(x) for x in eye_of):
        return seen, in_view
    eye_of, xy, what = np.concatenate(eye_of), np.vstack(xy), np.concatenate(what)
    ok = (what < 0) | shapely.contains_xy(feet[eye_of], xy[:, 0], xy[:, 1])
    eye_of, xy, what = eye_of[ok], xy[ok], what[ok]
    # Blocked if the sight line crosses any rock near this eye's cone.
    m = per_eye[eye_of]
    line = np.repeat(np.arange(len(eye_of)), m)
    rock = fr[np.repeat(eye_start[eye_of], m) + np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)] if len(line) else line
    blocked = np.zeros(len(eye_of), dtype=bool)
    if len(line):
        # cheap cull first: the rock's bounding circle must reach the sight line
        a, d = eyes[eye_of[line]], xy[line] - eyes[eye_of[line]]
        rel = rocks.center[rock] - a
        t = np.clip((rel * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0.0, 1.0)
        gap = rel - d * t[:, None]
        close = (gap * gap).sum(1) <= rocks.radius[rock] ** 2
        line, rock = line[close], rock[close]
        hit = _segments_cross(eyes[eye_of[line]], xy[line], rocks.nrm[rock], rocks.off[rock])
        blocked[line[hit]] = True
    w = what[~blocked]
    seen[w[w >= 0]] = True
    in_view[-1 - w[w < 0]] = True
    return seen, in_view

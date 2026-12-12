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


class VisionView:
    """What the swarm sees right now, as each eye's own visible shape.

    The simulation only asks point / near-rock questions, which the pieces
    answer directly through an STRtree, so the costly union of every shape is
    built only when something draws it (once per look, then cached). The union
    is the same shapely call on the same shapes as before."""

    __slots__ = ("_tree", "_union", "pieces")

    def __init__(self, pieces: list) -> None:
        self.pieces = pieces
        self._tree = None
        self._union = None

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

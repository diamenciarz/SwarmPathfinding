"""Turn a BeliefMap into a boolean occupancy grid that grid search can run on.

Grid worlds: one planning cell per world cell, straight from the last-seen map.
Continuous worlds: the last-seen obstacle polygons are inflated by the agent
radius (configuration space) and rasterised at `resolution` world units.

Unknown cells count as free when `belief.freespace_unknown` is set (the usual
optimistic fog-of-war assumption) and as blocked otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Polygon

from swarmpathfinding.core.belief import BLOCKED, UNKNOWN, BeliefMap
from swarmpathfinding.core.geom import Cell, Vec2


@dataclass(slots=True)
class PlanGrid:
    blocked: np.ndarray  # bool [height, width]
    cell_size: float

    @property
    def width(self) -> int:
        return int(self.blocked.shape[1])

    @property
    def height(self) -> int:
        return int(self.blocked.shape[0])

    def to_cell(self, point: Vec2) -> Cell:
        x = min(max(int(math.floor(point.x / self.cell_size)), 0), self.width - 1)
        y = min(max(int(math.floor(point.y / self.cell_size)), 0), self.height - 1)
        return Cell(x, y)

    def center(self, cell: Cell) -> Vec2:
        return Vec2((cell.x + 0.5) * self.cell_size, (cell.y + 0.5) * self.cell_size)

    def segment_blocked(self, a: Vec2, b: Vec2, ignore_a: float = 0.0, ignore_b: float = 0.0) -> bool:
        """Sample the segment a->b and report whether any sample is blocked.

        Samples closer than `ignore_a` / `ignore_b` to the ends are skipped, so an
        agent hugging a wall (inside the inflated margin) does not count as blocked.
        """
        length = a.dist(b)
        n = max(2, int(math.ceil(length / (self.cell_size * 0.5))) + 1)
        t = np.linspace(0.0, 1.0, n)
        d = t * length
        keep = (d >= ignore_a) & (length - d >= ignore_b)
        if not keep.any():
            return False
        t = t[keep]
        xs = np.floor((a.x + (b.x - a.x) * t) / self.cell_size).astype(int)
        ys = np.floor((a.y + (b.y - a.y) * t) / self.cell_size).astype(int)
        inside = (xs >= 0) & (xs < self.width) & (ys >= 0) & (ys < self.height)
        if not inside.all():
            return True
        return bool(self.blocked[ys, xs].any())


def plan_grid(belief: BeliefMap, agent_radius: float = 0.35, resolution: float = 0.5) -> PlanGrid:
    """Planning grid for `belief`, cached on the belief until its generation changes."""
    key = ("plan_grid", agent_radius, resolution)
    hit = belief.derived.get(key)
    if hit is not None and hit[0] == belief.generation:
        return hit[1]
    if belief.kind == "continuous":
        grid = _continuous_grid(belief, agent_radius, resolution)
    else:
        grid = _grid_grid(belief)
    belief.derived[key] = (belief.generation, grid)
    return grid


def regions(belief: BeliefMap, grid: PlanGrid) -> np.ndarray:
    """Which open cells hang together (4-neighbours): a region number per cell,
    0 for blocked cells. Two points in different regions have no route between
    them on what the fleet knows. Cached per planning grid.

    Runs of open cells per row, joined with the runs they touch in the row
    above (union-find): a few hundred runs instead of 25,000 cells."""
    hit = belief.derived.get("regions")
    if hit is not None and hit[0] is grid:
        return hit[1]
    h, w = grid.blocked.shape
    edge = np.diff(np.pad(~grid.blocked, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    row, first = np.nonzero(edge == 1)
    last = np.nonzero(edge == -1)[1]  # exclusive
    parent = list(range(len(row)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    start = np.searchsorted(row, np.arange(h + 1)).tolist()
    a, b = first.tolist(), last.tolist()
    for y in range(1, h):
        i, j = start[y - 1], start[y]
        while i < start[y] and j < start[y + 1]:
            if a[i] < b[j] and a[j] < b[i]:
                parent[root(i)] = root(j)
            if b[i] < b[j]:
                i += 1
            else:
                j += 1
    label = np.array([root(i) + 1 for i in range(len(row))], dtype=np.int32)
    out = np.zeros((h, w + 1), dtype=np.int32)
    out[row, first] += label
    out[row, last] -= label
    out = np.cumsum(out, axis=1)[:, :w]
    belief.derived["regions"] = (grid, out)
    return out


def nearest_open(grid: PlanGrid, p, reach: float) -> tuple[int, int] | None:
    """The open cell (x, y) nearest to point p, if its centre is within reach."""
    cs = grid.cell_size
    k = int(math.ceil(reach / cs))
    cx, cy = int(p[0] / cs), int(p[1] / cs)
    x0, x1 = max(0, cx - k), min(grid.width, cx + k + 1)
    y0, y1 = max(0, cy - k), min(grid.height, cy + k + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    ys, xs = np.nonzero(~grid.blocked[y0:y1, x0:x1])
    if not len(xs):
        return None
    d = np.hypot((xs + x0 + 0.5) * cs - p[0], (ys + y0 + 0.5) * cs - p[1])
    j = int(np.argmin(d))
    return (int(xs[j] + x0), int(ys[j] + y0)) if d[j] <= reach else None


def _grid_grid(belief: BeliefMap) -> PlanGrid:
    blocked = belief.occupancy == BLOCKED
    if not belief.freespace_unknown:
        blocked = blocked | (belief.occupancy == UNKNOWN)
    return PlanGrid(blocked=np.asarray(blocked, dtype=bool), cell_size=1.0)


def _continuous_grid(belief: BeliefMap, agent_radius: float, resolution: float) -> PlanGrid:
    """Rasterise the believed rocks. Incremental: each rock's stamp is kept with
    a per-cell count of the rocks covering it, so a new map version only
    re-rasterises the rocks whose record changed (a drifting rock re-sighted off
    its track, a new or forgotten rock) instead of every rock."""
    # The belief raster is one cell per world unit, so its size is the world size.
    w = max(1, int(round(belief.width / resolution)))
    h = max(1, int(round(belief.height / resolution)))
    key = ("plan_grid_stamps", agent_radius, resolution)
    state = belief.derived.get(key)
    if state is None or state[0].shape != (h, w):
        state = (np.zeros((h, w), dtype=np.int16), {})
        belief.derived[key] = state
    count, stamps = state
    obstacles = belief.obstacles
    for rid in [rid for rid in stamps if rid not in obstacles]:
        _unstamp(count, stamps.pop(rid))
    for rid, rec in obstacles.items():
        old = stamps.get(rid)
        if old is not None and (old[0] is rec.vertices or old[0] == rec.vertices):
            continue
        if old is not None:
            _unstamp(count, old)
            del stamps[rid]
        stamp = _stamp(rec, agent_radius, resolution, w, h)
        if stamp is not None:
            y0, x0, mask = stamp
            count[y0 : y0 + mask.shape[0], x0 : x0 + mask.shape[1]] += mask
            stamps[rid] = (rec.vertices, y0, x0, mask)
    blocked = count > 0
    # The map edge is a wall for ships (avoidance and physics keep them inside):
    # cells whose centre is within a ship radius of it are blocked too, or
    # routes run along the very edge where no ship fits.
    k = int(math.ceil(agent_radius / resolution - 0.5)) if agent_radius > 0 else 0
    if k > 0:
        blocked[:k, :] = True
        blocked[-k:, :] = True
        blocked[:, :k] = True
        blocked[:, -k:] = True
    if not belief.freespace_unknown:
        f = max(1, int(round(1.0 / resolution)))
        unknown = np.repeat(np.repeat(belief.occupancy == UNKNOWN, f, axis=0), f, axis=1)
        if unknown.shape == blocked.shape:
            blocked |= unknown
    return PlanGrid(blocked=blocked, cell_size=resolution)


def _unstamp(count: np.ndarray, stamp: tuple) -> None:
    _, y0, x0, mask = stamp
    count[y0 : y0 + mask.shape[0], x0 : x0 + mask.shape[1]] -= mask


def _stamp(rec, agent_radius: float, resolution: float, w: int, h: int):
    """Cells whose centre lies in the rock grown by the ship radius: (y0, x0, mask)."""
    if len(rec.vertices) < 3:
        return None
    poly = Polygon([(v.x, v.y) for v in rec.vertices])
    if not poly.is_valid:
        poly = poly.buffer(0)
    if agent_radius > 0:
        poly = poly.buffer(agent_radius, quad_segs=4)
    if poly.is_empty:
        return None
    minx, miny, maxx, maxy = poly.bounds
    x0 = max(0, int(math.floor(minx / resolution)))
    x1 = min(w - 1, int(math.floor(maxx / resolution)))
    y0 = max(0, int(math.floor(miny / resolution)))
    y1 = min(h - 1, int(math.floor(maxy / resolution)))
    if x1 < x0 or y1 < y0:
        return None
    xs = (np.arange(x0, x1 + 1) + 0.5) * resolution
    ys = (np.arange(y0, y1 + 1) + 0.5) * resolution
    gx, gy = np.meshgrid(xs, ys)
    return y0, x0, shapely.contains_xy(poly, gx, gy).astype(np.int16)

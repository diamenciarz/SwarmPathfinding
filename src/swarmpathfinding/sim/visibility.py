"""Visibility for the live lab: which cells the swarm sees right now."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.ops import unary_union

from swarmpathfinding.physics.bodies import Agent
from swarmpathfinding.worlds.grid import GridWorld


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


def vision_union(agents: list[Agent], blockers: list | None = None):
    """Union of every agent's vision shape. With `blockers` (convex shapely
    polygons), each shape first loses the shadows those polygons cast, so a
    rock hides whatever is behind it. Vectorised: all shadows of all agents
    are built in one shapely call."""
    seeing = [a for a in agents if getattr(a.vision, "radius", 0.0) > 0]
    if not seeing:
        return None
    feet = [a.vision.footprint_polygon(a.pos, a.heading) for a in seeing]
    if blockers:
        feet = clip_by_shadows(seeing, feet, blockers)
    feet = [f for f in feet if not f.is_empty]
    return shapely.union_all(feet) if feet else None


def shadow_points(origin: np.ndarray, corners: np.ndarray, reach: float) -> np.ndarray:
    """Corners of a convex polygon plus their projections away from the eye.
    Their convex hull is what the polygon hides: itself and everything behind
    it, out past `reach` (far enough that the hull's outer edge clears the
    vision arc even for a rock right in front of the eye)."""
    d = corners - origin
    n = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.vstack([corners, origin + d / n * (10.0 * reach)])


def clip_by_shadows(agents: list[Agent], feet: list, blockers: list) -> list:
    tree = shapely.STRtree(blockers)
    fi, bi = tree.query(feet, predicate="intersects")
    if len(fi) == 0:
        return feet
    corners: dict[int, np.ndarray] = {}  # only for the rocks some eye actually sees
    eyes = np.array([(a.pos.x, a.pos.y) for a in agents])
    # A rock the eye is pressed against (or inside) hides nothing sensible.
    near = shapely.distance(np.asarray(blockers, dtype=object)[bi], shapely.points(eyes[fi])) < 1e-6
    pts, idx, owner = [], [], []
    for f, b, skip in zip(fi.tolist(), bi.tolist(), near.tolist()):
        if skip:
            continue
        cb = corners.get(b)
        if cb is None:
            cb = corners[b] = shapely.get_coordinates(blockers[b].exterior)[:-1]
        sp = shadow_points(eyes[f], cb, agents[f].vision.radius)
        pts.append(sp)
        idx.append(np.full(len(sp), len(owner)))
        owner.append(f)
    if not owner:
        return feet
    hulls = shapely.convex_hull(shapely.multipoints(np.vstack(pts), indices=np.concatenate(idx)))
    per: dict[int, list] = {}
    for f, h in zip(owner, hulls):
        per.setdefault(f, []).append(h)
    out = list(feet)
    for f, hs in per.items():
        out[f] = shapely.difference(out[f], shapely.union_all(hs))
    return out


def raster_visible(union, width: int, height: int, cell_size: float = 1.0) -> np.ndarray:
    """Cells whose centre lies inside the vision union (vectorised)."""
    if union is None or union.is_empty:
        return np.zeros((height, width), dtype=bool)
    xs = (np.arange(width) + 0.5) * cell_size
    ys = (np.arange(height) + 0.5) * cell_size
    gx, gy = np.meshgrid(xs, ys)
    return shapely.contains_xy(union, gx, gy)

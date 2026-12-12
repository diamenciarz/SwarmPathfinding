"""Frozen copy of the fog-vision and believed-rock code as it was before the
speed-up (PR 28), so tests can check the fast versions give the same results."""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Polygon

from swarmpathfinding.core.belief import BeliefMap
from swarmpathfinding.sim.avoid import hull, inflate
from swarmpathfinding.sim.simulation import VISION_EVERY_S, ContinuousWorld, GridWorld
from swarmpathfinding.sim.visibility import raster_visible
from swarmpathfinding.worlds.continuous import PolygonObstacle
from swarmpathfinding.core.belief import ObstacleRecord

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




# ---------------------------------------------------------------- Simulation.reveal

def reveal(self, periodic: bool = False) -> None:
    """Update the shared last-seen map from what the swarm can see now.

    `periodic` (the per-step call): in polygon worlds under fog the swarm
    looks around every VISION_EVERY_S only, because clipping every vision
    shape by the rocks' shadows is the costly part of a step."""
    sc = self.scenario
    assert sc is not None
    c = self.config
    world = sc.world
    if periodic and isinstance(world, ContinuousWorld) and c.fow:
        if self.now + 1e-9 < self.next_vision:
            return
        self.next_vision = self.now + VISION_EVERY_S
    agents = sc.agents
    blockers = None
    if isinstance(world, ContinuousWorld) and c.los:
        blockers = [obs.polygon for obs in world.obstacles]  # rocks hide what is behind them
    self.union = vision_union(agents, blockers) if c.vision != "none" else None
    if isinstance(world, GridWorld):
        if not c.fow:
            if world.generation != self.truth_gen:
                sc.belief = BeliefMap.from_truth_grid(world)
                self.truth_gen = world.generation
            self.visible = None
            return
        self.visible = self.vision_cache.visible_mask(world, agents, require_los=bool(c.los))
        sc.belief.observe_mask(self.visible, world.blocked, self.now)
        return
    assert isinstance(world, ContinuousWorld)
    belief = sc.belief
    if not c.fow:
        self.visible = None
        live = set()
        for obs in world.obstacles:
            live.add(obs.id)
            belief.observe_obstacle(_record(obs, self.now))
        for oid in [oid for oid in belief.obstacles if oid not in live]:
            belief.forget_obstacle(oid)
        self.seen_ids = live
        return
    union = self.union
    self.visible = raster_visible(union, belief.width, belief.height)
    if self.visible.any():
        belief.occupancy[self.visible & (belief.occupancy < 0)] = 0
        belief.seen_time[self.visible] = self.now
    seen: set[str] = set()
    if union is not None and not union.is_empty:
        for obs in world.obstacles:
            # 0.05: with shadows the visible area only touches a rock's front face
            if shapely.dwithin(union, obs.polygon, 0.05):
                seen.add(obs.id)
                belief.observe_obstacle(_record(obs, self.now))
        # A remembered obstacle whose ghost sits in plain view but is not
        # actually there was deleted or moved away: forget it.
        for ghost in belief.ghost_obstacles(self.now):
            if ghost.id in seen or len(ghost.vertices) < 3:
                continue
            if union.contains(Polygon([(v.x, v.y) for v in ghost.vertices]).centroid):
                belief.forget_obstacle(ghost.id)
    self.seen_ids = seen



def _record(obs: PolygonObstacle, now: float) -> ObstacleRecord:
    return ObstacleRecord(
        id=obs.id,
        vertices=tuple(type(obs.position)(x, y) for x, y in list(obs.polygon.exterior.coords)[:-1]),
        position=obs.position,
        velocity=obs.velocity,
        last_seen_time=now,
    )


# ---------------------------------------------------------------- sim/avoid.py

def _rock_shape(shapes: dict, rec):
    """A record's convex outline relative to its position, with the inflate
    direction of each corner, computed once per observed shape: a drifting rock
    only translates, so each frame needs one add instead of hull + inflate."""
    hit = shapes.get(rec.id)
    if hit is not None and hit[0] is rec.vertices and hit[1] is rec.position:
        return hit[2]
    pts = np.array([(v.x - rec.position.x, v.y - rec.position.y) for v in rec.vertices], dtype=float)
    if len(pts) < 3:
        shape = None
    else:
        rel = hull(pts)
        bis = inflate(rel, 1.0) - rel  # inflate(p, r) == p + bis * r
        c = rel.mean(axis=0)
        shape = (rel, bis, c, float(np.max(np.linalg.norm(rel - c, axis=1))), {})
    shapes[rec.id] = (rec.vertices, rec.position, shape)
    return shape



def rocks_from_belief(cls, belief, now: float, size: tuple[float, float] | None = None) -> Rocks:
    """Believed rocks at `now`; with `size`, the map's edges are added as four
    still walls (ships know where the map ends)."""
    polys, vel, cen, reach = [], [], [], []
    if size is not None:
        w, h = size
        for x0, y0, x1, y1 in ((-2, -2, w + 2, 0), (-2, h, w + 2, h + 2), (-2, 0, 0, h), (w, 0, w + 2, h)):
            poly = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=float)
            c = poly.mean(axis=0)
            polys.append(poly)
            vel.append((0.0, 0.0))
            cen.append(c)
            reach.append(float(np.max(np.linalg.norm(poly - c, axis=1))))
    shapes = belief.derived.setdefault("legacy_avoid_shapes", {})
    src: dict = {}
    for rec in belief.obstacles.values():
        shape = _rock_shape(shapes, rec)
        if shape is None:
            continue
        rel, bis, rel_c, rel_reach, per_r = shape
        pos = rec.ghost_position(now)
        off = np.array((pos.x, pos.y))
        grow = rec.uncertainty(now)
        if grow > 1e-3:
            poly = rel + bis * grow + off  # == inflate(rel + off, grow)
            c = poly.mean(axis=0)
            reach.append(float(np.max(np.linalg.norm(poly - c, axis=1))))
        else:
            poly = rel + off
            c = rel_c + off
            reach.append(rel_reach)
            src[len(polys)] = (per_r, rel, off)
        polys.append(poly)
        vel.append((rec.velocity.x, rec.velocity.y))
        cen.append(c)
    if not polys:
        return cls([], np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))
    return cls(polys, np.array(vel), np.array(cen), np.array(reach), n_edges=4 if size is not None else 0, src=src)


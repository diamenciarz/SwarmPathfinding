from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.affinity import rotate, translate
from shapely.errors import GEOSException
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box

from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.worlds.continuous import ContinuousWorld, PolygonObstacle, as_valid_polygon


def random_polygons(
    width: float = 48.0,
    height: float = 36.0,
    occupancy: float = 0.10,
    n: int | None = None,
    rng: np.random.Generator | None = None,
    sides: int = 5,
    radius_range: tuple[float, float] = (1.2, 4.0),
) -> ContinuousWorld:
    """Keep adding non-overlapping convex k-gons until occupancy ρ is met (or n cap)."""
    rng = rng or np.random.default_rng()
    max_n = n if n is not None else 200
    world = ContinuousWorld(width=width, height=height, obstacles=[])
    bounds = box(1.0, 1.0, width - 1.0, height - 1.0)
    map_area = width * height
    occupied = 0.0
    attempts = 0
    while occupied / map_area < occupancy - 0.01 and len(world.obstacles) < max_n:
        attempts += 1
        if attempts > max_n * 60:
            break
        rlo, rhi = radius_range
        poly = _random_convex(rng, sides=sides, radius=float(rng.uniform(rlo, rhi)))
        x = float(rng.uniform(3, width - 3))
        y = float(rng.uniform(3, height - 3))
        poly = translate(poly, xoff=x, yoff=y)
        poly = rotate(poly, rng.uniform(0, 360), origin="centroid")
        poly = as_valid_polygon(poly)
        if poly is None or not bounds.contains(poly):
            continue
        if _overlaps_any(poly, world.obstacles):
            continue
        if occupied + poly.area > (occupancy + 0.03) * map_area and world.obstacles:
            continue
        world.obstacles.append(PolygonObstacle(id=f"p{len(world.obstacles)}", polygon=poly))
        occupied += float(poly.area)
    world.generation = 0
    world._union = None
    return world


def sparse_giants(
    width: float = 48.0,
    height: float = 36.0,
    occupancy: float = 0.08,
    rng: np.random.Generator | None = None,
) -> ContinuousWorld:
    return random_polygons(
        width, height, occupancy=occupancy, n=5, rng=rng, sides=6, radius_range=(4.0, 8.0)
    )


def dense_clutter(
    width: float = 48.0,
    height: float = 36.0,
    occupancy: float = 0.35,
    rng: np.random.Generator | None = None,
) -> ContinuousWorld:
    return random_polygons(
        width, height, occupancy=occupancy, n=160, rng=rng, sides=4, radius_range=(0.6, 1.6)
    )


def utrap_goal(width: float = 48.0, height: float = 36.0) -> Vec2:
    """A point deep in the u_trap's pocket (its bay opens to -x)."""
    return Vec2(width * 0.55 - 1.0, height * 0.5)


def u_trap(
    width: float = 48.0,
    height: float = 36.0,
) -> ContinuousWorld:
    """A C-shape that eats potential fields. Start left, goal inside the pocket."""
    cx, cy = width * 0.55, height * 0.5
    wall = 1.2
    depth = 10.0
    opening = 8.0
    outer = box(cx - depth, cy - opening, cx + 2.0, cy + opening)
    inner = box(cx - depth - 1.0, cy - opening + wall, cx + 2.0 - wall, cy + opening - wall)
    poly = outer.difference(inner)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    return ContinuousWorld(
        width=width,
        height=height,
        obstacles=[PolygonObstacle(id="utrap", polygon=poly)],
    )


def moving_polygons(
    width: float = 48.0,
    height: float = 36.0,
    n_static: int = 6,
    n_moving: int = 3,
    speed: float = 3.0,
    rng: np.random.Generator | None = None,
) -> ContinuousWorld:
    """Sparse static clutter plus constant-velocity convex movers (bounce on bounds)."""
    rng = rng or np.random.default_rng()
    world = random_polygons(width, height, occupancy=0.08, n=n_static, rng=rng, sides=5)
    bounds = box(2.0, 2.0, width - 2.0, height - 2.0)
    added = 0
    attempts = 0
    while added < n_moving and attempts < 80:
        attempts += 1
        poly = _random_convex(rng, sides=4, radius=float(rng.uniform(1.0, 2.2)))
        x = float(rng.uniform(6, width - 6))
        y = float(rng.uniform(6, height - 6))
        poly = translate(poly, xoff=x, yoff=y)
        poly = as_valid_polygon(poly)
        if poly is None or not bounds.contains(poly):
            continue
        if _overlaps_any(poly, world.obstacles):
            continue
        angle = float(rng.uniform(0, 2 * math.pi))
        vel = Vec2(math.cos(angle) * speed, math.sin(angle) * speed)
        world.obstacles.append(
            PolygonObstacle(id=f"m{added}", polygon=poly, velocity=vel)
        )
        added += 1
    world.generation = 0
    world._union = None
    return world


def pick_deletable_obstacle(world: ContinuousWorld, rng: np.random.Generator) -> str | None:
    static = [obs.id for obs in world.obstacles if obs.velocity.length_sq() == 0.0]
    if not static:
        return None
    return static[int(rng.integers(0, len(static)))]


def _overlaps_any(poly: Polygon, obstacles: list[PolygonObstacle]) -> bool:
    for existing in obstacles:
        try:
            if poly.intersects(existing.polygon):
                return True
        except GEOSException:
            return True
    return False


def _random_convex(rng: np.random.Generator, sides: int, radius: float) -> Polygon:
    """Convex hull of random disk points — always simple, never self-intersecting."""
    n = max(sides, 3) + 4
    pts = []
    for _ in range(n):
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        r = radius * math.sqrt(float(rng.uniform(0.05, 1.0)))
        pts.append((r * math.cos(angle), r * math.sin(angle)))
    hull = MultiPoint(pts).convex_hull
    valid = as_valid_polygon(hull)
    if valid is not None:
        return valid
    return Polygon(
        [
            (radius * math.cos(a), radius * math.sin(a))
            for a in np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
        ]
    )


def asteroid_field(
    width: float = 96.0,
    height: float = 64.0,
    occupancy: float = 0.08,
    moving_frac: float = 0.5,
    max_speed: float = 1.0,
    rng: np.random.Generator | None = None,
    min_gap: float = 1.2,
    radius_range: tuple[float, float] = (0.8, 4.5),
) -> ContinuousWorld:
    """The game's target map: sparse convex asteroids, small and large, some
    drifting on straight lines at constant speed (bouncing off the map edge).

    Sizes are log-uniform, so there are many pebbles and a few big rocks.
    Rocks start at least `min_gap` apart, so there is always a gap to try;
    drifting rocks may later pass through each other (they do not collide).
    `max_speed` is the fastest drift; each mover gets 30-100 % of it.
    """
    rng = rng or np.random.default_rng()
    world = ContinuousWorld(width=width, height=height, obstacles=[])
    bounds = box(1.0, 1.0, width - 1.0, height - 1.0)
    map_area = width * height
    occupied = 0.0
    lo, hi = math.log(radius_range[0]), math.log(radius_range[1])
    attempts = 0
    while occupied / map_area < occupancy and attempts < 6000:
        attempts += 1
        r = math.exp(float(rng.uniform(lo, hi)))
        poly = _random_convex(rng, sides=int(rng.integers(5, 9)), radius=r)
        poly = translate(poly, xoff=float(rng.uniform(2, width - 2)), yoff=float(rng.uniform(2, height - 2)))
        poly = as_valid_polygon(poly)
        if poly is None or poly.area < 0.3 or not bounds.contains(poly):
            continue
        if _overlaps_any(poly.buffer(min_gap), world.obstacles):
            continue
        k = len(world.obstacles)
        vel = Vec2(0.0, 0.0)
        if max_speed > 0.0 and rng.uniform() < moving_frac:
            angle = float(rng.uniform(0, 2 * math.pi))
            speed = max_speed * float(rng.uniform(0.3, 1.0))
            vel = Vec2(math.cos(angle) * speed, math.sin(angle) * speed)
        world.obstacles.append(PolygonObstacle(id=f"a{k}", polygon=poly, velocity=vel))
        occupied += float(poly.area)
    world.generation = 0
    world._union = None
    return world


# ---------------------------------------------------------------- concave rocks
# docs/09-concave-rocks.md. Each shape is built around (0, 0) with one "inside"
# point: a spot deep in its bay or tunnel that a ship can only reach by flying
# in through the opening. The caves map puts its goals there.


def _u_rock() -> tuple[Polygon, tuple[float, float]]:
    """A U: 14 x 12, walls 2.5 thick, the bay opening to +x."""
    outer = box(-7.0, -6.0, 7.0, 6.0)
    bay = box(-4.5, -3.5, 7.5, 3.5)
    return outer.difference(bay), (-3.0, 0.0)


def _s_rock() -> tuple[Polygon, tuple[float, float]]:
    """An S of three bars: two bays, opening to -x (top) and +x (bottom)."""
    parts = [box(-8, 6, 8, 8.5), box(-8, -1.25, 8, 1.25), box(-8, -8.5, 8, -6), box(-8, 0, -5.5, 8.5), box(5.5, -8.5, 8, 0)]
    poly = parts[0]
    for p in parts[1:]:
        poly = poly.union(p)
    return poly, (4.0, -3.7)


def _cave_rock() -> tuple[Polygon, tuple[float, float]]:
    """A 24 x 24 asteroid with a winding dead-end tunnel (2.6 wide) from +x."""
    rock = box(-12, -12, 12, 12)
    tunnel = [box(3.5, 5.5, 12.5, 8.1), box(3.5, -7.5, 6.1, 8.1), box(-8.5, -7.5, 6.1, -4.9),
              box(-8.5, -7.5, -5.9, 8.5), box(-8.5, 5.9, -1.5, 8.5)]
    for t in tunnel:
        rock = rock.difference(t)
    return rock, (-3.0, 7.2)


def _tunnelled_giant() -> tuple[list[Polygon], tuple[float, float]]:
    """A 22 x 22 asteroid cut through by a zig-zag tunnel (3.6 wide: room for
    ships both ways, since other groups use it as a shortcut), as two
    rocks of one body."""
    from shapely.geometry import LineString

    rock = box(-11, -11, 11, 11)
    path = LineString([(-12, -5), (-3, -5), (-3, 5), (3, 5), (3, -1), (12, -1)]).buffer(1.8, cap_style=2, join_style=2)
    halves = [g for g in getattr(rock.difference(path), "geoms", [rock.difference(path)]) if g.area > 1.0]
    return halves, (0.0, 5.0)


def caves_field(
    width: float = 96.0,
    height: float = 64.0,
    occupancy: float = 0.08,
    moving_frac: float = 0.5,
    max_speed: float = 1.0,
    rng: np.random.Generator | None = None,
) -> tuple[ContinuousWorld, list[Vec2]]:
    """The asteroid field plus four still concave rocks: a U, an S, a cave with
    a winding dead-end tunnel, and a giant cut through by a zig-zag tunnel,
    each turned and placed at random. Returns the world and the "inside" goal
    points (one per concave rock: the U's bay, the S's lower bay, the cave's
    tunnel end, the middle of the giant's tunnel)."""
    rng = rng or np.random.default_rng()
    bounds = box(2.0, 2.0, width - 2.0, height - 2.0)
    shapes = [_cave_rock(), _tunnelled_giant(), _s_rock(), _u_rock()]
    placed: list[PolygonObstacle] = []
    inside: list[Vec2] = []
    for k, (geom, (ix, iy)) in enumerate(shapes):
        parts = geom if isinstance(geom, list) else [geom]
        for _ in range(400):
            angle = float(rng.uniform(0.0, 360.0))
            x, y = float(rng.uniform(0, width)), float(rng.uniform(0, height))
            moved = [translate(rotate(p, angle, origin=(0, 0)), x, y) for p in parts]
            if not all(bounds.contains(m) for m in moved):
                continue
            if any(_overlaps_any(m.buffer(3.0), placed) for m in moved):
                continue
            pt = translate(rotate(Point(ix, iy), angle, origin=(0, 0)), x, y)
            for j, m in enumerate(moved):
                placed.append(PolygonObstacle(id=f"c{k}{'abc'[j] if len(moved) > 1 else ''}", polygon=as_valid_polygon(m) or m,
                                              body=f"c{k}" if len(moved) > 1 else None))
            inside.append(Vec2(pt.x, pt.y))
            break
    # Convex asteroids around them, kept clear of the concave rocks' hulls (so
    # no pebble sits in a bay or blocks a tunnel mouth).
    field = asteroid_field(width, height, occupancy=occupancy, moving_frac=moving_frac, max_speed=max_speed, rng=rng)
    keep_out = [PolygonObstacle(id=o.id, polygon=o.polygon.convex_hull.buffer(1.5)) for o in placed]
    rocks = [o for o in field.obstacles if not _overlaps_any(o.polygon, keep_out)]
    # A drifting rock that would wander into a bay or tunnel mouth within
    # TRACK_S seconds is made still: the goals inside stay reachable, so a run
    # measures getting in, not luck. (Rocks drifting into bays come later.)
    hulls = shapely.union_all([o.polygon for o in keep_out]) if keep_out else None
    if hulls is not None:
        shapely.prepare(hulls)
        rocks = [o if o.velocity.length_sq() == 0.0 or not _track_hits(o, hulls, width, height) else
                 PolygonObstacle(id=o.id, polygon=o.polygon) for o in rocks]
    world = ContinuousWorld(width=width, height=height, obstacles=placed + rocks)
    return world, inside


TRACK_S = 180.0


def _track_hits(obs: PolygonObstacle, area, width: float, height: float, dt: float = 0.5) -> bool:
    """Whether a drifting rock, bouncing off the map edges like the world
    steps it, touches `area` within TRACK_S seconds."""
    poly, vx, vy = obs.polygon, obs.velocity.x, obs.velocity.y
    minx, miny, maxx, maxy = poly.bounds
    ox = oy = 0.0
    for _ in range(int(TRACK_S / dt)):
        ox += vx * dt
        oy += vy * dt
        if minx + ox < 0 or maxx + ox > width:
            vx = -vx
        if miny + oy < 0 or maxy + oy > height:
            vy = -vy
        if area.intersects(translate(poly, ox, oy)):
            return True
    return False


BELT = (0.4, 0.6)  # the belt band, as fractions of the map width
BELT_GAP = 0.8  # least room between two belt rocks (a ship is 0.7 across)


def belt_field(
    width: float = 96.0,
    height: float = 64.0,
    occupancy: float = 0.08,
    moving_frac: float = 0.5,
    max_speed: float = 1.0,
    rng: np.random.Generator | None = None,
    belt_occupancy: float = 0.4,
) -> ContinuousWorld:
    """A sparse asteroid field cut in two by a dense belt of pebbles: the
    case where gaps are many and narrow (docs/08, dense fields). The belt is
    a vertical band (BELT) packed to `belt_occupancy` with rocks 0.6-1.9 across
    and at least 0.5 apart, so many gaps are narrower than a ship. Drifting
    belt rocks flow along the band (up or down), as a belt would."""
    rng = rng or np.random.default_rng()
    x0, x1 = BELT[0] * width, BELT[1] * width
    field = asteroid_field(width, height, occupancy=occupancy, moving_frac=moving_frac, max_speed=max_speed, rng=rng)
    band = box(x0 - 1.0, 0.0, x1 + 1.0, height)
    rocks = [o for o in field.obstacles if not o.polygon.intersects(band)]
    belt = asteroid_field(x1 - x0, height, occupancy=belt_occupancy, moving_frac=0.0, max_speed=0.0, rng=rng,
                          min_gap=BELT_GAP, radius_range=(0.6, 1.9))
    for o in belt.obstacles:
        vel = Vec2(0.0, 0.0)
        if max_speed > 0.0 and rng.uniform() < moving_frac:
            angle = math.pi / 2 + float(rng.uniform(-0.25, 0.25)) + (math.pi if rng.uniform() < 0.5 else 0.0)
            speed = max_speed * float(rng.uniform(0.3, 1.0))
            vel = Vec2(math.cos(angle) * speed, math.sin(angle) * speed)
        rocks.append(PolygonObstacle(id=f"b{o.id}", polygon=translate(o.polygon, xoff=x0, yoff=0.0), velocity=vel))
    world = ContinuousWorld(width=width, height=height, obstacles=rocks)
    world.generation = 0
    return world


def belt_lane_field(
    width: float = 96.0,
    height: float = 64.0,
    occupancy: float = 0.08,
    moving_frac: float = 0.5,
    max_speed: float = 1.0,
    rng: np.random.Generator | None = None,
) -> tuple[ContinuousWorld, list[Vec2]]:
    """The belt map, wider, with a winding open lane carved through it and two
    concave rocks (a U and an S) sitting inside the dense part. Tests that
    dense regions, pockets and a long non-convex free corridor are segmented
    sensibly. Returns the world and the concave rocks' inside points.

    Belt rocks next to the lane or the concave rocks stay still, so the lane
    stays open and the bays reachable for the length of a run."""
    rng = rng or np.random.default_rng()
    x0, x1 = 0.3 * width, 0.7 * width
    field = asteroid_field(width, height, occupancy=occupancy, moving_frac=moving_frac, max_speed=max_speed, rng=rng)
    band = box(x0 - 1.0, 0.0, x1 + 1.0, height)
    rocks = [o for o in field.obstacles if not o.polygon.intersects(band)]
    # the lane: an S across the band, 3.0 wide
    ts = np.linspace(0.0, 1.0, 60)
    phase = float(rng.uniform(0, 2 * math.pi))
    lane = LineString([(x0 - 2 + (x1 - x0 + 4) * t, height * (0.5 + 0.28 * math.sin(2 * math.pi * t * 1.25 + phase))) for t in ts])
    lane_area = lane.buffer(1.5)
    # the concave rocks, inside the band and clear of the lane
    placed: list[PolygonObstacle] = []
    inside: list[Vec2] = []
    for k, (geom, (ix, iy)) in enumerate((_s_rock(), _u_rock())):
        for _ in range(2000):
            angle = float(rng.uniform(0.0, 360.0))
            x, y = float(rng.uniform(x0 + 4, x1 - 4)), float(rng.uniform(6, height - 6))
            moved = translate(rotate(geom, angle, origin=(0, 0)), x, y)
            hull = moved.convex_hull
            if not box(x0, 1, x1, height - 1).contains(hull) or hull.buffer(1.0).intersects(lane_area):
                continue
            if any(hull.buffer(2.0).intersects(p.polygon.convex_hull) for p in placed):
                continue
            pt = translate(rotate(Point(ix, iy), angle, origin=(0, 0)), x, y)
            placed.append(PolygonObstacle(id=f"c{k}", polygon=as_valid_polygon(moved) or moved))
            inside.append(Vec2(pt.x, pt.y))
            break
    keep_out = shapely.union_all([lane_area.buffer(0.5)] + [p.polygon.convex_hull.buffer(1.5) for p in placed])
    near = shapely.union_all([lane_area.buffer(4.0)] + [p.polygon.convex_hull.buffer(4.0) for p in placed])
    belt = asteroid_field(x1 - x0, height, occupancy=0.4, moving_frac=0.0, max_speed=0.0, rng=rng,
                          min_gap=BELT_GAP, radius_range=(0.6, 1.9))
    for o in belt.obstacles:
        poly = translate(o.polygon, xoff=x0, yoff=0.0)
        if poly.intersects(keep_out):
            continue
        vel = Vec2(0.0, 0.0)
        if max_speed > 0.0 and rng.uniform() < moving_frac and not poly.intersects(near):
            angle = math.pi / 2 + float(rng.uniform(-0.25, 0.25)) + (math.pi if rng.uniform() < 0.5 else 0.0)
            speed = max_speed * float(rng.uniform(0.3, 1.0)) * 0.3  # slow, so the lane stays a lane
            vel = Vec2(math.cos(angle) * speed, math.sin(angle) * speed)
        rocks.append(PolygonObstacle(id=f"b{o.id}", polygon=poly, velocity=vel))
    world = ContinuousWorld(width=width, height=height, obstacles=placed + rocks)
    world.generation = 0
    return world, inside

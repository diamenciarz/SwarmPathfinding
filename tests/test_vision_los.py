"""Vision blocked by rocks in polygon worlds, and aging ghosts."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import math

from shapely.geometry import Point, box

from swarmpathfinding.core.belief import GHOST_GROWTH, GHOST_MAX_GROWTH, ObstacleRecord, planning_polygon
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.physics.bodies import Agent
from swarmpathfinding.sim.simulation import SimConfig, Simulation
from swarmpathfinding.sim.visibility import vision_union
from swarmpathfinding.vision.shapes import CircleVision, ConeVision
from swarmpathfinding.worlds.continuous import ContinuousWorld, PolygonObstacle


def _agent(x, y, vision, heading=0.0):
    return Agent(id=0, pos=Vec2(x, y), vision=vision, heading=heading)


def test_rock_hides_what_is_behind_it():
    near = box(4, 4, 6, 6)
    eye = _agent(1.0, 5.0, CircleVision(10.0))
    plain = vision_union([eye])
    clipped = vision_union([eye], [near])
    assert plain.contains(Point(9, 5))
    assert not clipped.contains(Point(9, 5))  # straight behind the rock
    assert clipped.contains(Point(9, 9))  # off to the side is still in view
    assert clipped.contains(Point(3, 5))  # in front of it too
    assert clipped.distance(near) < 0.05  # the front face is still seen
    assert clipped.area < plain.area


def test_cone_and_eye_against_rock():
    rock = box(4, 4, 6, 6)
    cone = vision_union([_agent(1.0, 5.0, ConeVision(10.0, math.radians(30)))], [rock])
    assert not cone.contains(Point(9, 5)) and cone.contains(Point(3, 5))
    touching = vision_union([_agent(3.999, 5.0, CircleVision(5.0))], [box(4, 4, 6, 6)])
    assert touching is not None and not touching.is_empty


def test_swarm_does_not_learn_rocks_hidden_behind_rocks():
    world = ContinuousWorld(width=30, height=10, obstacles=[
        PolygonObstacle("front", box(6, 4, 8, 6)),
        PolygonObstacle("back", box(12, 4.5, 13, 5.5)),
    ])
    for los, expect in ((True, {"front"}), (False, {"front", "back"})):
        sim = Simulation(SimConfig(world_kind="continuous", map_kind="sparse", n_agents=1, los=los, vision_radius=14.0))
        sc = sim.scenario
        sc.world = world
        sc.belief.obstacles.clear()
        sc.belief.occupancy[:] = -1
        agent = sc.agents[0]
        agent.pos = Vec2(2.0, 5.0)
        agent.heading = 0.0
        sim.reveal()
        assert set(sc.belief.obstacles) == expect
        # the fog raster agrees: the cell behind both rocks stays unknown with LOS
        sim.fog_picture()  # drawing-only, painted on demand
        assert (sc.belief.occupancy[5, 15] == -1) == los


def test_ghosts_grow_with_age_and_planners_get_the_grown_shape():
    rec = ObstacleRecord("m", (Vec2(0, 0), Vec2(2, 0), Vec2(2, 2), Vec2(0, 2)), Vec2(1, 1), Vec2(1.0, 0.0), 10.0)
    assert rec.uncertainty(10.0) == 0.0
    assert math.isclose(rec.uncertainty(14.0), 4 * GHOST_GROWTH)
    assert rec.uncertainty(1000.0) == GHOST_MAX_GROWTH
    still = ObstacleRecord("s", rec.vertices, rec.position, Vec2(0, 0), 0.0)
    assert still.uncertainty(100.0) == 0.0
    poly = planning_polygon(rec, 14.0)
    assert poly.contains(Point(5.0, 1.0))  # coasted 4 units right
    assert poly.area > 4.0  # and grown
    assert planning_polygon(rec, 14.0, coast=False).contains(Point(1.0, 1.0))


def test_vision_is_refreshed_on_an_interval_in_polygon_worlds():
    sim = Simulation(SimConfig(world_kind="continuous", map_kind="asteroids", n_agents=5, fow=True))
    unions = []
    for _ in range(6):
        sim.step(1 / 30)
        unions.append(id(sim.union))
    assert len(set(unions)) < 6  # not rebuilt every step

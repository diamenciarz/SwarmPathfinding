"""Baselines for the ship-swarm comparison: direct, TangentBug, horizon visibility graph."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from shapely.geometry import LineString, box

from swarmpathfinding.core.belief import BeliefMap, ObstacleRecord
from swarmpathfinding.core.capabilities import compatibility, scenario_traits
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.core.registry import create_planner, ensure_builtin_planners
from swarmpathfinding.core.results import Budget
from swarmpathfinding.sim.simulation import SimConfig, Simulation


def _belief(polys, w=60, h=20):
    b = BeliefMap.unknown_grid(w, h)
    b.kind = "continuous"
    for k, poly in enumerate(polys):
        c = poly.centroid
        verts = tuple(Vec2(x, y) for x, y in list(poly.exterior.coords)[:-1])
        b.observe_obstacle(ObstacleRecord(f"r{k}", verts, Vec2(c.x, c.y), Vec2(0, 0), 0.0))
    return b


def test_direct_always_beelines():
    ensure_builtin_planners()
    res = create_planner("direct").plan(_belief([box(9, 9, 11, 11)]), [Vec2(2, 10)], Vec2(20, 10), Budget())
    assert res.success and res.path == (Vec2(2, 10), Vec2(20, 10))


def test_tangent_bug_goes_round_the_blocking_rock_only():
    rock = box(9, 7, 11, 13)
    far = box(40, 8, 42, 12)  # beyond the sensor: ignored for now
    res = create_planner("tangent_bug").plan(_belief([rock, far]), [Vec2(2, 10)], Vec2(55, 10), Budget())
    assert res.success and len(res.path) == 3
    corner = res.path[1]
    assert abs(corner.y - 10) > 3.0  # a corner above or below the rock
    assert not LineString([(2, 10), (corner.x, corner.y)]).intersects(rock)
    clear = create_planner("tangent_bug").plan(_belief([box(9, 15, 11, 18)]), [Vec2(2, 10)], Vec2(20, 10), Budget())
    assert clear.path == (Vec2(2, 10), Vec2(20, 10))


def test_horizon_visibility_ignores_far_rocks():
    near = box(9, 6, 11, 14)
    far = box(45, 6, 47, 14)
    belief = _belief([near, far])
    full = create_planner("visibility_graph").plan(belief, [Vec2(2, 10)], Vec2(55, 10), Budget())
    hz = create_planner("visibility_horizon").plan(belief, [Vec2(2, 10)], Vec2(55, 10), Budget())
    assert full.success and hz.success
    hz_line = LineString([(p.x, p.y) for p in hz.path])
    full_line = LineString([(p.x, p.y) for p in full.path])
    assert not hz_line.intersects(near) and hz_line.intersects(far)  # blind beyond 30 units
    assert not full_line.intersects(far)


def test_compatibility_and_a_swarm_run():
    rocks = scenario_traits(SimConfig(world_kind="continuous", map_kind="asteroids", groups=2, n_agents=20))
    grid = scenario_traits(SimConfig(world_kind="grid"))
    for name in ("direct", "tangent_bug", "visibility_horizon"):
        assert compatibility(name, rocks).runnable
    assert not compatibility("tangent_bug", grid).runnable
    assert compatibility("direct", grid).runnable
    for planner in ("tangent_bug", "visibility_horizon"):
        cfg = SimConfig(world_kind="continuous", map_kind="asteroids", n_agents=8, groups=2, seed=3, planner=planner,
                        chassis="omni", avoidance="orca", check_every_s=1.0)
        assert Simulation(cfg).run(max_time=90.0), planner

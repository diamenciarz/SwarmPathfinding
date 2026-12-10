"""Gap graph planner and portal steering."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
from shapely.geometry import LineString, box

from swarmpathfinding.core.belief import BeliefMap, ObstacleRecord
from swarmpathfinding.core.capabilities import compatibility, scenario_traits
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.core.registry import create_planner, ensure_builtin_planners
from swarmpathfinding.core.results import Budget
from swarmpathfinding.planners.gap_graph import GapGraph, GapGraphPlanner, gap_graph
from swarmpathfinding.sim.portal import PortalRoute, slot_fraction
from swarmpathfinding.sim.simulation import SimConfig, Simulation


def _belief(rocks, w=40, h=20):
    b = BeliefMap.unknown_grid(w, h)
    b.kind = "continuous"
    for k, (poly, vel) in enumerate(rocks):
        verts = tuple(Vec2(x, y) for x, y in list(poly.exterior.coords)[:-1])
        c = poly.centroid
        b.observe_obstacle(ObstacleRecord(f"r{k}", verts, Vec2(c.x, c.y), Vec2(*vel), 0.0))
    return b


def _wall_with_gap(gap_y=(9.0, 11.0)):
    """A wall of rocks across x = 20 with one opening between gap_y."""
    rocks = []
    y = 0.5
    while y < 19.5:
        if not (gap_y[0] - 1.0 < y < gap_y[1] + 1.0):
            rocks.append((box(19, y - 0.5, 21, y + 0.5), (0, 0)))
        y += 1.0
    lo, hi = gap_y
    rocks.append((box(19, lo - 1.5, 21, lo), (0, 0)))
    rocks.append((box(19, hi, 21, hi + 1.5), (0, 0)))
    return rocks


def test_route_passes_through_the_only_gap():
    belief = _belief(_wall_with_gap())
    planner = GapGraphPlanner(horizon=100.0)
    res = planner.plan(belief, [Vec2(5, 3)], Vec2(35, 17), Budget(now=0.0))
    assert res.success and not res.extra["truncated"]
    path = LineString([(p.x, p.y) for p in res.path])
    crossing = path.intersection(LineString([(20, 0), (20, 20)]))
    assert 9.0 <= crossing.centroid.y <= 11.0  # through the opening
    assert any(9.0 <= ((p + q) / 2)[1] <= 11.0 for p, q, *_ in res.extra["portals"])


def test_closed_gap_is_not_used_and_graph_is_lazy():
    belief = _belief(_wall_with_gap((9.6, 10.4)))  # narrower than a ship plus clearance
    graph = GapGraph(belief, 0.35, 0.0)
    assert not any(g.built for g in graph.gaps)  # nothing worked out before a search
    res = GapGraphPlanner(horizon=100.0).plan(belief, [Vec2(5, 3)], Vec2(35, 17), Budget(now=0.0))
    if res.success:  # around the wall ends via the border is the only way
        path = LineString([(p.x, p.y) for p in res.path])
        assert path.intersection(box(19, 8.5, 21, 11.5)).length < 1e-6


def test_horizon_truncates_far_goals():
    belief = _belief([(box(10, 8, 12, 12), (0, 0)), (box(25, 2, 27, 6), (0, 0))])
    near = GapGraphPlanner(horizon=8.0).plan(belief, [Vec2(2, 10)], Vec2(38, 10), Budget(now=0.0))
    assert near.success and near.extra["truncated"]
    assert near.path[-1] == Vec2(38, 10)  # then straight at the goal


def test_drifting_rocks_closing_gap_is_avoided():
    # two rocks drifting towards each other close the gap between them in ~2 s
    rocks = [(box(18, 2, 22, 9.0), (0, 1.5)), (box(18, 11.0, 22, 18), (0, -1.5))]
    belief = _belief(rocks)
    graph = gap_graph(belief, 0.35, 0.0)
    g = next(i for i, gp in enumerate(graph.gaps) if {graph.ids[gp.a], graph.ids[gp.b]} == {"r0", "r1"})
    assert graph.passable(g)
    assert graph.width_at(g, 0.0) > 0.5
    assert graph.width_at(g, 3.0) == 0.0


def test_next_gap_table_is_shared():
    belief = _belief(_wall_with_gap())
    planner = GapGraphPlanner(horizon=100.0)
    planner.plan(belief, [Vec2(5, 3)], Vec2(35, 17), Budget(now=0.0))
    second = planner.plan(belief, [Vec2(5, 17)], Vec2(35, 17), Budget(now=0.0))
    assert second.success and second.extra.get("table_hit")
    assert planner.table_hits == 1


def test_capabilities():
    ensure_builtin_planners()
    grid = scenario_traits(SimConfig(world_kind="grid"))
    rocks = scenario_traits(SimConfig(world_kind="continuous", map_kind="asteroids", groups=3, n_agents=40))
    assert not compatibility("gap_graph", grid).runnable
    assert compatibility("gap_graph", rocks).runnable
    assert isinstance(create_planner("gap_graph"), GapGraphPlanner)


def test_portal_route_slots_and_string_pulling():
    assert slot_fraction(0) == 0.5
    fr = [slot_fraction(k) for k in range(8)]
    assert all(0.15 <= f <= 0.85 for f in fr) and len(set(round(f, 3) for f in fr)) == 8
    portals = [
        (np.array([10.0, 0.0]), np.array([10.0, 4.0]), np.zeros(2), np.zeros(2), 4.0),
        (np.array([20.0, 0.0]), np.array([20.0, 4.0]), np.zeros(2), np.array([0.0, 1.0]), 4.0),
    ]
    route = PortalRoute(portals, 0.0, Vec2(30.0, 2.0), 0.5)
    pts = route.points(0.0, Vec2(0.0, 2.0))
    assert pts[0] == Vec2(30.0, 2.0)  # straight line threads both gaps: go for the goal
    route2 = PortalRoute(portals, 0.0, Vec2(30.0, 30.0), 0.25)
    assert route2.points(0.0, Vec2(0.0, 2.0))[0] == Vec2(20.0, 1.0)  # the goal is off to the side: aim at the last slot
    assert route2.points(0.0, Vec2(0.0, 30.0))[0] == Vec2(10.0, 1.0)  # coming in steeply: first slot first
    assert route2.slot_point(1, 2.0)[1] == 0.0 + (6.0 - 0.0) * 0.25  # q drifted up by 2
    route2.advance(Vec2(11.0, 1.0), 0.0, 0.3)
    assert route2.remaining == 1


def test_swarm_crosses_asteroid_field_with_gap_graph():
    cfg = SimConfig(world_kind="continuous", map_kind="asteroids", n_agents=12, groups=2, seed=2,
                    planner="gap_graph", chassis="omni", avoidance="orca", check_every_s=1.0, fow=True,
                    vision="cone", vision_radius=10.0)
    sim = Simulation(cfg)
    assert sim.run(max_time=90.0)
    assert sim.planner.table_hits + sim.planner.table_misses > 0

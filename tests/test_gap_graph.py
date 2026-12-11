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
from swarmpathfinding.sim.portal import PortalRoute, funnel_fractions, slot_fraction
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
    res = planner.plan(belief, [Vec2(5, 3)], Vec2(35, 3), Budget(now=0.0))
    assert res.success and not res.extra["truncated"]
    path = LineString([(p.x, p.y) for p in res.path])
    crossing = path.intersection(LineString([(20, 0), (20, 20)]))
    assert 9.0 <= crossing.centroid.y <= 11.0  # through the opening
    assert any(9.0 <= ((p + q) / 2)[1] <= 11.0 for p, q, *_ in res.extra["portals"])


def test_closed_gap_is_not_used_and_graph_is_lazy():
    belief = _belief(_wall_with_gap((9.67, 10.33)))  # narrower than a ship (0.7)
    graph = GapGraph(belief, 0.35, 0.0)
    assert not any(g.built for g in graph.gaps)  # nothing worked out before a search
    res = GapGraphPlanner(horizon=100.0).plan(belief, [Vec2(5, 3)], Vec2(35, 17), Budget(now=0.0))
    if res.success:  # around the wall ends via the border is the only way
        path = LineString([(p.x, p.y) for p in res.path])
        assert path.intersection(box(19, 8.5, 21, 11.5)).length < 1e-6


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
    planner.plan(belief, [Vec2(5, 2)], Vec2(35, 3), Budget(now=0.0))
    second = planner.plan(belief, [Vec2(5, 4)], Vec2(35, 3), Budget(now=0.0))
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


def test_clear_straight_line_needs_no_gaps():
    belief = _belief(_wall_with_gap())
    planner = GapGraphPlanner(horizon=100.0)
    # this line threads the opening itself: fly straight
    res = planner.plan(belief, [Vec2(5, 3)], Vec2(35, 17), Budget(now=0.0))
    assert res.success and res.extra.get("direct") and not res.extra["portals"]
    # blocked by the wall: search the gaps
    res = planner.plan(belief, [Vec2(5, 3)], Vec2(35, 3), Budget(now=0.0))
    assert res.success and not res.extra.get("direct") and res.extra["portals"]


def test_rebuild_inherits_measured_gaps():
    belief = _belief(_wall_with_gap())
    first = gap_graph(belief, 0.35, 0.0)
    GapGraphPlanner(horizon=100.0).plan(belief, [Vec2(5, 3)], Vec2(35, 3), Budget(now=0.0))
    assert any(g.built for g in first.gaps)
    second = GapGraph(belief, 0.35, 5.0, first)  # a rebuild where nothing moved
    assert second.inherited > 0
    for g in second.gaps:
        if g.built and g.p is not None:
            old = first.gaps[first.index_of[second.key_of[second.gaps.index(g)]]]
            assert np.allclose(sorted(map(tuple, (g.p, g.q))), sorted(map(tuple, (old.p, old.q))))


def _wall_with_two_gaps():
    """Three rocks across x = 20: a narrow opening (one lane) at y 7-8.8 and
    a wide one (several lanes) at y 14-18."""
    return [(box(19, lo, 21, hi), (0, 0)) for lo, hi in ((0.0, 7.0), (8.8, 14.0), (18.0, 20.0))]


def _opening(res):
    path = LineString([(p.x, p.y) for p in res.path])
    y = path.intersection(LineString([(20, 0), (20, 20)])).centroid.y
    return "narrow" if y < 11 else "wide"


def test_crowded_narrow_gap_spreads_ships_to_a_wider_one():
    belief = _belief(_wall_with_two_gaps())
    planner = GapGraphPlanner(horizon=100.0)
    picks = []
    for k in range(20):
        res = planner.plan(belief, [Vec2(5, 2.0 + 0.1 * k)], Vec2(35, 2.5), Budget(now=0.0, agent_id=k))
        picks.append(_opening(res))
    assert picks[0] == "narrow"  # alone, the narrow gap costs nothing extra
    assert "wide" in picks  # once it is booked up, later ships go round


def test_only_ships_ahead_count_as_traffic():
    belief = _belief(_wall_with_two_gaps())
    planner = GapGraphPlanner(horizon=100.0)
    for k in range(6):  # a crowd due at the narrow gap long after this ship
        planner.plan(belief, [Vec2(5, 2.0 + 0.2 * k)], Vec2(35, 2.5), Budget(now=0.0, agent_id=k))
        for due in belief.derived["gap_traffic"].values():
            if k in due:
                due[k] += 30.0
    res = planner.plan(belief, [Vec2(5, 2.0)], Vec2(35, 2.5), Budget(now=0.0, agent_id="early"))
    assert _opening(res) == "narrow"


def test_funnel_fractions_find_the_taut_crossings():
    s, g = np.array([0.0, 0.0]), np.array([10.0, 0.0])
    straight = [(np.array([5.0, -2.0]), np.array([5.0, 2.0]))]
    assert funnel_fractions(s, straight, g, 0.0, 1.0) == [0.5]
    # a portal entirely above the line: the taut path bends at its lower end
    above = [(np.array([5.0, 1.0]), np.array([5.0, 3.0]))]
    assert funnel_fractions(s, above, g, 0.0, 1.0)[0] == 0.0


def test_ships_head_for_the_farthest_path_point_in_view():
    sim = Simulation(SimConfig(world_kind="continuous", map_kind="polygons", n_agents=1, seed=1, planner="weighted_a_star"))
    sim.step(1 / 30, sync_plans=True)
    agent = sim.scenario.agents[0]
    sim.scenario.belief.obstacles.clear()  # nothing known in the way
    sim._sight_tree = None
    sim._sight_due.clear()
    wps = [agent.pos + Vec2(0.5 * k, 0.0) for k in range(1, 8)]
    sim._skip_in_sight(agent, wps)
    assert len(wps) == 1 and wps[0] == agent.pos + Vec2(3.5, 0.0)


def test_goal_field_is_shared_and_optimal():
    belief = _belief([(box(10, 8, 12, 12), (0, 0)), (box(25, 2, 27, 6), (0, 0)), (box(18, 12, 20, 18), (0, 0)),
                      (box(30, 9, 33, 13), (0, 0))])
    planner = GapGraphPlanner(horizon=0.0)  # no straight-line shortcut: always use the field
    first = planner.plan(belief, [Vec2(2, 10)], Vec2(38, 10), Budget(now=0.0))
    second = planner.plan(belief, [Vec2(2.5, 10.5)], Vec2(38, 10), Budget(now=0.0))
    assert first.success and second.success
    assert first.extra["expanded_now"] > 0 and second.extra.get("table_hit")  # reused, nothing expanded
    assert second.extra["field"] is first.extra["field"]
    # the field route is within a few % of the true shortest path (visibility graph)
    ensure_builtin_planners()
    best = create_planner("visibility_graph").plan(belief, [Vec2(2, 10)], Vec2(38, 10), Budget(now=0.0))
    taut = _taut_length(first, Vec2(2, 10), Vec2(38, 10))
    assert taut < best.cost * 1.05


def _taut_length(res, s, g):
    ends = [(np.asarray(p), np.asarray(q)) for p, q, *_ in res.extra["portals"]]
    s, g = np.array([s.x, s.y]), np.array([g.x, g.y])
    u = funnel_fractions(s, ends, g, 0.0, 1.0)
    pts = [s] + [p + (q - p) * uu for (p, q), uu in zip(ends, u)] + [g]
    return sum(float(np.linalg.norm(b - a)) for a, b in zip(pts, pts[1:]))


def test_new_rock_on_the_highway_is_routed_round():
    rocks = _wall_with_gap()
    belief = _belief(rocks)
    planner = GapGraphPlanner(horizon=0.0)
    planner.plan(belief, [Vec2(5, 2)], Vec2(35, 3), Budget(now=0.0))
    # a wall placed right in the opening: the old field must not be reused
    c = box(19, 8.9, 21, 11.1)
    verts = tuple(Vec2(x, y) for x, y in list(c.exterior.coords)[:-1])
    belief.observe_obstacle(ObstacleRecord("plug", verts, Vec2(20, 10), Vec2(0, 0), 1.0))
    res = planner.plan(belief, [Vec2(5, 4)], Vec2(35, 3), Budget(now=1.0))
    if res.success:
        path = LineString([(p.x, p.y) for p in res.path])
        assert path.intersection(c).length < 1e-6


def test_ships_one_behind_another_do_not_wait():
    from swarmpathfinding.planners.gap_graph import HEADWAY, gap_delay, lanes

    assert lanes(0.1) == 1 and lanes(1.3) == 2 and lanes(2.5) == 3
    assert gap_delay([0.0, 1.0, 2.0], 3.0, 1) == 0.0  # a column: one at a time
    assert gap_delay([3.0, 3.0], 3.0, 2) > 0.0  # three abreast through two lanes
    assert gap_delay([3.0], 3.0, 2) == 0.0
    assert abs(gap_delay([3.0, 3.0, 3.0], 3.0, 1) - 3 * HEADWAY) < 1e-9


def test_tight_gap_is_open_but_costs_extra():
    # a 0.8 opening (a 0.7 ship fits with 0.05 to spare) and a wide one far round
    rocks = [(box(19, lo, 21, hi), (0, 0)) for lo, hi in ((0.0, 7.0), (7.8, 16.5), (19.0, 20.0))]
    belief = _belief(rocks)
    res = GapGraphPlanner(horizon=0.0).plan(belief, [Vec2(5, 2.5)], Vec2(35, 2.5), Budget(now=0.0))
    assert res.success
    graph = res.extra["graph"]
    assert any(graph.squeeze(g) > 0.0 for g in res.extra["chain"])  # went through the tight one
    path = LineString([(p.x, p.y) for p in res.path])
    assert 7.0 <= path.intersection(LineString([(20, 0), (20, 20)])).centroid.y <= 7.8

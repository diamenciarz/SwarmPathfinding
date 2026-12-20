"""Local planning with straight lines through open/unseen space, shared
routes (fleet reuse), and keeping the unchanged part of a route when the map
changes. Gap graph and weighted A*."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from shapely.geometry import box

from swarmpathfinding.core.belief import BeliefMap, ObstacleRecord
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.core.results import Budget
from swarmpathfinding.planners.best_first import AStarPlanner, WeightedAStarPlanner, fleet_routes
from swarmpathfinding.planners.gap_graph import GapGraphPlanner


def _belief(rocks, w=80, h=40):
    b = BeliefMap.unknown_grid(w, h)
    b.kind = "continuous"
    for k, poly in enumerate(rocks):
        _add(b, f"r{k}", poly)
    return b


def _add(b, rid, poly, t=0.0):
    verts = tuple(Vec2(x, y) for x, y in list(poly.exterior.coords)[:-1])
    c = poly.centroid
    b.observe_obstacle(ObstacleRecord(rid, verts, Vec2(c.x, c.y), Vec2(0, 0), t))


# A clump of rocks round the start, and nothing known beyond (unseen space).
CLUMP = [box(8, 14, 10, 26), box(8, 26, 16, 28), box(8, 12, 16, 14), box(14, 18, 16, 26)]  # open at the bottom right
START, GOAL = Vec2(12, 22), Vec2(75, 30)


def test_gap_graph_searches_only_near_the_ship_then_goes_straight():
    res = GapGraphPlanner().plan(_belief(CLUMP), [START], GOAL, Budget(now=0.0))
    assert res.success
    # it got out of the clump and then flew straight at the goal: no gaps
    # measured over the open (unseen) space on the way
    assert len(res.extra["searched"]) <= 6
    graph = res.extra["graph"]
    far = [g for g in graph.gaps if g.built and min(graph.sites[g.a][0], graph.sites[g.b][0]) > 30]
    assert not far


def test_gap_graph_highway_is_joined_and_survives_a_far_discovery():
    belief = _belief(CLUMP)
    planner = GapGraphPlanner()
    first = planner.plan(belief, [START], GOAL, Budget(now=0.0, agent_id=0))
    second = planner.plan(belief, [Vec2(12.3, 22.4)], GOAL, Budget(now=0.0, agent_id=1))
    assert second.extra.get("joined") is not None
    # a rock is found far from the highway: the graph is changed only there
    # (in place), and the highway is kept
    _add(belief, "far", box(60, 2, 62, 4), t=1.0)
    third = planner.plan(belief, [Vec2(12.1, 21.7)], GOAL, Budget(now=1.0, agent_id=2))
    assert third.extra["graph"] is first.extra["graph"] and third.extra["graph"].local_updates == 1
    assert third.extra["field"] is first.extra["field"] and third.extra["field"].togo
    assert third.extra.get("joined") is not None
    assert third.expansions <= 1


def test_gap_graph_highway_survives_a_far_discovery_after_a_full_rebuild():
    import swarmpathfinding.planners.gap_graph as gg

    gg.LOCAL_UPDATES = False
    try:
        belief = _belief(CLUMP)
        planner = GapGraphPlanner()
        first = planner.plan(belief, [START], GOAL, Budget(now=0.0, agent_id=0))
        planner.plan(belief, [Vec2(12.3, 22.4)], GOAL, Budget(now=0.0, agent_id=1))
        _add(belief, "far", box(60, 2, 62, 4), t=1.0)
        third = planner.plan(belief, [Vec2(12.1, 21.7)], GOAL, Budget(now=1.0, agent_id=2))
        assert third.extra["graph"] is not first.extra["graph"]
        assert third.extra["field"].carried > 0
        assert third.extra.get("joined") is not None
    finally:
        gg.LOCAL_UPDATES = True


def test_weighted_a_star_goes_straight_with_nothing_in_the_way():
    res = WeightedAStarPlanner().plan(_belief([box(30, 0, 32, 5)]), [Vec2(5, 20)], Vec2(75, 20), Budget(now=0.0))
    assert res.success and res.extra.get("direct") and res.expansions == 0
    assert len(res.path) == 2


def test_weighted_a_star_stops_once_the_goal_is_in_view():
    belief = _belief(CLUMP)
    fast = WeightedAStarPlanner().plan(belief, [START], GOAL, Budget(now=0.0))
    full = AStarPlanner().plan(belief, [START], GOAL, Budget(now=0.0))  # textbook A*: searches to the goal cell
    assert fast.success and "line_from" in fast.extra
    assert fast.expansions * 2 < full.expansions
    assert fast.cost <= full.cost + 1e-6  # the straight tail is no longer than the grid path


def test_weighted_a_star_fleet_route_is_joined_and_repaired_after_a_change():
    belief = _belief(CLUMP)
    planner = WeightedAStarPlanner()
    first = planner.plan(belief, [START], GOAL, Budget(now=0.0, agent_id=0))
    second = planner.plan(belief, [Vec2(11.5, 23)], GOAL, Budget(now=0.0, agent_id=1))
    assert "joined" in second.extra and second.expansions < first.expansions
    # a rock appears right on the first route near the clump exit: the route is
    # cut there, the part beyond it is kept, and a new search rejoins it
    routes = fleet_routes(belief, planner.agent_radius, planner.resolution)
    exit_pt = first.extra["line_from"]
    _add(belief, "new", box(exit_pt.x + 1, exit_pt.y - 1, exit_pt.x + 2.5, exit_pt.y + 1), t=1.0)
    third = planner.plan(belief, [START], GOAL, Budget(now=1.0, agent_id=2))
    assert routes.cut > 0
    assert third.success


def test_joining_a_highway_never_stores_a_shortcut_to_the_goal():
    # Regression: the new part of a route that joined a highway was stored as
    # leading straight to the goal (its last gap pointed at GOAL, not at the
    # highway), so later ships flew straight through rock.
    import numpy as np

    belief = _belief(CLUMP + [box(40, 10, 42, 34), box(40, 36, 42, 40)])
    planner = GapGraphPlanner()
    joined = 0
    for k, (x, y) in enumerate([(12, 22), (12.5, 21), (11, 24), (13, 19.5), (11.5, 16), (10.8, 18)]):
        res = planner.plan(belief, [Vec2(x, y)], GOAL, Budget(now=0.0, agent_id=k))
        assert res.success
        joined += res.extra.get("joined") is not None
    assert joined
    field, graph = res.extra["field"], res.extra["graph"]
    gl = np.array([GOAL.x, GOAL.y])
    fg = graph.locate(gl)
    for g, nxt in field.nxt.items():
        if nxt == -1:
            assert fg in graph.gaps[g].faces or graph.line_clear(field.at[g], gl)


def test_weighted_a_star_does_not_flood_the_map_when_the_goal_is_shut_in():
    # a small ring of rocks round the goal (as when a drifting rock's margin
    # covers it): no way in, so the search would flood every open cell
    ring = [box(59, 20, 63, 20.5), box(59, 23.5, 63, 24), box(59, 20, 59.5, 24), box(62.5, 20, 63, 24)]
    belief = _belief(ring)
    res = WeightedAStarPlanner().plan(belief, [Vec2(10, 30)], Vec2(61, 22), Budget(now=0.0))
    assert res.expansions < 2000  # the whole 160x80 grid is 12800 cells
    assert res.success and "retarget" in res.extra
    end = res.path[-1]
    assert end.dist(Vec2(61, 22)) < 6.0  # next to the ring, not inside it

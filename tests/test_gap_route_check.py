"""Gap routes are checked against new map info with the gap graph's own rock
cores, not the planning grid (docs/08, "Why the gap graph planned so often").
The grid's inflated cells shut narrow gaps the graph sees as open, so the grid
test flagged nearly every fresh gap route and each new sighting replanned them."""

import os
from itertools import pairwise

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from shapely.geometry import box

from swarmpathfinding.core.belief import ObstacleRecord
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.core.plan_grid import plan_grid
from swarmpathfinding.core.results import Budget
from swarmpathfinding.generators.scenarios import make_scenario
from swarmpathfinding.planners.gap_graph import GapGraphPlanner
from swarmpathfinding.sim.portal import PortalRoute


def _add(b, rid, poly, t=0.0):
    verts = tuple(Vec2(x, y) for x, y in list(poly.exterior.coords)[:-1])
    c = poly.centroid
    b.observe_obstacle(ObstacleRecord(rid, verts, Vec2(c.x, c.y), Vec2(0, 0), t))


def _routes(map_kind, seed=3):
    sc = make_scenario(world_kind="continuous", map_kind=map_kind, n_agents=8, groups=2, density=0.12, seed=seed,
                       fow=False, moving_frac=0.0)
    planner = GapGraphPlanner()
    out = []
    for a in sc.agents:
        res = planner.plan(sc.belief, [a.pos], a.goal, Budget(now=0.0, agent_id=a.id))
        if res.success and res.extra.get("portals"):
            route = PortalRoute(res.extra["portals"], 0.0, a.goal, 0.5, a.pos)
            out.append([a.pos, *route.points(0.0)])
    return sc, planner, out


def test_fresh_gap_routes_pass_their_own_check_but_trip_the_grid():
    sc, planner, routes = _routes("asteroids")
    assert routes
    grid = plan_grid(sc.belief, planner.agent_radius)
    m = grid.cell_size * 1.5
    grid_flags = 0
    for pts in routes:
        base = planner.route_rocks(sc.belief, pts, 0.0)
        assert planner.route_rocks(sc.belief, pts, 0.0) <= base
        last = len(pts) - 2
        grid_flags += any(grid.segment_blocked(a, b, m if i == 0 else 0.0, m if i == last else 0.0)
                          for i, (a, b) in enumerate(pairwise(pts)))
    assert grid_flags > 0  # the old check: routes flagged the moment they were made


def test_a_new_rock_on_the_route_flags_it_and_one_elsewhere_does_not():
    sc, planner, routes = _routes("asteroids")
    b = sc.belief
    pts = max(routes, key=len)
    base = planner.route_rocks(b, pts, 0.0)
    # far from every leg: a corner of the map
    _add(b, "far", box(0.2, 0.2, 0.6, 0.6), 0.1)
    assert planner.route_rocks(b, pts, 0.1) <= base
    mx, my = (pts[0].x + pts[1].x) / 2, (pts[0].y + pts[1].y) / 2
    _add(b, "block", box(mx - 0.6, my - 0.6, mx + 0.6, my + 0.6), 0.2)
    now = planner.route_rocks(b, pts, 0.2)
    assert "block" in now and not now <= base

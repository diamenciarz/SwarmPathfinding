"""Tunnels are discovered by looking in (docs/09, "Fog model for tunnels")."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import math

import numpy as np
import pytest
from shapely.affinity import translate
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from swarmpathfinding.core.belief import BeliefMap, is_jam
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.core.plan_grid import PlanGrid, plan_grid, regions
from swarmpathfinding.core.tunnels import Memory, Tunnels, body_of
from swarmpathfinding.generators.polygon_maps import _cave_rock, _tunnelled_giant, _u_rock
from swarmpathfinding.sim.simulation import SimConfig, Simulation
from swarmpathfinding.vision.shapes import ConeVision
from swarmpathfinding.worlds.continuous import PolygonObstacle


def _sim(parts, ships, goal, planner="weighted_a_star", vel=None, body=None, **kw):
    """A simulation on an otherwise empty 96x64 map with just these rocks,
    ships at `ships` = [(x, y, heading)] and one goal."""
    cfg = SimConfig(world_kind="continuous", map_kind="caves", density=0.0, n_agents=len(ships), seed=1, planner=planner,
                    chassis="omni", avoidance="rollout", fow=True, vision="cone", vision_radius=10.0, check_every_s=1.0, **kw)
    sim = Simulation(cfg)
    sc = sim.scenario
    body = body or ("rock" if len(parts) > 1 else None)
    sc.world.obstacles = [PolygonObstacle(f"rock{k}", p, vel or Vec2(0.0, 0.0), body) for k, p in enumerate(parts)]
    sc.world.invalidate()
    sim.sync_physics()
    sc.belief = BeliefMap.unknown_grid(96, 64)
    sc.belief.kind = "continuous"
    sim.tunnels = Tunnels()
    for a, (x, y, h) in zip(sc.agents, ships):
        a.pos, a.heading, a.vision = Vec2(x, y), h, ConeVision(10.0, math.radians(40.0))
        a.body.position, a.body.angle, a.body.velocity = (x, y), h, (0.0, 0.0)
        a.goal = Vec2(*goal)
    sc.goal = Vec2(*goal)
    sim.stats.arrived_at.clear()
    sim.reveal()
    return sim


def _rock(sim):
    """What the fleet counts as rock."""
    return unary_union([Polygon([(v.x, v.y) for v in r.vertices]) for r in sim.scenario.belief.obstacles.values() if not is_jam(r.id)])


def _at(x, y, shape_fn):
    geom, (ix, iy) = shape_fn()
    parts = geom if isinstance(geom, list) else [geom]
    return [translate(p, x, y) for p in parts], (ix + x, iy + y)


def test_spotting_a_rock_from_behind_does_not_reveal_its_bay():
    (u,), goal = _at(48, 32, _u_rock)
    sim = _sim([u], [(36.0, 32.0, 0.0)], goal)  # the bay opens to +x, away from the ship
    believed = _rock(sim)
    assert believed.symmetric_difference(u.convex_hull).area < 0.5
    assert believed.contains(Point(*goal))
    assert sim.tunnels.unknown_at(Vec2(*goal), 0.0) == "rock0"


def test_looking_in_reveals_only_what_is_in_sight():
    (cave,), goal = _at(48, 32, _cave_rock)
    sim = _sim([cave], [(63.0, 38.8, math.pi)], goal)  # in front of the mouth, looking down the first stretch
    believed = _rock(sim)
    assert not believed.contains(Point(57.0, 38.8))  # the entrance
    assert believed.contains(Point(52.8, 30.0))  # round the first bend
    assert believed.contains(Point(*goal))
    assert believed.buffer(0.05).contains(cave)  # real rock is never believed to be free


@pytest.mark.parametrize("planner", ["weighted_a_star", "gap_graph"])
@pytest.mark.parametrize("shape,ships", [
    (_u_rock, [(30.0, 32.0, 0.0), (30.0, 34.0, 0.0)]),
    (_cave_rock, [(20.0, 32.0, 0.0), (20.0, 34.0, 0.0)]),
    (_tunnelled_giant, [(48.0, 8.0, 1.57), (50.0, 8.0, 1.57)]),
])
def test_ships_find_their_way_into_unseen_rocks(planner, shape, ships):
    parts, goal = _at(48, 32, shape)
    sim = _sim(parts, ships, goal, planner)
    assert sim.run(max_time=75.0)
    assert sim.stats.explore_plans > 0
    assert all(a.pos.dist(Vec2(*goal)) < 2.0 for a in sim.scenario.agents)


def test_a_ship_that_starts_in_a_bay_looks_for_the_way_out():
    (u,), inside = _at(48, 32, _u_rock)
    sim = _sim([u], [(inside[0], inside[1], math.pi)], (20.0, 32.0))  # facing the back wall
    assert sim.run(max_time=30.0)


def test_a_goal_inside_solid_rock_ends_the_search():
    (u,), _ = _at(48, 32, _u_rock)
    sim = _sim([u], [(30.0, 32.0, 0.0)], (42.2, 32.0))  # in the U's back wall
    sim.run(max_time=60.0)
    plans = sim.stats.explore_plans
    sim.run(max_time=70.0)
    assert sim.stats.explore_plans - plans <= 3  # it does not search for ever


def test_seen_inside_moves_with_a_drifting_rock_and_a_second_look_is_no_news():
    (u,), _ = _at(48, 32, _u_rock)
    sim = _sim([u], [(60.0, 32.0, math.pi)], (60.0, 32.0), vel=Vec2(0.0, 0.5))
    known = int(sim.tunnels.memory["rock0"].known.sum())
    free = Point(52.0, 32.0)
    assert not _rock(sim).contains(free)
    sim.scenario.agents[0].vision = ConeVision(0.0, 0.1)  # look away
    for _ in range(60):
        sim.step(1 / 30, sync_plans=True)
    assert int(sim.tunnels.memory["rock0"].known.sum()) == known
    ghosts = unary_union([Polygon([(v.x, v.y) for v in r.vertices]) for r in sim.scenario.belief.ghost_obstacles(sim.now)])
    assert not ghosts.contains(translate(free, 0.0, 1.0))

    still = _sim([u], [(60.0, 32.0, math.pi)], (60.0, 32.0))
    for _ in range(30):
        still.step(1 / 30, sync_plans=True)
    gen = still.scenario.belief.generation
    for _ in range(30):
        still.step(1 / 30, sync_plans=True)
    assert still.scenario.belief.generation == gen


def test_the_fleet_remembers_a_tunnel_that_fell_in_until_it_looks_again():
    (u,), goal = _at(48, 32, _u_rock)
    sim = _sim([u], [(60.0, 32.0, math.pi)], (60.0, 32.0))
    ship = sim.scenario.agents[0]
    assert not _rock(sim).contains(Point(50.0, 32.0))
    ship.heading, ship.body.angle = 0.0, 0.0  # turn away, then the bay falls in
    filled = u.union(box(40.0, 28.0, 54.0, 36.0).intersection(u.convex_hull))
    sim.scenario.world.obstacles[0] = PolygonObstacle("rock0", filled)
    sim.scenario.world.invalidate()
    sim.now += 1.0
    sim.reveal()
    assert not _rock(sim).contains(Point(50.0, 32.0))  # nobody saw it happen
    ship.heading, ship.body.angle = math.pi, math.pi
    sim.now += 1.0
    sim.reveal()
    sim.now += 1.0
    sim.reveal()
    # the new wall at x = 54 is seen; what lies behind it is remembered as it was
    assert _rock(sim).buffer(0.05).contains(Point(53.5, 32.0))
    # and it opens again
    sim.reshape_rock("rock0", u)
    sim.now += 1.0
    sim.reveal()
    sim.now += 1.0
    sim.reveal()
    assert not _rock(sim).contains(Point(53.5, 32.0))


def test_a_removed_body_is_forgotten_whole():
    parts, _ = _at(48, 32, _tunnelled_giant)
    sim = _sim(parts, [(33.0, 27.0, 0.0)], (33.0, 27.0))
    assert {body_of(i) for i in sim.scenario.belief.obstacles} == {"rock"}
    sim.scenario.world.obstacles = []
    sim.scenario.world.invalidate()
    for a in sim.scenario.agents:
        a.vision = ConeVision(40.0, math.radians(40.0))
    sim.now += 1.0
    sim.reveal()
    assert not sim.scenario.belief.obstacles and not sim.tunnels.memory


def test_unseen_part_off_spots_whole_rocks_as_before():
    (u,), goal = _at(48, 32, _u_rock)
    sim = _sim([u], [(36.0, 32.0, 0.0)], goal, tunnel_fog=False)
    assert _rock(sim).symmetric_difference(u).area < 1e-6
    assert not sim.tunnels.memory


def test_a_ring_shaped_free_area_is_kept_as_parts_without_holes():
    parts = [box(0, 0, 9, 9)]
    from swarmpathfinding.core.tunnels import Body, BodyShape

    shape = BodyShape([np.asarray(p.exterior.coords)[:-1] - 4.5 for p in parts])
    mem = Memory.fresh(Body("b", shape, np.zeros(2), Vec2(0, 0), [0]), 0.0)
    hole = box(-1, -1, 1, 1)
    c = tuple(shape.cell_of(np.array([0.1, 0.1])))
    mem.known[c], mem.free[c] = True, hole
    out = unary_union([Polygon(p) for p in mem.believed(None)])
    assert not out.buffer(-0.02).contains(Point(0.5, 0.5))
    assert abs(out.area - (81 - 4)) < 0.1


def test_regions_label_connected_open_space():
    rng = np.random.default_rng(3)
    blocked = rng.random((40, 60)) < 0.4
    b = BeliefMap.unknown_grid(60, 40)
    lab = regions(b, PlanGrid(blocked, 1.0))
    seen = np.zeros_like(lab)
    names = {}
    for y, x in np.argwhere(~blocked):
        if seen[y, x]:
            continue
        stack, seen[y, x] = [(y, x)], 1
        while stack:
            v, u = stack.pop()
            assert names.setdefault((y, x), lab[v, u]) == lab[v, u] != 0
            for a, c in ((v + 1, u), (v - 1, u), (v, u + 1), (v, u - 1)):
                if 0 <= a < 40 and 0 <= c < 60 and not blocked[a, c] and not seen[a, c]:
                    seen[a, c] = 1
                    stack.append((a, c))
    assert len(set(names.values())) == len(names) and (lab[blocked] == 0).all()


def test_exact_vision_reveals_tunnels_too():
    (cave,), goal = _at(48, 32, _cave_rock)
    sim = _sim([cave], [(63.0, 38.8, math.pi)], goal, vision_check="exact")
    believed = _rock(sim)
    assert not believed.contains(Point(57.0, 38.8)) and believed.contains(Point(*goal))
    assert plan_grid(sim.scenario.belief, 0.35).blocked.any()


def test_lab_draws_the_unseen_inside():
    from swarmpathfinding.viz.live import LiveApp
    from swarmpathfinding.viz.settings import PRESETS

    app = LiveApp(PRESETS["caves"])
    app.panel.get("show_search").value = True
    app.paused = False
    for _ in range(60):
        app.step(1 / 30)
    app.draw()
    assert app.sim.tunnels.memory

"""Ships that get nowhere: wobbling in a bend or circling in front of a pass
does not reset the clocks, creeping frees them, and a queue filling a dead-end
tunnel counts as arrived."""

import numpy as np

from swarmpathfinding.bench.planner_matrix import config
from swarmpathfinding.core.belief import is_jam
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.core.results import PathResult
from swarmpathfinding.sim import simulation as simmod
from swarmpathfinding.sim.simulation import SimConfig, Simulation


def _sim(**kw):
    cfg = SimConfig(world_kind="continuous", map_kind="polygons", n_agents=4, fow=False, seed=3,
                    chassis="omni", avoidance="rollout", **kw)
    sim = Simulation(cfg)
    sim.step(1 / 30)
    return sim


def _jams(sim):
    return [r for j, r in sim.scenario.belief.obstacles.items() if is_jam(j)]


def test_wobbling_keeps_the_clock_running_and_leaving_resets_it():
    sim = _sim()
    a = sim.scenario.agents[0]
    a.pos = Vec2(20.0, 20.0)
    sim.anchor.clear()
    sim._watch_nowhere(a, True)
    sim.now += 5.0
    a.pos = Vec2(20.0 + 0.9 * simmod.CREEP_R, 20.0)
    sim._watch_nowhere(a, True)
    assert abs(sim._nowhere_s(sim.anchor, a.id) - 5.0) < 1e-9
    a.pos = Vec2(20.0 + 1.1 * simmod.CREEP_R, 20.0)
    sim._watch_nowhere(a, True)
    assert sim._nowhere_s(sim.anchor, a.id) == 0.0
    sim._watch_nowhere(a, False)  # arrived or waiting: not a ship that gets nowhere
    assert a.id not in sim.anchor


def test_a_creeping_ship_that_stays_put_marks_the_spot_ahead():
    sim = _sim()
    a = sim.scenario.agents[0]
    a.pos = Vec2(5.0, 5.0)
    for o in sim.scenario.agents[1:]:
        o.pos = Vec2(40.0, 40.0)
    sim.mill.clear()
    sim.wish[a.id] = (0.0, 2.0)
    sim.still_s[a.id] = 0.0  # wobbling: never "held still"
    sim.anchor = {a.id: (a.pos, sim.now - simmod.JAM_CREEP_S - 0.1)}
    sim.next_jam_check = 0.0
    sim._find_jams()
    (rec,) = _jams(sim)
    assert rec.position.dist(Vec2(5.0, 5.0 + simmod.JAM_AHEAD)) < 1e-9
    assert a.id not in sim.anchor and a.id in sim.dirty


def test_a_circling_ship_marks_its_next_route_point():
    for unstick in (True, False):
        sim = _sim(unstick=unstick)
        a = sim.scenario.agents[0]
        a.pos = Vec2(5.0, 5.0)
        sim.anchor.clear()
        sim.waypoints[a.id] = [Vec2(7.0, 5.0), Vec2(12.0, 5.0)]
        sim.mill = {a.id: (a.pos, sim.now - simmod.MILL_S - 0.1)}
        sim.next_jam_check = 0.0
        sim._find_jams()
        assert [r.position for r in _jams(sim)] == ([Vec2(7.0, 5.0)] if unstick else [])


def test_the_stalled_tail_of_a_queue_behind_parked_ships_has_arrived():
    sim = _sim()
    a, *parked = sim.scenario.agents
    goal = Vec2(30.0, 5.0)
    done = PathResult(success=True, path=[goal, goal])
    for k, o in enumerate(parked):
        o.goal = goal
        o.pos = Vec2(30.0 - 0.7 * k, 5.0)
        sim.waypoints[o.id], sim.results[o.id] = [], done
    a.goal, a.pos = goal, Vec2(parked[-1].pos.x - 0.7, 5.0)
    # the route left (5.5) is longer than QUEUE_REACH: a bend in the tunnel
    route = [Vec2(a.pos.x, 7.0), goal]
    assert simmod._route_left(a.pos, route, 99.0) > simmod.QUEUE_REACH
    sim.results[a.id], sim.waypoints[a.id] = done, list(route)
    sim.routes.pop(a.id, None)
    sim._sight_due[a.id] = sim.now + 9.0
    sim.anchor = {a.id: (a.pos, sim.now)}
    sim._move_agents(1 / 30)
    assert not sim.arrived(a)  # still on its way
    sim.anchor = {a.id: (a.pos, sim.now - simmod.CREEP_S - 0.1)}
    sim._move_agents(1 / 30)
    assert sim.arrived(a)


def test_two_ships_stuck_for_good_at_a_bend_get_home():
    """Asteroids, seed 2: ships 7 and 12 wobbled at the corner of a gap almost
    twice their width until the run ended (200 s), marking a single jam."""
    sim = Simulation(config("asteroids", 0.12, 1, False, 2, "weighted_a_star"))
    assert sim.run(max_time=60.0)
    assert np.isfinite(max(sim.stats.arrived_at.values()))


def test_a_ship_can_fly_right_along_the_map_edge():
    """The edge walls lie outside the map: nothing invisible keeps a ship away
    from room the planner counts as open."""
    import pymunk

    from swarmpathfinding.physics.bodies import make_space_for_world
    from swarmpathfinding.worlds.continuous import ContinuousWorld

    space, _ = make_space_for_world(ContinuousWorld(width=20.0, height=10.0, obstacles=[]))
    for p in ((10.0, 0.36), (10.0, 9.64), (0.36, 5.0), (19.64, 5.0)):
        assert space.point_query(p, 0.35, pymunk.ShapeFilter()) == []
    for p in ((10.0, 0.3), (10.0, 9.7), (0.3, 5.0), (19.7, 5.0)):
        assert space.point_query(p, 0.35, pymunk.ShapeFilter())


def test_a_pass_that_jams_again_stays_closed_longer():
    sim = _sim()
    a, b, *rest = sim.scenario.agents
    lives = []
    for _ in range(3):
        a.pos, b.pos = Vec2(20.0, 20.0), Vec2(21.6, 20.0)
        for o in rest:
            o.pos = Vec2(40.0, 40.0)
        sim.wish[a.id], sim.wish[b.id] = (1.0, 0.0), (-1.0, 0.0)
        sim.anchor, sim.mill = {}, {}
        for s in (a, b):
            sim.still_s[s.id] = simmod.JAM_STILL_S + 0.1
        sim.next_jam_check = 0.0
        sim._find_jams()
        (until,) = sim.jams.values()
        lives.append(round(until - sim.now, 6))
        sim.now = until + 0.01
        for s in (a, b):
            sim.still_s[s.id] = 0.0
        sim.next_jam_check = 0.0
        sim._find_jams()
        assert _jams(sim) == []
    assert lives == [5.0, 20.0, 40.0]


def test_a_car_held_still_mid_turn_leaves_reverse_gear():
    from swarmpathfinding.physics.chassis import CarChassis

    car = CarChassis()
    state = {"gear": -1, "rev_t": 0.0}
    for _ in range(int(30 * car.params.rev_max_s) - 2):
        car._plan(0.0, 0.0, 0.0, (0.0, 0.0), 1 / 30, state)
    assert state["gear"] == -1
    for _ in range(4):
        car._plan(0.0, 0.0, 0.0, (0.0, 0.0), 1 / 30, state)
    assert state["gear"] == 1

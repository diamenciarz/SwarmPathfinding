"""Jams: ships held still head-on (or a lone ship stuck where its plan sees an
open way) get a short-lived round rock in the fleet's memory, so planners route
round it. Plus the map-edge fixes found while testing them."""

import numpy as np

from swarmpathfinding.core.belief import is_jam
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.core.plan_grid import plan_grid
from swarmpathfinding.sim import simulation as simmod
from swarmpathfinding.sim.simulation import SimConfig, Simulation


def _sim(**kw):
    cfg = SimConfig(world_kind="continuous", map_kind="polygons", n_agents=4, fow=False, seed=3, **kw)
    sim = Simulation(cfg)
    sim.step(1 / 30)
    return sim


def _jams(sim):
    return [j for j in sim.scenario.belief.obstacles if is_jam(j)]


def _head_on(sim):
    a, b = sim.scenario.agents[:2]
    a.pos, b.pos = Vec2(20.0, 20.0), Vec2(21.6, 20.0)
    sim.wish[a.id], sim.wish[b.id] = (1.0, 0.0), (-1.0, 0.0)
    for s in (a, b):
        sim.still_s[s.id] = simmod.JAM_STILL_S + 0.1
    sim.next_jam_check = 0.0
    return a, b


def test_head_on_pair_is_marked_and_the_mark_expires():
    sim = _sim()
    a, b = _head_on(sim)
    sim._find_jams()
    jams = _jams(sim)
    assert len(jams) == 1 and sim.stats.jams == 1
    rec = sim.scenario.belief.obstacles[jams[0]]
    assert rec.position.dist(Vec2(20.8, 20.0)) < 1e-9
    assert sim.still_s[a.id] == 0.0 and a.id in sim.dirty
    sim.now += simmod.JAM_S + 0.01
    sim._find_jams()
    assert _jams(sim) == []


def test_ships_going_the_same_way_are_a_queue_not_a_jam():
    sim = _sim()
    a, b = _head_on(sim)
    sim.wish[b.id] = (1.0, 0.0)
    sim._find_jams()
    assert _jams(sim) == []


def test_jams_off_marks_nothing():
    sim = _sim(jams=False)
    _head_on(sim)
    for _ in range(3):
        sim.step(1 / 30)
    assert _jams(sim) == []


def test_lone_stuck_ship_marks_the_spot_ahead():
    sim = _sim()
    a = sim.scenario.agents[0]
    a.pos = Vec2(5.0, 5.0)
    for o in sim.scenario.agents[1:]:
        o.pos = Vec2(40.0, 40.0)
    sim.wish[a.id] = (0.0, 2.0)
    sim.still_s[a.id] = simmod.JAM_ALONE_S + 0.1
    sim.next_jam_check = 0.0
    sim._find_jams()
    (jid,) = _jams(sim)
    assert sim.scenario.belief.obstacles[jid].position.dist(Vec2(5.0, 5.0 + simmod.JAM_AHEAD)) < 1e-9


def test_lift_jams_forgets_them_and_keeps_the_spot_free_for_a_while():
    sim = _sim()
    _head_on(sim)
    sim._find_jams()
    sim._lift_jams()
    assert _jams(sim) == [] and len(sim.no_jam) == 1
    a, b = _head_on(sim)
    sim._find_jams()
    assert _jams(sim) == []  # same spot: not marked again yet


def test_plan_grid_blocks_the_map_border():
    sim = _sim()
    g = plan_grid(sim.scenario.belief, 0.35)
    blocked = np.asarray(g.blocked)
    assert blocked[0, :].all() and blocked[-1, :].all() and blocked[:, 0].all() and blocked[:, -1].all()

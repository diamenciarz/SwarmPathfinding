"""Rock-aware avoidance modes for ships (sim/avoid.py)."""

import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pytest

from swarmpathfinding.core.belief import BeliefMap, ObstacleRecord
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.physics.chassis import make_chassis
from swarmpathfinding.sim import avoid as av
from swarmpathfinding.sim.simulation import SimConfig, Simulation


def _square(cx, cy, h=1.0):
    return [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]


def _rocks(*rocks):
    """Rocks object from (vertices, velocity) pairs."""
    belief = BeliefMap(kind="continuous", width=40, height=40, occupancy=np.zeros((1, 1), np.int8), seen_time=np.zeros((1, 1)))
    for k, (verts, vel) in enumerate(rocks):
        vs = tuple(Vec2(x, y) for x, y in verts)
        cx = sum(v.x for v in vs) / len(vs)
        cy = sum(v.y for v in vs) / len(vs)
        belief.obstacles[f"r{k}"] = ObstacleRecord(f"r{k}", vs, Vec2(cx, cy), Vec2(*vel), 0.0)
    return av.Rocks.from_belief(belief, 0.0)


def _allowed(line, v):
    # allowed side is the left of the direction
    return line.dx * (v[1] - line.py) - line.dy * (v[0] - line.px) >= -1e-9


def test_hull_and_inflate():
    pts = [(0, 0), (2, 0), (1, 1), (2, 2), (0, 2), (1, 0.5)]
    h = av._hull(pts)
    assert sorted(h) == [(0, 0), (0, 2), (2, 0), (2, 2)]
    big = av.inflate(np.array(av._hull(_square(0, 0))), 0.5)
    assert np.allclose(np.abs(big).max(0), 1.5)  # every edge moved out by exactly 0.5


def test_vo_polygon_contains_head_on_velocity_only():
    rel = av._hull(_square(5.0, 0.0))  # rock 5 ahead (already grown)
    vo = av.vo_polygon(rel, 2.0, 6.0)
    assert av._closest(vo, 4.0, 0.0)[2]  # 4 u/s straight at it: hits within 2 s
    assert not av._closest(vo, 1.0, 0.0)[2]  # too slow to reach it within 2 s
    assert not av._closest(vo, 0.0, 4.0)[2]  # sideways misses


def test_avo_is_wider_than_vo_near_the_rock():
    rel = av._hull(_square(3.0, 0.0, 0.8))
    w = (4.0, 0.0)  # currently heading straight at it
    vo = av.vo_polygon(rel, 1.5, 6.0)
    avo = av.avo_polygon(rel, w, 1.5, 0.25)
    # sweeping velocity just past the VO corner: the VO allows it, but a ship
    # that still has to turn from (4, 0) would clip the rock
    probe = (3.0, 1.4)
    assert not av._closest(vo, *probe)[2]
    assert av._closest(avo, *probe)[2]


def test_rock_line_forbids_running_into_a_rock_and_allows_passing():
    rocks = _rocks((_square(4.0, 0.0), (0.0, 0.0)))
    chassis = make_chassis("omni")
    pos = np.array([[0.0, 0.0]])
    vel = np.array([[5.0, 0.0]])
    pref = np.array([[6.0, 0.0]])  # wants to go straight through
    out, dbg = av.lp_step("orca_rocks", pos, vel, pref, np.array([True]), np.zeros(1), 0.35, chassis, rocks, 1 / 30, debug_agent=0)
    assert dbg is not None and dbg.n_walls == 1 and len(dbg.rocks) == 1
    v = out[0]
    assert v[0] < 4.0 or abs(v[1]) > 1.0  # slows down or veers off
    # ORCA picks one side to pass on: one of the two sideways escapes is allowed
    assert _allowed(dbg.lines[0], (0.0, 5.0)) or _allowed(dbg.lines[0], (0.0, -5.0))
    assert not _allowed(dbg.lines[0], (5.0, 0.0))  # straight on is not


def test_moving_rock_is_avoided_in_its_own_frame():
    # rock crossing the ship's path from the side
    rocks = _rocks((_square(4.0, -4.0), (0.0, 4.0)))
    chassis = make_chassis("omni")
    out, dbg = av.lp_step("orca_rocks", np.zeros((1, 2)), np.array([[4.0, 0.0]]), np.array([[4.0, 0.0]]),
                          np.array([True]), np.zeros(1), 0.35, chassis, rocks, 1 / 30, debug_agent=0)
    assert dbg.n_walls == 1
    assert not np.allclose(out[0], (4.0, 0.0), atol=0.05)


def test_ship_inside_margin_escapes():
    rocks = _rocks((_square(1.0, 0.0), (0.0, 0.0)))  # ship at the origin, touching the rock's margin
    out, _ = av.lp_step("orca_rocks", np.array([[-0.2, 0.0]]), np.zeros((1, 2)), np.array([[3.0, 0.0]]),
                        np.array([True]), np.zeros(1), 0.35, make_chassis("omni"), rocks, 1 / 30)
    assert out[0, 0] < 0.0  # pushed back out, not into the rock


def test_nh_orca_car_only_offers_trackable_velocities():
    rocks = _rocks()
    car = make_chassis("car")
    out, dbg = av.lp_step("nh_orca", np.zeros((1, 2)), np.zeros((1, 2)), np.array([[0.0, 5.0]]),
                          np.array([True]), np.zeros(1), 0.35, car, rocks, 1 / 30, debug_agent=0)
    # heading is +x: going straight sideways at 5 u/s is not trackable
    assert dbg.n_walls == 8
    assert out[0, 1] < 4.0
    assert out[0, 0] > -0.6


def test_rollout_batch_matches_single_rollout():
    for kind in ("kinematic", "omni", "car"):
        c = make_chassis(kind)
        batch = c.rollout_batch(np.array([[1.0, 2.0]]), np.array([[2.0, 0.5]]), np.array([0.3]), np.array([0.1]),
                                np.array([[[3.0, -1.0]]]), 1.5, 0.1)
        single = c.rollout((1.0, 2.0), (2.0, 0.5), 0.3, {"steer": 0.1}, (3.0, -1.0), 1.5, 0.1)
        assert np.allclose(batch[0, 0], np.array(single), atol=1e-9)


def test_rollout_picks_a_clear_path_around_a_rock():
    rocks = _rocks((_square(6.0, 0.0, 1.0), (0.0, 0.0)))
    out, dbg = av.rollout_step(np.zeros((1, 2)), np.array([[4.0, 0.0]]), np.array([[5.0, 0.0]]), np.array([True]),
                               np.zeros(1), np.zeros(1), 0.35, make_chassis("omni"), rocks, debug_agent=0)
    assert dbg is not None and dbg.fan and dbg.hit[dbg.chosen] is False
    assert any(dbg.hit)  # straight on would have hit it
    assert abs(out[0, 1]) > 0.5


@pytest.mark.parametrize("mode,chassis", [("orca_rocks", "omni"), ("avo", "omni"), ("nh_orca", "car"), ("rollout", "car")])
def test_swarm_modes_cross_the_asteroid_field(mode, chassis):
    cfg = SimConfig(world_kind="continuous", map_kind="asteroids", n_agents=10, groups=2, seed=2,
                    planner="gap_graph", chassis=chassis, avoidance=mode, check_every_s=1.0, fow=True,
                    vision="cone", vision_radius=10.0)
    sim = Simulation(cfg)
    assert sim.run(max_time=90.0)
    assert sim.avoid_ms > 0.0


def test_rock_modes_on_grids_still_run():
    sim = Simulation(SimConfig(world_kind="grid", n_agents=4, avoidance="orca_rocks", seed=1))
    sim.run(max_time=3.0)
    assert sim.now > 0.0


def test_live_lab_draws_avoidance_views():
    from swarmpathfinding.viz.live import LiveApp
    from swarmpathfinding.viz.settings import parse_lab_args

    for mode in ("avo", "rollout"):
        settings = parse_lab_args(["--world", "continuous", "--map", "asteroids", "--agents", "6",
                                   "--chassis", "car", "--avoidance", mode])
        app = LiveApp(settings)
        assert app.sim.avoidance == mode
        app.paused = False
        for _ in range(10):
            app.step(1 / 30)
        app.draw()
        assert app.panel.get("show_orca").visible
        assert app.sim.orca_debug is not None
        assert math.isfinite(app.sim.avoid_ms)


def test_ship_metrics_reported():
    from swarmpathfinding.bench.experiment import METRICS, run_trial

    cfg = SimConfig(world_kind="continuous", map_kind="asteroids", n_agents=8, groups=2, seed=3,
                    planner="gap_graph", chassis="omni", avoidance="rollout", check_every_s=1.0, fow=True)
    m = run_trial(cfg, time_limit=20.0)
    for key, _, _ in METRICS:
        assert key in m, key
    assert m["frame_avoid_ms"] > 0.0 and m["frame_avoid_p95"] >= m["frame_avoid_ms"] * 0.5
    assert m["frame_plan_ms"] > 0.0
    assert 0.0 <= m["stuck_frac"] <= 1.0
    assert m["cache_hit"] == "" or 0.0 <= m["cache_hit"] <= 1.0
    assert m["replans_per_s"] > 0.0


def test_collision_events_count_onsets_not_frames():
    sim = Simulation(SimConfig(world_kind="continuous", map_kind="asteroids", n_agents=6, seed=2,
                               planner="direct", chassis="omni", avoidance="none"))
    sim.run(max_time=15.0)
    st = sim.stats
    # a touch that lasts many frames is one hit
    assert st.rock_hits <= st.rock_contact_s * 30 + 1e-9
    assert st.active_ship_s > 0.0


def test_ship_swarm_spec():
    from swarmpathfinding.bench.ship_swarm import AVOID, PLANNERS, spec_for, table

    spec = spec_for("car", 2, quick=True)
    assert not spec.problems()
    trials = spec.trials()
    assert len(trials) == 2 * len(PLANNERS) * len(AVOID["car"])
    assert all(t.config.chassis == "car" and t.config.map_kind == "asteroids" for t in trials)
    rows = [{"planner": "gap_graph+rollout", "scenario": 0, "skipped": 0, "success": 1, "makespan": 30.0, "cache_hit": 0.5}]
    assert "gap_graph+rollout" in table(rows)


def test_csv_header_has_every_metric():
    from swarmpathfinding.bench.runner import _EMPTY_METRICS

    cfg = SimConfig(world_kind="continuous", map_kind="asteroids", n_agents=3, seed=1, planner="direct", chassis="omni")
    from swarmpathfinding.bench.experiment import run_trial

    assert set(run_trial(cfg, time_limit=2.0)) <= set(_EMPTY_METRICS)


def test_rollout_angles_scale_with_dirs():
    assert av.rollout_angles(9) == av.ROLLOUT_ANGLES
    five = av.rollout_angles(5)
    assert len(five) == 5 and five[0] == 0.0 and max(five) == pytest.approx(av.ROLLOUT_FAN)
    assert len(av.rollout_angles(4)) == 4  # even: adds "turn round"


def test_cost_knobs_reach_the_rollouts():
    cfg = SimConfig(world_kind="continuous", map_kind="asteroids", n_agents=6, seed=2, planner="direct",
                    chassis="omni", avoidance="rollout", rollout_dirs=5, rollout_s=0.8, avoid_hz=5.0)
    sim = Simulation(cfg)
    sim.run(max_time=2.0)
    dbg = sim.orca_debug
    assert dbg is not None and len(dbg.fan) == 2 * 5 + 2
    assert len(dbg.fan[0]) == 1 + 8  # start + 0.8 s / 0.1 s


def test_car_three_point_turn_backs_up():
    import pymunk

    from swarmpathfinding.physics.chassis import CarChassis, ChassisParams

    for allow in (True, False):
        space = pymunk.Space()
        body = pymunk.Body(1.0, pymunk.moment_for_circle(1.0, 0, 0.35))
        space.add(body, pymunk.Circle(body, 0.35))
        car = CarChassis(ChassisParams(allow_reverse=allow))
        state: dict = {}
        xs = []
        for _ in range(20):
            car.control(body, body.angle, state, (-3.0, 0.3), 1 / 30)  # wish straight behind
            space.step(1 / 30)
            xs.append(body.position.x)
        if allow:
            assert state.get("gear") == -1 and xs[-1] < -0.05  # backing towards the wish
        else:
            assert xs[-1] > -0.05


def test_car_rollouts_offer_reverse():
    rocks = _rocks((_square(2.2, 0.0, 1.2), (0.0, 0.0)))  # wall right in front of the nose
    out, dbg = av.rollout_step(np.zeros((1, 2)), np.zeros((1, 2)), np.array([[4.0, 0.0]]), np.array([True]),
                               np.zeros(1), np.zeros(1), 0.35, make_chassis("car"), rocks, debug_agent=0,
                               gears=np.ones(1), rev_ts=np.zeros(1))
    assert len(dbg.fan) == 2 * 9 + 2 + 3


def test_goal_fields_are_reused():
    cfg = SimConfig(world_kind="continuous", map_kind="asteroids", n_agents=12, groups=2, seed=2,
                    planner="gap_graph", chassis="omni", avoidance="orca", check_every_s=1.0, fow=True)
    sim = Simulation(cfg)
    sim.run(max_time=15.0)
    pl = sim.planner
    # ships next to a ship that just planned take its route without planning (shared_plans)
    reused = pl.table_hits + sim.stats.shared_plans
    assert reused / max(1, pl.table_hits + pl.table_misses + sim.stats.shared_plans) > 0.3


@pytest.mark.parametrize("planner", ["gap_graph", "weighted_a_star"])
def test_group_order_shares_routes(planner):
    """A player sends a clump of ships to one goal: ships next to one that just
    planned take its route instead of searching again; ordinary replans don't."""
    cfg = SimConfig(world_kind="continuous", map_kind="asteroids", starts="clump", density=0.12, n_agents=30,
                    groups=1, seed=1, planner=planner, chassis="omni", avoidance="rollout", fow=False)
    sim = Simulation(cfg)
    while sim.now < 1.0:
        sim.step(1 / 30, sync_plans=True)
    assert sim.stats.shared_plans == 0  # start-up plans are not an order
    w, h = sim.scenario.world.width, sim.scenario.world.height
    p0 = sim.stats.plans
    sim.order_goal(0, Vec2(w * 0.5, h * 0.5))
    sim._plan_dirty(budget_ms=None)
    assert sim.stats.shared_plans >= 10
    assert sim.stats.plans - p0 + sim.stats.shared_plans <= 30
    assert all(sim.results[a.id].success for a in sim.scenario.agents)
    assert not sim.ordered

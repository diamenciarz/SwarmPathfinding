"""Ship physics: omni (thrust, drifts) and car (steers, grips) chassis."""

import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pymunk
import pytest

from swarmpathfinding.physics.chassis import CHASSIS, CarChassis, ChassisParams, OmniChassis, make_chassis
from swarmpathfinding.sim.simulation import SimConfig, Simulation

DT = 1 / 30


def _body(space, angle=0.0):
    body = pymunk.Body(1.0, pymunk.moment_for_circle(1.0, 0, 0.35))
    body.angle = angle
    space.add(body, pymunk.Circle(body, 0.35))
    return body


def _drive(chassis, wanted, seconds, angle=0.0):
    space = pymunk.Space()
    body = _body(space, angle)
    state: dict = {}
    for _ in range(int(seconds / DT)):
        chassis.control(body, body.angle, state, wanted, DT)
        space.step(DT)
    return body


def test_make_chassis_kinds():
    assert {make_chassis(k).name for k in CHASSIS} == set(CHASSIS)
    assert make_chassis("nonsense").name == "kinematic"


def test_omni_acceleration_is_limited():
    p = ChassisParams(max_accel=3.0)
    body = _drive(OmniChassis(p), (6.0, 0.0), 0.5)
    # 0.5 s at 3 u/s^2 can reach at most 1.5 u/s
    assert body.velocity.x == pytest.approx(1.5, abs=0.15)
    body = _drive(OmniChassis(p), (6.0, 0.0), 4.0)
    assert body.velocity.x == pytest.approx(6.0, abs=0.05)


def test_omni_keeps_drifting_without_thrust_change():
    space = pymunk.Space()
    body = _body(space)
    body.velocity = (4.0, 0.0)
    chassis = OmniChassis()
    # asking to go up: the sideways speed bleeds off only as fast as thrust allows
    chassis.control(body, 0.0, {}, (0.0, 4.0), DT)
    space.step(DT)
    assert body.velocity.x > 3.5


def test_car_cannot_move_sideways_and_turns_on_a_circle():
    chassis = CarChassis()
    # wants to go straight "up" while facing right: it has to drive a curve
    body = _drive(chassis, (0.0, 4.0), 0.5, angle=0.0)
    assert body.position.x > 0.3  # it moved forwards first
    body = _drive(chassis, (0.0, 4.0), 4.0, angle=0.0)
    assert math.cos(body.angle - math.pi / 2) > 0.95  # ends up facing up
    assert body.velocity.y > 3.0


def test_car_turn_radius_and_braking():
    p = ChassisParams()
    assert p.turn_radius() == pytest.approx(p.wheelbase / math.tan(p.max_steer))
    car, omni = CarChassis(p), OmniChassis(p)
    assert car.braking_distance(6.0) < omni.braking_distance(6.0)  # brakes are stronger than the engine
    assert omni.approach_speed(0.0) == 0.0
    assert omni.approach_speed(100.0) == p.max_speed


def test_rollouts_follow_the_model():
    car = CarChassis()
    pts = car.rollout((0.0, 0.0), (4.0, 0.0), 0.0, {}, (0.0, 4.0), 1.0, 0.1)
    assert len(pts) == 10
    assert pts[-1][1] > 0.5 and pts[-1][0] > 0.5  # curves up, not a sideways jump
    omni = OmniChassis()
    pts = omni.rollout((0.0, 0.0), (4.0, 0.0), 0.0, {}, (0.0, 4.0), 1.0, 0.1)
    assert pts[-1][0] > 1.0  # still drifting right


@pytest.mark.parametrize("chassis", ["omni", "car"])
@pytest.mark.parametrize("avoidance", ["none", "orca"])
def test_ships_reach_the_goal(chassis, avoidance):
    cfg = SimConfig(
        world_kind="continuous", map_kind="sparse", n_agents=6, seed=3, fow=True,
        planner="visibility_graph", chassis=chassis, avoidance=avoidance,
    )
    sim = Simulation(cfg)
    assert sim.run(max_time=60.0)
    assert sim.chassis.name == chassis
    assert sim.chassis_debug  # the view has something to draw


def test_grid_worlds_ignore_the_chassis():
    sim = Simulation(SimConfig(world_kind="grid", n_agents=2, chassis="car"))
    assert sim.chassis.name == "kinematic"


def test_live_lab_draws_chassis_view():
    from swarmpathfinding.viz.live import LiveApp
    from swarmpathfinding.viz.settings import LabSettings, parse_lab_args

    settings = parse_lab_args(["--world", "continuous", "--map", "sparse", "--chassis", "car", "--agents", "5"])
    assert settings.chassis == "car"
    app = LiveApp(settings)
    assert app.sim.chassis.name == "car"
    app.panel.get("chassis_all").value = True
    app.paused = False
    for _ in range(20):
        app.step(1 / 30)
    app.draw()
    assert app.panel.get("show_chassis").visible
    app2 = LiveApp(LabSettings(world_kind="continuous", map_kind="sparse", chassis="omni", n_agents=3))
    app2.paused = False
    app2.step(1 / 30)
    app2.draw()

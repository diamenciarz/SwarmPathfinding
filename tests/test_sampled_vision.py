"""The sampled rock-sighting check (SimConfig.vision_check="sampled")."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
from shapely.geometry import Polygon, box

from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.physics.bodies import Agent
from swarmpathfinding.sim import visibility as vis
from swarmpathfinding.sim.simulation import SimConfig, Simulation
from swarmpathfinding.vision.shapes import CircleVision, ConeVision

SHIPS = SimConfig(
    world_kind="polygon", map_kind="asteroids", chassis="omni", n_agents=40, groups=2, seed=2,
    fow=True, los=True, vision="cone", vision_radius=10.0, avoidance="rollout", moving_frac=0.5,
    planner="gap_graph", check_every_s=0.5, vision_check="sampled",
)


def _eye(x, y, vision, heading=0.0):
    return Agent(id=0, pos=Vec2(x, y), vision=vision, heading=heading)


def test_rock_behind_a_rock_is_hidden_and_the_front_one_seen():
    rocks = [box(6, 4, 8, 6), box(12, 4.5, 13, 5.5), Polygon([(5, 9), (7, 9), (6, 11)])]  # CCW and CW-agnostic
    seen, _ = vis.sampled_in_view([_eye(2, 5, CircleVision(14.0))], vis.RockOutlines(rocks))
    assert seen.tolist() == [True, False, True]
    cone, _ = vis.sampled_in_view([_eye(2, 5, ConeVision(14.0, np.radians(20)))], vis.RockOutlines(rocks))
    assert cone.tolist() == [True, False, False]  # the triangle is outside the cone


def test_clockwise_rings_and_pressed_eyes():
    cw = Polygon([(6, 4), (6, 6), (8, 6), (8, 4)])
    assert not cw.exterior.is_ccw
    seen, pts = vis.sampled_in_view([_eye(2, 5, CircleVision(14.0))], vis.RockOutlines([cw]), [(10, 5), (3, 5)])
    assert seen.tolist() == [True] and pts.tolist() == [False, True]
    touching, _ = vis.sampled_in_view([_eye(5.9999999, 5, CircleVision(5.0))], vis.RockOutlines([cw, box(9, 4, 10, 6)]))
    assert touching.tolist() == [True, True]  # the rock it touches sees it and hides nothing


def test_sampled_matches_exact_closely_and_never_sees_hidden_rocks():
    sim = Simulation(SHIPS)
    rng = np.random.default_rng(0)
    total = missed = 0
    for step in range(150):
        sim.step(1 / 30, sync_plans=True)
        if step % 5:
            continue
        agents = sim.scenario.agents
        rocks = [o.polygon for o in sim.scenario.world.obstacles]
        exact = vis.VisionView(vis.vision_pieces(agents, rocks))
        pts = np.c_[rng.uniform(0, 96, 200), rng.uniform(0, 64, 200)]
        seen, in_view = vis.sampled_in_view(agents, vis.RockOutlines(rocks), pts)
        truth = exact.near(rocks, 0.05)
        assert not (seen & ~truth).any(), step  # nothing hidden is reported
        total += int(truth.sum())
        missed += int((truth & ~seen).sum())
        assert (in_view == exact.contains_xy(pts[:, 0], pts[:, 1])).mean() > 0.99
    assert total > 100 and missed / total < 0.05


def test_headless_sampled_run_never_clips_vision_shapes(monkeypatch):
    calls = []
    real = vis.clip_by_shadows
    monkeypatch.setattr(vis, "clip_by_shadows", lambda *a: calls.append(1) or real(*a))
    sim = Simulation(SHIPS.with_(n_agents=12))
    for _ in range(30):
        sim.step(1 / 30)
    assert not calls and sim.scenario.belief.obstacles  # rocks were seen without clipping
    assert sim.union is not None and calls  # drawing still gets the exact picture

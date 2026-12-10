"""The asteroid-field scenario: drifting rocks, ship groups, order churn, quiet belief."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from swarmpathfinding.bench.experiment import ExperimentSpec
from swarmpathfinding.core.belief import DRIFT_BUMP, BeliefMap, ObstacleRecord
from swarmpathfinding.core.capabilities import scenario_traits
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.generators.polygon_maps import asteroid_field
from swarmpathfinding.generators.scenarios import ASTEROID_SIZE, make_scenario
from swarmpathfinding.sim.simulation import SimConfig, Simulation


def test_asteroid_field_is_sparse_with_gaps_and_drifters():
    world = asteroid_field(96, 64, occupancy=0.08, moving_frac=0.5, max_speed=2.0, rng=np.random.default_rng(4))
    assert 0.06 <= world.occupancy_fraction() <= 0.12
    assert len(world.obstacles) > 20
    movers = [o for o in world.obstacles if o.velocity.length_sq() > 0]
    assert 0.2 * len(world.obstacles) < len(movers) < 0.8 * len(world.obstacles)
    assert all(0.6 - 1e-9 <= o.velocity.length() <= 2.0 + 1e-9 for o in movers)
    obs = world.obstacles
    for i in range(len(obs)):
        for j in range(i + 1, len(obs)):
            assert obs[i].polygon.distance(obs[j].polygon) >= 1.2 - 1e-6


def test_static_field_when_speed_is_zero():
    world = asteroid_field(96, 64, max_speed=0.0, rng=np.random.default_rng(1))
    assert all(o.velocity.length_sq() == 0 for o in world.obstacles)
    traits = scenario_traits(SimConfig(world_kind="continuous", map_kind="asteroids", asteroid_speed=0.0))
    assert traits["changes"] == "static"
    traits = scenario_traits(SimConfig(world_kind="continuous", map_kind="asteroids", groups=3))
    assert traits["changes"] == "movers" and traits["goals"] == "opposite"


def test_groups_spawn_apart_and_share_goals_in_pairs():
    sc = make_scenario(world_kind="continuous", map_kind="asteroids", n_agents=40, groups=4, seed=3)
    assert (sc.world.width, sc.world.height) == ASTEROID_SIZE
    groups = {a.group for a in sc.agents}
    assert groups == {0, 1, 2, 3}
    goal = {g: next(a.goal for a in sc.agents if a.group == g) for g in groups}
    assert goal[0] == goal[1] and goal[2] == goal[3] and goal[0] != goal[2]
    assert all(a.goal == goal[a.group] for a in sc.agents)


def test_belief_ignores_predicted_drift_but_not_surprises():
    belief = BeliefMap.unknown_grid(10, 10)
    belief.kind = "continuous"
    square = (Vec2(-1, -1), Vec2(1, -1), Vec2(1, 1), Vec2(-1, 1))

    def rec(x, t, vx=1.0):
        return ObstacleRecord("a", tuple(v + Vec2(x, 5) for v in square), Vec2(x, 5), Vec2(vx, 0), t)

    assert belief.observe_obstacle(rec(2.0, 0.0))
    gen = belief.generation
    assert not belief.observe_obstacle(rec(2.5, 0.5))  # exactly where predicted
    assert not belief.observe_obstacle(rec(3.0, 1.0))
    assert belief.generation == gen
    assert belief.observe_obstacle(rec(2.0 + DRIFT_BUMP + 0.2, 1.7))  # drifted far: refresh planners
    assert belief.observe_obstacle(rec(5.0, 1.8))  # jumped off its track
    assert belief.observe_obstacle(rec(5.1, 1.9, vx=-1.0))  # bounced


def test_staggered_route_checks_cut_replanning():
    cfg = SimConfig(world_kind="continuous", map_kind="asteroids", n_agents=20, groups=2, seed=2,
                    planner="visibility_graph", fow=True, vision="cone", vision_radius=10.0)
    every_step = Simulation(cfg)
    staggered = Simulation(cfg.with_(check_every_s=1.0))
    for _ in range(150):
        every_step.step(1 / 30, sync_plans=True)
        staggered.step(1 / 30, sync_plans=True)
    assert staggered.stats.plans < every_step.stats.plans


def test_order_churn_moves_one_group_goal():
    cfg = SimConfig(world_kind="continuous", map_kind="asteroids", n_agents=12, groups=3, seed=5,
                    planner="straight_line", churn_s=1.0, check_every_s=0.5)
    sim = Simulation(cfg)
    before = {a.id: sim.goal_for(a) for a in sim.scenario.agents}
    for _ in range(35):
        sim.step(1 / 30, sync_plans=True)
    assert sim.stats.orders == 1
    changed = {a.group for a in sim.scenario.agents if sim.goal_for(a) != before[a.id]}
    assert len(changed) == 1
    again = Simulation(cfg)
    for _ in range(35):
        again.step(1 / 30, sync_plans=True)
    assert [again.goal_for(a) for a in again.scenario.agents] == [sim.goal_for(a) for a in sim.scenario.agents]


def test_benchmark_samples_the_new_ranges():
    spec = ExperimentSpec(worlds=["continuous"], poly_maps=["asteroids"], groups=(2, 4), churn_s=(5.0, 5.0),
                          chassis=["omni", "car"], check_every_s=1.0)
    cfgs = spec.scenarios()
    assert all(2 <= c.groups <= 4 and c.churn_s == 5.0 and c.check_every_s == 1.0 for c in cfgs)
    assert {c.chassis for c in cfgs} <= {"omni", "car"}


@pytest.mark.parametrize("n", [4])
def test_live_tab_selects_group_and_goal_click_orders_it(n):
    from swarmpathfinding.viz.live import LiveApp
    from swarmpathfinding.viz.settings import PRESETS

    app = LiveApp(PRESETS["asteroids"])
    sim = app.sim
    assert sim.group_ids() == [0, 1, 2, 3]
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB))
    assert sim.focus_group == 1
    assert next(a for a in sim.scenario.agents if a.id == sim.focus_id()).group == 1
    target = sim.scenario.world.sample_free(np.random.default_rng(0), radius=0.4, margin=2.0)
    sim.order_goal(sim.focus_group, target)
    assert all((sim.goal_for(a) == target) == (a.group == 1) for a in sim.scenario.agents)
    app.paused = False
    for _ in range(5):
        app.step(1 / 30)
    app.draw()

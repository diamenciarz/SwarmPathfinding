"""Hybrid planner: gap graph in open space, weighted A* through dense fields."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.core.registry import create_planner
from swarmpathfinding.planners import hybrid as hy
from swarmpathfinding.sim.simulation import SimConfig, Simulation


def test_peak_density_counts_rocks_near_the_line():
    centres = np.array([[10.0 + i * 0.5, 0.0] for i in range(8)])  # 8 rocks in a clump at x 10-13.5
    assert hy.peak_density(centres, Vec2(0, 0), Vec2(30, 0)) > hy.DENSE
    assert hy.peak_density(centres, Vec2(0, 20), Vec2(30, 20)) == 0.0  # line passes far from the clump
    assert hy.peak_density(np.zeros((0, 2)), Vec2(0, 0), Vec2(1, 1)) == 0.0


def test_registered():
    assert isinstance(create_planner("hybrid"), hy.HybridPlanner)


def test_picks_a_star_through_the_belt_and_gap_graph_in_open_space():
    cfg = SimConfig(world_kind="continuous", map_kind="belt", starts="clump", density=0.08, n_agents=20, seed=1,
                    planner="hybrid", chassis="omni", avoidance="rollout", fow=False, groups=1)
    sim = Simulation(cfg)
    pl = sim.planner
    w, h = sim.scenario.world.width, sim.scenario.world.height
    centres = hy.rock_centres(sim.scenario.belief, 0.0)
    # a line across the whole map crosses the belt somewhere; a short hop near a corner usually doesn't
    across = max(hy.peak_density(centres, Vec2(2, y), Vec2(w - 2, y)) for y in np.linspace(5, h - 5, 6))
    assert across > hy.DENSE
    for _ in range(60):
        sim.step(1 / 30, sync_plans=True)
    assert pl.picks["grid"] + pl.picks["gap"] >= 20
    for a in sim.scenario.agents:
        res = sim.results.get(a.id)
        if res is not None:
            pick, dens, _ = res.extra["hybrid"]
            assert (pick == "grid") == (dens > hy.DENSE)


def test_hybrid_ships_get_home_on_sparse_asteroids():
    cfg = SimConfig(world_kind="continuous", map_kind="asteroids", starts="clump", density=0.12, n_agents=12, seed=2,
                    planner="hybrid", chassis="omni", avoidance="rollout", fow=True, groups=2, tight_speed=1.0)
    sim = Simulation(cfg)
    sim.run(max_time=40.0)
    assert len(sim.stats.arrived_at) >= 11
    assert sim.planner.picks["gap"] > 0

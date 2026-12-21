"""Weighted A* fleet traffic (docs/08, "Traffic for weighted A*"): narrow
passages on the plan grid are found and booked like gap-graph gaps."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np

import swarmpathfinding.planners.best_first as bf
from swarmpathfinding.core.plan_grid import PlanGrid
from swarmpathfinding.sim.simulation import SimConfig, Simulation


def test_pinch_map_marks_a_narrow_gap_and_not_open_space():
    blocked = np.zeros((40, 60), dtype=bool)
    blocked[:, 28:32] = True  # a wall across the map
    blocked[18:21, 28:32] = False  # with a 3-cell (1.5 unit) gap in it
    keys, lanes = bf.pinch_map(PlanGrid(blocked=blocked, cell_size=0.5))
    keys = keys.reshape(blocked.shape)
    lanes = lanes.reshape(blocked.shape)
    assert (keys[18:21, 29:31] >= 0).all()
    assert lanes[19, 30] == 2  # 1.5 units: 1 + int(1.5 / 1.2)
    assert keys[5, 10] == -1 and keys[35, 50] == -1  # open space far from walls


def test_traffic_books_pinches_and_ships_still_arrive():
    bf.WeightedAStarPlanner.traffic = True
    try:
        cfg = SimConfig(world_kind="continuous", map_kind="belt", starts="clump", density=0.08, n_agents=16, seed=1,
                        vision="cone", vision_radius=10.0, fow=True, los=True, planner="weighted_a_star", w=1.0,
                        avoidance="rollout", chassis="omni", groups=2, asteroid_speed=1.0, moving_frac=0.0, check_every_s=1.0)
        sim = Simulation(cfg)
        booked = 0
        while sim.now < 60:
            sim.step(1 / 30, sync_plans=True)
            booked = max(booked, len(sim.scenario.belief.derived.get("cell_traffic", {})))
        assert booked > 0
        assert len(sim.stats.arrived_at) == 16  # every ship, not only the first few
    finally:
        bf.WeightedAStarPlanner.traffic = False

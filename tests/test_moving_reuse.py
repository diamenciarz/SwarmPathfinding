"""Drifting rocks and fog: work is reused instead of redone (PR #26)."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import shapely

from swarmpathfinding.core import plan_grid as pg
from swarmpathfinding.core.belief import BeliefMap, ObstacleRecord
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.sim import avoid as av
from swarmpathfinding.sim.simulation import SimConfig, Simulation
from swarmpathfinding.worlds.continuous import PolygonObstacle


def _belief():
    return BeliefMap(kind="continuous", width=40, height=30, occupancy=np.zeros((30, 40), np.int8), seen_time=np.zeros((30, 40)))


def _rock(rid, cx, cy, vel=(0.0, 0.0), t=0.0, h=1.5):
    vs = (Vec2(cx - h, cy - h), Vec2(cx + h, cy - h), Vec2(cx + h * 0.5, cy + h), Vec2(cx - h, cy + h * 0.7))
    return ObstacleRecord(rid, vs, Vec2(sum(v.x for v in vs) / 4, sum(v.y for v in vs) / 4), Vec2(*vel), t)


def _fresh_raster(belief, r=0.35, res=0.5):
    """The planning grid drawn from scratch, every rock."""
    return pg._continuous_grid(_belief_copy(belief), r, res).blocked


def _belief_copy(belief):
    b = _belief()
    b.obstacles = dict(belief.obstacles)
    return b


def test_plan_grid_redraws_only_changed_rocks_and_matches_a_fresh_one():
    b = _belief()
    for k in range(6):
        b.obstacles[f"r{k}"] = _rock(f"r{k}", 5 + 6 * k, 8 + (k % 2) * 10, vel=(0.5, 0.2) if k % 2 else (0, 0))
    first = pg._continuous_grid(b, 0.35, 0.5).blocked
    assert np.array_equal(first, _fresh_raster(b))
    stamps = b.derived[("plan_grid_stamps", 0.35, 0.5)][1]
    kept = {rid: s for rid, s in stamps.items()}
    # one rock drifts (re-sighted), one is forgotten, one is discovered
    b.obstacles["r1"] = _rock("r1", 12.4, 18.6, vel=(0.5, 0.2), t=1.0)
    del b.obstacles["r4"]
    b.obstacles["new"] = _rock("new", 20, 25)
    second = pg._continuous_grid(b, 0.35, 0.5).blocked
    assert np.array_equal(second, _fresh_raster(b))
    assert not np.array_equal(first, second)
    for rid in ("r0", "r2", "r3", "r5"):
        assert stamps[rid] is kept[rid]  # unchanged rocks were not drawn again
    assert stamps["r1"] is not kept["r1"] and "r4" not in stamps and "new" in stamps
    # a re-sighting that leaves the outline where it was is not a change either
    b.obstacles["r0"] = _rock("r0", 5, 8, t=2.0)
    pg._continuous_grid(b, 0.35, 0.5)
    assert stamps["r0"] is kept["r0"]


def test_avoidance_rocks_are_moved_not_rebuilt():
    b = _belief()
    b.obstacles["still"] = _rock("still", 10, 10)
    b.obstacles["drift"] = _rock("drift", 20, 15, vel=(1.0, -0.5), t=0.0)
    for now in (0.0, 0.7, 3.0):  # out of sight for 3 s: the ghost is grown by its age
        new = av.Rocks.from_belief(b, now, (40, 30))
        for j, rec in enumerate(b.obstacles.values(), start=4):
            pos = rec.ghost_position(now)
            d = pos - rec.position
            want = av.hull(np.array([(v.x + d.x, v.y + d.y) for v in rec.vertices]))
            if rec.uncertainty(now) > 1e-3:
                want = av.inflate(want, rec.uncertainty(now))
            assert np.allclose(new.polys[j], want)
            assert np.allclose(new.grown(j, 0.4), av.inflate(want, 0.4))
            nrm, off = new.planes([j], 0.4)
            g = av.inflate(want, 0.4)
            assert np.allclose(off[0, : len(g)], (g * nrm[0, : len(g)]).sum(1))
    assert len(b.derived["avoid_shapes"]) == 2  # one outline per rock, computed once


def test_drifting_obstacle_keeps_its_centroid_without_geos():
    poly = shapely.Polygon([(0, 0), (4, 0), (3, 2), (0, 3)])
    ob = PolygonObstacle("m", poly, Vec2(1.0, 0.5))
    for _ in range(50):
        ob = ob.translated(Vec2(0.1, 0.05))
    c = ob.polygon.centroid
    assert abs(ob.position.x - c.x) < 1e-9 and abs(ob.position.y - c.y) < 1e-9
    assert abs(ob.polygon.area - poly.area) < 1e-9


def test_parked_ships_do_not_replan_when_the_map_changes():
    cfg = SimConfig(world_kind="continuous", map_kind="asteroids", n_agents=12, groups=1, seed=2, planner="weighted_a_star",
                    chassis="omni", avoidance="orca", check_every_s=0.5, fow=True, moving_frac=0.5)
    sim = Simulation(cfg)
    while sim.now < 40.0 and len(sim.park_d) < 4:
        sim.step(1 / 30)
    parked = set(sim.park_d)
    assert len(parked) >= 4
    planned: list[int] = []
    orig = sim.planner.plan

    def plan(belief, starts, goal, budget=None):
        planned.append(budget.agent_id)
        return orig(belief, starts, goal, budget)

    sim.planner.plan = plan
    for _ in range(60):  # 2 s of drifting rocks: the map changes many times
        sim.scenario.belief.generation += 1
        sim.step(1 / 30)
    replanned = parked & set(planned)
    # before PR #26 every parked ship planned again on every map change
    assert len(replanned) <= len(parked) // 2, (replanned, parked)

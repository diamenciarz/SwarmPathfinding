"""The faster fog vision and believed-rock rebuild (PR 28) give exactly the
results the old code gave. `_legacy_fog.py` is a frozen copy of the old code."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import _legacy_fog as legacy
import numpy as np
import pytest
import shapely

from swarmpathfinding.sim import avoid as av
from swarmpathfinding.sim import visibility as vis
from swarmpathfinding.sim.simulation import SimConfig, Simulation

SHIPS = SimConfig(
    world_kind="polygon", map_kind="asteroids", chassis="omni", n_agents=30, groups=2, seed=2,
    fow=True, los=True, vision="cone", vision_radius=10.0, avoidance="rollout", moving_frac=0.5,
    planner="gap_graph", check_every_s=0.5, vision_check="exact",
)


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(a, b) and np.array_equal(np.signbit(a), np.signbit(b))


def _legacy_sim(cfg: SimConfig) -> Simulation:
    sim = Simulation(cfg)
    sim.reveal = legacy.reveal.__get__(sim)  # every look after the first one
    return sim


@pytest.fixture(params=["1", "4"], ids=["one-thread", "four-threads"])
def threads(request, monkeypatch):
    monkeypatch.setenv("SWARMPATHFINDING_VISION_THREADS", request.param)
    monkeypatch.setattr(vis, "MIN_PARALLEL", 4)  # thread even small batches
    return int(request.param)


@pytest.mark.parametrize(
    "cfg",
    [
        SHIPS,
        SHIPS.with_(chassis="car", seed=5, n_agents=24, vision="circle", vision_radius=8.0),
        SHIPS.with_(avoidance="orca_rocks", seed=7, moving_frac=1.0, asteroid_speed=2.0),
    ],
    ids=["omni-cone", "car-circle", "fast-rocks"],
)
def test_simulation_matches_old_code_step_for_step(cfg, threads, monkeypatch):
    new, old = Simulation(cfg), _legacy_sim(cfg)
    new.draw_fog = True  # paint every look into the fog map, as the old code did
    new_rocks = av.Rocks.from_belief
    for step in range(120):
        new.step(1 / 30, sync_plans=True)
        monkeypatch.setattr(av.Rocks, "from_belief", classmethod(legacy.rocks_from_belief))
        old.step(1 / 30, sync_plans=True)
        monkeypatch.setattr(av.Rocks, "from_belief", new_rocks)
        a, b = new.scenario, old.scenario
        where = f"step {step}"
        assert [(s.pos.x, s.pos.y, s.heading) for s in a.agents] == [(s.pos.x, s.pos.y, s.heading) for s in b.agents], where
        assert new.seen_ids == old.seen_ids, where
        assert a.belief.generation == b.belief.generation, where
        assert a.belief.obstacles == b.belief.obstacles, where
        assert _same(a.belief.occupancy, b.belief.occupancy) and _same(a.belief.seen_time, b.belief.seen_time), where
        assert _same(new.visible, old.visible), where
        if step % 30 == 0:
            # the drawn union covers the same area (it is unioned in chunks now)
            u, v = new.union, old.union
            assert shapely.area(shapely.symmetric_difference(u, v)) < 1e-9 * max(v.area, 1.0), where


def test_headless_ships_do_the_same_without_painting_fog():
    """The fog picture is drawing-only: skipping it changes nothing the ships do."""
    painted, plain = Simulation(SHIPS), Simulation(SHIPS)
    painted.draw_fog = True
    for step in range(120):
        painted.step(1 / 30, sync_plans=True)
        plain.step(1 / 30, sync_plans=True)
        assert [(s.pos.x, s.pos.y, s.heading) for s in painted.scenario.agents] == [
            (s.pos.x, s.pos.y, s.heading) for s in plain.scenario.agents
        ], step
        assert painted.scenario.belief.obstacles == plain.scenario.belief.obstacles
        assert painted.seen_ids == plain.seen_ids
    assert plain._picture is not None  # the last look is still waiting to be painted
    assert _same(plain.visible, painted.visible)  # and reading it paints it


def test_shadow_clipping_is_bit_identical(threads):
    sim = Simulation(SHIPS.with_(n_agents=60))
    for _ in range(60):
        sim.step(1 / 30, sync_plans=True)
        agents = sim.scenario.agents
        rocks = [o.polygon for o in sim.scenario.world.obstacles]
        feet = [a.vision.footprint_polygon(a.pos, a.heading) for a in agents]
        fast = vis.footprints(agents)
        assert [f.wkb for f in fast] == [f.wkb for f in feet]
        old = legacy.clip_by_shadows(agents, feet, rocks)
        new = vis.clip_by_shadows(agents, fast, rocks)
        assert [g.wkb for g in new] == [g.wkb for g in old]


def test_rock_rebuild_is_bit_identical():
    sim = Simulation(SHIPS.with_(seed=3))
    for step in range(120):
        sim.step(1 / 30, sync_plans=True)
        belief = sim.scenario.belief
        for t in (sim.now, sim.now + 0.013, sim.now + 5.0, sim.now + 60.0):
            for size in ((96, 64), None):
                a = legacy.rocks_from_belief(av.Rocks, belief, t, size)
                b = av.Rocks.from_belief(belief, t, size)
                assert len(a.polys) == len(b.polys) and a.n_edges == b.n_edges
                assert all(_same(p, q) for p, q in zip(a.polys, b.polys)), step
                assert _same(a.vel, b.vel) and _same(a.center, b.center) and _same(a.reach, b.reach), step
                assert a.src.keys() == b.src.keys()
                for k in a.src:
                    assert _same(a.src[k][1], b.src[k][1]) and _same(a.src[k][2], b.src[k][2])
                # the cached grown shapes the avoidance reads agree too
                for j in range(len(a.polys)):
                    assert a.grown(j, 0.45) == b.grown(j, 0.45)


def test_vision_view_answers_like_the_union():
    sim = Simulation(SHIPS.with_(n_agents=50))
    for _ in range(45):
        sim.step(1 / 30, sync_plans=True)
    rocks = [o.polygon for o in sim.scenario.world.obstacles]
    view = vis.VisionView(vis.vision_pieces(sim.scenario.agents, rocks))
    union = legacy.vision_union(sim.scenario.agents, rocks)
    assert _same(view.raster(96, 64), vis.raster_visible(union, 96, 64))
    assert view.near(rocks, 0.05).tolist() == [bool(shapely.dwithin(union, r, 0.05)) for r in rocks]
    rng = np.random.default_rng(0)
    xs, ys = rng.uniform(0, 96, 2000), rng.uniform(0, 64, 2000)
    assert view.contains_xy(xs, ys).tolist() == shapely.contains_xy(union, xs, ys).tolist()


def test_par_rows_keeps_each_group_in_one_chunk(monkeypatch):
    monkeypatch.setenv("SWARMPATHFINDING_VISION_THREADS", "4")
    seen = []

    def record(g):
        seen.append(set(g.tolist()))
        return g * 2

    groups = np.repeat(np.arange(7), [1, 9, 2, 30, 1, 5, 12])
    out = vis.par_rows(record, groups, groups=groups)
    assert _same(out, groups * 2)
    assert len(seen) > 1
    for i, a in enumerate(seen):
        for b in seen[i + 1 :]:
            assert not a & b

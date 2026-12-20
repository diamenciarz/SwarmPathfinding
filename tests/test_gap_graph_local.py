"""Local gap-graph updates (docs/08, dense fields): when the fleet finds or
forgets a rock in a still field, only the triangles round it are redone, and
the result is the same graph a full rebuild gives."""

import os
import random

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pytest
from shapely.geometry import box

from swarmpathfinding.core.belief import BeliefMap, ObstacleRecord
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.core.results import Budget
from swarmpathfinding.generators.scenarios import make_scenario
from swarmpathfinding.planners.gap_graph import GapGraph, GapGraphPlanner, gap_graph


def _tri_ids(graph):
    """The Delaunay triangles, named by their rocks' (and border posts') ids."""
    return {
        tuple(sorted(graph.ids[v] for v in tri))
        for f, tri in enumerate(graph.faces)
        if tri is not None and not graph.is_pocket[f]
    }


def _add(b, rid, poly, t=0.0):
    verts = tuple(Vec2(x, y) for x, y in list(poly.exterior.coords)[:-1])
    c = poly.centroid
    b.observe_obstacle(ObstacleRecord(rid, verts, Vec2(c.x, c.y), Vec2(0, 0), t))


@pytest.mark.parametrize("map_kind", ["belt", "asteroids", "belt_lane"])
def test_local_updates_match_a_full_rebuild(map_kind):
    """Rocks found and forgotten one by one: the in-place graph has the same
    triangles as one built from scratch, and routes are exactly as long."""
    sc = make_scenario(world_kind="continuous", map_kind=map_kind, n_agents=4, groups=1, density=0.08, seed=3,
                       fow=False, moving_frac=0.0)
    b = sc.belief
    recs = dict(b.obstacles)
    rng = random.Random(7)
    hidden = list(recs)
    rng.shuffle(hidden)
    hidden = hidden[: len(hidden) // 2]
    for rid in hidden:
        del b.obstacles[rid]
    b.derived.clear()
    planner = GapGraphPlanner()
    a = sc.agents[0]
    planner.plan(b, [a.pos], a.goal, Budget(now=0.0))
    graph = gap_graph(b, 0.35, 0.0)
    t = 0.0
    for _ in range(12):
        t += 0.1
        if rng.random() < 0.7 and hidden:
            rid = hidden.pop()
            b.obstacles[rid] = recs[rid]
        else:
            rid = rng.choice(list(b.obstacles))
            hidden.append(rid)
            del b.obstacles[rid]
        res = planner.plan(b, [a.pos], a.goal, Budget(now=t))
        fresh = GapGraph(b, 0.35, t)
        assert _tri_ids(gap_graph(b, 0.35, t)) == _tri_ids(fresh)
        ref = GapGraphPlanner().plan(b, [a.pos], a.goal, Budget(now=t))
        assert res.success == ref.success
        if res.success:
            assert res.cost == pytest.approx(ref.cost, abs=1e-9)
    assert gap_graph(b, 0.35, t) is graph and graph.local_updates >= 10


def _wall(b):
    for k, y in enumerate(range(0, 40, 4)):
        if y != 16:
            _add(b, f"w{k}", box(38, y, 42, y + 3.5))


def test_new_rock_across_a_highway_cuts_it_and_the_route_goes_round():
    b = BeliefMap.unknown_grid(80, 40)
    b.kind = "continuous"
    _wall(b)
    planner = GapGraphPlanner(horizon=0.0)
    first = planner.plan(b, [Vec2(10, 18)], Vec2(70, 18), Budget(now=0.0, agent_id=0))
    assert first.success
    field = first.extra["field"]
    assert field.togo
    plug = box(38.5, 19.4, 41.5, 20.0)  # fills the gap the highway uses
    _add(b, "plug", plug, t=1.0)
    second = planner.plan(b, [Vec2(10, 18)], Vec2(70, 18), Budget(now=1.0, agent_id=1))
    assert second.extra["graph"] is first.extra["graph"]  # changed in place
    from shapely.geometry import LineString

    if second.success:
        assert LineString([(p.x, p.y) for p in second.path]).intersection(plug).length < 1e-6


def test_forgotten_rock_keeps_only_highways_it_cannot_shorten():
    b = BeliefMap.unknown_grid(80, 40)
    b.kind = "continuous"
    _wall(b)
    _add(b, "far", box(2, 2, 4, 4))  # far from the route: no way past it can be shorter
    _add(b, "plug", box(38, 16.0, 42, 19.6))  # shuts the middle opening: the route goes round
    planner = GapGraphPlanner(horizon=0.0)
    first = planner.plan(b, [Vec2(10, 18)], Vec2(70, 18), Budget(now=0.0, agent_id=0))
    graph, field = first.extra["graph"], first.extra["field"]
    kept = dict(field.togo)
    assert kept
    del b.obstacles["far"]
    assert gap_graph(b, 0.35, 1.0) is graph and graph.local_updates == 1
    assert field.togo == kept  # every highway survives
    del b.obstacles["plug"]  # the opening is free again: the detour is no longer the best way
    assert gap_graph(b, 0.35, 2.0) is graph and graph.local_updates == 2
    assert len(field.togo) < len(kept)
    again = planner.plan(b, [Vec2(10, 18)], Vec2(70, 18), Budget(now=2.0, agent_id=1))
    ref = GapGraphPlanner(horizon=0.0).plan(b, [Vec2(10, 18)], Vec2(70, 18), Budget(now=2.0))
    assert again.cost == pytest.approx(ref.cost, abs=1e-9) and again.cost < first.cost


def test_drifting_rocks_still_rebuild_the_whole_graph():
    sc = make_scenario(world_kind="continuous", map_kind="asteroids", n_agents=4, groups=1, density=0.08, seed=2,
                       fow=False, moving_frac=0.5)
    b = sc.belief
    g0 = gap_graph(b, 0.35, 0.0)
    assert not g0.update(b, 0.0) or not any(r.velocity.x or r.velocity.y for r in b.obstacles.values())
    del b.obstacles[next(iter(b.obstacles))]
    assert gap_graph(b, 0.35, 0.0) is not g0

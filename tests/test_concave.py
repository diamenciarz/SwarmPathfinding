"""Concave rocks (docs/09-concave-rocks.md, step 1): convex pieces in physics,
avoidance and vision, and the caves map with goals inside bays and tunnels."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from swarmpathfinding.core.belief import BeliefMap, ObstacleRecord
from swarmpathfinding.core.convex import convex_pieces, is_convex
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.generators.polygon_maps import (
    _cave_rock,
    _s_rock,
    _tunnelled_giant,
    _u_rock,
    caves_field,
)
from swarmpathfinding.generators.scenarios import make_scenario
from swarmpathfinding.physics.bodies import Agent, make_space_for_world
from swarmpathfinding.sim import avoid as av
from swarmpathfinding.sim.simulation import SimConfig, Simulation, _convex_blockers
from swarmpathfinding.sim.visibility import RockOutlines, sampled_in_view
from swarmpathfinding.vision.shapes import ConeVision
from swarmpathfinding.worlds.continuous import ContinuousWorld, PolygonObstacle


def _shapes():
    return [_u_rock()[0], _s_rock()[0], _cave_rock()[0], *_tunnelled_giant()[0]]


def test_pieces_are_convex_and_cover_the_rock_exactly():
    for poly in _shapes():
        pts = np.asarray(poly.exterior.coords)[:-1]
        assert not is_convex(pts)
        pieces = convex_pieces(pts)
        assert 1 < len(pieces) <= len(pts)
        assert all(is_convex(p) for p in pieces)
        union = unary_union([Polygon(p) for p in pieces])
        assert union.symmetric_difference(poly).area < 1e-6
        assert abs(sum(Polygon(p).area for p in pieces) - poly.area) < 1e-6  # no overlaps


def test_convex_rock_is_one_untouched_piece_and_split_is_cached():
    sq = np.array([(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)])
    (piece,) = convex_pieces(sq)
    assert piece is sq or np.array_equal(piece, sq)
    u = np.asarray(_u_rock()[0].exterior.coords)[:-1]
    a = convex_pieces(u)
    b = convex_pieces(u + (5.0, -3.0))  # translated: same split, moved
    assert all(np.allclose(p + (5.0, -3.0), q) for p, q in zip(a, b))


def _u_world(vel: Vec2 | None = None):
    u = _u_rock()[0]
    from shapely.affinity import translate

    vel = vel if vel is not None else Vec2(0.0, 0.0)
    return ContinuousWorld(width=40.0, height=30.0, obstacles=[PolygonObstacle("u", translate(u, 20, 15), vel)])


def test_physics_body_has_a_shape_per_piece_and_the_bay_is_free():
    for vel in (Vec2(0.0, 0.0), Vec2(0.5, 0.0)):
        world = _u_world(vel)
        out: dict = {}
        space, _ = make_space_for_world(world, out)
        shapes, _body = out["u"]
        assert isinstance(shapes, tuple) and len(shapes) >= 3
        # a point deep in the bay is not inside any rock shape (it was, when
        # pymunk took the U's convex hull)
        bay = (20 - 3.0, 15.0)
        hits = [q for q in space.point_query(bay, 0.0, __import__("pymunk").ShapeFilter()) if q.shape in shapes]
        assert not hits


def test_avoidance_sees_pieces_not_the_hull():
    world = _u_world()
    b = BeliefMap.unknown_grid(40, 30)
    b.kind = "continuous"
    obs = world.obstacles[0]
    b.observe_obstacle(ObstacleRecord("u", obs.vertices(), obs.position, obs.velocity, 0.0))
    rocks = av.Rocks.from_belief(b, 0.0)
    assert len(rocks.polys) >= 3
    bay = np.array([17.0, 15.0])
    for j in range(len(rocks.polys)):
        nrm, off = rocks.planes([j], 0.35)
        assert (nrm[0] @ bay - off[0]).max() > 0.0  # the bay point is outside every grown piece


def test_vision_sees_into_the_bay():
    world = _u_world()
    blockers, owner = _convex_blockers(world)
    assert owner is not None and len(blockers) == len(owner) >= 3
    # a ship in front of the bay mouth, looking in (the bay opens to +x)
    eye = Agent(id=0, pos=Vec2(30.0, 15.0), heading=np.pi, vision=ConeVision(15.0, 0.6))
    _, in_view = sampled_in_view([eye], RockOutlines(blockers), [(18.0, 15.0)])
    assert in_view[0]  # with the hull as the blocker the bay was all shadow
    behind = Agent(id=1, pos=Vec2(5.0, 15.0), heading=0.0, vision=ConeVision(30.0, 0.6))
    _, in_view = sampled_in_view([behind], RockOutlines(blockers), [(18.0, 15.0)])
    assert not in_view[0]  # from behind the U's back wall it stays hidden


def test_caves_map_puts_goals_inside_concave_rocks():
    world, inside = caves_field(rng=np.random.default_rng(4))
    assert len(inside) == 4
    concave = [o.polygon for o in world.obstacles if o.id.startswith("c")]
    for g in inside:
        p = Point(g.x, g.y)
        assert not any(o.polygon.buffer(0.5).contains(p) for o in world.obstacles)  # free, with room for a ship
        assert any(c.convex_hull.contains(p) for c in concave)  # but inside some rock's hull
    sc = make_scenario(world_kind="continuous", map_kind="caves", n_agents=8, groups=4, seed=3)
    assert {(a.goal.x, a.goal.y) for a in sc.agents} <= {(g.x, g.y) for g in sc.goals}
    assert all(any(c.convex_hull.contains(Point(a.goal.x, a.goal.y)) for c in
                   [o.polygon for o in sc.world.obstacles if o.id.startswith("c")]) for a in sc.agents)


def test_ships_fly_into_the_utrap_pocket():
    cfg = SimConfig(world_kind="continuous", map_kind="utrap", n_agents=6, seed=1, planner="a_star", chassis="omni",
                    avoidance="rollout", fow=True, vision="cone", vision_radius=10.0, check_every_s=1.0)
    sim = Simulation(cfg)
    rock = sim.scenario.world.obstacles[0].polygon
    goal = sim.scenario.goal
    assert rock.convex_hull.contains(Point(goal.x, goal.y)) and not rock.contains(Point(goal.x, goal.y))
    assert sim.run(max_time=40.0)


def test_ships_reach_goals_deep_in_caves():
    cfg = SimConfig(world_kind="continuous", map_kind="caves", n_agents=12, groups=4, seed=2, planner="weighted_a_star",
                    chassis="omni", avoidance="rollout", fow=True, vision="cone", vision_radius=10.0, check_every_s=1.0,
                    density=0.15)
    sim = Simulation(cfg)
    assert sim.run(max_time=90.0)  # one ship froze in a tunnel bend here before the stall rule


# ---------------------------------------------------------------- step 2: gap graph pockets


def _concave_belief(polys, w=96, h=64):
    b = BeliefMap.unknown_grid(w, h)
    b.kind = "continuous"
    for k, poly in enumerate(polys):
        verts = tuple(Vec2(x, y) for x, y in list(poly.exterior.coords)[:-1])
        c = poly.centroid
        b.observe_obstacle(ObstacleRecord(f"r{k}", verts, Vec2(c.x, c.y), Vec2(0.0, 0.0), 0.0))
    return b


def _route_clear(path, polys, slack=0.15):
    from shapely.geometry import LineString

    line = LineString([(p.x, p.y) for p in path])
    return not any(line.intersects(p.buffer(-slack)) for p in polys)


def _placed(shape_fn, x=50.0, y=32.0):
    from shapely.affinity import translate

    geom, (ix, iy) = shape_fn()
    parts = geom if isinstance(geom, list) else [geom]
    return [translate(p, x, y) for p in parts], Vec2(ix + x, iy + y)


def test_gap_graph_routes_into_bays_and_tunnels_without_cutting_rock():
    from swarmpathfinding.core.results import Budget
    from swarmpathfinding.planners.gap_graph import GapGraphPlanner

    for shape_fn, start in ((_u_rock, (20.0, 32.0)), (_s_rock, (50.0, 58.0)), (_cave_rock, (8.0, 32.0)), (_tunnelled_giant, (8.0, 10.0))):
        polys, goal = _placed(shape_fn)
        res = GapGraphPlanner(horizon=1000.0).plan(_concave_belief(polys), [Vec2(*start)], goal, Budget(now=0.0))
        assert res.success, shape_fn.__name__
        assert res.path[-1] == goal
        assert _route_clear(res.path, polys), shape_fn.__name__  # the old one-site-per-rock graph cut through all but the U
        if shape_fn is not _s_rock:  # the S rock's goal is in clear straight view from outside its hull
            assert any(k for k in (res.extra["graph"].gaps[g].kind for g in res.extra["chain"]))  # it used the pocket mesh


def test_pockets_have_mouths_and_overlapping_hulls_share_one_cluster():
    from swarmpathfinding.planners.gap_graph import MOUTH, POCKET, GapGraph

    polys, _ = _placed(_tunnelled_giant)
    graph = GapGraph(_concave_belief(polys), 0.35, 0.0)
    kinds = [g.kind for g in graph.gaps]
    assert kinds.count(MOUTH) >= 2 and kinds.count(POCKET) > 0  # the tunnel opens on both sides
    assert graph.shapes[0] is graph.shapes[1] or graph.shapes[0].equals(graph.shapes[1])  # one hull for both halves
    # mouth gaps also belong to Delaunay triangles outside the hull
    assert all(any(f < graph.n_tri for f in g.faces) for g in graph.gaps if g.kind == MOUTH)


def test_convex_fields_build_no_pockets():
    from swarmpathfinding.planners.gap_graph import GapGraph

    sc = make_scenario(world_kind="continuous", map_kind="asteroids", n_agents=4, seed=5, fow=False)
    graph = GapGraph(sc.belief, 0.35, 0.0)
    assert not graph.pocket_tris and graph.n_tri == len(graph.faces)
    assert all(s is o for s, o in zip(graph.shapes, graph.solids))


def test_gap_graph_ships_reach_goals_in_caves():
    cfg = SimConfig(world_kind="continuous", map_kind="caves", n_agents=12, groups=4, seed=2, planner="gap_graph",
                    chassis="omni", avoidance="rollout", fow=True, vision="cone", vision_radius=10.0, check_every_s=1.0,
                    density=0.06)
    sim = Simulation(cfg)
    assert sim.run(max_time=90.0)


def test_pocket_overlay_draws():
    import pygame

    from swarmpathfinding.core.results import Budget
    from swarmpathfinding.planners.gap_graph import GapGraphPlanner
    from swarmpathfinding.viz.camera import Camera

    polys, goal = _placed(_cave_rock)
    res = GapGraphPlanner(horizon=1000.0).plan(_concave_belief(polys), [Vec2(8.0, 32.0)], goal, Budget(now=0.0))
    pygame.init()
    surf = pygame.Surface((800, 600))
    GapGraphPlanner.draw_overlay(surf, Camera(zoom=8.0, viewport=pygame.Rect(0, 0, 800, 600)), res)

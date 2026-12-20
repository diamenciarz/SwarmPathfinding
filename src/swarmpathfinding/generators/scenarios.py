from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from swarmpathfinding.core.belief import BeliefMap, ObstacleRecord
from swarmpathfinding.core.geom import Cell, Vec2
from swarmpathfinding.generators.grid_maps import (
    clustered_grid,
    corridor_grid,
    empty_grid,
    ensure_free,
    game_grid,
    maze_grid,
    open_grid,
    pick_interior_wall,
    random_grid,
    rooms_grid,
    street_grid,
)
from swarmpathfinding.generators.polygon_maps import (
    dense_clutter,
    BELT,
    asteroid_field,
    belt_field,
    belt_lane_field,
    caves_field,
    moving_polygons,
    pick_deletable_obstacle,
    random_polygons,
    sparse_giants,
    u_trap,
    utrap_goal,
)
from swarmpathfinding.generators.spawn import spawn_agents, spawn_groups
from swarmpathfinding.physics.bodies import Agent
from swarmpathfinding.worlds.continuous import ContinuousWorld
from swarmpathfinding.worlds.grid import GridWorld

GRID_MAPS = ("empty", "bernoulli", "clustered", "rooms", "maze", "street", "open", "game", "corridor")
POLY_MAPS = ("polygons", "sparse", "clutter", "utrap", "movers", "asteroids", "caves", "belt", "belt_lane")
# Maps on the big asteroid-field canvas, with drifting rocks (speed and share knobs).
ASTEROID_MAPS = ("asteroids", "caves", "belt", "belt_lane")
ASTEROID_SIZE = (96, 64)  # the asteroid field is bigger: room for 100 ships in groups
START_LAYOUTS = ("clump", "scattered", "flanks", "opposite")


@dataclass(slots=True)
class PendingEdit:
    kind: str  # "cell" | "obstacle"
    cell: Cell | None = None
    obstacle_id: str | None = None


@dataclass(slots=True)
class Scenario:
    world: GridWorld | ContinuousWorld
    agents: list[Agent]
    goal: Vec2
    seed: int
    map_kind: str
    density: float
    belief: BeliefMap
    rng: np.random.Generator = field(repr=False)
    pack: str = "custom"
    scenario_id: str = ""
    start_layout: str = "clump"
    goals: tuple[Vec2, ...] = ()
    pending_edit: PendingEdit | None = None
    shared_belief: bool = True
    fow: bool = True
    world_kind: str = "grid"

    @property
    def starts(self) -> list[Vec2]:
        return [agent.pos for agent in self.agents]


def make_scenario(
    *,
    world_kind: str = "grid",
    map_kind: str = "bernoulli",
    density: float = 0.15,
    n_agents: int = 8,
    seed: int = 1,
    clump: bool | None = None,
    start_layout: str = "clump",
    vision_kind: str = "circle",
    vision_radius: float = 6.0,
    fow: bool = True,
    width: int = 48,
    height: int = 36,
    eight: bool = True,
    pack: str = "custom",
    slow_edit: bool = False,
    shared_belief: bool = True,
    scenario_id: str = "",
    groups: int = 1,
    asteroid_speed: float = 1.0,
    moving_frac: float = 0.5,
) -> Scenario:
    rng = np.random.default_rng(seed)
    if clump is not None:
        start_layout = "clump" if clump else "scattered"
    if world_kind == "grid":
        world = _make_grid(map_kind, width, height, density, rng, eight)
        start_cell = world.sample_free(rng, margin=2)
        goal_cell = world.sample_free(rng, margin=2)
        ensure_free(world, start_cell, radius=1)
        ensure_free(world, goal_cell, radius=1)
        if start_cell == goal_cell:
            goal_cell = world.sample_free(rng, margin=2)
            ensure_free(world, goal_cell, radius=1)
        goal = world.cell_center(goal_cell)
        extra = None
        if start_layout == "opposite":
            extra = world.cell_center(start_cell)
        if groups > 1:
            agents = spawn_groups(n_agents, groups, world, rng, vision_kind=vision_kind, vision_radius=vision_radius)
            goal = agents[0].goal or goal
        else:
            agents = spawn_agents(
                n_agents,
                world,
                goal,
                rng,
                start_layout=start_layout,
                vision_kind=vision_kind,
                vision_radius=vision_radius,
                extra_goal=extra,
            )
        belief = BeliefMap.unknown_grid(world.width, world.height)
        if not fow:
            belief = BeliefMap.from_truth_grid(world)
        pending = None
        if slow_edit:
            wall = pick_interior_wall(world, rng)
            if wall is not None:
                pending = PendingEdit(kind="cell", cell=wall)
        goals = tuple(dict.fromkeys([*(a.goal or goal for a in agents), goal]))
        return Scenario(
            world=world,
            agents=agents,
            goal=goal,
            seed=seed,
            map_kind=map_kind,
            density=world.occupancy_fraction(),
            belief=belief,
            rng=rng,
            pack=pack,
            scenario_id=scenario_id or f"{pack}-{world_kind}-{map_kind}-s{seed}-n{n_agents}",
            start_layout=start_layout,
            goals=goals,
            pending_edit=pending,
            shared_belief=shared_belief,
            fow=fow,
            world_kind="grid",
        )

    inside: list[Vec2] = []  # goals deep inside concave rocks (caves map)
    lane_inside: list[Vec2] = []  # belt_lane: the concave rocks' inside points (goals for some groups)
    if map_kind == "asteroids":
        width, height = ASTEROID_SIZE
        world = asteroid_field(
            float(width), float(height), occupancy=density, moving_frac=moving_frac, max_speed=asteroid_speed, rng=rng
        )
    elif map_kind == "belt":
        width, height = ASTEROID_SIZE
        world = belt_field(
            float(width), float(height), occupancy=density, moving_frac=moving_frac, max_speed=asteroid_speed, rng=rng
        )
    elif map_kind == "belt_lane":
        width, height = ASTEROID_SIZE
        world, lane_inside = belt_lane_field(
            float(width), float(height), occupancy=density, moving_frac=moving_frac, max_speed=asteroid_speed, rng=rng
        )
    elif map_kind == "caves":
        width, height = ASTEROID_SIZE
        world, inside = caves_field(
            float(width), float(height), occupancy=density, moving_frac=moving_frac, max_speed=asteroid_speed, rng=rng
        )
    else:
        world = _make_poly(map_kind, float(width), float(height), density, rng)
    if map_kind == "utrap":
        inside = [utrap_goal(float(width), float(height))]
    goal = inside[seed % len(inside)] if inside else world.sample_free(rng, radius=0.4, margin=2.0)
    if map_kind in ("belt", "belt_lane") and groups <= 1:  # put the goal on the far side of the belt from the start
        band = (0.3, 0.7) if map_kind == "belt_lane" else BELT
        goal = _across_belt(world, rng, float(width), left=goal.x > float(width) / 2, avoid=goal, band=band)
    extra = None
    if start_layout == "opposite":
        extra = world.sample_free(rng, radius=0.4, margin=2.0)
    if groups > 1:
        band = None
        if map_kind in ("belt", "belt_lane"):
            band = (0.3, 0.7) if map_kind == "belt_lane" else BELT
        agents = spawn_groups(n_agents, groups, world, rng, vision_kind=vision_kind, vision_radius=vision_radius, keep_out=band)
        if inside:  # every pair of groups heads into its own concave rock
            for a in agents:
                a.goal = inside[(a.group // 2) % len(inside)]
                a.look_at(a.goal)
        if map_kind in ("belt", "belt_lane"):  # every goal across the belt from the group that picked it
            _goals_across_belt(agents, world, rng, float(width), 0.3 if map_kind == "belt_lane" else BELT[0],
                               0.7 if map_kind == "belt_lane" else BELT[1])
        if map_kind == "belt_lane" and lane_inside:  # groups 2 and 3 head into a concave rock inside the belt
            for a in agents:
                if (a.group // 2) % 2 == 1:
                    a.goal = lane_inside[(a.group // 4) % len(lane_inside)]
                    a.look_at(a.goal)
        goal = agents[0].goal or goal
    else:
        agents = spawn_agents(
            n_agents,
            world,
            goal,
            rng,
            start_layout=start_layout,
            vision_kind=vision_kind,
            vision_radius=vision_radius,
            extra_goal=extra,
        )
    raster_w, raster_h = int(width), int(height)
    belief = BeliefMap.unknown_grid(raster_w, raster_h)
    belief.kind = "continuous"
    if not fow:
        belief.occupancy[:, :] = 0
        belief.seen_time[:, :] = 0.0
        for obs in world.obstacles:
            belief.observe_obstacle(
                ObstacleRecord(
                    id=obs.id,
                    vertices=obs.vertices(),
                    position=obs.position,
                    velocity=obs.velocity,
                    last_seen_time=0.0,
                )
            )
    pending = None
    if slow_edit:
        oid = pick_deletable_obstacle(world, rng)
        if oid is not None:
            pending = PendingEdit(kind="obstacle", obstacle_id=oid)
    goals = tuple(dict.fromkeys([*(a.goal or goal for a in agents), goal]))
    return Scenario(
        world=world,
        agents=agents,
        goal=goal,
        seed=seed,
        map_kind=map_kind,
        density=world.occupancy_fraction(),
        belief=belief,
        rng=rng,
        pack=pack,
        scenario_id=scenario_id or f"{pack}-{world_kind}-{map_kind}-s{seed}-n{n_agents}",
        start_layout=start_layout,
        goals=goals,
        pending_edit=pending,
        shared_belief=shared_belief,
        fow=fow,
        world_kind="continuous",
    )


def apply_pending_edit(scenario: Scenario) -> bool:
    """Delete the pre-chosen wall / polygon. Used by the slow_edit pack."""
    edit = scenario.pending_edit
    if edit is None:
        return False
    world = scenario.world
    if edit.kind == "cell" and edit.cell is not None and isinstance(world, GridWorld):
        changed = world.delete_wall(edit.cell)
        if changed and not scenario.fow:
            scenario.belief = BeliefMap.from_truth_grid(world)
        scenario.pending_edit = None
        return changed
    if edit.kind == "obstacle" and edit.obstacle_id and isinstance(world, ContinuousWorld):
        changed = world.remove_obstacle(edit.obstacle_id)
        if changed and not scenario.fow:
            # Under fog the swarm only learns about the removal when it looks again.
            scenario.belief.forget_obstacle(edit.obstacle_id)
        scenario.pending_edit = None
        return changed
    return False


def _make_grid(kind: str, width: int, height: int, density: float, rng, eight: bool) -> GridWorld:
    if kind == "empty":
        return empty_grid(width, height, eight=eight)
    if kind == "bernoulli":
        return random_grid(width, height, p=density, rng=rng, eight=eight)
    if kind == "clustered":
        return clustered_grid(width, height, p=density, rng=rng, eight=eight)
    if kind == "rooms":
        return rooms_grid(width, height, rng=rng, eight=eight)
    if kind == "maze":
        return maze_grid(width, height, rng=rng, eight=eight)
    if kind == "street":
        return street_grid(width, height, rng=rng, eight=eight)
    if kind == "open":
        return open_grid(width, height, p=min(density, 0.12), rng=rng, eight=eight)
    if kind == "game":
        return game_grid(width, height, rng=rng, eight=eight)
    if kind == "corridor":
        return corridor_grid(width, height, eight=eight)
    return random_grid(width, height, p=density, rng=rng, eight=eight)


def _make_poly(kind: str, width: float, height: float, density: float, rng) -> ContinuousWorld:
    if kind == "sparse":
        return sparse_giants(width, height, occupancy=max(0.04, density), rng=rng)
    if kind == "clutter":
        return dense_clutter(width, height, occupancy=max(0.2, density), rng=rng)
    if kind == "utrap":
        return u_trap(width, height)
    if kind == "movers":
        return moving_polygons(width, height, rng=rng)
    return random_polygons(width, height, occupancy=density, rng=rng)


def _across_belt(world, rng, width: float, left: bool, avoid=None, band=BELT) -> Vec2:
    """A free point on one side of the belt (left of it, or right of it)."""
    lo, hi = (2.0, band[0] * width - 3.0) if left else (band[1] * width + 3.0, width - 2.0)
    for _ in range(400):
        p = world.sample_free(rng, radius=0.4, margin=2.0)
        if lo <= p.x <= hi:
            return p
    return avoid if avoid is not None else world.sample_free(rng, radius=0.4, margin=2.0)


def _goals_across_belt(agents, world, rng, width: float, b0: float = BELT[0], b1: float = BELT[1]) -> None:
    """Every group gets a goal across the belt from where it starts, so each
    group has to cross it. Groups that start on the same side share a goal."""
    by_side: dict = {}
    for a in agents:
        by_side.setdefault(a.group, []).append(a)
    shared: dict = {}
    for grp in sorted(by_side):
        members = by_side[grp]
        cx = sum(a.pos.x for a in members) / len(members)
        side = cx > width / 2
        if side not in shared:
            shared[side] = _across_belt(world, rng, width, left=side, band=(b0, b1))
        g = shared[side]
        for a in members:
            a.goal = g
            a.look_at(g)

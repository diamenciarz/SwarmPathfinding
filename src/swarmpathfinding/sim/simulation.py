"""The swarm simulation, without any drawing.

The live lab draws a `Simulation`; the benchmark runner steps one headless.
Both therefore produce the same numbers for the same `SimConfig` and seed.

One step: agents move along their routes (physics in continuous worlds), the
swarm looks around and updates the shared last-seen map, routes that now cross
something newly seen are queued, and queued agents replan within a time budget.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
import shapely
from shapely.geometry import Point, Polygon, box

from swarmpathfinding.core.belief import JAM_PREFIX, BeliefMap, ObstacleRecord, is_jam
from swarmpathfinding.core.convex import piece_polygons
from swarmpathfinding.core.geom import Cell, Vec2
from swarmpathfinding.core.plan_grid import nearest_open, plan_grid, regions
from swarmpathfinding.core.registry import create_planner, ensure_builtin_planners
from swarmpathfinding.core.results import Budget, PathResult
from swarmpathfinding.core.tunnels import Tunnels, body_of
from swarmpathfinding.generators.scenarios import (
    Scenario,
    apply_pending_edit,
    make_scenario,
)
from swarmpathfinding.physics.bodies import (
    add_obstacle_body,
    attach_pymunk,
    make_space_for_world,
    remove_obstacle_body,
    sync_mover_bodies,
)
from swarmpathfinding.physics.chassis import (
    Chassis,
    ChassisDebug,
    ChassisParams,
    make_chassis,
)
from swarmpathfinding.sim.portal import PortalRoute, slot_fraction
from swarmpathfinding.sim.visibility import (
    GridVisionCache,
    RockOutlines,
    VisionView,
    _Eye,
    points_in_view,
    sampled_in_view,
    vision_pieces,
)
from swarmpathfinding.vision.shapes import CircleVision
from swarmpathfinding.worlds.continuous import ContinuousWorld, PolygonObstacle
from swarmpathfinding.worlds.grid import GridWorld

AGENT_SPEED = 6.0  # world units per second
WAYPOINT_EPS = 0.2
ARRIVE_EPS = 0.5
PLAN_BUDGET_MS = 8.0  # replanning time per step; the rest waits for the next step
SHARE_R = 4.0  # ships this close (with a clear line) share one route in a group order
STUCK_S = 1.0  # a ship pinned this long replans from where it is
RETRY_S = 0.5
QUEUE_REACH = 4.0  # a ship touching a parked one counts as arrived with at most this much route left
PARK_SLACK = 15.0  # a parked ship pushed this much farther from its goal by the arriving crowd plans again
SIGHT_EVERY_S = 0.2  # how often a ship looks for a farther path point in clear view
SIGHT_RANGE = 20.0  # ... up to this far ahead
SIGHT_MARGIN = 0.15  # ... with this much room beyond its radius
# Jams: two ships held still for JAM_STILL_S, wanting to go opposite ways,
# touching or nearly, with each in front of the other, are stuck head-on in a
# pass too narrow to get by. The spot between them becomes a temporary rock of
# radius JAM_R in the fleet's memory for JAM_S seconds: routes through it are
# replanned round it, and the ships in it plan their way out (Stan: getting
# stuck is far worse than a detour).
JAM_STILL_S = 1.0
JAM_TOUCH = 2.0  # gap between the two hulls (beyond 2 radii) that still counts as meeting: avoidance stops them short of touching
JAM_R = 0.6
JAM_S = 5.0
# A ship held still for JAM_ALONE_S with no ship just ahead of it is stuck on
# rocks where its route says there is room (a pass a little narrower than the
# plan thought): the spot just ahead of it becomes a jam too.
JAM_ALONE_S = 3.0
JAM_AHEAD = 0.8  # ... centred this far ahead of the ship, along its wish
JAM_CHECK_S = 0.25
# A pass that jams again within JAM_MEMORY_S of its last jam there (within 1
# unit) is closed JAM_AGAIN times longer each time, up to JAM_MAX times JAM_S:
# otherwise two groups keep meeting in it every few seconds.
JAM_AGAIN = 4.0
JAM_MEMORY_S = 60.0
JAM_MAX = 8.0
# A stuck ship is rarely perfectly still: it wobbles, or circles in front of a
# pass it cannot enter, and every nudge resets a "held still" clock. So being
# stuck is also judged by getting nowhere: a ship that wants to move but stays
# within CREEP_R of one spot for CREEP_S creeps (wished speed at most
# CREEP_SPEED, so its predicted paths fit the bend it is in) until it is out.
CREEP_R = 1.5
CREEP_S = 3.0
CREEP_SPEED = 1.2
# Still there after JAM_CREEP_S: the spot ahead of it becomes a jam. A ship
# that stays within MILL_R for MILL_S (circling in a crowd) marks the next
# point of its route, whoever is in the way.
JAM_CREEP_S = 8.0
MILL_R = 4.0
MILL_S = 12.0
# A stuck car backs up only once it has got nowhere for this long: backing up
# after every short stop threw it out of the bend it was working through.
BACK_UP_S = 2.5
VISION_EVERY_S = 0.1  # polygon worlds under fog: how often the swarm looks around  # how often an agent without a path tries again
NO_NEARER_S = 3.0  # gap routes: no progress for this long, and the ship plans with weighted A* instead
GRID_S = 15.0  # ... for this long
CHANGES = ("none", "slow_edit")
# Tunnels under fog (core/tunnels.py). A ship notices the inside of a concave
# rock this close all round, not only in its cone: it cannot miss the wall
# beside it, and a ship that reaches a frontier always learns what is there.
NEAR_SIGHT = 2.0
ENTER_R = 1.75  # a ship flies to within this of a frontier (where it fits) to look in
EXPLORE_S = 0.3  # a searching ship picks its next frontier at most this often
# Which frontier: the way to it, plus the rest of the way to the goal (weighted
# a little more), plus a handicap for stretches of the outside nobody has seen,
# where there may be no opening at all.
REST_WEIGHT = 1.5
RIM_COST = 12.0


@dataclass(slots=True)
class SimConfig:
    """Everything that defines one run. Same config + same seed = same run."""

    world_kind: str = "grid"
    map_kind: str = "bernoulli"
    starts: str = "clump"
    density: float = 0.15
    n_agents: int = 8
    seed: int = 1
    vision: str = "circle"
    vision_radius: float = 6.0
    fow: bool = True
    los: bool = True
    planner: str = "weighted_a_star"
    w: float = 1.0
    # "slow_edit": the pre-picked wall / polygon is deleted automatically at `edit_at`
    # seconds. With "none" it stays available for a manual edit (E in the live lab).
    changes: str = "none"
    edit_at: float = 3.0
    # Local collision avoidance between agents, on top of the planner's route:
    # "none" (agents pass through each other on grids, push on polygons), "orca"
    # (ships dodge each other), or one of the ship modes in sim/avoid.py that
    # also dodge rocks: "orca_rocks", "avo", "nh_orca", "rollout".
    avoidance: str = "none"
    # How ships turn a wanted velocity into motion (polygon worlds only):
    # "kinematic" sets the velocity, "omni" thrusts with limited acceleration,
    # "car" steers and accelerates along its heading. See physics/chassis.py.
    chassis: str = "kinematic"
    # Ships come in this many groups (player selections) from different starts;
    # pairs of groups share a goal. 1 = the start layout decides.
    groups: int = 1
    # Asteroid field ("asteroids" map): fastest drift speed and share of drifting rocks.
    asteroid_speed: float = 1.0
    moving_frac: float = 0.5
    # Order churn: every `churn_s` seconds one group gets a new goal, like a
    # player changing their mind. 0 = off.
    churn_s: float = 0.0
    # How often each ship re-checks its route against the shared map (seconds,
    # staggered across ships). 0 = every step. Busy maps with many drifting
    # rocks need a few tenths of a second or more, or the swarm replans non-stop.
    check_every_s: float = 0.0
    # Rock-aware avoidance cost knobs (sim/avoid.py): how often each ship re-runs
    # it (staggered), and for "rollout" how many directions it tries and how far
    # ahead it simulates. Cost grows roughly with hz * dirs * rollout_s.
    avoid_hz: float = 10.0
    rollout_dirs: int = 9
    rollout_s: float = 1.5
    # Ships slow down where rocks are close (rock-aware avoidance only): within
    # `tight_reach` of a rock the wished speed falls towards `tight_speed`, so
    # their predicted paths fit the room there. 0 = off.
    tight_speed: float = 1.0
    tight_reach: float = 1.5
    # Head-on blockages and ships stuck on rocks mark a temporary blocked spot
    # (a jam) that planners route round (see JAM_*). Polygon worlds only.
    jams: bool = True
    # Ships that get nowhere for a few seconds creep, and mark a jam if that
    # does not free them (see CREEP_*, MILL_*).
    unstick: bool = True
    # Under fog, the inside of a concave rock (bays, tunnels) is unknown until a
    # ship looks in. Off: spotting the rock reveals all of it.
    tunnel_fog: bool = True
    # Cars may back up (three-point turns, and reverse candidates in rollouts).
    car_reverse: bool = True
    # How the fleet decides which rocks it sees under fog in polygon worlds
    # (the host's job in a networked game): "sampled" tests points along the
    # rocks' eye-facing edges for a clear sight line (cheap, misses ~2% of
    # sightings: slivers thinner than 0.5); "exact" clips every vision cone by
    # the rocks' shadows. The fog picture is drawn exactly either way.
    vision_check: str = "sampled"

    def with_(self, **kwargs: Any) -> SimConfig:
        return replace(self, **kwargs)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SimStats:
    """Running totals for one run (what a benchmark row reports)."""

    plans: int = 0
    plan_ms: float = 0.0
    expansions: int = 0
    plan_failures: int = 0
    edit_time: float | None = None
    plans_after_edit: int = 0
    plan_ms_after_edit: float = 0.0
    travelled: dict[int, float] = field(default_factory=dict)
    arrived_at: dict[int, float] = field(default_factory=dict)
    # agent-pair seconds spent overlapping (closer than two radii), arrived agents excluded
    overlap_s: float = 0.0
    # ship-seconds spent touching a rock (polygon worlds), arrived ships excluded
    rock_contact_s: float = 0.0
    orders: int = 0  # goal changes from order churn
    shared_plans: int = 0  # ships that took a nearby ship's fresh route instead of searching
    grid_rescues: int = 0  # gap-graph ships without progress that switched to weighted A* for a while
    explore_plans: int = 0  # routes to a frontier of an unseen tunnel, not to the goal itself
    jams: int = 0  # head-on blockages marked as temporary rocks (Simulation._find_jams)
    # collision *events*: a ship starts touching a rock / two ships start overlapping
    rock_hits: int = 0
    ship_hits: int = 0
    active_ship_s: float = 0.0  # ship-seconds not yet arrived (the denominator for rates)
    stuck_s: float = 0.0  # ship-seconds wanting to move but standing still
    frame_plan_ms: list[float] = field(default_factory=list)  # planning time of every frame
    frame_avoid_ms: list[float] = field(default_factory=list)  # avoidance time of every frame
    # one "trip" per ship per order: from the order (or the start) to arriving
    order_at: dict[int, float] = field(default_factory=dict)
    trips: list[float] = field(default_factory=list)


class Simulation:
    def __init__(self, config: SimConfig | None = None) -> None:
        ensure_builtin_planners()
        self.config = config or SimConfig()
        self.scenario: Scenario | None = None
        self.planner: Any = None
        self.now = 0.0
        self.space = None
        self.movers: dict = {}
        self.obstacle_bodies: dict = {}
        self.vision_cache = GridVisionCache()
        self._visible: np.ndarray | None = None
        self._picture: tuple | None = None  # (VisionView, time) not yet painted into the fog map
        # Paint the fog picture at every look (the lab, which draws it). Headless
        # runs leave it off: the fog map is drawing-only in polygon worlds, so it
        # is only painted when something reads `visible`.
        self.draw_fog = False
        self.vision: VisionView | None = None
        self.seen_ids: set[str] = set()
        self.truth_gen = -1
        # per-agent planning state
        self.results: dict[int, PathResult] = {}
        self.waypoints: dict[int, list[Vec2]] = {}
        self.plan_gen: dict[int, int] = {}
        self.retry_at: dict[int, float] = {}
        self._sight_tree: tuple | None = None  # (key, STRtree of remembered rocks)
        self._sight_due: dict[int, float] = {}  # ship -> next look-ahead check
        self._round_due: dict[int, float] = {}  # ship -> next blocked-line check
        self._detours: dict[int, tuple] = {}  # ship -> (corner to steer round, the target it was for)
        self.dirty: list[int] = []
        self.ordered: set[int] = set()  # ships given a new order and not yet planned (route sharing)
        self.plan_ms = 0.0
        self.record_focus_trace = False
        self.orca_debug = None  # OrcaDebug / AvoidDebug for the focus agent, when avoidance runs
        self.avoid_prev: dict[int, tuple[float, float]] = {}  # rollout: last chosen wish per ship
        self.avoid_ms = 0.0  # total time spent in rock-aware avoidance
        self.avoid_frame = 0
        self.avoid_dbg = None
        self._rocks = None
        self._touching_pairs: set = set()
        self._touching_rocks: set = set()
        self.chassis: Chassis = make_chassis("kinematic")
        self.chassis_state: dict[int, dict] = {}
        self.chassis_debug: dict[int, ChassisDebug] = {}
        self.stuck_s: dict[int, float] = {}
        self.still_s: dict[int, float] = {}  # ship -> how long it has wanted to move but stood still
        self.wish: dict[int, tuple[float, float]] = {}  # ship -> its route's wished velocity (before avoidance)
        self.anchor: dict[int, tuple[Vec2, float]] = {}  # ship -> (spot, since when) it has not got CREEP_R away from
        self.mill: dict[int, tuple[Vec2, float]] = {}  # the same for MILL_R
        self.on_grid: dict[int, float] = {}  # ship -> until when it plans with weighted A* (see _watch_progress)
        self._rescue: Any = None  # the weighted A* planner for that
        self._nearest: dict[int, tuple] = {}  # ship -> (goal, shortest way left so far, when)
        self.jams: dict[str, float] = {}  # jam id -> time it expires
        self.jam_spots: list = []  # (spot, when) of every jam marked in the last JAM_MEMORY_S
        self.no_jam: list = []  # (spot, until): jams lifted because they closed the only way somewhere
        self.next_jam_check = 0.0
        self.n_jams = 0
        self.tunnels = Tunnels()  # what the fleet has seen inside concave rocks
        # ship -> (body, frontier cell) it flies to because its goal lies in space
        # nobody has seen; (None, None) while it waits for a frontier to open up
        self.exploring: dict[int, tuple] = {}
        self.explore_at: dict[int, float] = {}  # ship -> earliest next pick
        self.next_check: dict[int, float] = {}
        self.next_vision = 0.0
        self.routes: dict[int, PortalRoute] = {}  # portal steering, for planners that return gaps
        self.route_base: dict[int, frozenset] = {}  # rocks a gap route touched when it was planned
        self.slots: dict[int, float] = {}  # each ship's place across a gap
        self.focus_group = 0  # the group the debug views follow (Tab in the lab)
        self.churn_rng = random.Random(0)
        self.next_churn = math.inf
        self.stats = SimStats()
        self.rebuild()

    # ------------------------------------------------------------------ setup

    def rebuild(self, config: SimConfig | None = None) -> None:
        if config is not None:
            self.config = config
        c = self.config
        self.scenario = make_scenario(
            world_kind=c.world_kind,
            map_kind=c.map_kind,
            density=float(c.density),
            n_agents=int(c.n_agents),
            seed=int(c.seed),
            start_layout=c.starts,
            vision_kind=c.vision,
            vision_radius=float(c.vision_radius),
            fow=bool(c.fow),
            slow_edit=True,
            groups=int(c.groups),
            asteroid_speed=float(c.asteroid_speed),
            moving_frac=float(c.moving_frac),
        )
        self.space = None
        self.movers = {}
        self.obstacle_bodies = {}
        if isinstance(self.scenario.world, ContinuousWorld):
            self.space, self.movers = make_space_for_world(self.scenario.world, self.obstacle_bodies)
            attach_pymunk(self.scenario.agents, self.space)
            for agent in self.scenario.agents:
                agent.body.angle = agent.heading
                if c.chassis != "kinematic":
                    agent.shape.friction = 0.0  # hulls slide along rocks instead of sticking
        kind = c.chassis if isinstance(self.scenario.world, ContinuousWorld) else "kinematic"
        self.chassis = make_chassis(kind, ChassisParams(allow_reverse=bool(c.car_reverse)))
        self.chassis_state = {a.id: {} for a in self.scenario.agents}
        self.chassis_debug = {}
        self.stuck_s = {}
        self.still_s = {}
        self.wish = {}
        self.anchor = {}
        self.mill = {}
        self._nearest = {}
        self.on_grid = {}
        self.jams = {}
        self.no_jam = []
        self.jam_spots = []
        self.next_jam_check = 0.0
        self.n_jams = 0
        self.avoid_prev = {}
        self.avoid_ms = 0.0
        self.avoid_frame = 0
        self.avoid_dbg = None
        self._rocks = None
        self._touching_pairs: set = set()
        self._touching_rocks: set = set()
        self.tunnels = Tunnels()
        self.exploring = {}
        self.explore_at = {}
        self.next_check = {}
        self.park_d = {}  # parked ship -> its distance to the goal when it parked
        self.next_vision = 0.0
        self.routes = {}
        self.route_base = {}
        ranks: dict[int, int] = {}
        self.slots = {}
        for agent in self.scenario.agents:
            self.slots[agent.id] = slot_fraction(ranks.get(agent.group, 0))
            ranks[agent.group] = ranks.get(agent.group, 0) + 1
        if self.focus_group not in {a.group for a in self.scenario.agents}:
            self.focus_group = 0
        self.churn_rng = random.Random(f"churn:{c.seed}")
        self.next_churn = float(c.churn_s) if c.churn_s > 0 else math.inf
        self.vision_cache.clear()
        self.visible = None
        self.vision = None
        self.seen_ids = set()
        self.truth_gen = -1
        self.now = 0.0
        self.results.clear()
        self.waypoints.clear()
        self.plan_gen.clear()
        self.retry_at.clear()
        self._sight_due.clear()
        self._round_due.clear()
        self._detours.clear()
        self._sight_tree = None
        self.dirty = []
        self.ordered = set()
        self.stats = SimStats(travelled={a.id: 0.0 for a in self.scenario.agents})
        self.planner = create_planner(c.planner)
        self.reveal()
        self.replan_all(sync=True)

    def set_planner(self, name: str, sync: bool = True) -> None:
        self.config.planner = name
        self.planner = create_planner(name)
        self.replan_all(sync=sync)

    def set_weight(self, w: float, sync: bool = True) -> None:
        self.config.w = float(w)
        self.replan_all(sync=sync)

    def set_view_option(self, **kwargs: Any) -> None:
        """Options that change what the swarm sees but not the scenario (e.g. los)."""
        for key, value in kwargs.items():
            setattr(self.config, key, value)
        self.vision_cache.clear()

    # ------------------------------------------------------------------ queries

    def goal_for(self, agent) -> Vec2:
        assert self.scenario is not None
        return agent.goal or self.scenario.goal

    def focus_id(self) -> int:
        assert self.scenario is not None
        for agent in self.scenario.agents:
            if agent.group == self.focus_group:
                return agent.id
        return self.scenario.agents[0].id if self.scenario.agents else -1

    def group_ids(self) -> list[int]:
        assert self.scenario is not None
        return sorted({a.group for a in self.scenario.agents})

    def arrived(self, agent) -> bool:
        res = self.results.get(agent.id)
        if agent.id in self.exploring:
            return False  # at the end of a route to a frontier, not to its goal
        return res is not None and res.success and not self.waypoints.get(agent.id)

    @property
    def done(self) -> bool:
        """Every agent has finished its route."""
        assert self.scenario is not None
        return all(self.arrived(a) for a in self.scenario.agents)

    def stale_count(self) -> int:
        sc = self.scenario
        assert sc is not None
        world = sc.world
        if isinstance(world, GridWorld):
            return int(np.count_nonzero(sc.belief.stale_cells(world.blocked)))
        live = {obs.id for obs in world.obstacles} | {obs.body for obs in world.obstacles}
        return sum(1 for oid in sc.belief.obstacles if body_of(oid) not in live and not is_jam(oid))

    def fog_memory(self) -> tuple[list[ObstacleRecord], set[str]]:
        """Split the remembered obstacles for drawing under fog.

        Returns (records drawn as remembered walls, ids drawn as moving ghosts).
        Every obstacle in view is included in the first list too, so the part of
        a half-visible obstacle that sticks out of view stays drawn (dimmed by the
        fog) instead of being cut off. Movers out of view are ghosts instead.
        """
        sc = self.scenario
        assert sc is not None
        remembered: list[ObstacleRecord] = []
        ghost_ids: set[str] = set()
        for rec in sc.belief.obstacles.values():
            if rec.id not in self.seen_ids and rec.velocity.length_sq() > 0.0:
                ghost_ids.add(rec.id)
            else:
                remembered.append(rec)
        return remembered, ghost_ids

    # ------------------------------------------------------------------ fog / belief

    def reveal(self, periodic: bool = False) -> None:
        """Update the shared last-seen map from what the swarm can see now.

        `periodic` (the per-step call): in polygon worlds under fog the swarm
        looks around every VISION_EVERY_S only, because clipping every vision
        shape by the rocks' shadows is the costly part of a step."""
        sc = self.scenario
        assert sc is not None
        c = self.config
        world = sc.world
        if periodic and isinstance(world, ContinuousWorld) and c.fow:
            if self.now + 1e-9 < self.next_vision:
                return
            self.next_vision = self.now + VISION_EVERY_S
        agents = sc.agents
        blockers = None
        owner: list[int] | None = None  # blocker -> index of its rock in world.obstacles
        if isinstance(world, ContinuousWorld) and c.los:
            # Rocks hide what is behind them. Shadows and the sampled check need
            # convex shapes, so a concave rock blocks as its convex pieces: a ship
            # can see into a U's bay instead of the bay being in the rock's shadow.
            blockers, owner = _convex_blockers(world)
        sampled = (
            c.vision_check == "sampled" and c.fow and c.los and c.vision != "none" and isinstance(world, ContinuousWorld)
        )
        if c.vision == "none":
            self.vision = None
        elif sampled:
            self.vision = VisionView.lazy(agents, blockers)  # clipped only if drawn
        else:
            self.vision = VisionView(vision_pieces(agents, blockers))
        if isinstance(world, GridWorld):
            if not c.fow:
                if world.generation != self.truth_gen:
                    sc.belief = BeliefMap.from_truth_grid(world)
                    self.truth_gen = world.generation
                self.visible = None
                return
            self.visible = self.vision_cache.visible_mask(world, agents, require_los=bool(c.los))
            sc.belief.observe_mask(self.visible, world.blocked, self.now)
            return
        assert isinstance(world, ContinuousWorld)
        belief = sc.belief
        if not c.fow:
            self.visible = None
            live = set()
            for obs in world.obstacles:
                live.add(obs.id)
                belief.observe_obstacle(_record(obs, self.now))
            for oid in [oid for oid in belief.obstacles if oid not in live and not is_jam(oid)]:
                belief.forget_obstacle(oid)
            self.seen_ids = live
            return
        view = self.vision if self.vision is not None else VisionView([])
        # The host's share: which rocks are in view, and which remembered
        # ghosts sit in plain view. The fog picture (cells in view, the
        # explored map) is drawing-only here; see `fog_picture`.
        self._picture = (view, self.now)  # an unpainted earlier look is dropped
        if self.draw_fog:
            self.fog_picture()
        # Concave rocks go through the tunnel memory: a look fills in what it saw
        # of their inside. Every other rock is known whole once it is spotted.
        bodies: list = []
        if c.tunnel_fog and c.vision != "none":
            if blockers is None:
                concave = [len(piece_polygons(obs.polygon)) > 1 for obs in world.obstacles]
            else:
                concave = (np.bincount(owner, minlength=len(world.obstacles)) > 1).tolist() if owner is not None else [False] * len(world.obstacles)
            bodies = self.tunnels.bodies(world.obstacles, concave)
        body_at = {k: b.id for b in bodies for k in b.rocks}
        memory = self.tunnels.memory
        # ghost candidates first: records not re-seen keep their identity
        cands = [rec for rec in belief.obstacles.values()
                 if len(rec.vertices) >= 3 and not is_jam(rec.id) and body_of(rec.id) not in memory]
        gone = self.tunnels.ghost_points(bodies, self.now) if memory else []
        pts = [_ghost_centroid(belief, rec, self.now) for rec in cands] + [(x, y) for _, x, y in gone]
        inner, owners = np.zeros((0, 2)), []
        eyes = [a for a in agents if getattr(a.vision, "radius", 0.0) > 0]
        if bodies and eyes:
            look = np.array([(a.pos.x, a.pos.y, a.heading, getattr(a.vision, "half_angle", math.pi)) for a in eyes])
            reach = np.array([max(a.vision.radius, NEAR_SIGHT) for a in eyes])
            inner, owners, close, by = self.tunnels.sights(bodies, look, reach, NEAR_SIGHT, self.now)
        n = len(pts)
        every = np.vstack([np.asarray(pts, dtype=float).reshape(-1, 2), inner])
        if sampled:
            outlines = RockOutlines(blockers)
            hit, in_view = sampled_in_view(agents, outlines, every)
            if owner is not None and len(owner) != len(world.obstacles):
                per_rock = np.zeros(len(world.obstacles), dtype=bool)
                per_rock[np.asarray(owner, dtype=int)[hit]] = True
                hit = per_rock
        elif view.empty:
            hit, in_view = np.zeros(len(world.obstacles), dtype=bool), np.zeros(len(every), dtype=bool)
        else:
            # 0.05: with shadows the visible area only touches a rock's front face
            hit = view.near([obs.polygon for obs in world.obstacles], 0.05)
            in_view = view.contains_xy(every[:, 0], every[:, 1])
        if len(inner):
            if len(by):
                feel = CircleVision(NEAR_SIGHT)
                around = [_Eye(eyes[k].pos, 0.0, feel) for k in by.tolist()]
                walls = outlines if sampled else RockOutlines(blockers if blockers is not None else _convex_blockers(world)[0])
                in_view[n + np.flatnonzero(close)] |= points_in_view(around, walls, inner[close])
        seen: set[str] = set()
        for k, (obs, h) in enumerate(zip(world.obstacles, hit.tolist())):
            if not h:
                continue
            if k in body_at:
                seen.add(body_at[k])
                continue
            seen.add(obs.id)
            if memory and (obs.body or obs.id) in memory:
                self.tunnels.forget(belief, obs.body or obs.id)  # its other half is gone: a plain rock now
            belief.observe_obstacle(_record(obs, self.now))
        # A remembered rock whose ghost sits in plain view but is not actually
        # there was deleted or moved away: forget it.
        for rec, h in zip(cands, in_view[: len(cands)].tolist()):
            if h and rec.id not in seen:
                belief.forget_obstacle(rec.id)
        for (bid, _x, _y), h in zip(gone, in_view[len(cands) : n].tolist()):
            if h:
                self.tunnels.forget(belief, bid)
        if bodies or memory:
            self.tunnels.look(belief, bodies, seen, owners, in_view[n:], self.now)
            seen |= {rid for bid in seen if bid in memory for rid in memory[bid].records}
        self.seen_ids = seen

    def fog_picture(self) -> None:
        """Paint the latest look into the fog map: the cells in view now
        (`visible`) and the explored / last-seen rasters. Planners never read
        these in polygon worlds (they plan from the rock records), so this is
        the client's drawing work, done only when something draws or reads it."""
        if self._picture is None:
            return
        view, when = self._picture
        self._picture = None
        belief = self.scenario.belief
        vis = view.raster(belief.width, belief.height)
        self._visible = vis
        if vis.any():
            belief.occupancy[vis & (belief.occupancy < 0)] = 0
            belief.seen_time[vis] = when

    @property
    def visible(self) -> np.ndarray | None:
        """Cells in view at the last look (painting the fog picture if due)."""
        self.fog_picture()
        return self._visible

    @visible.setter
    def visible(self, value) -> None:
        self._picture = None
        self._visible = value

    @property
    def union(self):
        """The union of everything in view (for drawing), built on first use."""
        return None if self.vision is None else self.vision.union

    @union.setter
    def union(self, value) -> None:
        self.vision = None if value is None else VisionView.fixed(value)

    # ------------------------------------------------------------------ planning

    def replan_all(self, sync: bool = False) -> None:
        assert self.scenario is not None
        self.dirty = [a.id for a in self.scenario.agents]
        self.retry_at.clear()
        self.park_d.clear()
        self._sight_due.clear()
        self._round_due.clear()
        self._detours.clear()
        self._sight_tree = None
        self._plan_dirty(budget_ms=None if sync else PLAN_BUDGET_MS)

    def _plan_dirty(self, budget_ms: float | None) -> None:
        sc = self.scenario
        assert sc is not None
        by_id = {a.id: a for a in sc.agents}
        focus = self.focus_id()
        t0 = time.perf_counter()
        cache: dict[tuple, PathResult] = {}
        incremental = bool(getattr(self.planner, "incremental", False))
        # Ships of one order standing together share a route (a player sends 50
        # ships from one spot to one goal): a ship just ordered, within SHARE_R of a ship
        # already planned in this call, with a clear line to it and to that
        # route's first point, takes its route instead of searching. Only on
        # a fresh order: in later replans (ships jammed in a crowd) a shared
        # route would keep the whole crowd on one choice instead of spreading. Each
        # still steers from where it is and books its own place in the gaps.
        leaders: dict[tuple, list] = {}
        adopt = getattr(self.planner, "adopt", None)
        grid = None
        done = 0
        while self.dirty:
            if budget_ms is not None and done and (time.perf_counter() - t0) * 1000.0 > budget_ms:
                break
            aid = self.dirty.pop(0)
            agent = by_id.get(aid)
            if agent is None:
                continue
            order = goal = self.goal_for(agent)
            # A goal in the unseen inside of a rock: fly to where the unknown
            # can be entered, look in, and pick again (see `_frontier`).
            self.exploring.pop(aid, None)
            if self.tunnels.memory:
                pick = self._frontier(agent, order)
                if pick is not None:
                    self.exploring[aid] = pick[:2]
                    if pick[0] is None:  # every way in was just tried: wait a moment
                        self.results[aid] = PathResult(success=False)
                        self._no_route(aid)
                        done += 1
                        continue
                    goal = pick[2]
                    self.stats.explore_plans += 1
            record = self.record_focus_trace and aid == focus
            planner = self.planner
            if self.on_grid.get(aid, 0.0) > self.now:
                if self._rescue is None:
                    self._rescue = create_planner("weighted_a_star")
                planner = self._rescue
            key = (round(agent.pos.x * 2), round(agent.pos.y * 2), goal.x, goal.y, planner is self.planner)
            # incremental planners keep per-agent state, so they never share a result
            result = None if record or incremental else cache.get(key)
            gkey = (goal.x, goal.y)
            if result is None and not record and not incremental and SHARE_R > 0.0 and aid in self.ordered:
                for lpos, lres in leaders.get(gkey, ()):
                    if agent.pos.dist(lpos) > SHARE_R:
                        continue
                    if grid is None:
                        grid = plan_grid(sc.belief, agent.radius)
                    m = grid.cell_size * 1.5 if sc.belief.kind == "continuous" else 0.0
                    if grid.segment_blocked(agent.pos, lpos, m, m) or grid.segment_blocked(agent.pos, lres.path[1], m, 0.0):
                        continue
                    result = lres
                    self.stats.shared_plans += 1
                    if adopt is not None:
                        adopt(sc.belief, lres, aid, agent.pos, self.now)
                    break
            if result is None:
                t1 = time.perf_counter()
                budget = Budget(weight=self.config.w, record_trace=record, agent_id=aid, now=self.now)
                result = planner.plan(sc.belief, [agent.pos], goal, budget)
                if not result.runtime_ms:
                    result.runtime_ms = (time.perf_counter() - t1) * 1000.0
                cache[key] = result
                self._count_plan(result)
                if result.success and len(result.path) >= 2 and planner is self.planner:
                    leaders.setdefault(gkey, []).append((agent.pos, result))
            if aid in self.exploring and not self.jams and (not result.success or "retarget" in result.extra):
                # This planner finds no way to that frontier: try the next.
                bid, cell = self.exploring[aid]
                self.tunnels.memory[bid].skip(cell, self.now)
                cache.pop(key, None)
                self.dirty.insert(0, aid)
                continue
            self.ordered.discard(aid)
            self.results[aid] = result
            self.plan_gen[aid] = sc.belief.generation
            self.park_d.pop(aid, None)
            self.routes.pop(aid, None)
            self.route_base.pop(aid, None)
            if result.success and result.extra.get("portals"):
                route = PortalRoute(result.extra["portals"], result.extra.get("t_plan", self.now), goal, self.slots.get(aid, 0.5), agent.pos)
                route.truncated = bool(result.extra.get("truncated"))
                self.routes[aid] = route
                self.waypoints[aid] = route.points(self.now)
                rocks_of = getattr(self.planner, "route_rocks", None)
                if rocks_of is not None:
                    self.route_base[aid] = rocks_of(sc.belief, [agent.pos, *self.waypoints[aid]], self.now)
            elif result.success and len(result.path) >= 2:
                self.waypoints[aid] = list(result.path[1:])
            else:
                self.waypoints[aid] = []
                if not result.success and self.jams:
                    # A jam may close the only way to a goal (the mouth of a
                    # bay): then going round is impossible. Lift every jam and
                    # plan again at once; those spots are not marked again for JAM_S.
                    self._lift_jams()
                    cache.pop(key, None)
                    self.dirty.insert(0, aid)
                    continue
                if not result.success:
                    self.retry_at[aid] = self.now + RETRY_S
            done += 1
        if done:
            res = self.results.get(focus)
            self.plan_ms = res.runtime_ms if res else 0.0

    def _no_route(self, aid: int) -> None:
        self.waypoints[aid] = []
        self.routes.pop(aid, None)
        self.route_base.pop(aid, None)
        self.park_d.pop(aid, None)
        self.plan_gen[aid] = self.scenario.belief.generation
        self.retry_at[aid] = self.now + RETRY_S

    # ------------------------------------------------------- unseen tunnels

    def _frontier(self, agent, goal: Vec2) -> tuple | None:
        """Where to look for a way to `goal`: (body, frontier cell, point to fly
        to). None when no search is needed (the goal's place is known and there
        is a way to it) or nothing is left to find out; (None, None, None) when
        every reachable frontier is being left alone for a moment."""
        sc = self.scenario
        t = self.tunnels
        lost = t.unknown_at(goal, self.now) is not None
        round_goal, round_ship = t.holding(goal, self.now), t.holding(agent.pos, self.now)
        if not lost and (self.jams or not (round_goal or round_ship)):
            return None  # (a jam may be all that is in the way: planning lifts it)
        grid = plan_grid(sc.belief, agent.radius)
        region = regions(sc.belief, grid)
        here = nearest_open(grid, (agent.pos.x, agent.pos.y), ENTER_R)
        mine = int(region[here[1], here[0]]) if here is not None else 0
        if not lost:
            there = nearest_open(grid, (goal.x, goal.y), 1.0)
            if there is None or mine == 0 or region[there[1], there[0]] == mine:
                return None
        waiting = False
        # First round the goal; if none of that can be reached, the ship itself
        # is shut in by something unseen (it started inside a bay).
        for bodies in (round_goal, [b for b in round_ship if b not in round_goal]):
            best = None
            for bid in bodies:
                mem = t.memory[bid]
                cells, pts, rim, at, reg = self._ways_in(bid, mem, grid, region)
                ok = reg == mine
                for k in np.flatnonzero(ok).tolist():
                    until = mem.left_alone(cells[k])
                    if until > self.now:
                        ok[k] = False
                        waiting = waiting or until < math.inf
                open_ = np.flatnonzero(ok)
                if not len(open_):
                    continue
                cost = (np.linalg.norm(at[open_] - (agent.pos.x, agent.pos.y), axis=1)
                        + REST_WEIGHT * np.linalg.norm(pts[open_] - (goal.x, goal.y), axis=1) + RIM_COST * rim[open_])
                k = int(np.argmin(cost))
                if best is None or cost[k] < best[0]:
                    j = int(open_[k])
                    best = (float(cost[k]), bid, cells[j], Vec2(*at[j].tolist()))
            if best is not None:
                return best[1:]
        return (None, None, None) if waiting else None

    def _ways_in(self, bid: str, mem, grid, region) -> tuple:
        """A body's frontiers a ship can get to: cells, points, rim?, the open
        planning cell next to each and its region. Worked out once per map."""
        cache = self.scenario.belief.derived.setdefault("ways_in", {})
        hit = cache.get(bid)
        moved = mem.at(self.now)
        if hit is not None and hit[0] is grid and hit[1] == mem.version and hit[2] is mem and np.abs(hit[3] - moved).max() < 0.5:
            return hit[4]
        cells, pts, rim = mem.frontiers()
        pts = pts + moved
        at = [nearest_open(grid, p, ENTER_R) for p in pts]
        ok = [k for k, c in enumerate(at) if c is not None]
        xy = np.array([at[k] for k in ok], dtype=int).reshape(-1, 2)
        out = ([tuple(c) for c in cells[ok].tolist()], pts[ok], rim[ok], (xy + 0.5) * grid.cell_size, region[xy[:, 1], xy[:, 0]])
        cache[bid] = (grid, mem.version, mem, moved, out)
        return out

    def _watch_explorers(self) -> None:
        """Ships flying to a frontier pick again once it has been seen (often
        from far off, by any ship), or give it up when they are there and it
        still has not."""
        for agent in self.scenario.agents:
            aid = agent.id
            target = self.exploring.get(aid)
            if target is None or aid in self.dirty or self.now < self.explore_at.get(aid, 0.0):
                continue
            bid, cell = target
            mem = self.tunnels.memory.get(bid)
            there = not self.waypoints.get(aid)
            if bid is None:
                if self.retry_at.get(aid, 0.0) > self.now:
                    continue
            elif mem is not None and not mem.known[cell]:
                if not there:
                    continue
                mem.skip(cell, self.now)
            elif mem is not None and mem.dirty:
                continue  # seen, but not on the map yet: a moment more
            self.explore_at[aid] = self.now + EXPLORE_S
            self.dirty.append(aid)

    def _count_plan(self, result: PathResult) -> None:
        s = self.stats
        s.plans += 1
        s.plan_ms += result.runtime_ms
        s.expansions += result.expansions
        if not result.success:
            s.plan_failures += 1
        if s.edit_time is not None:
            s.plans_after_edit += 1
            s.plan_ms_after_edit += result.runtime_ms

    def _check_paths(self) -> None:
        """Queue agents whose route now crosses something the swarm has learned about."""
        sc = self.scenario
        assert sc is not None
        gen = sc.belief.generation
        grid = None
        route_rocks = getattr(self.planner, "route_rocks", None)
        every = float(self.config.check_every_s)
        for agent in sc.agents:
            aid = agent.id
            if aid in self.dirty:
                continue
            if every > 0.0:
                due = self.next_check.get(aid)
                if due is None:  # stagger: ships spread their checks over the interval
                    due = self.now + every * ((aid * 0.618034) % 1.0)
                if self.now < due:
                    self.next_check[aid] = due
                    continue
                self.next_check[aid] = self.now + every
            wps = self.waypoints.get(aid)
            if not wps and aid in self.exploring:
                continue  # `_watch_explorers` sees to it
            if not wps:
                if self.retry_at.get(aid, 0.0) <= self.now and self.plan_gen.get(aid) != gen:
                    d = agent.pos.dist(self.goal_for(agent))
                    park = self.park_d.get(aid)
                    # A parked ship stays parked when the map changes, unless it
                    # was pushed well away: its crowd still sits round the goal.
                    if d > ARRIVE_EPS and (park is None or d > park + PARK_SLACK):
                        self.dirty.append(aid)
                    else:
                        self.plan_gen[aid] = gen
                continue
            if self.plan_gen.get(aid) == gen:
                continue
            pts = [agent.pos, *wps]
            if route_rocks is not None and aid in self.route_base:
                # A gap route threads gaps that the grid's inflated cells can
                # shut, so the grid test below flagged ~90% of fresh gap routes
                # and every bit of new map info replanned them all. Flag one
                # only when a rock it did not touch at plan time now cuts it.
                if route_rocks(sc.belief, pts, self.now) <= self.route_base[aid]:
                    self.plan_gen[aid] = gen
                else:
                    self.dirty.append(aid)
                continue
            if grid is None:
                grid = plan_grid(sc.belief, agent.radius)
            margin = grid.cell_size * 1.5 if sc.belief.kind == "continuous" else 0.0
            last = len(pts) - 2
            if any(
                grid.segment_blocked(a, b, margin if i == 0 else 0.0, margin if i == last else 0.0)
                for i, (a, b) in enumerate(zip(pts, pts[1:]))
            ):
                self.dirty.append(aid)
            else:
                self.plan_gen[aid] = gen

    # ------------------------------------------------------------------ stepping

    def step(self, dt: float, sync_plans: bool = False) -> None:
        """Advance by `dt` seconds. `sync_plans` replans every queued agent now
        (headless runs) instead of spreading the work over frames."""
        sc = self.scenario
        assert sc is not None
        plan0, avoid0 = self.stats.plan_ms, self.avoid_ms
        self.now += dt
        world = sc.world
        before = {a.id: a.pos for a in sc.agents}
        self._move_agents(dt)
        if isinstance(world, ContinuousWorld):
            world.step_movers(dt)
            if self.movers:
                sync_mover_bodies(world, self.movers)
            if self.space is not None:
                self.space.step(dt)
                holonomic = self.chassis.holonomic
                for agent in sc.agents:
                    previous = agent.heading
                    agent.sync_from_body()
                    if not holonomic:
                        agent.heading = float(agent.body.angle)
                        continue
                    agent.heading = previous if self.chassis.name == "omni" else agent.heading
                    wps = self.waypoints.get(agent.id)
                    if wps:
                        agent.look_at(wps[0])
        for agent in sc.agents:
            self.stats.travelled[agent.id] = self.stats.travelled.get(agent.id, 0.0) + agent.pos.dist(before[agent.id])
        self._count_overlaps(dt)
        self._count_rock_contacts(dt)
        self.stats.active_ship_s += sum(1 for a in sc.agents if not self.arrived(a)) * dt
        if (
            self.config.changes == "slow_edit"
            and sc.pending_edit is not None
            and self.now >= self.config.edit_at
        ):
            self.apply_pending_edit(sync=sync_plans)
        if self.now >= self.next_churn:
            self.next_churn += float(self.config.churn_s)
            self.churn_order()
        self.reveal(periodic=True)
        if isinstance(world, ContinuousWorld) and self.config.jams:
            self._find_jams()
        if self.exploring:
            self._watch_explorers()
        self._check_paths()
        self._plan_dirty(None if sync_plans else PLAN_BUDGET_MS)
        for agent in sc.agents:
            if agent.id not in self.stats.arrived_at and self.arrived(agent):
                self.stats.arrived_at[agent.id] = self.now
                self.stats.trips.append(self.now - self.stats.order_at.get(agent.id, 0.0))
            if agent.id not in self.park_d and self.arrived(agent):
                self.park_d[agent.id] = agent.pos.dist(self.goal_for(agent))
        self.stats.frame_plan_ms.append(self.stats.plan_ms - plan0)
        self.stats.frame_avoid_ms.append(self.avoid_ms - avoid0)

    def _nowhere_s(self, clocks: dict, aid: int) -> float:
        """How long ship `aid` has stayed around one spot (`anchor` or `mill`)."""
        held = clocks.get(aid)
        return 0.0 if held is None else self.now - held[1]

    def _watch_nowhere(self, agent, wants: bool) -> None:
        for clocks, r in ((self.anchor, CREEP_R), (self.mill, MILL_R)):
            held = clocks.get(agent.id)
            if not wants:
                clocks.pop(agent.id, None)
            elif held is None or agent.pos.dist(held[0]) > r:
                clocks[agent.id] = (agent.pos, self.now)

    def _lift_jams(self) -> None:
        belief = self.scenario.belief
        for jid in list(self.jams):
            rec = belief.obstacles.get(jid)
            if rec is not None:
                self.no_jam.append((rec.position, self.now + JAM_S))
            belief.forget_obstacle(jid)
        self.jams.clear()

    def _find_jams(self) -> None:
        """Mark head-on blockages as temporary rocks, and drop expired ones
        (see JAM_*). Both changes bump the map, so routes are checked again."""
        sc = self.scenario
        belief = sc.belief
        for jid in [j for j, t in self.jams.items() if t <= self.now]:
            del self.jams[jid]
            belief.forget_obstacle(jid)
        if self.now < self.next_jam_check:
            return
        self.next_jam_check = self.now + JAM_CHECK_S
        held = [a for a in sc.agents if self.still_s.get(a.id, 0.0) >= JAM_STILL_S and not self.arrived(a)]
        creeping, milling = [], []
        if self.config.unstick:
            creeping = [a for a in sc.agents if self._nowhere_s(self.anchor, a.id) >= JAM_CREEP_S and not self.arrived(a)]
            milling = [a for a in sc.agents if self._nowhere_s(self.mill, a.id) >= MILL_S and not self.arrived(a)]
        if not held and not creeping and not milling:
            return
        reach = 2 * sc.agents[0].radius + JAM_TOUCH
        self.no_jam = [(p, t) for p, t in self.no_jam if t > self.now]
        spots = [rec.position for jid, rec in belief.obstacles.items() if is_jam(jid)] + [p for p, _ in self.no_jam]

        def mark(mid: Vec2, ships) -> None:
            self.n_jams += 1
            self.stats.jams += 1
            jid = f"{JAM_PREFIX}{self.n_jams}"
            verts = tuple(Vec2(mid.x + JAM_R * math.cos(t), mid.y + JAM_R * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 8, endpoint=False))
            belief.observe_obstacle(ObstacleRecord(jid, verts, mid, Vec2(0.0, 0.0), self.now))
            self.jam_spots = [(p, at) for p, at in self.jam_spots if self.now - at < JAM_MEMORY_S]
            again = sum(1 for p, _ in self.jam_spots if p.dist(mid) < 1.0) if self.config.unstick else 0
            self.jam_spots.append((mid, self.now))
            self.jams[jid] = self.now + JAM_S * min(JAM_AGAIN**again, JAM_MAX)
            spots.append(mid)
            for s in ships:
                self.still_s[s.id] = 0.0
                self.anchor.pop(s.id, None)
                self.mill.pop(s.id, None)
                if s.id not in self.dirty:
                    self.dirty.append(s.id)

        for a in milling:
            wps = self.waypoints.get(a.id)
            if not wps:
                continue
            d = wps[0] - a.pos
            spot = wps[0] if JAM_AHEAD <= d.length() <= MILL_R else a.pos + d.normalized() * JAM_AHEAD
            if all(spot.dist(p) >= 1.0 for p in spots):
                mark(spot, [a])
        slow = {a.id for a in creeping}
        for a in [*creeping, *(a for a in held if a.id not in slow)]:
            if a.id not in slow and self.still_s.get(a.id, 0.0) < JAM_ALONE_S:
                continue
            wa = Vec2(*self.wish.get(a.id, (0.0, 0.0)))
            if wa.length_sq() < 1e-6:
                continue
            ua = wa.normalized()
            ahead = a.pos + ua * JAM_AHEAD
            if any(ahead.dist(p) < 1.0 for p in spots):
                continue
            if any(o is not a and (o.pos - a.pos).dot(ua) > 0.0 and o.pos.dist(ahead) < 2 * a.radius + 0.3 for o in sc.agents):
                continue  # a ship in the way: a queue or a head-on meeting, not a rock
            mark(ahead, [a])
        held = [a for a in held if self.still_s.get(a.id, 0.0) >= JAM_STILL_S]
        for i, a in enumerate(held):
            wa = Vec2(*self.wish.get(a.id, (0.0, 0.0)))
            if wa.length_sq() < 1e-6:
                continue
            for b in held[i + 1 :]:
                d = b.pos - a.pos
                if d.length() > reach:
                    continue
                wb = Vec2(*self.wish.get(b.id, (0.0, 0.0)))
                if wb.length_sq() < 1e-6:
                    continue
                ua, ub = wa.normalized(), wb.normalized()
                # opposite wishes, and each ship has the other in front of it
                if ua.dot(ub) > -0.3 or d.dot(ua) <= 0.0 or d.dot(ub) >= 0.0:
                    continue
                mid = (a.pos + b.pos) * 0.5
                if any(mid.dist(p) < 2.0 for p in spots):
                    continue
                mark(mid, [a, b])

    def churn_order(self) -> int:
        """Give one random group a new goal (a player re-clicking). Returns the group."""
        sc = self.scenario
        assert sc is not None
        groups = sorted({a.group for a in sc.agents})
        group = self.churn_rng.choice(groups)
        world = sc.world
        np_rng = np.random.default_rng(self.churn_rng.randrange(1 << 30))
        if isinstance(world, GridWorld):
            goal = world.cell_center(world.sample_free(np_rng, margin=2))
        else:
            goal = world.sample_free(np_rng, radius=0.4, margin=2.0)
        self.order_goal(group, goal)
        self.stats.orders += 1
        return group

    def order_goal(self, group: int, goal: Vec2) -> None:
        """Send one group to `goal`. Its ships replan in the next steps."""
        sc = self.scenario
        assert sc is not None
        for agent in sc.agents:
            if agent.group != group:
                continue
            agent.goal = goal
            self.stats.arrived_at.pop(agent.id, None)
            self.stats.order_at[agent.id] = self.now
            self.results.pop(agent.id, None)
            self.waypoints[agent.id] = []
            self.routes.pop(agent.id, None)
            self.route_base.pop(agent.id, None)
            self.exploring.pop(agent.id, None)
            self.ordered.add(agent.id)
            if agent.id not in self.dirty:
                self.dirty.append(agent.id)
        forget = getattr(self.planner, "forget", None)
        if forget is not None:  # their old bookings would make the new routes dodge them
            forget(sc.belief, [a.id for a in sc.agents if a.group == group], self.now)
        sc.goals = tuple(dict.fromkeys(self.goal_for(a) for a in sc.agents))

    def run(self, max_time: float = 60.0, dt: float = 1.0 / 30.0) -> bool:
        """Step headless until every agent arrives or `max_time` passes. Returns success."""
        while self.now < max_time:
            if self.done and (self.config.changes != "slow_edit" or self.scenario.pending_edit is None):
                return True
            self.step(dt, sync_plans=True)
        return self.done

    @property
    def avoidance(self) -> str:
        if getattr(self.planner, "forces_avoidance", False):
            return "orca"
        return self.config.avoidance

    def _move_agents(self, dt: float) -> None:
        sc = self.scenario
        assert sc is not None
        world = sc.world
        agents = sc.agents
        pref = np.zeros((len(agents), 2))
        has_target = [False] * len(agents)
        mode = self.avoidance
        avoid = mode != "none" and (len(agents) > 1 or mode != "orca")
        parked = [a for a in agents if self.arrived(a)] if avoid else []
        chassis = self.chassis
        physical = chassis.name != "kinematic"
        # Ships with inertia cannot hit a point exactly: they count a waypoint as
        # reached a little further out (a car about one turning circle).
        pass_eps = WAYPOINT_EPS
        end_eps = WAYPOINT_EPS * 0.5
        if physical:
            end_eps = chassis.arrive_radius()
            pass_eps = max(end_eps, 0.9 if not chassis.holonomic else end_eps)
        for k, agent in enumerate(agents):
            wps = self.waypoints.get(agent.id) or []
            route = self.routes.get(agent.id)
            if route is not None and wps:
                # Portal steering: the route knows which gap is next and where this
                # ship's slot in it is now (the gap drifts with its rocks).
                left = route.remaining
                route.advance(agent.pos, self.now, max(pass_eps, 0.6))
                wps[:] = route.points(self.now, agent.pos)
                if avoid:
                    self._watch_progress(agent, wps)
                if route.truncated and left and not route.remaining and agent.id not in self.dirty:
                    self.dirty.append(agent.id)  # past the planned horizon: look further
            while len(wps) > 1 and agent.pos.dist(wps[0]) < pass_eps:
                wps.pop(0)
            if route is None and len(wps) > 1:
                self._skip_in_sight(agent, wps)
            if wps and agent.pos.dist(wps[0]) < end_eps:
                wps.pop(0)
            if physical and not avoid:
                while len(wps) > 1 and self._passed(agent.pos, wps[0], wps[1]):
                    wps.pop(0)
            if avoid and wps:
                # Pushed off the path by a neighbour: skip waypoints already passed
                # instead of walking back to them (that jams a crowd).
                while len(wps) > 1 and self._passed(agent.pos, wps[0], wps[1]):
                    wps.pop(0)
                # A crowd cannot all stand on one goal point: an agent on its last leg
                # that touches an agent already parked at the same goal has arrived
                # (the usual RTS "bump an arrived unit" rule).
                # Arrival also counts once the body covers the goal point, so the
                # first agent there is not boxed out by neighbours 0.1 short of it.
                # In a narrow tunnel the queue behind the parked ships bends round
                # corners, so a ship still a few waypoints short counts too, once
                # its route has at most QUEUE_REACH left.
                if len(wps) == 1 and agent.pos.dist(wps[0]) < max(agent.radius, end_eps):
                    wps.pop(0)
                elif agent.id not in self.exploring and self._touches_parked(agent, parked) and (len(wps) == 1 or _route_left(agent.pos, wps, QUEUE_REACH) <= QUEUE_REACH):
                    wps.clear()
                elif agent.id not in self.exploring and self._nowhere_s(self.anchor, agent.id) >= CREEP_S and self._touches_parked(agent, parked):
                    # The queue behind the parked ships can fill a dead-end
                    # tunnel for longer than QUEUE_REACH: its tail can never
                    # get nearer. One that has stopped getting anywhere counts
                    # too, if the parked ships could fill the rest of its route.
                    goal = self.goal_for(agent)
                    room = QUEUE_REACH + 2 * agent.radius * sum(1 for o in parked if self.goal_for(o).dist_sq(goal) < 1e-6)
                    if _route_left(agent.pos, wps, room) <= room:
                        wps.clear()
            if not wps:
                res = self.results.get(agent.id)
                if physical and res is not None and not res.success:
                    # No route (e.g. squeezed against a rock): when in doubt, drift
                    # towards the goal until the next retry finds one.
                    goal = self.goal_for(agent)
                    v = (goal - agent.pos).normalized() * (0.5 * chassis.params.max_speed)
                    pref[k] = (v.x, v.y)
                    has_target[k] = True
                continue
            target = self._round_rock(agent, wps[0], pass_eps)
            delta = target - agent.pos
            dist = delta.length()
            if chassis.holonomic:
                agent.look_at(target)
            if physical:
                speed = chassis.approach_speed(dist, self._corner_speed(agent.pos, wps))
            else:
                speed = min(AGENT_SPEED, dist / max(dt, 1e-6))
            v = delta.normalized() * speed
            pref[k] = (v.x, v.y)
            has_target[k] = True
        if self.config.unstick and physical and avoid and mode != "orca":
            for k, agent in enumerate(agents):
                self._watch_nowhere(agent, has_target[k])
        for k, agent in enumerate(agents):
            self.wish[agent.id] = (float(pref[k, 0]), float(pref[k, 1]))
        vel = pref
        self.orca_debug = None
        if avoid:
            pos = np.array([(a.pos.x, a.pos.y) for a in agents])
            cur = np.array([(a.vel.x, a.vel.y) for a in agents])
            active = np.array([not self.arrived(a) for a in agents])
            fid = self.focus_id()
            focus_k = next((k for k, a in enumerate(agents) if a.id == fid), 0)
            if mode == "orca":
                from swarmpathfinding.sim.orca import orca_step

                t0 = time.perf_counter()
                vel, self.orca_debug = orca_step(pos, cur, pref, active, agents[0].radius, AGENT_SPEED, dt, debug_agent=focus_k)
                self.avoid_ms += (time.perf_counter() - t0) * 1000.0
            else:
                vel, self.orca_debug = self._avoid_ships(mode, pos, cur, pref, active, focus_k, dt)
        blocked: set[int] = set()
        if avoid and mode != "orca" and self._rocks is not None and physical:
            for k, agent in enumerate(agents):
                if len(self._rocks.near(np.array([agent.pos.x, agent.pos.y]), agent.radius + 0.6)):
                    blocked.add(k)
        if physical:
            self.chassis_debug = {}
        for k, agent in enumerate(agents):
            vx, vy = float(vel[k, 0]), float(vel[k, 1])
            if agent.body is not None:
                if physical:
                    state = self.chassis_state.setdefault(agent.id, {})
                    self.chassis_debug[agent.id] = chassis.control(agent.body, agent.heading, state, (vx, vy), dt)
                    wx, wy = vx, vy
                    if k in blocked:
                        wx, wy = float(pref[k, 0]), float(pref[k, 1])  # held still by a rock VO: judge by the route's wish
                    self._watch_stuck(agent, has_target[k], wx, wy, dt)
                    # Held still against the route's wish (whatever avoidance said):
                    # rollout avoidance may then take a move it can stop from.
                    px, py = float(pref[k, 0]), float(pref[k, 1])
                    if has_target[k] and px * px + py * py > 1.0 and agent.vel.length_sq() < 0.09:
                        self.still_s[agent.id] = self.still_s.get(agent.id, 0.0) + dt
                    else:
                        self.still_s[agent.id] = 0.0
                else:
                    agent.body.velocity = (vx, vy)
                continue
            assert isinstance(world, GridWorld)
            if not has_target[k] and vx == 0.0 and vy == 0.0:
                agent.vel = Vec2(0.0, 0.0)
                continue
            step = Vec2(vx * dt, vy * dt)
            before = agent.pos
            moved = self._grid_move(world, agent.pos, step)
            if has_target[k] and step.length_sq() > 1e-12 and moved == before and agent.id not in self.dirty:
                # Walked into something: replan from here.
                self.dirty.append(agent.id)
            agent.pos = moved
            agent.vel = (moved - before) * (1.0 / max(dt, 1e-6))

    def _avoid_ships(self, mode, pos, cur, pref, active, focus_k, dt):
        """Rock-aware avoidance (sim/avoid.py). Rocks come from the shared belief."""
        from swarmpathfinding.sim import avoid as av

        sc = self.scenario
        agents = sc.agents
        chassis = self.chassis
        t0 = time.perf_counter()
        world = sc.world
        if isinstance(world, ContinuousWorld):
            rocks = av.Rocks.from_belief(sc.belief, self.now, (world.width, world.height))
        else:
            rocks = av.Rocks.from_belief_empty()
        self._rocks = rocks
        if float(self.config.tight_speed) > 0.0:
            pref = av.slow_near_rocks(pos, pref, active, rocks, agents[0].radius, float(self.config.tight_speed),
                                      float(self.config.tight_reach))
        heads = np.array([float(a.body.angle) if (a.body is not None and not chassis.holonomic) else a.heading for a in agents])
        radius = agents[0].radius
        # Staggered: each ship re-runs its avoidance avoid_hz times a second and
        # holds its last answer in between (a chassis reacts over ~0.25 s anyway).
        self.avoid_frame += 1
        every = max(1, int(round(1.0 / (max(float(self.config.avoid_hz), 0.1) * max(dt, 1e-6)))))
        due = np.array([(self.avoid_frame + k) % every == 0 or a.id not in self.avoid_prev for k, a in enumerate(agents)])
        if mode == "rollout":
            states = [self.chassis_state.get(a.id, {}) for a in agents]
            steers = np.array([st.get("steer", 0.0) for st in states])
            gears = np.array([st.get("gear", 1) for st in states], dtype=float)
            rev_ts = np.array([st.get("rev_t", 0.0) for st in states])
            prev = np.array([self.avoid_prev.get(a.id, (0.0, 0.0)) for a in agents])
            stalled = np.array([self.still_s.get(a.id, 0.0) >= av.STALL_S for a in agents])
            creep = np.array([self._nowhere_s(self.anchor, a.id) >= CREEP_S for a in agents])
            if creep.any():
                speed = np.maximum(np.hypot(pref[:, 0], pref[:, 1]), 1e-9)
                pref = np.where(creep[:, None], pref * np.minimum(1.0, CREEP_SPEED / speed)[:, None], pref)
                stalled = stalled | creep
            vel, dbg = av.rollout_step(pos, cur, pref, active, heads, steers, radius, chassis, rocks, debug_agent=focus_k, previous=prev, due=due,
                                       dirs=int(self.config.rollout_dirs), horizon=float(self.config.rollout_s),
                                       gears=gears, rev_ts=rev_ts, stalled=stalled)
        else:
            vel, dbg = av.lp_step(mode, pos, cur, pref, active, heads, radius, chassis, rocks, dt, debug_agent=focus_k, due=due)
        for k, a in enumerate(agents):
            if not active[k]:
                self.avoid_prev.pop(a.id, None)
            elif due[k]:
                self.avoid_prev[a.id] = (float(vel[k, 0]), float(vel[k, 1]))
            elif float(pref[k, 0]) == 0.0 and float(pref[k, 1]) == 0.0:
                vel[k] = (0.0, 0.0)
            else:
                vel[k] = self.avoid_prev[a.id]
        if dbg is None and self.avoid_dbg is not None and self.avoid_dbg.agent == focus_k:
            dbg = self.avoid_dbg  # focus ship was not due this frame: show its last answer
        self.avoid_dbg = dbg
        self.avoid_ms += (time.perf_counter() - t0) * 1000.0
        return vel, dbg

    def _watch_stuck(self, agent, has_target: bool, vx: float, vy: float, dt: float) -> None:
        """A ship that wants to move but has barely moved for STUCK_S seconds
        (pressed against a rock it was pushed onto) replans from where it is.
        "Wants" is the route's wish before avoidance: avoidance that holds a
        ship still in front of a rock is exactly the case to catch."""
        if has_target and vx * vx + vy * vy > 1.0 and agent.vel.length_sq() < 0.09:
            self.stats.stuck_s += dt
            t = self.stuck_s.get(agent.id, 0.0) + dt
            if t >= STUCK_S:
                if agent.id not in self.dirty:
                    self.dirty.append(agent.id)
                if agent.id not in self.anchor or self._nowhere_s(self.anchor, agent.id) >= BACK_UP_S:
                    self.chassis.unstick(self.chassis_state.setdefault(agent.id, {}))
                t = 0.0
            self.stuck_s[agent.id] = t
        else:
            self.stuck_s[agent.id] = 0.0

    def _skip_in_sight(self, agent, wps: list[Vec2]) -> None:
        """Head for the farthest path point in clear view, instead of the next
        one. A grid path is a chain of short legs; a ship pushed a little off it
        on open ground otherwise brakes and turns back to the nearest point.

        Clear = no rock the swarm remembers within a ship radius of the line.
        Checked about five times a second per ship, staggered."""
        sc = self.scenario
        if sc is None or sc.belief.kind != "continuous":
            return
        due = self._sight_due.get(agent.id, -1.0)
        if self.now < due:
            return
        self._sight_due[agent.id] = self.now + SIGHT_EVERY_S
        tree = self._sight_rocks()  # None: no rock known, all clear
        reach = agent.radius + SIGHT_MARGIN
        here = (agent.pos.x, agent.pos.y)
        far = 0
        for j in range(1, len(wps)):
            p = wps[j]
            if agent.pos.dist(p) > SIGHT_RANGE:
                break
            line = shapely.LineString([here, (p.x, p.y)])
            if tree is not None and len(tree.query(line, predicate="dwithin", distance=reach)):
                break
            far = j
        if far:
            del wps[:far]

    def _round_rock(self, agent, target: Vec2, eps: float) -> Vec2:
        """The point to steer at for `target`: the target itself, or, if a
        remembered rock lies on the straight line to it, a corner just off that
        rock from which both legs are clear. A gap route only says which gaps
        to pass; inside a triangle a rock's corner can still stick out between
        the ship and its next gap (cars without avoidance drove into it and
        stalled). Re-checked about five times a second. Only without
        rock-aware avoidance, which does this job itself."""
        sc = self.scenario
        if sc is None or sc.belief.kind != "continuous" or self.avoidance not in ("none", "orca"):
            return target  # rock-aware avoidance steers round rocks itself (doing both fought: 2/10 cars home)
        aid = agent.id
        held = self._detours.get(aid)
        if held is not None and (held[1].dist(target) > 0.5 or agent.pos.dist(held[0]) < eps):
            self._detours.pop(aid)  # reached the corner, or heading somewhere else now
            held = None
        if self.now < self._round_due.get(aid, -1.0):
            return held[0] if held is not None else target
        self._round_due[aid] = self.now + SIGHT_EVERY_S
        self._detours.pop(aid, None)
        tree = self._sight_rocks()
        if tree is None:
            return target
        reach = agent.radius + SIGHT_MARGIN
        here = (agent.pos.x, agent.pos.y)
        line = shapely.LineString([here, (target.x, target.y)])
        hits = tree.query(line, predicate="dwithin", distance=reach)
        if not len(hits):
            return target
        polys = tree.geometries
        # the blocking rock nearest the ship
        k_rock = min((int(i) for i in hits), key=lambda i: polys[i].distance(shapely.Point(here)))
        rock = polys[k_rock]
        ring = rock.buffer(reach + 0.25, quad_segs=2).exterior.coords
        best = None
        for x, y in ring:
            leg1 = shapely.LineString([here, (x, y)])
            leg2 = shapely.LineString([(x, y), (target.x, target.y)])
            # the first leg runs off the blocking rock (the ship may be pressed
            # against it): only other rocks count there
            if any(int(i) != k_rock for i in tree.query(leg1, predicate="dwithin", distance=agent.radius)):
                continue
            if len(tree.query(leg2, predicate="dwithin", distance=reach)):
                continue
            d = leg1.length + leg2.length
            if best is None or d < best[0]:
                best = (d, Vec2(float(x), float(y)))
        if best is None:
            return target  # no single corner clears it: leave it to the planner
        self._detours[aid] = (best[1], target)
        return best[1]

    def _watch_progress(self, agent, wps: list[Vec2]) -> None:
        """A ship on a gap route whose way left to go has not shrunk for
        NO_NEARER_S takes weighted A* routes for GRID_S seconds. Inside one
        triangle a gap route can cut a big rock's corner; avoidance then mills
        about there for good, and planning again gives the same route."""
        aid = agent.id
        goal = self.exploring.get(aid) or self.goal_for(agent)
        left = _route_left(agent.pos, wps, 1e9)
        held = self._nearest.get(aid)
        if held is None or held[0] != goal or left < held[1] - 0.5 or left > held[1] + 15.0:
            self._nearest[aid] = (goal, left, self.now)
        elif self.now - held[2] >= NO_NEARER_S:
            del self._nearest[aid]
            self.on_grid[aid] = self.now + GRID_S
            self.stats.grid_rescues += 1
            if aid not in self.dirty:
                self.dirty.append(aid)

    def _sight_rocks(self):
        sc = self.scenario
        b = sc.belief
        key = (b.generation, len(b.obstacles), round(self.now * 2))  # drifting rocks: every 0.5 s
        if self._sight_tree is None or self._sight_tree[0] != key:
            from swarmpathfinding.core.belief import planning_polygon

            polys = [planning_polygon(rec, self.now) for rec in b.obstacles.values() if len(rec.vertices) >= 3 and not is_jam(rec.id)]
            self._sight_tree = (key, shapely.STRtree(polys) if polys else None)
        return self._sight_tree[1]

    def _corner_speed(self, pos: Vec2, wps: list[Vec2]) -> float:
        """Speed a ship may still have at waypoint wps[0]: full speed for a
        straight continuation, slower the sharper the turn, zero at the end."""
        if len(wps) < 2:
            return 0.0
        a = (wps[0] - pos).normalized()
        b = (wps[1] - wps[0]).normalized()
        return self.chassis.corner_speed(a.dot(b))  # cos of the turn: 1 straight on, -1 U-turn

    @staticmethod
    def _passed(pos: Vec2, w0: Vec2, w1: Vec2) -> bool:
        """Is `pos` already beyond waypoint w0 on the leg to w1 (and still near
        it, so a waypoint across a wall is never skipped)?"""
        leg = w1 - w0
        off = pos - w0
        return off.length_sq() < 1.0 and off.x * leg.x + off.y * leg.y > 0.0

    def _touches_parked(self, agent, parked: list) -> bool:
        goal = self.goal_for(agent)
        reach = (2 * agent.radius + 0.1) ** 2
        return any(
            other.pos.dist_sq(agent.pos) <= reach and self.goal_for(other).dist_sq(goal) < 1e-6
            for other in parked
        )

    def _count_overlaps(self, dt: float) -> None:
        sc = self.scenario
        assert sc is not None
        live = [a for a in sc.agents if not self.arrived(a)]
        if len(live) < 2:
            return
        pos = np.array([(a.pos.x, a.pos.y) for a in live])
        d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
        lim = (2 * live[0].radius * 0.95) ** 2
        touching = np.triu(d2 < lim, 1)
        pairs = int(np.count_nonzero(touching))
        self.stats.overlap_s += pairs * dt
        ids = [a.id for a in live]
        now_pairs = {(ids[i], ids[j]) for i, j in zip(*np.nonzero(touching))}
        self.stats.ship_hits += len(now_pairs - self._touching_pairs)
        self._touching_pairs = now_pairs

    def _count_rock_contacts(self, dt: float) -> None:
        sc = self.scenario
        world = sc.world
        if not isinstance(world, ContinuousWorld) or not world.obstacles:
            return
        live = [a for a in sc.agents if not self.arrived(a)]
        if not live:
            return
        rocks = shapely.multipolygons([o.polygon for o in world.obstacles])
        pts = shapely.points([(a.pos.x, a.pos.y) for a in live])
        d = shapely.distance(pts, rocks)
        touching = {a.id for a, di in zip(live, d) if di < a.radius + 0.02}
        self.stats.rock_contact_s += len(touching) * dt
        self.stats.rock_hits += len(touching - self._touching_rocks)
        self._touching_rocks = touching

    def _grid_move(self, world: GridWorld, pos: Vec2, step: Vec2) -> Vec2:
        """Move on the true grid; a wall stops the agent (and is felt, i.e. remembered)."""
        sc = self.scenario
        assert sc is not None
        for candidate in (pos + step, pos + Vec2(step.x, 0.0), pos + Vec2(0.0, step.y)):
            cell = world.world_to_cell(candidate)
            if not world.is_blocked(cell):
                return candidate
            sc.belief.observe_cells([cell], world, self.now)
        return pos

    # ------------------------------------------------------------------ edits

    def after_edit(self, sync: bool = True) -> None:
        if self.stats.edit_time is None:
            self.stats.edit_time = self.now
        self.sync_physics()
        self.vision_cache.clear()
        self.reveal()
        self.replan_all(sync=sync)

    def apply_pending_edit(self, sync: bool = True) -> bool:
        assert self.scenario is not None
        if apply_pending_edit(self.scenario):
            self.after_edit(sync=sync)
            return True
        return False

    def set_cell(self, cell: Cell, blocked: bool, sync: bool = True) -> bool:
        world = self.scenario.world if self.scenario else None
        if not isinstance(world, GridWorld):
            return False
        changed = world.punch_wall(cell) if blocked else world.delete_wall(cell)
        if changed:
            self.after_edit(sync=sync)
        return changed

    def add_box(self, center: Vec2, half: float = 1.2, sync: bool = True) -> str | None:
        world = self.scenario.world if self.scenario else None
        if not isinstance(world, ContinuousWorld):
            return None
        poly = box(center.x - half, center.y - half, center.x + half, center.y + half)
        oid = f"user{world.generation}"
        world.add_obstacle(PolygonObstacle(id=oid, polygon=poly))
        self.after_edit(sync=sync)
        return oid

    def remove_obstacle_at(self, point: Vec2, sync: bool = True) -> bool:
        world = self.scenario.world if self.scenario else None
        if not isinstance(world, ContinuousWorld):
            return False
        p = Point(point.x, point.y)
        for obs in reversed(world.obstacles):
            if obs.polygon.contains(p):
                world.remove_obstacle(obs.id)
                self.after_edit(sync=sync)
                return True
        return False

    def reshape_rock(self, obstacle_id: str, polygon: Polygon, sync: bool = True) -> bool:
        """Change a rock's true outline (a tunnel falls in, or a new one opens).
        Under fog the fleet keeps its old picture until a ship looks again."""
        world = self.scenario.world if self.scenario else None
        if not isinstance(world, ContinuousWorld):
            return False
        for k, obs in enumerate(world.obstacles):
            if obs.id == obstacle_id:
                world.obstacles[k] = PolygonObstacle(obs.id, polygon, obs.velocity, obs.body)
                world.invalidate()
                if self.space is not None and obs.id in self.obstacle_bodies:
                    remove_obstacle_body(self.space, self.obstacle_bodies.pop(obs.id))
                    self.movers.pop(obs.id, None)
                self.after_edit(sync=sync)
                return True
        return False

    def sync_physics(self) -> None:
        """Keep pymunk bodies in step with the obstacle list after adds / deletes."""
        sc = self.scenario
        if self.space is None or sc is None or not isinstance(sc.world, ContinuousWorld):
            return
        live = {obs.id: obs for obs in sc.world.obstacles}
        for oid in [oid for oid in self.obstacle_bodies if oid not in live]:
            remove_obstacle_body(self.space, self.obstacle_bodies.pop(oid))
            self.movers.pop(oid, None)
        for oid, obs in live.items():
            if oid in self.obstacle_bodies:
                continue
            entry = add_obstacle_body(self.space, obs)
            if entry is not None:
                self.obstacle_bodies[oid] = entry
                if entry[1] is not None:
                    self.movers[oid] = entry[1]

    def set_goal(self, point: Vec2, sync: bool = True) -> None:
        sc = self.scenario
        assert sc is not None
        sc.goal = point
        sc.goals = (point,)
        for agent in sc.agents:
            agent.goal = point
            agent.look_at(point)
        self.stats.arrived_at.clear()
        self.replan_all(sync=sync)


def _route_left(pos: Vec2, wps: list[Vec2], cap: float) -> float:
    """Length of the route from pos through wps (stops counting past cap)."""
    total = 0.0
    prev = pos
    for w in wps:
        total += prev.dist(w)
        if total > cap:
            return total
        prev = w
    return total


def _convex_blockers(world: ContinuousWorld) -> tuple[list, list[int] | None]:
    """The rocks as convex shapely polygons for vision, and which rock each one
    belongs to (None when every rock is convex: one polygon per rock, as is)."""
    polys = [obs.polygon for obs in world.obstacles]
    out: list = []
    owner: list[int] = []
    for i, poly in enumerate(polys):
        parts = piece_polygons(poly)
        out.extend(parts)
        owner.extend([i] * len(parts))
    return (polys, None) if len(out) == len(polys) else (out, owner)


def _ghost_centroid(belief: BeliefMap, rec: ObstacleRecord, now: float) -> tuple[float, float]:
    """Centroid of the record's coasted ghost: the outline's centroid (cached
    per observed outline) moved along with it. For a concave rock whose
    centroid lies outside it (in a U's bay) a point inside the rock is used,
    so seeing into the empty bay does not make the fleet forget the rock."""
    cache = belief.derived.setdefault("ghost_centroids", {})
    hit = cache.get(rec.id)
    if hit is None or hit[0] is not rec.vertices:
        poly = Polygon([(v.x, v.y) for v in rec.vertices])
        c = poly.centroid
        if len(rec.vertices) > 3 and poly.is_valid and not poly.contains(c):
            c = poly.representative_point()
        hit = cache[rec.id] = (rec.vertices, c.x - rec.position.x, c.y - rec.position.y)
    pos = rec.ghost_position(now)
    return pos.x + hit[1], pos.y + hit[2]


def _record(obs: PolygonObstacle, now: float) -> ObstacleRecord:
    return ObstacleRecord(
        id=obs.id,
        vertices=obs.vertices(),
        position=obs.position,
        velocity=obs.velocity,
        last_seen_time=now,
    )

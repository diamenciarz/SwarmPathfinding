"""Hybrid planner: the gap graph in open space, weighted A* through dense fields.

The comparison in docs/08 found neither planner simply better. The gap graph
is cheaper on sparse fields and in caves, and finds shorter routes round
concave rocks. Weighted A* is cheaper inside dense fields (many small rocks
per area), where the gap graph has many gaps to measure. So each plan picks
one by how crowded with rocks the way ahead is:

- Sample the straight line from the ship to its goal every DENSITY_STEP units.
- At each sample, count believed rocks whose centre lies within DENSITY_R.
- If any sample has more than DENSE rocks per 100 square units, the route
  crosses a dense field and weighted A* plans it; otherwise the gap graph does.

Rock count, not covered area, is the measure because the gap graph's cost
grows with the number of gaps, i.e. with rocks; one huge cave rock is cheap
for it, a swarm of pebbles is not. Thresholds come from the maps (docs/08):
sparse asteroids peak at ~5 rocks per 100 u² (drift can clump them to 6-7),
belt cores reach 8-17. At 6 some sparse plans went to A* for nothing.

Each ship's plan is wholly one planner's: fleet routes stay with A*, highways
and gap traffic with the gap graph. A ship replans when the map changes
under its route, and then the choice is made again from where it is, so a
ship that leaves a belt goes back to the gap graph on its next plan.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from swarmpathfinding.core.capabilities import adapted, designed
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.core.protocols import BasePathfinder, EmptyDebugLayer
from swarmpathfinding.core.registry import register
from swarmpathfinding.core.results import Budget, PathResult
from swarmpathfinding.planners.best_first import WeightedAStarPlanner
from swarmpathfinding.planners.gap_graph import GapGraphPlanner

DENSITY_R = 5.0  # radius of the area counted round each sample of the line
DENSITY_STEP = 2.0  # spacing of the samples along the line
DENSE = 8.0  # rocks per 100 square units above which a field counts as dense


def rock_centres(belief: Any, now: float) -> np.ndarray:
    """Believed rock centres at time `now`, shape (n, 2). Positions and
    velocities are gathered once per map generation; drift is applied here."""
    key = ("rock_centres", belief.generation)
    cached = belief.derived.get(key)
    if cached is None:
        for k in [k for k in belief.derived if isinstance(k, tuple) and k and k[0] == "rock_centres"]:
            del belief.derived[k]
        recs = list(belief.obstacles.values())
        pos = np.array([(r.position.x, r.position.y) for r in recs], float).reshape(-1, 2)
        vel = np.array([(r.velocity.x, r.velocity.y) for r in recs], float).reshape(-1, 2)
        seen = np.array([r.last_seen_time for r in recs], float)
        moving = bool(np.any(vel))
        cached = belief.derived[key] = (pos, vel, seen, moving)
    pos, vel, seen, moving = cached
    if not moving:
        return pos
    return pos + vel * np.maximum(0.0, now - seen)[:, None]


def peak_density(centres: np.ndarray, a: Vec2, b: Vec2) -> float:
    """Most rocks per 100 square units within DENSITY_R of any sample of the line a-b."""
    if len(centres) == 0:
        return 0.0
    length = a.dist(b)
    n = max(2, int(math.ceil(length / DENSITY_STEP)) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    pts = np.array([a.x, a.y]) * (1.0 - t) + np.array([b.x, b.y]) * t
    # only rocks near the line's box can count
    lo = pts.min(0) - DENSITY_R
    hi = pts.max(0) + DENSITY_R
    near = centres[np.all((centres >= lo) & (centres <= hi), axis=1)]
    if len(near) == 0:
        return 0.0
    d2 = ((pts[:, None, :] - near[None, :, :]) ** 2).sum(2)
    count = (d2 <= DENSITY_R * DENSITY_R).sum(1).max()
    return 100.0 * float(count) / (math.pi * DENSITY_R * DENSITY_R)


@register("hybrid")
class HybridPlanner(BasePathfinder):
    name = "hybrid"
    label = "hybrid (gap graph + A*)"
    summary = (
        "Picks a planner per plan by how crowded with rocks the way ahead is: the gap graph in open space and "
        "caves (cheap there, shorter routes round concave rocks), weighted A* when the straight line to the goal "
        "crosses a dense field (many small rocks per area), where A* is cheaper."
    )
    uses_weight = True
    records_trace = False
    overlays = (
        "the planner that made the focus ship's route: its own overlay",
        "the straight line to the goal the choice was made on: orange = dense field, A*; teal = gap graph",
    )
    capabilities = {
        ("world", "continuous"): designed("gap graph in sparse space, weighted A* through dense fields"),
        ("world", "grid"): adapted("grid worlds have no rocks to count: always weighted A*"),
        ("knowledge", "fog"): designed("only believed rocks count; a field found later triggers a replan that chooses again"),
        ("changes", "slow_edit"): adapted("each planner handles edits as it does alone"),
        ("changes", "movers"): adapted("rock centres are counted where they have drifted to; the A* part replans drift as A* does"),
        ("agents", "crowd"): designed("fleet routes (A*) and highways with gap traffic (gap graph), and route sharing on group orders"),
    }

    def __init__(self, agent_radius: float = 0.35, weight: float = 1.0):
        self.agent_radius = agent_radius
        self.gap = GapGraphPlanner(agent_radius=agent_radius)
        self.grid = WeightedAStarPlanner(weight=weight, agent_radius=agent_radius)
        self.picks = {"gap": 0, "grid": 0}

    # the sim reads these as reuse statistics of the gap graph
    @property
    def table_hits(self) -> int:
        return self.gap.table_hits

    @property
    def table_misses(self) -> int:
        return self.gap.table_misses

    def choose(self, belief: Any, start: Vec2, goal: Vec2, now: float) -> tuple[str, float]:
        """('gap' or 'grid', peak rock density on the straight line)."""
        if belief.kind != "continuous":
            return "grid", 0.0
        dens = peak_density(rock_centres(belief, now), start, goal)
        return ("grid" if dens > DENSE else "gap"), dens

    def plan(self, belief: Any, starts: Sequence[Vec2], goal: Vec2, budget: Budget | None = None) -> PathResult:
        now = getattr(budget, "now", 0.0) if budget is not None else 0.0
        pick, dens = self.choose(belief, starts[0], goal, now)
        self.picks[pick] += 1
        if pick == "grid":
            # a ship moving into a dense field drops its gap bookings
            me = getattr(budget, "agent_id", None)
            if me is not None and me in self.gap._booked:
                self.gap.forget(belief, [me], now)
            result = self.grid.plan(belief, starts, goal, budget)
        else:
            result = self.gap.plan(belief, starts, goal, budget)
        result.extra["hybrid"] = (pick, dens, (starts[0], goal))
        return result

    def route_rocks(self, belief: Any, pts: Sequence[Vec2], now: float) -> frozenset:
        return self.gap.route_rocks(belief, pts, now)

    def forget(self, belief: Any, ships, now: float) -> None:
        self.gap.forget(belief, ships, now)

    def adopt(self, belief: Any, result: PathResult, me, pos: Vec2, now: float) -> None:
        if "booking" in result.extra:
            self.gap.adopt(belief, result, me, pos, now)

    def debug_layer(self):
        return EmptyDebugLayer()

    @staticmethod
    def draw_overlay(surface, camera, result, blocked=None) -> None:
        """The overlay of the planner that made this route, then the straight
        line to the goal that the choice was made on: orange when it crossed a
        dense field (weighted A*), teal when it did not (gap graph)."""
        import pygame

        info = result.extra.get("hybrid")
        if info is None:
            return
        pick, _dens, (a, b) = info
        cls = WeightedAStarPlanner if pick == "grid" else GapGraphPlanner
        cls.draw_overlay(surface, camera, result, blocked)
        col = (255, 150, 40) if pick == "grid" else (60, 200, 190)
        pygame.draw.line(surface, col, camera.local(a), camera.local(b), 1)

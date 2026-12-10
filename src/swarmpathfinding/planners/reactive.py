"""Baselines with (almost) no long-range planning.

- ``direct``: no planning at all. Every ship heads straight at the goal and
  the local layers (avoidance, physics, the stuck detector) do the rest. This
  answers "how much does a long-range plan buy us at all?".
- ``tangent_bug``: the motion-to-goal rule of TangentBug (Kamon, Rimon &
  Rivlin): head straight at the goal; if a remembered rock within sensor
  range blocks that line, head for the corner of that rock that minimises
  distance-to-corner + corner-to-goal, then on to the goal. One step of
  lookahead, no graph. (The boundary-following mode for traps is left out:
  sparse convex rocks do not make traps.)
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from swarmpathfinding.core.belief import BeliefMap
from swarmpathfinding.core.capabilities import adapted, cannot, designed
from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.core.protocols import BasePathfinder, EmptyDebugLayer
from swarmpathfinding.core.registry import register
from swarmpathfinding.core.results import Budget, PathResult

CLEAR = 0.15
CORNER = 0.25  # corners sit this far outside the grown rock
SENSOR = 12.0


@register("direct")
class DirectPlanner(BasePathfinder):
    name = "direct"
    label = "direct (no planning)"
    summary = "No planning: straight at the goal. Avoidance, physics and the stuck detector do all the work."
    capabilities = {
        ("world", "grid"): adapted("walks into walls and slides along them"),
        ("world", "continuous"): adapted("relies entirely on local avoidance to get round rocks"),
        ("knowledge", "fog"): designed("needs no map at all"),
        ("changes", "movers"): designed("nothing to go stale"),
    }

    def debug_layer(self):
        return EmptyDebugLayer()

    def plan(self, belief: Any, starts: Sequence[Vec2], goal: Vec2, budget: Budget | None = None) -> PathResult:
        if not starts:
            return PathResult(success=False)
        start = starts[0]
        return PathResult(path=(start, goal), cost=start.dist(goal), success=True, expansions=0)


@register("tangent_bug")
class TangentBugPlanner(BasePathfinder):
    name = "tangent_bug"
    label = "TangentBug (one step)"
    summary = (
        "Straight at the goal; if a remembered rock within 12 units blocks the line, go via that rock's corner "
        "that makes the trip shortest. One step of lookahead, no graph."
    )
    overlays = ("blocking rock", "candidate corners")
    capabilities = {
        ("world", "grid"): cannot("merged grid walls are not convex rocks; corners would lead into dead ends"),
        ("world", "continuous"): designed("convex rocks: going round the blocking one is enough"),
        ("knowledge", "fog"): designed("only needs what is near"),
        ("changes", "movers"): adapted("uses rocks where they were last seen; replans when the line is blocked"),
        ("agents", "crowd"): adapted("one tiny plan per ship"),
    }

    def __init__(self, agent_radius: float = 0.35, sensor: float = SENSOR):
        self.agent_radius = agent_radius
        self.sensor = sensor
        # ship -> (where it last planned, corner it picked): a ship that replans
        # from the same spot is stuck on that corner, so it tries another one
        self.last: dict[object, tuple[np.ndarray, np.ndarray]] = {}

    def debug_layer(self):
        return EmptyDebugLayer()

    def plan(self, belief: Any, starts: Sequence[Vec2], goal: Vec2, budget: Budget | None = None) -> PathResult:
        if not starts or not isinstance(belief, BeliefMap) or belief.kind != "continuous":
            return PathResult(success=False)
        start = starts[0]
        s = np.array([start.x, start.y])
        g = np.array([goal.x, goal.y])
        eye = Point(s)
        grown = []
        for rec in belief.obstacles.values():
            if len(rec.vertices) < 3:
                continue
            poly = shapely.Polygon([(v.x, v.y) for v in rec.vertices])
            if poly.distance(eye) <= self.sensor:
                grown.append(poly.buffer(self.agent_radius + CLEAR, quad_segs=2))
        line = LineString([s, g])
        sensed = line.intersection(eye.buffer(self.sensor)) if np.linalg.norm(g - s) > self.sensor else line
        hits = [p for p in grown if p.intersects(sensed) and not p.contains(eye)]
        extra: dict[str, Any] = {}
        if not hits:
            return PathResult(path=(start, goal), cost=start.dist(goal), success=True, expansions=1, extra=extra)
        first = min(hits, key=lambda p: p.distance(eye))
        corners = np.asarray(first.buffer(CORNER - CLEAR, join_style="mitre").exterior.coords)[:-1]
        others = [p for p in grown if p is not first]
        best, best_cost = None, np.inf
        aid = getattr(budget, "agent_id", None)
        banned = None
        prev = self.last.get(aid) if aid is not None else None
        if prev is not None and np.linalg.norm(prev[0] - s) < 0.5:
            banned = prev[1]
        for c in corners:
            if banned is not None and np.linalg.norm(c - banned) < 0.3:
                continue
            seg = LineString([s, c])
            if any(p.intersects(seg) and not p.contains(eye) for p in others) or first.crosses(seg) and first.intersection(seg).length > 1e-3:
                continue
            cost = float(np.linalg.norm(c - s) + np.linalg.norm(g - c))
            if cost < best_cost:
                best, best_cost = c, cost
        extra["blocking"] = first
        extra["corners"] = corners
        if best is None:
            return PathResult(path=(start,), success=False, expansions=1, extra=extra)
        if aid is not None:
            self.last[aid] = (s, best)
        corner = Vec2(float(best[0]), float(best[1]))
        return PathResult(path=(start, corner, goal), cost=best_cost, success=True, expansions=len(corners), extra=extra)

    @staticmethod
    def draw_overlay(surface, camera, result, blocked=None) -> None:
        import pygame

        ex = result.extra
        poly = ex.get("blocking")
        if poly is not None:
            pts = [camera.local(Vec2(x, y)) for x, y in poly.exterior.coords]
            pygame.draw.polygon(surface, (240, 120, 90), pts, 2)
        for x, y in ex.get("corners", []):
            pygame.draw.circle(surface, (240, 200, 90), camera.local(Vec2(float(x), float(y))), 3, 1)

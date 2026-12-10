"""Portal steering: each ship aims at its own slot across each planned gap.

A planner that returns `extra["portals"]` (the gap graph) gives a list of gap
segments, each with the velocities of the two rocks that bound it. The ship
does not chase one shared point: it aims at a point a fixed fraction `slot`
of the way across the gap, so a group spreads over the gap's width instead
of queueing on one corner. The gap's ends move with their rocks, so the slot
point tracks a gap that is drifting.

A gap counts as passed once the ship is on its far side (the side the next
target is on) and roughly within the gap's span, or close to its slot point.
"""

from __future__ import annotations

import numpy as np

from swarmpathfinding.core.geom import Vec2

EDGE_MARGIN = 0.15  # slots use the middle 70 % of a gap


def slot_fraction(rank: int) -> float:
    """Spread ranks 0, 1, 2, ... over a gap (golden-ratio sequence, 0.5 first)."""
    return EDGE_MARGIN + (1.0 - 2 * EDGE_MARGIN) * ((0.5 + rank * 0.6180339887) % 1.0)


class PortalRoute:
    def __init__(self, portals: list, t_plan: float, tail: Vec2, slot: float):
        self.portals = [(np.asarray(p, float), np.asarray(q, float), np.asarray(va, float), np.asarray(vb, float)) for p, q, va, vb, *_ in portals]
        self.t_plan = t_plan
        self.tail = np.array([tail.x, tail.y])
        self.slot = slot
        self.k = 0  # next portal to pass
        self.truncated = False  # the plan stopped at its horizon: replan once it is used up

    @property
    def remaining(self) -> int:
        return len(self.portals) - self.k

    def ends(self, i: int, now: float) -> tuple[np.ndarray, np.ndarray]:
        p, q, va, vb = self.portals[i]
        dt = now - self.t_plan
        return p + va * dt, q + vb * dt

    def slot_point(self, i: int, now: float) -> np.ndarray:
        p, q = self.ends(i, now)
        return p + (q - p) * self.slot

    def points(self, now: float, pos: Vec2 | None = None) -> list[Vec2]:
        """Targets still ahead: slot points, then the tail (goal). With `pos`,
        string-pulled: skip slot points the ship can head past directly
        because the straight line to a later one already threads every gap
        in between (like the funnel algorithm, but per ship and per slot)."""
        start = self.k
        if pos is not None:
            start = self.lookahead(np.array([pos.x, pos.y]), now)
        pts = [self.slot_point(i, now) for i in range(start, len(self.portals))]
        return [Vec2(float(x), float(y)) for x, y in pts] + [Vec2(float(self.tail[0]), float(self.tail[1]))]

    def lookahead(self, x: np.ndarray, now: float) -> int:
        """Index of the farthest target (len = the tail) reachable in a straight
        line from x through every gap before it."""
        n = len(self.portals)
        best = self.k
        for j in range(self.k + 1, n + 1):
            target = self.slot_point(j, now) if j < n else self.tail
            if all(_threads(x, target, *self.ends(i, now)) for i in range(self.k, j)):
                best = j
            else:
                break
        return best

    def advance(self, pos: Vec2, now: float, eps: float) -> None:
        x = np.array([pos.x, pos.y])
        while self.k < len(self.portals):
            p, q = self.ends(self.k, now)
            target = self.slot_point(self.k + 1, now) if self.k + 1 < len(self.portals) else self.tail
            if np.linalg.norm(x - (p + (q - p) * self.slot)) < eps or _beyond(x, p, q, target):
                self.k += 1
            else:
                break


def _threads(a: np.ndarray, b: np.ndarray, p: np.ndarray, q: np.ndarray, margin: float = 0.1) -> bool:
    """Does segment a-b cross gap p-q within its inner (1 - 2 margin) part?"""
    d = b - a
    e = q - p
    den = d[0] * e[1] - d[1] * e[0]
    if abs(den) < 1e-12:
        return False
    w = p - a
    t = (w[0] * e[1] - w[1] * e[0]) / den  # along a-b
    u = (w[0] * d[1] - w[1] * d[0]) / den  # along p-q
    return -1e-9 <= t <= 1.0 + 1e-9 and margin <= u <= 1.0 - margin


def _beyond(x: np.ndarray, p: np.ndarray, q: np.ndarray, target: np.ndarray) -> bool:
    d = q - p
    n2 = float(d @ d)
    if n2 < 1e-12:
        return False
    t = float((x - p) @ d) / n2
    if t < -0.5 or t > 1.5:
        return False  # far off to the side: not through this gap
    side_x = d[0] * (x[1] - p[1]) - d[1] * (x[0] - p[0])
    side_t = d[0] * (target[1] - p[1]) - d[1] * (target[0] - p[0])
    return side_x * side_t > 0.0

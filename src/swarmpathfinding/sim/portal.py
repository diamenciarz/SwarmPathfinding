"""Portal steering: each ship aims at its own slot across each planned gap.

A planner that returns `extra["portals"]` (the gap graph) gives a list of gap
segments, each with the velocities of the two rocks that bound it. The ship
does not chase one shared point: it aims at a point a fixed fraction `slot`
of the way across the gap, so a group spreads over the gap's width instead
of queueing on one corner. The gap's ends move with their rocks, so the slot
point tracks a gap that is drifting.

Where across a gap: first the taut route through all the gaps is found (the
funnel algorithm), which says where the shortest line crosses each gap. Each
ship's slot is then spread around that crossing, by at most SPREAD in total,
and never past the gap's middle 70 %. (Spreading a group over the whole
width of a 20-unit gap made routes ~1.5x longer than the straight line.)

A gap counts as passed once the ship is on its far side (the side the next
target is on) and roughly within the gap's span, or close to its slot point.
"""

from __future__ import annotations

import itertools

import numpy as np

from swarmpathfinding.core.geom import Vec2

EDGE_MARGIN = 0.15  # slots use the middle 70 % of a gap
SPREAD = 2.5  # world units: a group fans out over at most this much of a wide gap
AIM_ROOM = 0.15  # a ship aims at least this far from either end of a gap, where it fits


def slot_fraction(rank: int) -> float:
    """Spread ranks 0, 1, 2, ... over a gap (golden-ratio sequence, 0.5 first)."""
    return EDGE_MARGIN + (1.0 - 2 * EDGE_MARGIN) * ((0.5 + rank * 0.6180339887) % 1.0)


class PortalRoute:
    def __init__(self, portals: list, t_plan: float, tail: Vec2, slot: float, start: Vec2 | None = None):
        self.portals = [(np.asarray(p, float), np.asarray(q, float), np.asarray(va, float), np.asarray(vb, float)) for p, q, va, vb, *_ in portals]
        # Optional 6th field: a point on the far side of the portal (moving with
        # its first end), for portals whose far side is not where the next
        # target lies (into and out of a concave rock's pocket).
        self.far = [np.asarray(x[5], float) if len(x) > 5 and x[5] is not None else None for x in portals]
        self.t_plan = t_plan
        self.tail = np.array([tail.x, tail.y])
        self.slot = slot
        self.k = 0  # next portal to pass
        self.truncated = False  # the plan stopped at its horizon: replan once it is used up
        self.start = None if start is None else np.array([start.x, start.y], float)
        self.fracs = self._fractions(t_plan)

    @property
    def remaining(self) -> int:
        return len(self.portals) - self.k

    def ends(self, i: int, now: float) -> tuple[np.ndarray, np.ndarray]:
        p, q, va, vb = self.portals[i]
        dt = now - self.t_plan
        return p + va * dt, q + vb * dt

    def slot_point(self, i: int, now: float) -> np.ndarray:
        p, q = self.ends(i, now)
        return p + (q - p) * self.fracs[i]

    def _fractions(self, now: float) -> list[float]:
        """Per gap: how far across it this ship aims (0 at p, 1 at q)."""
        n = len(self.portals)
        if n == 0:
            return []
        if self.start is None:
            return [self.slot] * n
        ends = [self.ends(i, now) for i in range(n)]
        # Keep the aim point AIM_ROOM clear of both rocks where the gap allows
        # (the planner's gaps reach to within a ship radius + 0.03 of the rocks);
        # a gap too tight for that is aimed at its middle.
        los = []
        for p, q in ends:
            w = max(float(np.linalg.norm(q - p)), 1e-6)
            los.append(min(0.5, max(EDGE_MARGIN, AIM_ROOM / w)))
        cross = funnel_fractions(self.start, ends, self.tail, EDGE_MARGIN, 1.0 - EDGE_MARGIN)
        out = []
        for (p, q), u, lo in zip(ends, cross, los):
            hi = 1.0 - lo
            w = float(np.linalg.norm(q - p))
            band = min(hi - lo, SPREAD / max(w, 1e-6))
            out.append(min(hi, max(lo, u + (self.slot - 0.5) * band)))
        return out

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
            far = self.far[self.k]
            if far is not None:
                target = far + self.portals[self.k][2] * (now - self.t_plan)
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


def funnel_fractions(start: np.ndarray, ends: list, goal: np.ndarray, lo: float, hi: float) -> list[float]:
    """Where the shortest path from start to goal through every portal (each
    narrowed to its [lo, hi] part) crosses each portal, as a fraction along it.
    The simple stupid funnel algorithm (Mononen), then one intersection per portal.
    Plain float maths: numpy on 2-vectors made a 30-portal route cost ~1.5 ms."""
    n = len(ends)
    if n == 0:
        return []
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])
    E = [(float(p[0]), float(p[1]), float(q[0]), float(q[1])) for p, q in ends]
    # orient each portal as (left, right) seen when travelling through it
    lefts, rights = [], []
    prev = (sx, sy)
    for i, (px, py, qx, qy) in enumerate(E):
        ex, ey = qx - px, qy - py
        a = (px + ex * lo, py + ey * lo)
        b = (px + ex * hi, py + ey * hi)
        if i + 1 < n:
            nx = (E[i + 1][0] + E[i + 1][2]) * 0.5
            ny = (E[i + 1][1] + E[i + 1][3]) * 0.5
        else:
            nx, ny = gx, gy
        dx, dy = nx - prev[0], ny - prev[1]
        mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
        if dx * (a[1] - mid[1]) - dy * (a[0] - mid[0]) > 0:  # a is on the left
            lefts.append(a)
            rights.append(b)
        else:
            lefts.append(b)
            rights.append(a)
        prev = mid
    lefts.append((gx, gy))
    rights.append((gx, gy))

    def tri(a, b, c):  # > 0 when c is to the right of a->b (y up: clockwise)
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def close(a, b):  # np.allclose(a, b)
        return abs(a[0] - b[0]) <= 1e-8 + 1e-5 * abs(b[0]) and abs(a[1] - b[1]) <= 1e-8 + 1e-5 * abs(b[1])

    st = (sx, sy)
    path = [st]
    apex, left, right = st, st, st
    li = ri = ai = -1
    i = 0
    guard = 0
    while i <= n and guard < 4 * (n + 2):
        guard += 1
        pl, pr = lefts[i], rights[i]
        # right side: tighten if the new right is inside the funnel
        if tri(apex, right, pr) >= 0.0:  # pr not further right than the current right
            if close(apex, right) or tri(apex, left, pr) < 0.0:
                right, ri = pr, i
            else:  # crossed over the left: left becomes a corner
                path.append(left)
                apex, ai = left, li
                left, right, li, ri = apex, apex, ai, ai
                i = ai + 1
                continue
        if tri(apex, left, pl) <= 0.0:
            if close(apex, left) or tri(apex, right, pl) > 0.0:
                left, li = pl, i
            else:
                path.append(right)
                apex, ai = right, ri
                left, right, li, ri = apex, apex, ai, ai
                i = ai + 1
                continue
        i += 1
    path.append((gx, gy))
    # where the taut path crosses each portal
    out = []
    for px, py, qx, qy in E:
        ex, ey = qx - px, qy - py
        best = None
        for a, b in itertools.pairwise(path):
            dx, dy = b[0] - a[0], b[1] - a[1]
            den = dx * ey - dy * ex
            if abs(den) < 1e-12:
                continue
            wx, wy = px - a[0], py - a[1]
            t = (wx * ey - wy * ex) / den
            u = (wx * dy - wy * dx) / den
            if -1e-6 <= t <= 1 + 1e-6 and lo - 1e-6 <= u <= hi + 1e-6:
                best = u
                break
        if best is None:  # passes through a corner: the nearest path point
            dist = [abs(ex * (v[1] - py) - ey * (v[0] - px)) for v in path]
            v = path[dist.index(min(dist))]
            best = min(hi, max(lo, ((v[0] - px) * ex + (v[1] - py) * ey) / max(ex * ex + ey * ey, 1e-12)))
        out.append(min(hi, max(lo, best)))
    return out

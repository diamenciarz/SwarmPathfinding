"""Local avoidance for ship swarms: ships dodge each other *and* the rocks.

The plain ``orca`` mode (sim/orca.py) only makes agents dodge each other and
leaves the rocks to the route. Ships with inertia need more: a drifting rock
does not dodge back, and a ship that brakes late hits it anyway. This module
adds four avoidance modes on top of the same 2D linear program:

``orca_rocks``
    ORCA between ships, plus one *non-reciprocal* velocity-obstacle line per
    nearby rock. The ship takes all of the responsibility (the rock will not
    move aside), and looks further ahead for rocks than for ships: about its
    stopping time plus half a second.

``avo``
    Acceleration-velocity obstacles (van den Berg, Snape, Guy, Manocha 2011).
    A plain velocity obstacle assumes the ship can switch to its new velocity
    at once. An omni ship cannot: its thrust closes a velocity error with a
    time constant ``delta`` (``ChassisParams.response``), so its relative
    position follows ``p(t) = v' t + delta (v - v')(1 - exp(-t/delta))``. The
    AVO is the set of new velocities ``v'`` for which that curve hits the
    obstacle within ``tau``. Near obstacles it is wider than the VO: it starts
    turning earlier because it knows the turn itself takes time.

``nh_orca``
    Non-holonomic ORCA (Alonso-Mora et al. 2010) for cars. A car cannot drive
    sideways, so it only offers ORCA the velocities it could track within a
    small error ``NH_EPS``: a fan around its heading, slower the further it
    points away. Every radius is grown by that tracking error. For an omni
    ship it is the same as ``orca_rocks`` with a slightly bigger radius.

``rollout``
    Sampled control rollouts (a dynamic-window / context-steering hybrid). For
    each ship, about twenty wanted velocities around the preferred one are fed
    through the chassis model for ``ROLLOUT_S`` seconds. Each predicted path is
    checked against the predicted rocks and neighbours, then scored on progress,
    clearance and how far it strays from the wish; the best is used. It is the
    only mode that sees the car's real turning circle.

Rocks come from the fleet's shared belief: what the ships last saw, coasted
along the remembered velocity, and grown by its age uncertainty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from swarmpathfinding.core.belief import GHOST_GROWTH, GHOST_MAX_GROWTH, is_jam
from swarmpathfinding.core.convex import convex_pieces, is_convex
from swarmpathfinding.sim.orca import EPS, PERTURB, Line, _lp2, _lp3, orca_lines

AVOIDANCE = ("none", "orca", "orca_rocks", "avo", "nh_orca", "rollout")
AVOID_LABEL = {
    "none": "none",
    "orca": "ORCA (ships only)",
    "orca_rocks": "ORCA + rock VOs",
    "avo": "AVO (accel-aware)",
    "nh_orca": "NH-ORCA (car fan)",
    "rollout": "Control rollouts",
}
AVOID_SHORT = {"orca": "ORCA", "orca_rocks": "ORCA+rocks", "avo": "AVO", "nh_orca": "NH-ORCA", "rollout": "rollouts"}
ROCK_MODES = ("orca_rocks", "avo", "nh_orca", "rollout")

TAU_AGENT = 1.0  # seconds: ships look this far ahead for each other (like plain ORCA)
ROCK_EXTRA = 0.5  # seconds added to the stopping time for rocks
TAU_MIN = 0.6  # never look less far ahead than this for rocks
ESCAPE_S = 0.4  # a ship inside a rock's margin leaves it within about this long
NH_EPS = 0.3  # nh_orca: tracking error a car may have around its holonomic velocity
AVO_SAMPLES = (1.0, 0.55, 0.3, 0.13, 0.04, 0.01)  # fractions of tau
ROLLOUT_S = 1.5  # rollout horizon, seconds
ROLLOUT_DT = 0.1
ROLLOUT_ANGLES = (0.0, 0.35, -0.35, 0.8, -0.8, 1.4, -1.4, 2.2, -2.2)  # radians off the wish
ROLLOUT_FAN = 2.2  # radians: the widest direction tried, either side of the wish
ROLLOUT_SPEEDS = (1.0, 0.5)  # fractions of the wished speed
MARGIN = 0.4  # rollout: clearance below which a path starts to cost
STALL_S = 1.0  # rollout: a ship held still this long while wanting to move may take a move it can still stop from
LATE_HIT_SLACK = 0.4  # seconds added to the stopping time before a hit counts as late
ROLLOUT_CHUNK = 256  # (ship, rock) pairs per numpy call


# ---------------------------------------------------------------- convex geometry


def hull(points: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise, no repeat) of an (n, 2) array."""
    pts = sorted(set(map(tuple, np.round(points, 9))))
    if len(pts) <= 2:
        return np.array(pts, dtype=float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=float)


def inflate(poly: np.ndarray, r: float) -> np.ndarray:
    """Grow a CCW convex polygon by `r` with mitred corners (each edge moves out
    by exactly r; sharp corners are capped so they stay within 2r)."""
    if r <= 0.0:
        return poly
    n = len(poly)
    nxt = np.roll(poly, -1, axis=0)
    e = nxt - poly
    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), EPS)
    nrm = np.stack([e[:, 1], -e[:, 0]], axis=1)  # outward for CCW
    prev = np.roll(nrm, 1, axis=0)
    bis = prev + nrm
    bl = np.linalg.norm(bis, axis=1, keepdims=True)
    cos_half = np.clip(bl / 2.0, 0.5, 1.0)
    bis = bis / np.maximum(bl, EPS)
    out = poly + bis * (r / cos_half)
    return out if n >= 3 else poly


def disc_poly(r: float, sides: int = 12) -> np.ndarray:
    """A polygon that circumscribes a disc of radius r."""
    k = np.arange(sides)
    rr = r / math.cos(math.pi / sides)
    return np.stack([rr * np.cos(2 * math.pi * k / sides), rr * np.sin(2 * math.pi * k / sides)], axis=1)


# ---------------------------------------------------------------- obstacles in velocity space
# The per-ship work below runs on tiny polygons (about 10 points), where plain
# Python tuples are several times faster than numpy calls.


def _hull(pts: list) -> list:
    """Convex hull, CCW, of a list of (x, y) tuples (monotone chain)."""
    pts = sorted(pts)
    if len(pts) <= 2:
        return pts
    lower: list = []
    for p in pts:
        while len(lower) >= 2 and (lower[-1][0] - lower[-2][0]) * (p[1] - lower[-2][1]) - (lower[-1][1] - lower[-2][1]) * (p[0] - lower[-2][0]) <= 0:
            lower.pop()
        lower.append(p)
    upper: list = []
    for p in reversed(pts):
        while len(upper) >= 2 and (upper[-1][0] - upper[-2][0]) * (p[1] - upper[-2][1]) - (upper[-1][1] - upper[-2][1]) * (p[0] - upper[-2][0]) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _closest(poly: list, wx: float, wy: float):
    """(closest boundary point, outward normal of that edge, inside?) for a CCW convex polygon."""
    best = None
    inside = True
    n = len(poly)
    for k in range(n):
        ax, ay = poly[k]
        bx, by = poly[(k + 1) % n]
        ex, ey = bx - ax, by - ay
        if ex * (wy - ay) - ey * (wx - ax) < 0.0:
            inside = False
        ll = ex * ex + ey * ey
        t = ((wx - ax) * ex + (wy - ay) * ey) / ll if ll > EPS else 0.0
        t = min(max(t, 0.0), 1.0)
        qx, qy = ax + ex * t, ay + ey * t
        d = (qx - wx) ** 2 + (qy - wy) ** 2
        if best is None or d < best[0]:
            best = (d, qx, qy, ex, ey)
    _, qx, qy, ex, ey = best
    el = math.hypot(ex, ey) or 1.0
    return (qx, qy), (ey / el, -ex / el), inside


def vo_polygon(rel: list, tau: float, vmax: float) -> list:
    """Truncated velocity obstacle of the inflated, relative obstacle `rel`
    (CCW polygon around the ship at the origin): every relative velocity that
    reaches it within tau. Equal to the hull of rel/tau and a far copy of rel,
    because the union of s*rel for s >= 1/tau is convex."""
    dmin = min(math.hypot(x, y) for x, y in rel)
    far = max(4.0 * vmax / max(dmin, 0.05), 2.0 / tau)
    it = 1.0 / tau
    return _hull([(x * it, y * it) for x, y in rel] + [(x * far, y * far) for x, y in rel])


def avo_polygon(rel: list, v_rel, tau: float, delta: float) -> list:
    """Acceleration-velocity obstacle: new relative velocities v' whose
    exponential approach from v_rel (time constant delta) hits `rel` within
    tau. Sampled at a few times and wrapped in a hull (slightly conservative)."""
    vx, vy = v_rel
    pts = []
    for f in AVO_SAMPLES:
        t = f * tau
        h = delta * (1.0 - math.exp(-t / delta))
        g = t - h
        if g <= 1e-9:
            continue
        ig = 1.0 / g
        pts += [((x - vx * h) * ig, (y - vy * h) * ig) for x, y in rel]
    return _hull(pts)


def line_from_obstacle(region: list, w, v_self, share: float) -> Line:
    """ORCA half-plane from a convex velocity obstacle `region` and the current
    relative velocity w: push the velocity out along the shortest way past the
    boundary, taking `share` of the push (1 for rocks, 0.5 between ships)."""
    (qx, qy), edge_n, inside = _closest(region, w[0], w[1])
    ux, uy = qx - w[0], qy - w[1]
    ul = math.hypot(ux, uy)
    if ul < EPS:
        nx, ny = edge_n
    elif inside:
        nx, ny = ux / ul, uy / ul
    else:
        nx, ny = -ux / ul, -uy / ul
    return Line(v_self[0] + share * ux, v_self[1] + share * uy, ny, -nx)


def escape_line(rel: list, v_other) -> Line:
    """The ship is already inside the obstacle's margin: leave it along the
    shortest way out within about ESCAPE_S."""
    (qx, qy), edge_n, _ = _closest(rel, 0.0, 0.0)
    d = math.hypot(qx, qy)
    nx, ny = (qx / d, qy / d) if d > EPS else edge_n
    s = d / ESCAPE_S
    return Line(v_other[0] + nx * s, v_other[1] + ny * s, ny, -nx)


def _planes(poly: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e = np.roll(poly, -1, axis=0) - poly
    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), EPS)
    nrm = np.stack([e[:, 1], -e[:, 0]], axis=1)
    return nrm, (poly * nrm).sum(1)


def _rock_shape(shapes: dict, rec):
    """A record's convex pieces relative to its position, each with the inflate
    direction of every corner, computed once per observed shape: a drifting rock
    only translates, so each frame needs one add instead of hull + inflate.

    A convex rock is one piece (its hull). A concave rock (a U, a cave) is split
    into convex pieces (core/convex.py) so ships can fly into its bays; each
    piece is avoided like a rock of its own, moving with the record.

    A re-sighted drifting rock comes back as a new record whose relative corners
    differ from the last ones only in the last bits. `hull` works on corners
    rounded to 1e-9, so when the rounded corners match, its result (and the
    inflate directions) would be exactly the same: reuse them."""
    hit = shapes.get(rec.id)
    if hit is not None and hit[0] is rec.vertices and hit[1] is rec.position:
        return hit[2]
    pts = np.array([(v.x - rec.position.x, v.y - rec.position.y) for v in rec.vertices], dtype=float)
    key = np.round(pts, 9)
    if hit is not None and hit[3] is not None and hit[3].shape == key.shape and np.array_equal(hit[3], key):
        pieces = hit[2]
    elif len(pts) < 3:
        pieces = []
    else:
        parts = [pts] if is_convex(pts) else convex_pieces(pts)
        pieces = []
        for part in parts:
            rel = hull(part)
            bis = inflate(rel, 1.0) - rel  # inflate(p, r) == p + bis * r
            c = rel.mean(axis=0)
            pieces.append((rel, bis, c, float(np.max(np.linalg.norm(rel - c, axis=1))), {}))
    shapes[rec.id] = (rec.vertices, rec.position, pieces, key)
    return pieces


_EDGES: dict = {}


def _edge_walls(size: tuple[float, float]) -> list:
    """The four still walls just outside the map, as (outline, center, reach)."""
    hit = _EDGES.get(size)
    if hit is None:
        w, h = size
        hit = []
        for x0, y0, x1, y1 in ((-2, -2, w + 2, 0), (-2, h, w + 2, h + 2), (-2, 0, 0, h), (w, 0, w + 2, h)):
            poly = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=float)
            c = poly.mean(axis=0)
            hit.append((poly, c, float(np.max(np.linalg.norm(poly - c, axis=1)))))
        _EDGES[size] = hit
    return [(p.copy(), c.copy(), r) for p, c, r in hit]


class _RockTable:
    """The believed rocks' outlines packed into flat arrays: rebuilt only when
    the belief's records change (a sighting, a new or forgotten rock), not every
    frame. Shapes come from `_rock_shape`'s per-record cache."""

    __slots__ = (
        "bis",
        "counts",
        "idx",
        "m",
        "per_r",
        "pos",
        "recs",
        "rel",
        "rel_c",
        "rel_reach",
        "rels",
        "seen",
        "starts",
        "still",
        "vel",
    )

    @classmethod
    def of(cls, belief) -> _RockTable:
        recs = [r for r in belief.obstacles.values() if not is_jam(r.id)]  # jams are for planners only
        hit = belief.derived.get("avoid_table")
        if hit is not None and len(hit.recs) == len(recs) and all(a is b for a, b in zip(hit.recs, recs)):
            return hit
        table = cls(belief.derived.setdefault("avoid_shapes", {}), recs)
        belief.derived["avoid_table"] = table
        return table

    def __init__(self, shapes: dict, recs: list) -> None:
        self.recs = recs
        keep, rels, bis, rel_c, rel_reach, per_r = [], [], [], [], [], []
        for rec in recs:
            for shape in _rock_shape(shapes, rec):  # one entry per convex piece
                keep.append(rec)
                rels.append(shape[0])
                bis.append(shape[1])
                rel_c.append(shape[2])
                rel_reach.append(shape[3])
                per_r.append(shape[4])
        self.m = len(keep)
        self.rels, self.per_r = rels, per_r
        if not keep:
            return
        self.counts = np.array([len(r) for r in rels])
        self.starts = np.concatenate(([0], np.cumsum(self.counts)[:-1]))
        self.idx = np.repeat(np.arange(self.m), self.counts)
        self.rel = np.concatenate(rels)
        self.bis = np.concatenate(bis)
        self.rel_c = np.array(rel_c)
        self.rel_reach = np.array(rel_reach)
        self.pos = np.array([(r.position.x, r.position.y) for r in keep])
        self.vel = np.array([(r.velocity.x, r.velocity.y) for r in keep])
        self.seen = np.array([r.last_seen_time for r in keep], dtype=float)
        self.still = np.array([r.velocity.length_sq() == 0.0 for r in keep])


@dataclass(slots=True)
class Rocks:
    """The rocks the fleet believes in right now, ready for avoidance."""

    polys: list[np.ndarray]  # CCW convex outlines at `now` (uncertainty included)
    vel: np.ndarray  # (m, 2)
    center: np.ndarray  # (m, 2)
    reach: np.ndarray  # (m,) outline radius around the center
    _grown: dict = field(default_factory=dict)
    n_edges: int = 0  # the first n_edges entries are the map's edge walls (not drawn)
    # rock index -> (per-radius cache, outline relative to `off`, off) for rocks
    # with an exact outline: their grown shapes are cached across frames and moved
    src: dict = field(default_factory=dict)

    @classmethod
    def from_belief(cls, belief, now: float, size: tuple[float, float] | None = None) -> Rocks:
        """Believed rocks at `now`; with `size`, the map's edges are added as four
        still walls (ships know where the map ends).

        Vectorised over all rocks: the per-record outlines are packed into flat
        arrays once per set of records (`_RockTable`), and each frame only coasts
        and grows them in a handful of numpy calls. Elementwise the arithmetic is
        the same as the old per-rock loop, so the outlines are bit-identical."""
        polys, vel, cen, reach = [], [], [], []
        if size is not None:
            for poly, c, r in _edge_walls(size):
                polys.append(poly)
                vel.append((0.0, 0.0))
                cen.append(c)
                reach.append(r)
        table = _RockTable.of(belief)
        src: dict = {}
        if table.m:
            t = table
            dt = np.maximum(0.0, now - t.seen)
            off = t.pos + t.vel * dt[:, None]  # == rec.ghost_position(now)
            grow = np.where(t.still, 0.0, np.minimum(GHOST_MAX_GROWTH, GHOST_GROWTH * dt))  # == rec.uncertainty(now)
            grown = grow > 1e-3
            g = np.where(grown, grow, 0.0)[t.idx]
            exact = t.rel + off[t.idx]
            flat = np.where((g > 0.0)[:, None], t.rel + t.bis * g[:, None] + off[t.idx], exact)
            rock_polys = np.split(flat, t.starts[1:])
            c = t.rel_c + off
            r = t.rel_reach.copy()
            if grown.any():
                sel = np.flatnonzero(grown)
                rows = np.isin(t.idx, sel)
                # Summed corner by corner, in order: what poly.mean(axis=0) does.
                cnt, st = t.counts[sel], t.starts[sel]
                sums = flat[st].copy()
                for k in range(1, int(cnt.max())):
                    more = cnt > k
                    sums[more] += flat[st[more] + k]
                gc = sums / cnt[:, None]
                c[sel] = gc
                cfull = np.zeros_like(flat)
                cfull[rows] = c[t.idx[rows]]
                dist = np.linalg.norm(flat - cfull, axis=1)
                r[sel] = np.maximum.reduceat(dist, t.starts)[sel]
            base = len(polys)
            for i in np.flatnonzero(~grown).tolist():
                src[base + i] = (t.per_r[i], t.rels[i], off[i])
            polys.extend(rock_polys)
            vel.extend(t.vel)
            cen.extend(c)
            reach.extend(r.tolist())
        if not polys:
            return cls([], np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))
        return cls(polys, np.array(vel), np.array(cen), np.array(reach), n_edges=4 if size is not None else 0, src=src)

    @classmethod
    def from_belief_empty(cls) -> Rocks:
        return cls([], np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))

    def grown(self, j: int, r: float) -> list:
        """Rock j grown by r, as a list of (x, y) (cached per radius)."""
        key = (j, round(r, 6))
        out = self._grown.get(key)
        if out is None:
            src = self.src.get(j)
            if src is None:
                arr = inflate(self.polys[j], r)
            else:
                per_r, rel, off = src
                g = per_r.get(key[1])
                if g is None:
                    g = per_r[key[1]] = inflate(rel, r)
                arr = g + off
            out = list(map(tuple, arr.tolist()))
            self._grown[key] = out
        return out

    def planes(self, idx, r: float) -> tuple[np.ndarray, np.ndarray]:
        """Edge normals (R, E, 2) and offsets (R, E) of rocks `idx` grown by r,
        padded so that one numpy call can test many points against all of them
        (a point is inside a rock when every n.x - off <= 0)."""
        rows = []
        for j in idx:
            key = (int(j), round(r, 6), "planes")
            hp = self._grown.get(key)
            if hp is None:
                src = self.src.get(int(j))
                if src is None:
                    hp = _planes(np.array(self.grown(int(j), r)))
                else:
                    per_r, rel, off = src
                    rp = per_r.get(key[1:])
                    if rp is None:
                        rp = per_r[key[1:]] = _planes(inflate(rel, r))
                    hp = (rp[0], rp[1] + rp[0] @ off)  # a translated plane keeps its normal
                self._grown[key] = hp
            rows.append(hp)
        m = max(len(h[1]) for h in rows)
        nrm = np.zeros((len(rows), m, 2))
        off = np.full((len(rows), m), np.inf)
        for k, (nn, oo) in enumerate(rows):
            nrm[k, : len(oo)] = nn
            off[k, : len(oo)] = oo
        return nrm, off

    def bounds(self, idx, r: float) -> tuple[np.ndarray, np.ndarray]:
        """For rocks `idx` grown by r: kappa and h such that every point at
        distance d from the rock's centre is at least kappa * d - h outside the
        farthest edge plane (kappa = cos of half the widest turn between edge
        normals, h = the farthest edge plane from the centre)."""
        kap, hh = [], []
        for j in idx:
            key = (int(j), round(r, 6), "bounds")
            b = self._grown.get(key)
            if b is None:
                nrm, off = self.planes([j], r)
                nrm, off = nrm[0], off[0]
                ok = np.isfinite(off)
                nrm, off = nrm[ok], off[ok]
                ang = np.arctan2(nrm[:, 1], nrm[:, 0])
                turn = np.mod(np.roll(ang, -1) - ang, 2 * math.pi)
                widest = float(turn.max()) if len(turn) else 2 * math.pi
                kappa = math.cos(widest / 2) if widest < math.pi else 0.0
                b = (kappa, float((off - nrm @ self.center[int(j)]).max()))
                self._grown[key] = b
            kap.append(b[0])
            hh.append(b[1])
        return np.array(kap), np.array(hh)

    def near(self, p: np.ndarray, dist: float) -> np.ndarray:
        if not len(self.polys):
            return np.zeros(0, dtype=int)
        gap = np.linalg.norm(self.center - p, axis=1) - self.reach
        return np.nonzero(gap < dist)[0]


# ---------------------------------------------------------------- the LP modes


@dataclass(slots=True)
class AvoidDebug:
    """What the focus ship's avoidance saw. Shares its first fields with
    OrcaDebug so the ORCA view can draw the half-planes."""

    agent: int
    lines: list[Line]
    pref: tuple[float, float]
    new: tuple[float, float]
    max_speed: float
    neighbors: list[int]
    n_walls: int = 0
    mode: str = ""
    rocks: list[np.ndarray] = field(default_factory=list)  # inflated outlines of the rocks it reacted to
    fan: list[np.ndarray] = field(default_factory=list)  # (rollout) every candidate's predicted path
    costs: list[float] = field(default_factory=list)
    chosen: int = -1
    hit: list[bool] = field(default_factory=list)  # (rollout) does the candidate collide


def _nh_lines(heading: float, vmax: float) -> list[Line]:
    """The velocities a car can track: a fan around its heading (CCW polygon,
    every edge a hard half-plane). It keeps a sliver behind the origin so that
    stopping is always allowed."""
    fan = [(1.0, 0.0), (0.8, 0.35), (0.45, 0.6), (0.0, 0.3), (-0.08, 0.0), (0.0, -0.3), (0.45, -0.6), (0.8, -0.35)]
    c, s = math.cos(heading), math.sin(heading)
    pts = [(vmax * (x * c - y * s), vmax * (x * s + y * c)) for x, y in fan]
    lines = []
    for k, a in enumerate(pts):
        b = pts[(k + 1) % len(pts)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        n = math.hypot(dx, dy) or 1.0
        lines.append(Line(a[0], a[1], dx / n, dy / n))  # CCW: inside is on the left
    return lines


def _solve(lines: list[Line], pref, vmax: float, n_hard: int) -> tuple[float, float]:
    """Like orca.solve, but if the hard lines (rocks, car fan) cannot all hold
    it relaxes those too instead of returning nonsense."""
    result = [0.0, 0.0]
    fail = _lp2(lines, vmax, pref, False, result)
    if fail < len(lines):
        if fail < n_hard:
            n_hard = 0
            result = [0.0, 0.0]
            fail = _lp2(lines, vmax, pref, False, result)
            if fail < len(lines):
                _lp3(lines, 0, fail, vmax, result)
        else:
            _lp3(lines, n_hard, fail, vmax, result)
    return result[0], result[1]


def rock_tau(chassis, speed: float | None = None) -> float:
    """How far ahead a ship looks for rocks: the time it needs to stop from
    `speed` (default: top speed), plus ROCK_EXTRA. A slow ship looks less far,
    so it can still creep through a tight spot (e.g. a goal between rocks)."""
    p = chassis.params
    if speed is None:
        speed = p.max_speed
    if chassis.name == "kinematic":
        return max(TAU_MIN, speed / p.max_speed + ROCK_EXTRA)
    return max(TAU_MIN, speed / chassis.brake_accel() + ROCK_EXTRA)


def lp_step(
    mode: str,
    pos: np.ndarray,
    vel: np.ndarray,
    pref: np.ndarray,
    active: np.ndarray,
    headings: np.ndarray,
    radius: float,
    chassis,
    rocks: Rocks,
    dt: float,
    debug_agent: int | None = None,
    neighbor_dist: float = 5.0,
    max_neighbors: int = 10,
    due: np.ndarray | None = None,
) -> tuple[np.ndarray, AvoidDebug | None]:
    """New velocities for the LP-based modes (orca_rocks, avo, nh_orca), for
    the ships in `due` (default: all); the others keep `pref`."""
    n = len(pos)
    out = pref.copy()
    dbg = None
    if n == 0:
        return out, dbg
    vmax = chassis.params.max_speed
    car = mode == "nh_orca" and not chassis.holonomic
    r = radius + (NH_EPS if mode == "nh_orca" else 0.0)
    tau_r = rock_tau(chassis)
    delta = max(chassis.params.response, 1e-3)
    k = np.arange(n)
    pos = pos + 1e-3 * np.stack([np.cos(k * 2.399963), np.sin(k * 2.399963)], axis=1)
    d2 = ((pos[None, :, :] - pos[:, None, :]) ** 2).sum(-1)
    ship = [tuple(map(float, q)) for q in disc_poly(2 * r, 8)]
    pos_l = pos.tolist()
    vel_l = vel.tolist()
    reach = vmax * tau_r + r + 0.5
    for i in range(n):
        if not active[i] or (due is not None and not due[i]):
            continue
        me = pos[i]
        mx, my = pos_l[i]
        vi = vel_l[i]
        hard: list[Line] = []
        if car:
            hard += _nh_lines(float(headings[i]), vmax)
        reacted = []
        tau_r = rock_tau(chassis, max(math.hypot(*vi), 0.5 * math.hypot(pref[i, 0], pref[i, 1])))
        for j in rocks.near(me, reach):
            outline = rocks.grown(int(j), r)
            rel = [(x - mx, y - my) for x, y in outline]
            vr = (float(rocks.vel[j, 0]), float(rocks.vel[j, 1]))
            w = (vi[0] - vr[0], vi[1] - vr[1])
            (qx, qy), _, inside = _closest(rel, 0.0, 0.0)
            if not inside and math.hypot(qx, qy) > (vmax + math.hypot(*vr)) * tau_r:
                continue  # cannot reach it within tau whatever it does
            if inside:
                hard.append(escape_line(rel, vr))
            else:
                region = avo_polygon(rel, w, tau_r, delta) if mode == "avo" else vo_polygon(rel, tau_r, vmax)
                (qx, qy), _, inside = _closest(region, w[0], w[1])
                if not inside and math.hypot(qx - w[0], qy - w[1]) > vmax * 2.0:
                    continue  # far from mattering
                hard.append(line_from_obstacle(region, w, vi, 1.0))
            if j >= rocks.n_edges:
                reacted.append(outline)
        cand = np.nonzero(active & (d2[i] < neighbor_dist * neighbor_dist))[0]
        cand = cand[cand != i]
        # Parked ships are left to physics, as in plain ORCA: treating them as
        # hard obstacles keeps the rest of a group from ever reaching the goal.
        if len(cand) > max_neighbors:
            cand = cand[np.argsort(d2[i, cand])[:max_neighbors]]
        if mode == "avo":
            soft = []
            for j in cand:
                ox, oy = pos_l[j][0] - mx, pos_l[j][1] - my
                rel = [(x + ox, y + oy) for x, y in ship]
                vj = vel_l[j]
                w = (vi[0] - vj[0], vi[1] - vj[1])
                if _closest(rel, 0.0, 0.0)[2]:
                    soft.append(escape_line(rel, (0.5 * (vi[0] + vj[0]), 0.5 * (vi[1] + vj[1]))))
                else:
                    soft.append(line_from_obstacle(avo_polygon(rel, w, TAU_AGENT, delta), w, vi, 0.5))
        else:
            others = [(tuple(pos_l[j]), tuple(vel_l[j]), r) for j in cand]
            soft = orca_lines((mx, my), (vi[0], vi[1]), others, r, TAU_AGENT, dt)
        lines = hard + soft
        p = (float(pref[i, 0]), float(pref[i, 1]))
        if lines:
            h = math.sin(i * 12.9898 + me[0] * 78.233 + me[1] * 37.719) * 43758.5453
            a = (h - math.floor(h)) * 2 * math.pi
            p = (p[0] + PERTURB * math.cos(a), p[1] + PERTURB * math.sin(a))
            new = _solve(lines, p, vmax, len(hard))
        else:
            new = p
        out[i] = new
        if i == debug_agent:
            dbg = AvoidDebug(i, lines, p, (float(new[0]), float(new[1])), vmax, [int(j) for j in cand], len(hard), mode, [np.array(o) for o in reacted])
    return out, dbg


# ---------------------------------------------------------------- sampled rollouts


def slow_near_rocks(pos: np.ndarray, pref: np.ndarray, active: np.ndarray, rocks: Rocks, radius: float,
                    v_tight: float, reach: float) -> np.ndarray:
    """Cap each ship's wished speed by how close the nearest rock is: full
    speed `reach` or more from every rock (grown by the ship radius), falling
    linearly to `v_tight` against one. A fast ship in a tight field predicts
    long straight paths that all hit something; a slow one's fit the room, so
    it threads tight gaps and sharp corners instead of stalling."""
    speed = np.hypot(pref[:, 0], pref[:, 1])
    want = active & (speed > v_tight)
    if not want.any() or len(rocks.polys) <= rocks.n_edges:
        return pref
    idx = np.nonzero(want)[0]
    real = np.arange(rocks.n_edges, len(rocks.polys))
    gaps = np.linalg.norm(pos[idx][:, None, :] - rocks.center[None, real, :], axis=-1) - rocks.reach[None, real]
    row, col = np.nonzero(gaps < reach + radius)
    if not len(row):
        return pref
    uniq, inv = np.unique(real[col], return_inverse=True)
    nrm, off = rocks.planes(uniq, radius)  # (U, E, 2), (U, E)
    p = pos[idx[row]]  # (P, 2)
    sd = (nrm[inv] * p[:, None, :]).sum(-1) - off[inv]  # (P, E); padded edges give -inf
    clear = np.full(len(idx), np.inf)
    np.minimum.at(clear, row, sd.max(axis=1))
    cap = v_tight + (speed[idx] - v_tight) * np.clip(clear / reach, 0.0, 1.0)
    out = pref.copy()
    scale = np.minimum(1.0, cap / np.maximum(speed[idx], 1e-9))
    out[idx] *= scale[:, None]
    return out


def rollout_angles(dirs: int) -> tuple[float, ...]:
    """`dirs` directions spread over +-ROLLOUT_FAN around the wish, straight on first."""
    dirs = max(1, int(dirs))
    if dirs == len(ROLLOUT_ANGLES):
        return ROLLOUT_ANGLES
    side = (dirs - 1) // 2
    out = [0.0]
    for k in range(1, side + 1):
        a = ROLLOUT_FAN * k / side
        out += [a, -a]
    if dirs % 2 == 0:
        out.append(math.pi)  # an even count adds "turn round"
    return tuple(out)


def _candidates(pref: np.ndarray, vel: np.ndarray, dirs: int = 9) -> np.ndarray:
    """(n, K, 2) wanted velocities to try for every ship: K = 2 * dirs + 2."""
    speed = np.linalg.norm(pref, axis=1)
    base = np.arctan2(pref[:, 1], pref[:, 0])
    cands = []
    for f in ROLLOUT_SPEEDS:
        for da in rollout_angles(dirs):
            a = base + da
            cands.append(np.stack([np.cos(a), np.sin(a)], axis=1) * (speed * f)[:, None])
    cands.append(np.zeros_like(pref))  # stop
    cands.append(vel.copy())  # keep going as now
    return np.stack(cands, axis=1)


def _min_into(clear: np.ndarray, rows: np.ndarray, vals: np.ndarray) -> None:
    """clear[rows[k]] = min(clear[rows[k]], vals[k]) for sorted `rows`
    (a segmented reduce: much faster than np.minimum.at)."""
    if not len(rows):
        return
    starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
    u = rows[starts]
    clear[u] = np.minimum(clear[u], np.minimum.reduceat(vals, starts, axis=0))


def _unfreeze(best, cost, cands, first, steps, wn, vel, chassis, stalled) -> None:
    """A ship whose every moving rollout meets a rock within the horizon picks
    "stop" and stands still for good: in a narrow bending tunnel (docs/09)
    every straight path hits a wall a second or so ahead. Such a ship takes
    instead the moving candidate it could still stop from before its hit (the
    one DWA calls admissible) with the lowest cost, ignoring the late hit, and
    decides again a tenth of a second later. Only ships that have stood
    still for STALL_S while wanting to move (`stalled`) are helped, so every
    other choice is unchanged (applied to all ships at once it pushed some
    into rocks in open fields)."""
    speed = np.linalg.norm(cands, axis=-1)  # (m, K)
    chosen = speed[np.arange(len(best)), best]
    frozen = np.nonzero((chosen < 0.1) & (wn > 1.0) & stalled)[0]
    if not len(frozen):
        return
    brake = max(chassis.brake_accel(), 1e-6)
    for r in frozen.tolist():
        t_stop = max(float(np.linalg.norm(vel[r])), 0.0) / brake
        late = (speed[r] > 0.1) & (first[r] < steps) & (first[r] * ROLLOUT_DT > speed[r] / brake + t_stop + LATE_HIT_SLACK)
        if not late.any():
            continue
        soft = np.where(late, cost[r] - (4.0 + 6.0 * (1.0 - first[r] / steps)) + (1.0 - first[r] / steps), np.inf)
        best[r] = int(np.argmin(soft))


def rollout_step(
    pos: np.ndarray,
    vel: np.ndarray,
    pref: np.ndarray,
    active: np.ndarray,
    headings: np.ndarray,
    steers: np.ndarray,
    radius: float,
    chassis,
    rocks: Rocks,
    debug_agent: int | None = None,
    neighbor_dist: float = 8.0,
    previous: np.ndarray | None = None,
    due: np.ndarray | None = None,
    dirs: int = len(ROLLOUT_ANGLES),
    horizon: float = ROLLOUT_S,
    gears: np.ndarray | None = None,
    rev_ts: np.ndarray | None = None,
    stalled: np.ndarray | None = None,
) -> tuple[np.ndarray, AvoidDebug | None]:
    """Pick, for every active ship, the wanted velocity whose predicted path
    (through the chassis model) is clear and makes the most progress."""
    out = pref.copy()
    dbg = None
    want = active & (np.linalg.norm(pref, axis=1) > 1e-3)
    if due is not None:
        want &= due
    idx = np.nonzero(want)[0]
    if not len(idx):
        return out, dbg
    cands = _candidates(pref[idx], vel[idx], dirs)  # (m, K, 2)
    steps = int(round(horizon / ROLLOUT_DT))
    if gears is not None and not chassis.holonomic:
        # cars can also back up: try reversing straight and at either lock
        back = headings[idx] + math.pi
        rev = [np.stack([np.cos(back + d), np.sin(back + d)], axis=1) * chassis.params.reverse_speed for d in (0.0, 0.6, -0.6)]
        cands = np.concatenate([cands, np.stack(rev, axis=1)], axis=1)
        paths = chassis.rollout_batch(pos[idx], vel[idx], headings[idx], steers[idx], cands, horizon, ROLLOUT_DT,
                                      gear=gears[idx], rev_t=rev_ts[idx])
    else:
        paths = chassis.rollout_batch(pos[idx], vel[idx], headings[idx], steers[idx], cands, horizon, ROLLOUT_DT)  # (m, K, S, 2)
    times = (np.arange(steps) + 1) * ROLLOUT_DT
    radius = float(radius)
    vmax = chassis.params.max_speed
    m, k_n = cands.shape[:2]
    # All ships at once: every (ship, nearby rock) and (ship, neighbour) pair is
    # one row of a single numpy call, instead of a Python loop per ship.
    clear = np.full((m, k_n, steps), np.inf)
    reach = vmax * horizon + radius + 0.5
    if len(rocks.polys):
        gaps = np.linalg.norm(pos[idx][:, None, :] - rocks.center[None, :, :], axis=-1) - rocks.reach[None, :]
        pair_row, pair_rock = np.nonzero(gaps < reach)  # (ship, nearby rock) pairs, ship-major
    else:
        pair_row = pair_rock = np.zeros(0, dtype=int)
    if len(pair_rock):
        uniq, inv = np.unique(pair_rock, return_inverse=True)
        nrm, off = rocks.planes(uniq, radius)  # (U, E, 2), (U, E)
        # Cheap exact cull: a path point at distance d from a rock's centre is at
        # least kappa * d - h outside every rock edge plane, so pairs whose whole
        # fan stays MARGIN clear by that bound cannot change the score.
        kappa, h = rocks.bounds(uniq, radius)
        cen = rocks.center[uniq[inv]]
        vel_p = rocks.vel[uniq[inv]]
        rel_c = paths[pair_row] - cen[:, None, None, :]
        rel_c -= vel_p[:, None, None, :] * times[None, None, :, None]
        x, y = rel_c[..., 0], rel_c[..., 1]
        lo = np.sqrt((x * x + y * y).min(axis=(1, 2))) * kappa[inv] - h[inv]
        keep = lo < MARGIN
        rows_p, inv = pair_row[keep], inv[keep]
        for a in range(0, len(rows_p), ROLLOUT_CHUNK):  # bounded memory in dense fields
            r_ = rows_p[a : a + ROLLOUT_CHUNK]
            u_ = inv[a : a + ROLLOUT_CHUNK]
            rel = paths[r_] - rocks.vel[uniq[u_]][:, None, None, :] * times[None, None, :, None]  # rock frames
            # signed distance outside the rock: the largest over its edge planes,
            # one edge at a time (E is small; this beats einsum and matmul here)
            rx, ry = rel[..., 0], rel[..., 1]
            nx, ny, oo = nrm[u_, :, 0], nrm[u_, :, 1], off[u_]
            sd = rx * nx[:, None, None, 0] + ry * ny[:, None, None, 0] - oo[:, None, None, 0]
            for e in range(1, nrm.shape[1]):
                np.maximum(sd, rx * nx[:, None, None, e] + ry * ny[:, None, None, e] - oo[:, None, None, e], out=sd)  # (P, K, S)
            _min_into(clear, r_, sd)
    # neighbours keep their current velocity (parked ones stay put). Parked ships
    # are left to physics (as in the LP modes), or the rest of a group could
    # never get close enough to bump them and count as arrived.
    future = pos[:, None, :] + vel[:, None, :] * times[None, :, None] * active[:, None, None]  # (n, S, 2)
    d2 = ((pos[idx][:, None, :] - pos[None, :, :]) ** 2).sum(-1)  # (m, n)
    close = active[None, :] & (d2 < neighbor_dist * neighbor_dist)
    close[np.arange(m), idx] = False
    # Exact cull: a neighbour that cannot come within 2r + MARGIN of any point
    # of this ship's fan during the horizon cannot change its score.
    ext = np.sqrt(((paths - pos[idx][:, None, None, :]) ** 2).sum(-1).max(axis=(1, 2)))  # (m,) fan reach
    far = ext[:, None] + np.hypot(vel[:, 0], vel[:, 1])[None, :] * horizon * active[None, :] + 2 * radius + MARGIN
    close &= d2 < far * far
    nb_row, nb_j = np.nonzero(close)
    for a in range(0, len(nb_row), ROLLOUT_CHUNK):
        r_ = nb_row[a : a + ROLLOUT_CHUNK]
        dd = paths[r_] - future[nb_j[a : a + ROLLOUT_CHUNK]][:, None, :, :]
        x, y = dd[..., 0], dd[..., 1]
        _min_into(clear, r_, np.sqrt(x * x + y * y) - 2 * radius)  # (Q, K, S)
    hit = clear < 0.0
    first = np.where(hit.any(2), hit.argmax(2), steps)  # (m, K) first colliding step
    wish = pref[idx]
    wn = np.hypot(wish[:, 0], wish[:, 1])
    wdir = wish / wn[:, None]
    progress = ((paths[:, :, -1, :] - pos[idx][:, None, :]) * wdir[:, None, :]).sum(-1) / (wn * horizon)[:, None]  # 1 = full speed straight on
    stray = np.linalg.norm(cands - wish[:, None, :], axis=-1) / np.maximum(wn, 1e-6)[:, None]
    crowd = (np.clip(MARGIN - clear, 0.0, None) ** 2).mean(-1) / (MARGIN * MARGIN)
    collide = np.where(first < steps, 4.0 + 6.0 * (1.0 - first / steps), 0.0)
    cost = -progress + 0.15 * stray + 1.5 * crowd + collide
    if previous is not None:
        cost += 0.1 * np.linalg.norm(cands - previous[idx][:, None, :], axis=-1) / max(vmax, 1e-6)
    best = np.argmin(cost, axis=1)
    if stalled is not None and stalled[idx].any():
        _unfreeze(best, cost, cands, first, steps, wn, vel[idx], chassis, stalled[idx])
    out[idx] = cands[np.arange(m), best]
    if debug_agent is not None and debug_agent in set(idx.tolist()):
        row = int(np.nonzero(idx == debug_agent)[0][0])
        i = int(debug_agent)
        near = rocks.near(pos[i], reach)
        reacted = [np.array(rocks.grown(int(j), radius)) for j in near if j >= rocks.n_edges]
        idx_nb = [j for j in np.nonzero(active & (d2[row] < neighbor_dist * neighbor_dist))[0] if j != i]
        dbg = AvoidDebug(
            i, [], (float(wish[row, 0]), float(wish[row, 1])), (float(out[i, 0]), float(out[i, 1])), vmax,
            [int(j) for j in idx_nb], 0, "rollout", reacted,
            [np.vstack([pos[i][None, :], p]) for p in paths[row]], [float(c) for c in cost[row]], int(best[row]),
            [bool(h) for h in hit[row].any(1)],
        )
    return out, dbg

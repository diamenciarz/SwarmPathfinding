"""Split a rock's outline into convex pieces (docs/09-concave-rocks.md).

Physics (pymunk), rock-aware avoidance and vision shadows all work on convex
polygons. A concave rock (a U, an S, a cave) is handed to them as a few convex
pieces that together cover exactly the rock, so a ship can fly into its bay.

The split is Hertel-Mehlhorn: triangulate the outline (constrained Delaunay),
then merge neighbouring pieces while the merged piece stays convex. That gives
at most four times the fewest possible pieces, and in practice about as few.
It runs once per outline shape: results are cached by the outline's corners
relative to its first corner, so a drifting rock (which only translates) and
every re-sighting of it reuse the same split.
"""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Polygon

_CACHE: dict = {}
_CACHE_MAX = 4096
EPS = 1e-9


def is_convex(pts: np.ndarray) -> bool:
    """Whether a closed ring (n, 2), without the repeated closing point, turns
    the same way at every corner (collinear corners allowed)."""
    n = len(pts)
    if n < 4:
        return True
    a = pts
    b = np.roll(pts, -1, axis=0)
    c = np.roll(pts, -2, axis=0)
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - b[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - b[:, 0])
    scale = max(1.0, float(np.abs(pts).max()))
    tol = 1e-9 * scale * scale
    return bool((cross >= -tol).all() or (cross <= tol).all())


def convex_pieces(pts) -> list[np.ndarray]:
    """Convex pieces (each a CCW (k, 2) array, no closing point) whose union is
    the simple polygon with corners `pts`. A convex outline comes back as one
    piece: the same corners, untouched."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    if len(pts) < 4 or is_convex(pts):
        return [pts]
    origin = pts[0].copy()
    key = np.round(pts - origin, 9).tobytes()
    hit = _CACHE.get(key)
    if hit is None:
        hit = _split(pts - origin)
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.clear()
        _CACHE[key] = hit
    return [p + origin for p in hit]


def _ccw(p: np.ndarray) -> np.ndarray:
    x, y = p[:, 0], p[:, 1]
    area = float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))
    return p if area >= 0 else p[::-1].copy()


def _split(pts: np.ndarray) -> list[np.ndarray]:
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = shapely.make_valid(poly)
        parts = [g for g in shapely.get_parts(poly) if g.geom_type == "Polygon" and g.area > EPS]
        out: list[np.ndarray] = []
        for g in parts:
            out.extend(_split(np.asarray(g.exterior.coords)[:-1]))
        return out
    tris = [np.asarray(t.exterior.coords)[:-1] for t in shapely.get_parts(shapely.constrained_delaunay_triangles(poly))]
    tris = [_ccw(t) for t in tris if abs(Polygon(t).area) > EPS]
    pieces: list[np.ndarray | None] = list(tris)

    def corner_key(p) -> tuple:
        return (round(float(p[0]), 7), round(float(p[1]), 7))

    # Greedy merging across shared edges, longest shared edge first (a long
    # diagonal is the one most worth removing), until no merge stays convex.
    merged = True
    while merged:
        merged = False
        edges: dict[tuple, list[int]] = {}
        for i, p in enumerate(pieces):
            if p is None:
                continue
            for k in range(len(p)):
                a, b = corner_key(p[k]), corner_key(p[(k + 1) % len(p)])
                edges.setdefault((min(a, b), max(a, b)), []).append(i)
        shared = [(np.hypot(e[0][0] - e[1][0], e[0][1] - e[1][1]), e, ids) for e, ids in edges.items() if len(ids) == 2]
        shared.sort(key=lambda s: -s[0])
        for _, edge, (i, j) in shared:
            if pieces[i] is None or pieces[j] is None:
                continue
            m = _join(pieces[i], pieces[j], edge, corner_key)
            if m is not None and is_convex(m):
                pieces[i], pieces[j] = m, None
                merged = True
    return [_drop_collinear(p) for p in pieces if p is not None]


def _join(p: np.ndarray, q: np.ndarray, edge: tuple, corner_key) -> np.ndarray | None:
    """The ring of p and q glued along their shared edge (both CCW)."""
    kp = [corner_key(v) for v in p]
    kq = [corner_key(v) for v in q]
    a, b = edge
    # In p the edge runs u -> v; in q (CCW too) it runs v -> u.
    for s in range(len(p)):
        u, v = kp[s], kp[(s + 1) % len(p)]
        if {u, v} == {a, b}:
            break
    else:
        return None
    try:
        t = kq.index(v)
    except ValueError:
        return None
    if kq[(t + 1) % len(q)] != u:
        return None
    # p from v round to u, then q's corners strictly between u and v.
    ring = [p[(s + 1 + k) % len(p)] for k in range(len(p))]  # starts at v, ends at u
    k = (t + 2) % len(q)
    while kq[k] != v:
        ring.append(q[k])
        k = (k + 1) % len(q)
    return np.array(ring)


def _drop_collinear(p: np.ndarray) -> np.ndarray:
    if len(p) <= 3:
        return p
    a = np.roll(p, 1, axis=0)
    c = np.roll(p, -1, axis=0)
    cross = (p[:, 0] - a[:, 0]) * (c[:, 1] - p[:, 1]) - (p[:, 1] - a[:, 1]) * (c[:, 0] - p[:, 0])
    keep = np.abs(cross) > 1e-9 * max(1.0, float(np.abs(p).max())) ** 2
    return p[keep] if keep.sum() >= 3 else p


def piece_polygons(polygon: Polygon) -> list[Polygon]:
    """Convex pieces of a shapely polygon (exterior only), as shapely polygons.
    A convex polygon comes back as itself (the same object)."""
    pts = np.asarray(polygon.exterior.coords)[:-1]
    if len(pts) < 4 or is_convex(pts):
        return [polygon]
    return [Polygon(p) for p in convex_pieces(pts)]

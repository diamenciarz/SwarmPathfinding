"""What the fleet remembers about the inside of concave rocks (docs/09-concave-rocks.md,
"Fog model for tunnels").

Spotting an asteroid reveals its outside, not its tunnels. A concave rock (or a
body made of several rocks, like an asteroid cut in two by a tunnel) is believed
to be its convex hull, filled in, minus the free space ships have looked at.

The hull is covered by a lattice of CELL-sized squares that moves with the rock.
Each cell is either unknown (counts as rock) or known (then the fleet remembers
exactly which part of it was free when it was last seen). A look makes a cell
known when a ship sees one of its sample points: points just in front of the
rock's faces and points in its free space. The believed outline,

    hull - (free part of every known cell),

is written to the belief as ordinary obstacle records, so planners, avoidance
and drawing need no special case.

**Frontiers** are where the unknown can be entered: an unknown cell next to the
free part of a known one, or an unknown cell on the hull's rim that nobody has
looked at yet. A ship whose goal lies in unknown space flies to a frontier,
which reveals it, then to the next one, until the goal's cell is known.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.affinity import translate
from shapely.geometry import LineString, Polygon, box

from swarmpathfinding.core.belief import BeliefMap, ObstacleRecord
from swarmpathfinding.core.geom import Vec2

CELL = 1.0  # lattice size: how finely the fleet remembers what it has looked at
POINT_STEP = 0.25  # spacing of the sample points along the rock's faces
POINT_LIFT = 0.02  # ... which sit this far in front of the face
TINY = 0.05  # cells with less free area than this never matter to a route
PUBLISH_S = 0.25  # newly seen space reaches the planners at most this often per body
OPENING = 0.2  # a cell side with at least this much free length leads on
CLEAN = 0.01  # slivers thinner than twice this are dropped from the believed outline
MOVED = 0.3  # a body this far off its predicted track is somewhere else (as SURPRISE)
# Record ids of a body: "c1~7", "c1~7~1", ... = body, revision, part. A new
# revision is a new rock to the planners, so no cached geometry of the old
# outline (portals, highways, grown shapes) is ever mistaken for the new one.
PART = "~"
CACHES = ("gap_shapes", "avoid_shapes", "ghost_centroids")  # per-record caches in belief.derived


def body_of(record_id: str) -> str:
    """The body a record belongs to (its own id for an ordinary rock)."""
    return record_id.split(PART, 1)[0] if isinstance(record_id, str) else record_id


def _drop(belief: BeliefMap, rid: str) -> None:
    belief.forget_obstacle(rid)
    for name in CACHES:
        belief.derived.get(name, {}).pop(rid, None)


class BodyShape:
    """One true shape of a body, cut up by the lattice. Everything is relative
    to the hull's centroid, so it is built once per shape and only translated."""

    def __init__(self, parts: list[np.ndarray]) -> None:
        self.parts = parts  # true outlines, relative
        rock = shapely.union_all([Polygon(p) for p in parts])
        self.hull = shapely.multipoints(np.vstack(parts)).convex_hull
        x0, y0, x1, y1 = self.hull.bounds
        self.ix0, self.iy0 = math.floor(x0 / CELL), math.floor(y0 / CELL)
        nx, ny = math.floor(x1 / CELL) - self.ix0 + 1, math.floor(y1 / CELL) - self.iy0 + 1
        self.shape = (nx, ny)
        gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        cx, cy = (gx + self.ix0) * CELL, (gy + self.iy0) * CELL
        boxes = shapely.box(cx, cy, cx + CELL, cy + CELL)
        shapely.prepare(self.hull)
        shapely.prepare(rock)
        self.inside = shapely.area(shapely.intersection(boxes, self.hull)) > 1e-9
        self.rim = self.inside & shapely.intersects(boxes, self.hull.exterior)
        self.free = np.full(self.shape, None, dtype=object)  # free part of each cell
        self.free[self.inside] = shapely.difference(shapely.intersection(boxes[self.inside], self.hull), rock)
        self.area = np.where(self.inside, shapely.area(np.where(self.inside, self.free, None)), 0.0)
        # How much of each side (left, right, bottom, top) is free.
        t = (np.arange(10) + 0.5) / 10 * CELL
        self.sides = np.zeros((nx, ny, 4))
        for s, (dx, dy, ux, uy) in enumerate(((0, 0, 0, 1), (CELL, 0, 0, 1), (0, 0, 1, 0), (0, CELL, 1, 0))):
            px, py = cx[..., None] + dx + ux * t, cy[..., None] + dy + uy * t
            ok = shapely.contains_xy(self.hull, px, py) & ~shapely.intersects_xy(rock, px, py)
            self.sides[..., s] = ok.mean(-1) * CELL
        self._sample(rock, cx, cy)

    def _sample(self, rock, cx: np.ndarray, cy: np.ndarray) -> None:
        pts, cells = [], []
        for ring in shapely.get_rings(shapely.get_parts(rock)):
            c = np.asarray(ring.coords)
            # GEOS rings may run either way: find which side of the edge is free
            e = np.diff(c, axis=0)
            length = np.linalg.norm(e, axis=1)
            for a, d, n in zip(c[:-1], e, length):
                if n < 1e-9:
                    continue
                k = max(1, math.ceil(n / POINT_STEP))
                on = a + d * ((np.arange(k) + 0.5) / k)[:, None]
                out = np.array([d[1], -d[0]]) / n * POINT_LIFT
                if shapely.intersects_xy(rock, *(on[k // 2] + out)):
                    out = -out
                # A face lying on a cell border belongs to the cells on both sides.
                for side in (out, -out):
                    pts.append(on + out)
                    cells.append(self.cell_of(on + side))
        gi, gj = np.nonzero(self.area > 1e-6)
        if len(gi):
            rep = shapely.get_coordinates(shapely.point_on_surface(self.free[gi, gj]))
            pts.append(rep)
            cells.append(np.stack([gi, gj], 1))
            for ox, oy in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)):
                p = np.stack([cx[gi, gj] + ox * CELL, cy[gi, gj] + oy * CELL], 1)
                ok = shapely.contains_xy(self.free[gi, gj], p[:, 0], p[:, 1])
                pts.append(p[ok])
                cells.append(np.stack([gi, gj], 1)[ok])
        pts, cells = np.vstack(pts), np.vstack(cells)
        nx, ny = self.shape
        ok = (cells >= 0).all(1) & (cells[:, 0] < nx) & (cells[:, 1] < ny)
        ok[ok] &= self.inside[cells[ok, 0], cells[ok, 1]]
        self.points, self.point_cell = pts[ok], cells[ok]
        self.visible = np.zeros(self.shape, dtype=bool)  # cells that can be seen at all
        self.visible[self.point_cell[:, 0], self.point_cell[:, 1]] = True

    def cell_of(self, rel: np.ndarray) -> np.ndarray:
        rel = np.asarray(rel, dtype=float)
        return np.floor(rel / CELL).astype(int) - (self.ix0, self.iy0)

    def same_as(self, parts: list[np.ndarray]) -> bool:
        return len(parts) == len(self.parts) and all(
            a.shape == b.shape and bool(np.abs(a - b).max() < 1e-5) for a, b in zip(parts, self.parts))


@dataclass
class Body:
    """A concave rock as it truly is right now (what a look can reveal)."""

    id: str
    shape: BodyShape
    pos: np.ndarray  # hull centroid
    vel: Vec2
    rocks: list[int]  # indices in world.obstacles


@dataclass
class Memory:
    """What the fleet remembers of one body."""

    shape: BodyShape  # the lattice (and hull) this memory is laid out on
    pos: np.ndarray
    vel: Vec2
    seen: float
    known: np.ndarray  # bool per cell
    free: np.ndarray  # remembered free part per known cell
    sides: np.ndarray  # remembered free length of each cell side
    version: int = 0  # +1 whenever a cell changes
    outlines: list[np.ndarray] = field(default_factory=list)  # believed rock, relative
    revision: int = 0  # +1 whenever the believed outlines change
    published: float = -math.inf
    dirty: bool = True
    records: list[str] = field(default_factory=list)
    verts: list[tuple] = field(default_factory=list)  # still bodies: the same tuples every look
    todo: tuple | None = None  # (true shape, version, cells worth looking at)
    skips: dict = field(default_factory=dict)  # frontier cell -> (until, tries, version)

    @classmethod
    def fresh(cls, body: Body, now: float) -> Memory:
        s = body.shape
        return cls(s, body.pos, body.vel, now, np.zeros(s.shape, bool), np.full(s.shape, None, object), np.zeros((*s.shape, 4)))

    def at(self, now: float) -> np.ndarray:
        dt = max(0.0, now - self.seen)
        return self.pos + np.array([self.vel.x, self.vel.y]) * dt

    def cell(self, pt: Vec2, now: float) -> tuple[int, int] | None:
        """The lattice cell holding `pt`, or None outside the hull."""
        rel = np.array([pt.x, pt.y]) - self.at(now)
        if not shapely.intersects_xy(self.shape.hull, *rel):
            return None
        i, j = self.shape.cell_of(rel)
        nx, ny = self.shape.shape
        return (int(i), int(j)) if 0 <= i < nx and 0 <= j < ny else None

    def wanted(self, true: BodyShape) -> np.ndarray:
        """Cells a look can teach something about: unknown ones, and ones that
        have changed since they were seen (a tunnel that fell in or opened)."""
        if self.todo is None or self.todo[0] is not true or self.todo[1] != self.version:
            want = true.inside & ~self.known
            if true is not self.shape:
                for i, j in np.argwhere(self.known):
                    a, b = self.free[i, j], true.free[i, j]
                    want[i, j] = b is None or a.symmetric_difference(b).area > 1e-6
            self.todo = (true, self.version, want)
        return self.todo[2]

    def learn(self, true: BodyShape, cells: np.ndarray) -> None:
        i, j = cells[:, 0], cells[:, 1]
        self.known[i, j] = True
        self.free[i, j] = true.free[i, j]
        self.sides[i, j] = true.sides[i, j]
        self.version += 1
        self.dirty = True

    def believed(self, true: BodyShape | None) -> list[np.ndarray]:
        """Outlines (relative) of what counts as rock: the hull minus the known
        free space. Once everything has been seen as it is, the true outlines."""
        if true is not None and not (self.wanted(true) & (true.area > TINY)).any() and not (
                true is not self.shape and self.wanted(true).any()):
            return true.parts
        known = [g for g in self.free[self.known] if g is not None and not g.is_empty]
        solid = self.shape.hull.difference(shapely.union_all(known)) if known else self.shape.hull
        # Drop hair-thin slivers and leftover corners on the lattice lines.
        solid = solid.buffer(-CLEAN, join_style="mitre").buffer(CLEAN, join_style="mitre").simplify(CLEAN / 2)
        out: list[np.ndarray] = []
        todo = [g for g in shapely.get_parts(solid) if g.geom_type == "Polygon"]
        while todo:
            g = todo.pop()
            if g.area < TINY:
                continue
            holes = [Polygon(h) for h in g.interiors]
            holes = [h for h in holes if h.area > TINY]
            if holes:
                # Outlines have no holes: cut the rock in two through the hole.
                x = holes[0].centroid.x
                x0, y0, x1, y1 = g.bounds
                for half in (box(x0 - 1, y0 - 1, x, y1 + 1), box(x, y0 - 1, x1 + 1, y1 + 1)):
                    todo.extend(p for p in shapely.get_parts(g.intersection(half)) if p.geom_type == "Polygon")
                continue
            out.append(np.asarray(g.exterior.coords)[:-1])
        out.sort(key=lambda p: (round(float(p[:, 0].min()), 6), round(float(p[:, 1].min()), 6)))
        return out

    # ------------------------------------------------------------ frontiers

    def frontiers(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(cells (n, 2), entry points (n, 2) relative, rim? (n,)) of the places
        where the unknown can be entered. `rim` ones are stretches of the outside
        nobody has looked at: there may be a mouth there, or just rock."""
        s = self.shape
        nx, ny = s.shape
        unknown = s.inside & ~self.known & s.visible
        cells, pts, rim = [], [], []
        # The side a known cell shares with the unknown one, and the step to it.
        for side, di, dj in ((0, -1, 0), (1, 1, 0), (2, 0, -1), (3, 0, 1)):
            for i, j in np.argwhere(self.known & (self.sides[..., side] >= OPENING)):
                a, b = i + di, j + dj
                if 0 <= a < nx and 0 <= b < ny and unknown[a, b]:
                    cells.append((a, b))
                    mid = (np.array([i + s.ix0, j + s.iy0]) + 0.5 + np.array([di, dj]) * 0.5) * CELL
                    pts.append(mid)
                    rim.append(False)
        have = set(cells)
        for i, j in np.argwhere(unknown & s.rim):
            if (i, j) in have:
                continue
            x, y = (i + s.ix0) * CELL, (j + s.iy0) * CELL
            edge = s.hull.exterior.intersection(box(x, y, x + CELL, y + CELL))
            if edge.length < 1e-6:
                continue
            p = edge.interpolate(0.5, normalized=True) if isinstance(edge, LineString) else edge.representative_point()
            cells.append((i, j))
            pts.append((p.x, p.y))
            rim.append(True)
        return (np.array(cells, dtype=int).reshape(-1, 2), np.array(pts, dtype=float).reshape(-1, 2), np.array(rim, dtype=bool))

    def left_alone(self, cell: tuple[int, int]) -> float:
        """Until when this frontier is being left alone (see `skip`)."""
        until, _, version = self.skips.get(cell, (0.0, 0, 0))
        return 0.0 if until == math.inf and version != self.version else until

    def skip(self, cell: tuple[int, int], now: float) -> None:
        """Leave a frontier alone for a while: a ship could not get there, or got
        there and saw nothing new. The third time, until this body's memory changes."""
        _, tries, version = self.skips.get(cell, (0.0, 0, self.version))
        tries = tries + 1 if version == self.version else 1
        self.skips[cell] = (math.inf if tries >= 3 else now + 5.0, tries, self.version)


class Tunnels:
    """The fleet's memory of every concave body, and the looks that fill it."""

    def __init__(self) -> None:
        self.memory: dict[str, Memory] = {}
        self._shapes: dict[str, tuple] = {}  # body id -> (polygons, BodyShape, offset)

    def bodies(self, obstacles: list, concave: list[bool]) -> list[Body]:
        """The concave bodies in the world: rocks that share a `body`, and
        single concave rocks (`concave`, per obstacle)."""
        groups: dict[str, list[int]] = {}
        for k, obs in enumerate(obstacles):
            if obs.body is not None:
                groups.setdefault(obs.body, []).append(k)
            elif concave[k]:
                groups.setdefault(obs.id, []).append(k)
        out = []
        for bid, idx in groups.items():
            if len(idx) == 1 and not concave[idx[0]]:
                continue  # what is left of a body is a plain convex rock
            polys = [obstacles[k].polygon for k in idx]
            hit = self._shapes.get(bid)
            if hit is not None and len(hit[0]) == len(polys) and all(a is b for a, b in zip(hit[0], polys)):
                shape, pos = hit[1], hit[2]
            else:
                rings = [np.asarray(p.exterior.coords)[:-1] for p in polys]
                pos = np.asarray(shapely.multipoints(np.vstack(rings)).convex_hull.centroid.coords[0])
                rel = [r - pos for r in rings]
                shape = hit[1] if hit is not None and hit[1].same_as(rel) else BodyShape(rel)
                self._shapes[bid] = (polys, shape, pos)
            out.append(Body(bid, shape, pos, obstacles[idx[0]].velocity, idx))
        return out

    def sights(self, bodies: list[Body], eyes: np.ndarray, reach: np.ndarray, near: float, now: float) -> tuple[np.ndarray, list, np.ndarray, np.ndarray]:
        """Sample points worth testing in this look, and whose they are:
        (points (n, 2), [(body, first, last, cells)], close?, eyes). `eyes` are (x, y,
        heading, half angle) and `reach` how far each sees. Whole cells out of
        every eye's cone are dropped here, cheaply. `close?` marks the points
        that may lie within `near` of an eye, and the returned indices those eyes."""
        pts, owners, close, n = [], [], [], 0
        close_eyes = np.zeros(len(eyes), dtype=bool)
        far = reach + CELL  # a cell's points lie within 0.71 + POINT_LIFT of its centre
        for b in bodies:
            x0, y0, x1, y1 = b.shape.hull.bounds
            rel = eyes[:, :2] - b.pos
            e = np.flatnonzero((rel[:, 0] > x0 - far) & (rel[:, 0] < x1 + far) & (rel[:, 1] > y0 - far) & (rel[:, 1] < y1 + far))
            if not len(e):
                continue
            mem = self.memory.get(b.id)
            s = b.shape
            want = (s.visible if mem is None or not self._same_body(mem, b, now) else mem.wanted(s)) & s.visible
            i, j = np.nonzero(want)
            if not len(i):
                continue
            dx = (i + s.ix0 + 0.5)[None] * CELL - rel[e, 0, None]
            dy = (j + s.iy0 + 0.5)[None] * CELL - rel[e, 1, None]
            d = np.sqrt(dx * dx + dy * dy)
            by = d <= near + CELL
            # In the cone: near its axis, or within a cell of it.
            h, half = eyes[e, 2, None], eyes[e, 3, None]
            along = dx * np.cos(h) + dy * np.sin(h)
            across = np.abs(dy * np.cos(h) - dx * np.sin(h))
            cone = (half >= np.pi / 2) | (across * np.cos(half) - along * np.sin(half) <= CELL)
            hit = by | ((d <= far[e, None]) & cone)
            keep = np.zeros(s.shape, dtype=np.int8)
            keep[i, j] = hit.any(0)
            keep[i, j] += by.any(0)
            close_eyes[e[by.any(1)]] = True
            c = s.point_cell
            level = keep[c[:, 0], c[:, 1]]
            sel = level > 0
            if not sel.any():
                continue
            p = s.points[sel] + b.pos
            pts.append(p)
            close.append(level[sel] > 1)
            owners.append((b, n, n + len(p), c[sel]))
            n += len(p)
        if not pts:
            return np.zeros((0, 2)), [], np.zeros(0, dtype=bool), np.zeros(0, dtype=int)
        return np.vstack(pts), owners, np.concatenate(close), np.flatnonzero(close_eyes)

    @staticmethod
    def _same_body(mem: Memory, b: Body, now: float) -> bool:
        """Same outside as remembered? (Else it is met as a new body.)"""
        a = mem.shape
        return a is b.shape or (a.shape == b.shape.shape and (a.ix0, a.iy0) == (b.shape.ix0, b.shape.iy0)
                                and a.hull.symmetric_difference(b.shape.hull).area < 1e-3)

    def ghost_points(self, bodies: list[Body], now: float) -> list[tuple[str, float, float]]:
        """For every remembered body that is no longer where the fleet expects
        it: points inside its believed rock. Seeing one means it is gone."""
        live = {b.id: b for b in bodies}
        out = []
        for bid, mem in self.memory.items():
            b = live.get(bid)
            at = mem.at(now)
            if b is not None and self._same_body(mem, b, now) and float(np.linalg.norm(b.pos - at)) <= MOVED:
                continue
            for ring in mem.outlines:
                p = Polygon(ring).representative_point()
                out.append((bid, p.x + at[0], p.y + at[1]))
        return out

    def look(self, belief: BeliefMap, bodies: list[Body], seen: set[str], owners: list, in_view: np.ndarray, now: float) -> None:
        """Take in one look: `seen` body ids, and which sample points are in view."""
        cells: dict[str, np.ndarray] = {}
        for b, first, last, c in owners:
            hit = in_view[first:last]
            if hit.any():
                seen.add(b.id)
                cells[b.id] = np.unique(c[hit], axis=0)
        for b in bodies:
            mem = self.memory.get(b.id)
            if b.id in seen:
                if mem is None or not self._same_body(mem, b, now):
                    if mem is not None:
                        self.forget(belief, b.id)
                    mem = self.memory[b.id] = Memory.fresh(b, now)
                mem.pos, mem.vel, mem.seen = b.pos, b.vel, now
                if b.id in cells:
                    mem.learn(b.shape, cells[b.id])
            if mem is None:
                continue
            if mem.dirty and now - mem.published >= PUBLISH_S:
                mem.outlines = mem.believed(b.shape)
                mem.verts = []
                mem.revision += 1
                mem.dirty = False
                mem.published = now
                self._write(belief, b.id, mem, moved=True)
            elif b.id in seen:
                self._write(belief, b.id, mem, moved=bool(mem.vel.length_sq()))

    @staticmethod
    def _write(belief: BeliefMap, bid: str, mem: Memory, moved: bool) -> None:
        if moved or not mem.verts:
            mem.verts = [tuple(Vec2(x, y) for x, y in (ring + mem.pos).tolist()) for ring in mem.outlines]
        name = f"{bid}{PART}{mem.revision}"
        ids = [name if k == 0 else f"{name}{PART}{k}" for k in range(len(mem.verts))]
        for old in mem.records:
            if old not in ids:
                _drop(belief, old)
        for rid, verts, ring in zip(ids, mem.verts, mem.outlines):
            c = ring.mean(axis=0) + mem.pos
            belief.observe_obstacle(ObstacleRecord(rid, verts, Vec2(float(c[0]), float(c[1])), mem.vel, mem.seen))
        mem.records = ids

    def forget(self, belief: BeliefMap, bid: str) -> None:
        mem = self.memory.pop(bid, None)
        for rid in mem.records if mem is not None else ():
            _drop(belief, rid)

    # ------------------------------------------------------------ questions

    def unknown_at(self, pt: Vec2, now: float) -> str | None:
        """The body in whose unseen inside `pt` lies, if any."""
        for bid, mem in self.memory.items():
            c = mem.cell(pt, now)
            if c is not None and not mem.known[c]:
                return bid
        return None

    def holding(self, pt: Vec2, now: float) -> list[str]:
        """Every body whose hull holds `pt`."""
        return [bid for bid, mem in self.memory.items() if mem.cell(pt, now) is not None]

    def unknown_area(self, bid: str, now: float):
        """The unseen part of a body's hull (for drawing)."""
        mem = self.memory[bid]
        s = mem.shape
        i, j = np.nonzero(s.inside & ~mem.known)
        if not len(i):
            return None
        x, y = (i + s.ix0) * CELL, (j + s.iy0) * CELL
        area = shapely.union_all(shapely.box(x, y, x + CELL, y + CELL)).intersection(s.hull)
        at = mem.at(now)
        return translate(area, at[0], at[1])

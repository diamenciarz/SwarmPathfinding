from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterator, Literal

import numpy as np

from swarmpathfinding.core.geom import Cell, Vec2

if TYPE_CHECKING:
    from swarmpathfinding.worlds.grid import GridWorld

# A moving obstacle seen where its remembered velocity predicts is not news.
# The map only changes (generation + 1) when it is seen off its predicted track
# by more than SURPRISE, changes velocity or shape, or has drifted DRIFT_BUMP
# since the last change (so planners' cached geometry never lags far behind).
SURPRISE = 0.3
DRIFT_BUMP = 1.5

# A drifting rock out of sight is coasted along its last velocity, but the
# longer ago it was seen, the less that guess is worth: planners grow it by
# GHOST_GROWTH units per second of age, up to GHOST_MAX_GROWTH.
GHOST_GROWTH = 0.1
GHOST_MAX_GROWTH = 2.0

# Jams (sim/simulation.py, Simulation._find_jams): a spot where ships meet
# head-on in a pass too narrow to get by each other is marked as a temporary
# rock in the fleet's memory, so planners route round it. Jams are not real
# rocks: vision never sees or forgets them, avoidance and physics ignore them.
JAM_PREFIX = "jam:"


def is_jam(obstacle_id) -> bool:
    return isinstance(obstacle_id, str) and obstacle_id.startswith(JAM_PREFIX)


UNKNOWN = np.int8(-1)
FREE = np.int8(0)
BLOCKED = np.int8(1)


@dataclass(slots=True)
class ObstacleRecord:
    id: str
    vertices: tuple[Vec2, ...]
    position: Vec2
    velocity: Vec2
    last_seen_time: float

    def uncertainty(self, now: float) -> float:
        """How far the real rock may be from its coasted ghost (0 for still rocks)."""
        if self.velocity.length_sq() == 0.0:
            return 0.0
        return min(GHOST_MAX_GROWTH, GHOST_GROWTH * max(0.0, now - self.last_seen_time))

    def ghost_position(self, now: float, freeze: bool = False) -> Vec2:
        if freeze:
            return self.position
        dt = max(0.0, now - self.last_seen_time)
        return self.position + self.velocity * dt


@dataclass(slots=True)
class BeliefMap:
    """Shared last-seen copy planners read. Never ground truth."""

    kind: Literal["grid", "continuous"]
    width: int
    height: int
    occupancy: np.ndarray  # int8 [height, width] — grid or fog raster
    seen_time: np.ndarray  # float64 [height, width], -1 never
    obstacles: dict[str, ObstacleRecord] = field(default_factory=dict)
    generation: int = 0
    freespace_unknown: bool = True
    # Derived data (e.g. planning grids) keyed by generation; see core/plan_grid.py.
    derived: dict = field(default_factory=dict, repr=False, compare=False)
    # obstacle id -> its position when the map last changed because of it
    anchors: dict = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def unknown_grid(cls, width: int, height: int) -> BeliefMap:
        occupancy = np.full((height, width), UNKNOWN, dtype=np.int8)
        seen_time = np.full((height, width), -1.0, dtype=np.float64)
        return cls(
            kind="grid",
            width=width,
            height=height,
            occupancy=occupancy,
            seen_time=seen_time,
        )

    @classmethod
    def from_truth_grid(cls, world: GridWorld) -> BeliefMap:
        belief = cls.unknown_grid(world.width, world.height)
        belief.occupancy[:, :] = np.where(world.blocked, BLOCKED, FREE)
        belief.seen_time[:, :] = 0.0
        return belief

    def clone_empty(self) -> BeliefMap:
        empty = BeliefMap.unknown_grid(self.width, self.height)
        empty.kind = self.kind
        empty.freespace_unknown = self.freespace_unknown
        return empty

    def is_unknown(self, cell: Cell) -> bool:
        if not self.in_bounds(cell):
            return False
        return int(self.occupancy[cell.y, cell.x]) == int(UNKNOWN)

    def is_blocked_for_planning(self, cell: Cell) -> bool:
        if not self.in_bounds(cell):
            return True
        value = int(self.occupancy[cell.y, cell.x])
        if value == int(BLOCKED):
            return True
        if value == int(UNKNOWN):
            return not self.freespace_unknown
        return False

    def in_bounds(self, cell: Cell) -> bool:
        return 0 <= cell.x < self.width and 0 <= cell.y < self.height

    def revealed_fraction(self) -> float:
        known = np.count_nonzero(self.occupancy != UNKNOWN)
        return float(known) / float(self.width * self.height)

    def observe_cells(
        self,
        cells: Iterator[Cell] | list[Cell],
        truth: GridWorld,
        now: float,
    ) -> int:
        """Write ground truth for currently visible cells. Returns discrepancy count."""
        discrepancies = 0
        for cell in cells:
            if not self.in_bounds(cell) or not truth.in_bounds(cell):
                continue
            actual = BLOCKED if truth.is_blocked(cell) else FREE
            previous = int(self.occupancy[cell.y, cell.x])
            if previous != int(actual):
                discrepancies += 1
                self.generation += 1
            self.occupancy[cell.y, cell.x] = actual
            self.seen_time[cell.y, cell.x] = now
        return discrepancies

    def observe_mask(self, visible: np.ndarray, truth_blocked: np.ndarray, now: float) -> int:
        """Vectorised `observe_cells`: write truth for every True cell of `visible`.

        Returns how many cells changed value (unknown -> known counts too).
        """
        actual = np.where(truth_blocked, BLOCKED, FREE).astype(np.int8)
        changed = visible & (self.occupancy != actual)
        n = int(np.count_nonzero(changed))
        if n:
            self.occupancy[changed] = actual[changed]
            self.generation += 1
        self.seen_time[visible] = now
        return n

    def stale_cells(self, truth_blocked: np.ndarray) -> np.ndarray:
        """Known cells whose remembered value no longer matches the world."""
        known = self.occupancy != UNKNOWN
        remembered_blocked = self.occupancy == BLOCKED
        return known & (remembered_blocked != truth_blocked)

    def observe_obstacle(self, record: ObstacleRecord) -> bool:
        previous = self.obstacles.get(record.id)
        self.obstacles[record.id] = record
        if previous is None:
            changed = True
        elif record.velocity.length_sq() == 0.0 and previous.velocity.length_sq() == 0.0:
            changed = previous.position.dist_sq(record.position) > 1e-8 or previous.vertices != record.vertices
        else:
            predicted = previous.ghost_position(record.last_seen_time)
            anchor = self.anchors.get(record.id, previous.position)
            changed = (
                previous.velocity.dist_sq(record.velocity) > 1e-8
                or predicted.dist(record.position) > SURPRISE
                or anchor.dist(record.position) > DRIFT_BUMP
                or not _same_shape(previous, record)
            )
        if changed:
            self.anchors[record.id] = record.position
            self.generation += 1
        return changed

    def forget_obstacle(self, obstacle_id: str) -> bool:
        self.anchors.pop(obstacle_id, None)
        if obstacle_id in self.obstacles:
            del self.obstacles[obstacle_id]
            self.generation += 1
            return True
        return False

    def ghost_obstacles(self, now: float, freeze: bool = False) -> list[ObstacleRecord]:
        ghosts: list[ObstacleRecord] = []
        for record in self.obstacles.values():
            pos = record.ghost_position(now, freeze=freeze)
            delta = pos - record.position
            ghosts.append(
                ObstacleRecord(
                    id=record.id,
                    vertices=tuple(v + delta for v in record.vertices),
                    position=pos,
                    velocity=record.velocity,
                    last_seen_time=record.last_seen_time,
                )
            )
        return ghosts


def planning_polygon(record: ObstacleRecord, now: float, coast: bool = True):
    """The shapely polygon a planner should avoid for `record` at time `now`:
    coasted along its velocity and grown by its age uncertainty."""
    from shapely.geometry import Polygon

    pos = record.ghost_position(now, freeze=not coast)
    delta = pos - record.position
    poly = Polygon([(v.x + delta.x, v.y + delta.y) for v in record.vertices])
    if not poly.is_valid:
        poly = poly.buffer(0)
    grow = record.uncertainty(now)
    return poly.buffer(grow, quad_segs=3) if grow > 1e-3 else poly


def _same_shape(a: ObstacleRecord, b: ObstacleRecord, tol: float = 1e-6) -> bool:
    """Same outline relative to the position (a pure translation is the same shape)."""
    if len(a.vertices) != len(b.vertices):
        return False
    for va, vb in zip(a.vertices, b.vertices):
        da, db = va - a.position, vb - b.position
        if abs(da.x - db.x) > tol or abs(da.y - db.y) > tol:
            return False
    return True

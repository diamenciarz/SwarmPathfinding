# 10. Every setting in one table

Values are the recommended ones (the lab's defaults, or the benchmark setting where the lab default differs). Lengths in world units (ship radius 0.35, max speed 6), times in seconds. "Where" names the Python file and the section of this spec.

## World, belief, vision

| Setting | Value | Where |
|---|---|---|
| Ship radius | 0.35 | `physics/bodies.py`; file 1 |
| Frame | 1/30 s | file 5 |
| `SURPRISE` (off-track distance that counts as news) | 0.3 | `core/belief.py`; 1.2 |
| `DRIFT_BUMP` (drift since last bump that counts as news) | 1.5 | 1.2 |
| `GHOST_GROWTH` / `GHOST_MAX_GROWTH` | 0.1 per s / 2.0 | 1.2 |
| Vision cone radius / half-angle | 10 / 40° | 1.3 |
| `VISION_EVERY_S` | 0.1 | `sim/simulation.py`; 1.3 |
| `SAMPLE_SPACING` / `SAMPLE_LIFT` / seen reach | 0.5 / 0.02 / 0.05 | `sim/visibility.py`; 1.3 |
| `tunnel_fog` | on (off: spotting a concave rock reveals all of it) | `sim/simulation.py`; 1.6 |
| `CELL` (tunnel memory lattice) | 1.0 | `core/tunnels.py`; 1.6 |
| `POINT_STEP` / `POINT_LIFT` | 0.25 / 0.02 | 1.6 |
| `PUBLISH_S` | 0.25 | 1.6 |
| `OPENING` / `TINY` / `CLEAN` | 0.2 / 0.05 / 0.01 | 1.6 |
| `NEAR_SIGHT` | 2.0 | `sim/simulation.py`; 1.6 |

## Planner switch (optional)

| Setting | Value | Where |
|---|---|---|
| `DENSITY_R` (radius counted round each sample) | 5.0 | `planners/hybrid.py`; file 2 |
| `DENSITY_STEP` (sample spacing) | 2.0 | file 2 |
| `DENSE` (rocks per 100 square units) | 8.0 | file 2 |

## Weighted A*

| Setting | Value | Where |
|---|---|---|
| Grid resolution | 0.5 | `core/plan_grid.py`; 3.1 |
| Weight `w` | 1.0 (benchmarks); up to 3 trades length for speed | 3.2 |
| Straight-line / end margin | 1.5 cells | 3.2 |
| `POCKET_PROBE` | 128 cells | `planners/best_first.py`; 3.2 |
| `LOS_EVERY` | 32 (plus at 1, 8, 16, ...) | 3.2 |
| `ROUTES_PER_GOAL` | 48 | 3.3 |
| Fleet route `REACH` (repair zone) | 2 cells | 3.3 |
| Traffic | off | 3.4 |

## Gap graph (optional)

| Setting | Value | Where |
|---|---|---|
| `MARGIN` | 0.03 | `planners/gap_graph.py`; 4.1 |
| `COMFORT` / `SQUEEZE` | 0.24 / 4.0 | 4.1, 4.4 |
| `JAM_SHUT` | 1.5 (gaps at a jam narrower than this are closed) | 4.3 |
| `BORDER_STEP` | 8.0 | 4.3 |
| `REBUILD_S` | 1.0 | 4.5 |
| `LOCAL_UPDATES` / `LOCAL_MAX` | on / 12 | 4.5 |
| `CRUISE` | 6.0 | 4.8 |
| `LANE` / `HEADWAY` | 1.2 / 0.2 | 4.8 |
| `TRAFFIC_WINDOW` | 4.0 | 4.8 |
| `CROWD_EXP` | 48 | 4.6 |
| `JOIN_SLACK` | 0.1 | 4.6 |
| Horizon (straight-line range) | infinite | 4.6 |
| Traffic | on | 4.8 |
| `WALL_REACH` | 1.0 | 4.9 |
| `POCKET_MIN_AREA` / `SLIVER` | 0.05 / 0.8 | 4.2, 4.10 |
| Goal key rounding | 0.5 | 4.6 |
| Goal fields kept across rebuilds | 32 | 4.7 |

## Orders and replanning

| Setting | Value | Where |
|---|---|---|
| `PLAN_BUDGET_MS` | 8.0 per frame | `sim/simulation.py`; 5.3 |
| `SHARE_R` | 4.0 | 5.3 |
| `check_every_s` | 1.0 (staggered) | 5.4 |
| `RETRY_S` | 0.5 | 5.5 |
| `STUCK_S` (and stuck speed) | 1.0 (under 0.3 units/s while wishing > 1) | 5.5 |
| `ARRIVE_EPS` | 0.5 | 5.6 |
| `QUEUE_REACH` | 4.0 | 5.6 |
| `PARK_SLACK` | 15.0 | 5.6 |
| `jams` | on | 5.7 |
| `JAM_STILL_S` | 1.0 (still time before a ship counts as held) | 5.7 |
| `JAM_TOUCH` | 2.0 (hull gap that still counts as a head-on meeting) | 5.7 |
| `JAM_ALONE_S` / `JAM_AHEAD` | 3.0 s / 0.8 | 5.7 |
| `JAM_R` | 0.6 (octagon radius) | 5.7 |
| `JAM_S` | 5.0 (first jam's lifetime; also how long a lifted spot stays unmarked) | 5.7 |
| `JAM_AGAIN` / `JAM_MEMORY_S` / `JAM_MAX` | 4.0 / 60.0 s / 8.0 (a pass that jams again: 5, 20, 40 s) | 5.7 |
| `BACK_UP_S` | 2.5 s (cars) | 5.5 |
| `JAM_CHECK_S` | 0.25 | 5.7 |
| `ENTER_R` | 1.75 | 5.8 |
| `EXPLORE_S` | 0.3 | 5.8 |
| `REST_WEIGHT` / `RIM_COST` | 1.5 / 12.0 | 5.8 |
| Frontier left alone | 5 s, for good after 3 tries (until the body's memory changes) | `core/tunnels.py`; 5.8 |
| `NO_NEARER_S` / `GRID_S` | 3.0 / 15.0 | 5.9 |
| `unstick` | on | 5.10 |
| `CREEP_R` / `CREEP_S` / `CREEP_SPEED` | 1.5 / 3.0 s / 1.2 | 5.10 |
| `JAM_CREEP_S` | 8.0 s | 5.10 |
| `MILL_R` / `MILL_S` | 4.0 / 12.0 s | 5.10 |

## Steering and avoidance

| Setting | Value | Where |
|---|---|---|
| `EDGE_MARGIN` / `SPREAD` / `AIM_ROOM` | 0.15 / 2.5 / 0.15 | `sim/portal.py`; 6.1 |
| `WAYPOINT_EPS` | 0.2 (kinematic) | 6.2 |
| `SIGHT_EVERY_S` / `SIGHT_RANGE` / `SIGHT_MARGIN` | 0.2 / 20 / 0.15 | 6.2 |
| Approach-speed braking margin | 0.8 of braking acceleration | `physics/chassis.py`; 6.3 |
| `tight_speed` / `tight_reach` | 1.0 / 1.5 | `sim/avoid.py`; 6.5 |
| Avoidance | rollout | 6.6 |
| `avoid_hz` | 10 (staggered) | 6.6 |
| `rollout_dirs` / angles | 9 / 0, ±0.35, ±0.8, ±1.4, ±2.2 rad | 6.6 |
| `ROLLOUT_SPEEDS` | 1.0, 0.5 | 6.6 |
| `ROLLOUT_S` / `ROLLOUT_DT` | 1.5 / 0.1 | 6.6 |
| Rollout `MARGIN` | 0.4 | 6.6 |
| Neighbour range | 8.0 | 6.6 |
| Score weights | progress 1, stray 0.15, crowd 1.5, collide 4 + 6 x earliness, change 0.1 | 6.6 |
| `STALL_S` / `LATE_HIT_SLACK` | 1.0 / 0.4 | 6.6 |

## Chassis

See file 7, table 7.1.

# 3. Weighted A* on a plan grid, with fleet routes

The recommended planner, used for every route unless the optional switch in file 2 is built. In the tests it was the cheapest single planner overall, with the steadiest worst frames. Gap routes that make no progress (file 5, 5.9) and tunnel searches also rely on it or its grid.

Python reference: `core/plan_grid.py`, `planners/best_first.py` (`GridBestFirst.plan`, `best_first_search`, `FleetRoutes`, `_pocket`).

## 3.1 The plan grid

- Resolution `0.5` units per cell (a 96 x 64 map is 192 x 128 cells).
- A cell is **blocked** when its centre lies inside a remembered rock grown by the ship radius (0.35), using the record's **last-seen** outline (not coasted: drift is handled by replanning when the generation bumps, and by avoidance).
- Built incrementally: keep per rock the stamp (bounding box + mask of covered cells) and a per-cell `int16` count of covering rocks. On a new generation, only rocks whose record changed are un-stamped and re-stamped. `blocked = count > 0`.
- Cached on the belief per generation. The simulation's route check also reads it (file 5).
- Unknown space is free.
- **Map border**: the cells within the ship radius of the map edge are blocked (`ceil(radius / resolution - 0.5)` rows/columns, 1 at 0.5 resolution). Without it, routes hugged the edge where avoidance (which treats the edge as a wall) could not follow, and ships stalled there.

Helper used everywhere: `segment_blocked(a, b, ignore_a, ignore_b)` samples the segment every half cell and reports whether any sample cell is blocked, skipping samples within `ignore_a` of `a` and `ignore_b` of `b` (so a ship hugging a rock inside its grown margin does not count as blocked). Outside the grid counts as blocked.

## 3.2 One plan

Input: belief, ship position `start`, goal, weight `w` (heuristic weight; the tests used `w = 1`, larger is faster and at most `w` times longer), current time, ship id.

1. `grid = plan_grid(belief)`. Copy `blocked` and unblock the goal cell (inflation can swallow a goal parked near a rock). The start cell is unblocked too.
2. **Straight line first.** `end = 1.5 * cell_size`. If `!segment_blocked(start, goal, end, end)`: return the path `[start, goal]` with no search.
3. **Shut-in check** (stops a failing search from flooding the whole map). `pocket(cell, 128)`: 4-connected flood of open cells from `cell`, giving up (= "open to the map") after `POCKET_PROBE = 128` cells; skipped at once when no blocked cell is within 2 cells.
   - If the goal is in a pocket that does not hold the start: re-target to the nearest open cell outside it that is itself open to the map (check the nearest `4 * 128` open cells by distance). A later replan reaches the real goal once the drifting rock has moved on. No such cell: fail.
   - Else if the start is in a pocket (and the goal is not): if the pocket is tiny (at most `ESCAPE_CELLS = 4` cells, i.e. the ship sits inside a rock's grown margin or a jam), plan from the centre of the nearest open cell outside it and prepend the start (an escape step). Otherwise fail at once (the ship is boxed in; steering and the stuck rule deal with it).
4. **Search.** 8-connected best-first, `f = g + w * h`, octile `h` (`max(dx,dy) + (sqrt2 - 1) * min(dx,dy)`), no corner cutting (a diagonal step needs both side cells open), closed cells never reopened, ties to larger `g` then insertion order. Costs are in cells (1 and sqrt 2).
5. **Early stops** (asked for every expanded cell `c`, expansion count `n`):
   - **Fleet route join**: if `c` is a cell of a fleet route stored for this goal (3.3), stop; the path is the search path to `c` followed by the rest of that route. If that route cell is on the route's straight tail, it only counts if `c` still has a clear line to the goal.
   - **Goal in clear view**: at `n = 1`, at `n = 8, 16, 32, 64, ...` (powers of two from 8) and every `LOS_EVERY = 32` expansions, test `segment_blocked(centre(c), goal, 0, end)`; if clear, stop and end the path with a straight line to the goal.
6. **Result path**: `start`, the centres of the path cells (without the start cell), then either the joined route's cells or a straight line, then `goal`. If the first leg from an off-centre start would clip a blocked cell, insert the start cell's centre first.
7. **Store the route** (3.3) for this goal, so later ships join it.

Failure (no path): the ship gets no waypoints and retries after `RETRY_S = 0.5` s (file 5).

## 3.3 Fleet routes (reuse between ships and groups)

```
FleetRoutes (one per belief, per ship radius and resolution)
  goals: goal key -> (list of routes, index: flat cell -> (route, position in route))
  goal key = goal rounded to 0.01
  route = list of (flat cell index, kind)
     kind KNOT  a cell of the path
          LINK  a corner cell beside a diagonal step (so a crossing search cannot slip between two diagonal cells)
          LINE  a cell on the route's final straight line to the goal
  at most ROUTES_PER_GOAL = 48 routes per goal (oldest dropped)
```

- Every successful plan stores its cells (path cells, the corner cells beside diagonal steps, and, for a straight-line ending, the cells along that line; blocked cells skipped). When it joined another route, the joined part is appended.
- **Repair on map change** (`sync`, called at the start of every plan): diff the new blocked grid against the one the routes were checked on. Grow the changed cells by `REACH = 2` cells (8-neighbourhood). For every route, find the **last** route cell in that zone; drop everything up to and including it, keep the rest (if 2 or more cells). The kept tail runs through map nobody changed, and ships that have to go round the new rock rejoin it there. If the grid size changed, drop all.

## 3.4 What it costs and what to watch

- Per plan in the tests: a few hundred to a few thousand cells for the first ship to a new goal, a handful for followers (they meet a fleet route almost at once). Python: ~12 µs per cell expanded. Compiled: well under 1 µs.
- **Known weakness**: a goal shut in by a pocket **larger than 128 cells** (a big cave whose mouth a drifting rock closes) still makes a failing search flood every reachable cell. Rare in the tests. If it matters in the game: keep a connected-component labelling of the plan grid per generation (one flood fill, cheap in C++) and fail in O(1) when start and goal are in different components.
- **Traffic for A*** (`WeightedAStarPlanner.traffic`, booking narrow passages found on the grid) was built and measured: 1.5-4.7x the planning cost for no more arrivals. Leave it out.

## 3.5 Engine notes

- Godot's `AStarGrid2D` cannot do the early stops (fleet route join, clear-view stop) or the per-goal route store. Write the search yourself in C++ (or C#): a binary heap of `(f, -g, counter, cell)`, flat arrays for `g`, `parent`, `closed` sized to the grid, reset with a generation stamp instead of clearing.
- `segment_blocked` is a sampled walk; a supercover line (Amanatides-Woo) over the grid gives the same answer with no sampling gaps and is fine to use instead.

# Ship swarm: first headline results

This is step 7 of the build order in [07-ship-swarm-architecture.md](07-ship-swarm-architecture.md). It is the first run of the headline experiment: every long-range planner × every local avoidance, for both chassis.

## Setup

Command: `uv run python -m swarmpathfinding.bench.ship_swarm --quick`

| | |
|---|---|
| Map | Randomised `asteroids` fields, density 0.08-0.18, half the rocks drifting at 0.5-1.5 u/s |
| Ships | 16-24 per field, in 2-4 groups, starting clumped or scattered |
| Vision | Fog of war, cone vision with radius 8-12, blocked by rocks |
| Orders | Re-ordering every 0-20 s (0 means never), route check every 1 s |
| Limit | 90 s per run |
| Runs | **4 fields per chassis**, so 64 runs per chassis |

Each number is a mean over the 4 fields. A field where not every ship arrived counts as a makespan of 90 s.

The full run (`ship_swarm` without `--quick`) uses 20 fields and 30-60 ships. It takes a few hours on 4 cores, so run it on the desktop.

**These are small samples.** Only differences of several times are worth reading. Arrival rates swing a lot from one field to the next.

## Metrics (new in step 7)

| column | meaning |
|---|---|
| rock hits/ship-min | Times a ship *starts* touching a rock, per minute of a ship still under way |
| ship hits/ship-min | The same for two ships starting to overlap |
| stuck | Share of ship-time spent wanting to move (route wish above 1 u/s) while standing still |
| plan ms/frame, p95 | Long-range planning time per simulation frame: the mean and the 95th percentile |
| avoid ms/frame | Time spent in rock-aware avoidance per frame |
| replans/s | Planner calls per simulated second (for the whole fleet) |
| gap table hits | `gap_graph` only: share of route lookups answered from the shared next-gap table |

All of these columns are also in the CSVs and on the lab's Results tab. When a benchmark contains omni or car ships, the summary table switches to these columns.

## Omni ships (thrust and drift)

| planner + avoidance | all arrived | arrived | makespan s | rock hits/ship-min | ship hits/ship-min | stuck | plan ms/frame | plan p95 | avoid ms/frame | replans/s | gap table hits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| visibility_horizon+orca | 75% | 93% | 43.5 | 14.11 | 1.46 | 0.8% | 5.48 | 18.43 | 0.00 | 12.49 | - |
| visibility_horizon+orca_rocks | 50% | 81% | 55.2 | 3.26 | 1.21 | 1.4% | 5.32 | 18.89 | 7.96 | 12.49 | - |
| visibility_horizon+rollout | 50% | 78% | 56.0 | 1.31 | 0.80 | 2.4% | 5.69 | 20.49 | 10.46 | 12.26 | - |
| tangent_bug+rollout | 50% | 81% | 61.0 | 0.97 | 0.70 | 7.9% | 1.27 | 3.81 | 10.47 | 13.52 | - |
| direct+rollout | 50% | 82% | 61.3 | 1.85 | 0.81 | 6.2% | 0.00 | 0.01 | 9.66 | 12.84 | - |
| gap_graph+orca_rocks | 50% | 78% | 68.5 | 1.66 | 0.68 | 2.7% | 4.52 | 23.53 | 9.27 | 11.58 | 8% |
| direct+orca | 50% | 78% | 69.5 | 20.15 | 1.81 | 9.2% | 0.00 | 0.01 | 0.00 | 14.24 | - |
| gap_graph+rollout | 50% | 81% | 70.9 | 0.91 | 0.60 | 1.8% | 4.56 | 23.32 | 11.72 | 12.06 | 11% |
| tangent_bug+orca_rocks | 50% | 80% | 72.3 | 6.19 | 0.87 | 8.6% | 1.40 | 4.19 | 8.21 | 14.11 | - |
| visibility_horizon+avo | 50% | 84% | 73.0 | 2.74 | 0.69 | 1.9% | 7.13 | 21.52 | 9.17 | 12.36 | - |
| tangent_bug+orca | 50% | 76% | 79.9 | 19.55 | 1.88 | 8.4% | 1.31 | 3.85 | 0.00 | 13.82 | - |
| direct+orca_rocks | 25% | 74% | 73.1 | 6.54 | 0.79 | 12.4% | 0.00 | 0.01 | 7.93 | 14.98 | - |
| gap_graph+orca | 25% | 71% | 73.3 | 8.78 | 1.21 | 1.3% | 4.36 | 22.62 | 0.00 | 11.81 | 15% |
| direct+avo | 25% | 71% | 73.3 | 5.28 | 0.68 | 11.4% | 0.00 | 0.01 | 9.00 | 15.00 | - |
| tangent_bug+avo | 25% | 74% | 73.3 | 4.91 | 0.70 | 9.2% | 1.38 | 4.27 | 9.44 | 14.09 | - |
| gap_graph+avo | 25% | 74% | 73.9 | 1.58 | 0.66 | 2.6% | 4.47 | 23.16 | 10.52 | 11.31 | 10% |

## Cars (steer and grip)

| planner + avoidance | all arrived | arrived | makespan s | rock hits/ship-min | ship hits/ship-min | stuck | plan ms/frame | plan p95 | avoid ms/frame | replans/s | gap table hits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| visibility_horizon+orca_rocks | 50% | 76% | 55.7 | 6.82 | 0.84 | 4.8% | 8.97 | 28.53 | 8.09 | 13.25 | - |
| direct+rollout | 50% | 72% | 77.5 | 2.13 | 1.07 | 9.3% | 0.00 | 0.01 | 11.18 | 14.11 | - |
| tangent_bug+orca_rocks | 25% | 68% | 73.4 | 10.09 | 0.86 | 6.9% | 1.47 | 4.18 | 8.07 | 14.26 | - |
| tangent_bug+rollout | 25% | 66% | 73.9 | 1.80 | 0.89 | 9.1% | 1.44 | 4.56 | 11.48 | 14.13 | - |
| visibility_horizon+orca | 25% | 78% | 77.5 | 12.14 | 1.38 | 7.8% | 9.46 | 29.73 | 0.00 | 13.10 | - |
| gap_graph+rollout | 25% | 65% | 84.3 | 1.35 | 0.78 | 12.2% | 5.16 | 27.14 | 13.45 | 12.41 | 14% |
| gap_graph+orca | 25% | 72% | 84.5 | 8.09 | 0.98 | 7.8% | 4.95 | 25.88 | 0.00 | 12.07 | 14% |
| gap_graph+orca_rocks | 0% | 49% | 90.0 | 5.90 | 0.84 | 8.1% | 5.25 | 26.60 | 9.76 | 12.07 | 13% |
| gap_graph+nh_orca | 0% | 46% | 90.0 | 5.14 | 0.46 | 7.6% | 5.74 | 28.10 | 10.07 | 11.93 | 11% |
| direct+orca | 0% | 37% | 90.0 | 17.25 | 1.29 | 21.3% | 0.01 | 0.01 | 0.00 | 17.18 | - |
| visibility_horizon+nh_orca | 0% | 41% | 90.0 | 5.85 | 0.62 | 8.4% | 8.44 | 28.13 | 9.54 | 13.26 | - |
| direct+orca_rocks | 0% | 48% | 90.0 | 11.43 | 1.15 | 10.2% | 0.01 | 0.01 | 8.64 | 14.74 | - |
| visibility_horizon+rollout | 0% | 52% | 90.0 | 2.08 | 0.78 | 12.1% | 10.69 | 31.48 | 12.19 | 12.97 | - |
| direct+nh_orca | 0% | 40% | 90.0 | 5.57 | 0.61 | 10.6% | 0.01 | 0.01 | 9.22 | 15.06 | - |
| tangent_bug+orca | 0% | 35% | 90.0 | 17.24 | 1.31 | 18.6% | 1.74 | 5.78 | 0.00 | 16.38 | - |
| tangent_bug+nh_orca | 0% | 42% | 90.0 | 6.27 | 0.63 | 9.3% | 1.72 | 4.86 | 9.71 | 14.59 | - |

## What it says

1. **Rollouts are the safest avoidance for both chassis, whatever the planner.** Rock hits drop 5-20x compared with ships-only ORCA:
   - Omni: about 0.9-1.9 against 9-20 per ship-minute.
   - Cars: about 1.4-2.1 against 8-17.

   The extra cost is about 10-13 ms per frame for 16-24 ships in Python, measured with each ship updating at 10 Hz.
2. **Ships-only ORCA arrives fastest when the planner already keeps ships off rocks.** For example, `visibility_horizon+orca` is the quickest omni pair. It pays for that with 10x more rock hits. In a game where rocks hurt, that is not acceptable.
3. **No planner clearly wins on arrival yet.** At 4 fields the spread between planners is smaller than the spread between fields. Planning cost does separate them:
   - `tangent_bug`: about 1.5 ms per frame (p95 4-6 ms).
   - `gap_graph`: about 5 ms (p95 about 25 ms).
   - `visibility_horizon`: 5-10 ms (p95 18-31 ms).
   - `direct`: zero.

   The gap graph's p95 is still high, because a full graph rebuild lands on one frame.
4. **The shared next-gap table hardly gets used: only 8-15% hits.** Groups rarely share gaps on these maps and goals move with the re-orders. Sharing will not pay off unless it is keyed more coarsely. *Update: the real cause was that the table was thrown away on every graph rebuild. It now reaches about 70-80% (see Follow-ups).*
5. **Cars are the hard case.** At best, about three quarters of the cars arrive within 90 s, and `nh_orca` is the worst avoidance for them. The cars' trouble is turning near rocks, not planning: their stuck share is usually several times the omni ships' for the same pair (for example 12% against 2% for `gap_graph+rollout`). *Update: most of this came from re-orders arriving faster than cars can cross the map. See Follow-ups.*
6. **The VO-based modes (`orca_rocks`, `avo`, `nh_orca`) keep ships off rocks but stall crowds near goals tucked between rocks.** That is visible as a lower "arrived" share than `orca` for the same planner.

## What to look at next

- The full-size run, 20 fields with 30-60 ships, to see whether any planner difference survives more samples.
- Car-specific work:
  - A reverse candidate in the rollouts.
  - Route waypoints that respect the turning circle.
- Gap graph:
  - Spread its rebuild over frames to cut the p95.
  - A coarser sharing key, so the next-gap table is actually reused.

## Follow-ups (same day)

### Avoidance cost: ORCA against rollouts

These are per-frame avoidance times on the asteroid map, with omni ships, `gap_graph`, 20 s runs, averaged over 2 seeds. Two runs went in parallel, so the absolute numbers are a little high. The ratios hold.

| ships | avoidance | ms/frame | p95 | rock hits/ship-min |
|---|---|---|---|---|
| 40 | `orca` (ships only) | 0.8 | 1.6 | 10.3 |
| 40 | `orca_rocks` | 12.8 | 17.4 | 0.9 |
| 40 | `rollout` (9 directions, 1.5 s, 10 Hz) | 19.2 | 27.7 | 0.6 |
| 40 | `rollout`, 5 directions | 17.0 | 23.8 | 0.5 |
| 40 | `rollout`, 15 directions | 22.3 | 29.8 | 1.1 |
| 40 | `rollout`, 5 Hz | 12.8 | 17.8 | 0.9 |
| 40 | `rollout`, 20 Hz | 22.1 | 29.3 | 0.6 |
| 40 | `rollout`, 0.8 s look-ahead | 12.0 | 15.8 | 1.3 |
| 100 | `orca` | 3.5 | 5.5 | 9.1 |
| 100 | `orca_rocks` | 21.6 | 26.9 | 2.1 |
| 100 | `rollout` | 37.4 | 50.8 | 1.0 |
| 100 | `rollout`, 5 directions, 5 Hz | 21.6 | 30.4 | 0.7 |

- Plain ORCA between ships is about 10-20x cheaper than rollouts. It is also tunable: neighbour count, horizon and update rate. It is already cheap because it only solves a tiny linear program per ship.
- Most of the rollout cost is per ship, not per direction: going from 5 to 15 directions costs about 30% more. The update rate and the look-ahead are the knobs that matter. Halving the update rate to 5 Hz halved the cost with no measurable loss in these runs.
- These knobs are now in the lab: *Avoidance updates / s*, *Rollout directions* and *Rollout look-ahead* (side panel and lab menu), and `--avoid-hz`, `--rollout-dirs` and `--rollout-s` on the command line.
- The timings are Python. A compiled game version would be far cheaper, but the ratios should hold.

### Where the gap graph's slow frames came from

Every slow frame (58 of the 60 frames at or above p95) was a frame where the graph was rebuilt from scratch:
- A rebuild costs about 15-20 ms.
- The first searches on the fresh graph then re-measure up to a few hundred gaps, which costs another 10-35 ms.

In fog, the fleet's map changes about 9-11 times a second, because a drifting rock seen slightly off its predicted track counts as a change. Each change threw the graph away, and **the shared next-gap table went with it**. That is why reuse was so low.

Fixes:
- The graph is now rebuilt only when a rock is discovered or forgotten, or every 0.5 s for drift.
- The next-gap table is keyed by the two rocks a gap lies between, so it survives rebuilds.

40 omni ships, seed 2, 40 s:

| | before | after |
|---|---|---|
| plan ms/frame | 7.4 | 2.7 |
| plan p95 | 29 | 17 |
| rebuilds | 305 | 137 |
| table reuse | 15% | 69% |

The remaining p95 frames are still rebuilds, triggered by newly discovered rocks. Spreading a rebuild over several frames is the next step if that matters.

The gap-graph view now draws the shared table for the focus ship's goal: magenta dots on solved gaps, with lines to the gap each one leads to. Its top line shows the gap count, whether this route reused the table, and the fleet's reuse rate.

### Cars: the "hard case" was mostly the re-orders

In the quick run, a group was often re-ordered every 3-5 s, and crossing a 96-unit map takes a car 15-25 s. So many cars never reached any goal before the next order. "Arrived" only counts the last order, so those runs looked like failures.

- Two new metrics count every order: *trips/ship-min* (arrivals per ship-minute) and *trip s* (mean time from an order to arriving).
- Cars can now **reverse**:
  - A wish more than about 115° off the nose, at low speed, makes the car back up at full lock until it is within about 50° of the wish, then it drives on. That is a three-point turn.
  - Rollouts also try 3 back-up candidates.
  - It is on by default. The side panel has a *Cars can reverse* switch.

6 car fields, 16-24 cars, 2-4 groups, **no re-orders**:

| pair | reverse | arrived | makespan s | trip s | stuck | rock hits/ship-min |
|---|---|---|---|---|---|---|
| `direct+rollout` | off | 98% | 54.7 | 16.0 | 9.9% | 2.93 |
| `direct+rollout` | **on** | 99% | **36.8** | **14.8** | **4.8%** | **1.87** |
| `gap_graph+rollout` | off | 100% | 53.2 | 24.2 | 13.2% | 2.40 |
| `gap_graph+rollout` | **on** | 98% | 56.2 | 22.2 | 9.6% | 1.65 |
| `gap_graph+orca` | off | 99% | 59.2 | 23.3 | 10.7% | 11.23 |
| `gap_graph+orca` | on | 98% | 63.0 | 24.1 | 9.5% | 13.28 |
| `direct+orca` | off | 86% | 90 | 30.9 | 24.1% | 18.58 |
| `direct+orca` | on | 89% | 90 | 32.3 | 22.8% | 18.78 |

- Without re-orders, 86-100% of cars arrive. Cars are slower and get stuck more than omni ships, but they are not failing.
- Reversing helps where the avoidance can choose it. With rollouts, stuck time falls by a quarter to a half, and rock hits by about a third. With ORCA it changes little, because ORCA never asks to back up.
- A new question: the gap graph's trips are about 50% longer than `direct`'s (22 s against 15 s) on these sparse fields. Its routes detour through wide gaps, and the cost it adds for narrow gaps may be too high. Worth a look in the lab.

## Incremental gap graph and traffic-aware gaps

### Rebuild only what changed

A rebuild no longer starts from nothing:
- Each rock's grown outline is cached. A drifting rock's outline is only moved along its track.
- A rock's signature is its whole predicted track (where it would be at t = 0, its velocity and its size). Seeing a drifting rock where the fleet expected it is therefore not a change.
- The new triangulation inherits every measured gap whose two rocks kept their signatures. Its ends move with the rocks. Only gaps that touch a new, lost or surprising rock are measured again.

40 omni ships, seed 2, 40 s: a rebuild went from about 29 ms to about 8 ms, the plan cost per frame from 2.7 ms to 1.6 ms, and the p95 from 17 ms to about 8 ms. About 70% of routes reuse the shared table.

### Narrow gaps cost only when crowded

The fixed penalty for narrow gaps is gone. Instead, the fleet keeps a list of bookings: for each gap, which ships plan to pass it and when.
- A gap has `width / 1.2` lanes (at least 1).
- Its extra cost is `1.0 * max(0, queued + 1 - lanes) / lanes`. Here `queued` counts ships due through it in the 4 s **before** this ship, which is the queue it would wait in.
- One ship alone never pays for a narrow gap. A crowd spreads over the gaps nearby in proportion to their width.
- The gap-graph view writes "booked / lanes" on every booked gap and draws it orange when it is over capacity.

### Why gap-graph trips were longer than direct

Every single plan was nearly straight: 1.00-1.04 times the straight-line distance, the same as a visibility graph. The ships still flew about 1.25 times that, even with avoidance off. There were four causes:
1. **Ships pushed each other off gaps in turn.** Traffic first counted ships due both before and after. On each replan, two ships would make each other's gap look full, and the routes flip-flopped. Now only ships ahead count.
2. **Detours leaked into the shared table.** A route bent by traffic was stored as the way to the goal for everyone. Leaving those routes out was tried, then reverted on 2026-12-11: it cut table reuse from about 50% to 11%, and fewer ships got home (see below).
3. **The search measured between gap midpoints.** A long Delaunay edge from a rock to the map border has its midpoint far off the way, so routes went round an opening close by. Now the search measures to the nearest point of each gap's free part.
4. **No straight-line check.** A ship that had already slipped past a gap through a rock's margin was sent back to the gap. Now a clear straight line within the horizon needs no gaps at all.

Omni, 6 fields of seed 7 (scenarios 0-2, 66 ships), no re-orders, 50 s:

| | arrived | flown / straight | mean trip |
|---|---|---|---|
| direct + rollout | 43 | 1.12 | 14.0 s |
| gap_graph + rollout, no traffic | 47 | 1.21 | 14.3 s |
| gap_graph + rollout, traffic | **58** | 1.26 | 18.1 s |

Traffic gets about a quarter more ships home in the same time. They fly slightly longer routes, because part of the crowd takes the next gap over. The mean trip is longer partly because the extra arrivals are the slow ones that otherwise would not have arrived at all. At 3.0 per queued ship the penalty over-detoured (47 arrived, 1.42); 1.0 is roughly one ship spacing.

## Detours round placed walls, and looking ahead along the path (2026-12-11)

Stan placed a wall across the route of gap-graph cars, and they drove into it. Reproduction: 8 cars, fog, no avoidance, a 16-unit row of boxes across the route after 2 s, 3 seeds per map, 60 s.

| cars home (of 24) | polygons | asteroids |
|---|---|---|
| gap_graph before | 9 | 11 |
| gap_graph now | 22 | 23 |
| weighted_a_star | 20 | 21 |

Causes and fixes:
1. **Stale shared routes.** The shared table still held a route from before the wall. Its last step was "straight to the goal", which now ran through the wall. Every ship that reached that gap trusted it, so the cars kept replanning into the wall. Now a remembered route is checked before it is used. Each gap must still exist and be open, each must share a triangle with the one before, and the last one must border the goal's triangle. A broken route is deleted from the table.
2. **A wall that only partly covered a gap shut all of it.** A gap with a third rock across it was closed outright. A long rock-to-border edge partly covered by the new wall was therefore sealed off. Now the gap keeps the widest stretch that is still free.
3. **Ships pinned in a sealed pocket.** A ship pressed against the wall can sit in a sliver triangle whose gaps are all closed. If the search from its own triangle fails, it now starts again from every triangle within reach.
4. **Crossing a triangle round its corner rock.** Going from one gap to the next means passing the rock the two gaps share. If that rock reaches the triangle's third edge, for example a rock touching the map border, it splits the triangle and the way is shut. This is now checked.

**Shared table and traffic:** the table again stores routes that traffic bent. Leaving them out cut reuse to about 11%, and got 49 of 66 ships home against 55 of 66 with them stored.

**Look-ahead for every planner:** grid paths are chains of short legs. A ship that drifted a little off one went back to the nearest path point, and braked hard to do it. Ships now head for the farthest path point in clear view. Clear means no remembered rock within a ship radius plus 0.15 of the line. Each ship looks up to 20 units ahead, about five times a second. This applies to every planner except the gap graph, which already steers through its gaps. Weighted A* on 4 seeds, 8 ships:

| mean trip | before | after |
|---|---|---|
| omni, polygons | 10.0 s | 6.2 s |
| omni, asteroids | 12.8 s | 6.2 s |
| car, polygons | 7.7 s | 6.8 s |

## Goal fields replace the next-gap table; queue-based gap capacity (2026-12-11)

**Why:** once the shared next-gap table filled up, planned routes ran 1.3 to 1.6 times the shortest route. A ship's search stopped at the first gap it found in the table and followed "the rest of someone else's route". Nothing checked that the remembered route was still the best one from there.

**Goal field.** Each goal now gets one shared field: a backward Dijkstra from the goal's triangle over the gaps.
- It stores the exact cost to go from every gap it has settled, and which gap comes next.
- It grows only as far as some ship needs it, and resumes when a ship starts beyond it (like Silver's Reverse Resumable A*).
- A ship runs A* with that cost to go as its heuristic. Without traffic the heuristic is exact, so the search just walks down the field, one step per gap on the route. A crowded gap adds cost, so the ship leaves the "highway" exactly where a way round becomes cheaper, and nowhere else.
- The areas are the triangles of the planar gap graph, and a field's settled gaps are the optimal connections from every area to the goal's area.
- Fields belong to the graph. When a rock is discovered or forgotten, the graph is rebuilt and the fields go with it, so a route that new information made worse is never reused. A field of still rocks is no longer rebuilt every 0.5 s; only drifting rocks trigger timed rebuilds.
- Bug found while building it: a route may not touch a gap and turn back into the same triangle. Allowing that stranded 6 of 8 cars on one seed.

**Gap capacity as a queue.**
- A gap has `1 + free width / 1.2` lanes, where the free width is what is left after both rocks are grown by a ship radius. Any open gap fits one ship.
- Each ship holds a lane for one headway (1.2 / cruise speed, about 0.2 s).
- A ship's extra cost is the time it would wait behind the ships booked before it, converted to distance. Ships in a column never wait. Only ships that arrive together, beyond the lane count, do.

Results (cars, fog, no avoidance, 8 ships):

| | gap graph | weighted A* |
|---|---|---|
| no wall, polygons, 4 seeds: home / mean trip | 32/32, 7.1 s | 32/32, 6.8 s |
| no wall, asteroids, 4 seeds | 32/32, 8.4 s | 32/32, 6.3 s |
| wall across the route, polygons, 3 seeds | 24/24 | 20/24 |
| wall across the route, asteroids, 3 seeds | 21/24 | 21/24 |

With rollout avoidance on 66 omni ships, 57 got home (55 before) and flew 1.18 times the straight-line distance (1.22 before).

Planned routes now match the visibility graph's to within a few percent. The exception is a gap narrower than a ship plus 2 × 0.15 clearance, which the gap graph treats as closed and the visibility graph squeezes through. There, routes can be about 15% longer. Asteroid seed 3 (drifting rocks) is still slower than A*, 17 s against 11 s. That case is left for when dynamic rocks are tested.

## Tight gaps stay open at a cost (2026-12-11)

Before this change, a gap was open only if a ship fitted with 0.15 to spare on each side, so it had to be at least 1.0 wide. Gaps narrower than that, which a ship could still squeeze through, counted as closed. Now:
- Rocks are grown by the ship radius + 0.03 (`MARGIN`). Any gap a ship fits through is open.
- A gap with less than 0.24 of spare width (`COMFORT`) costs up to 4 extra distance units (`SQUEEZE`). The extra cost is largest when the ship only just fits and falls to zero at 0.24. A ship squeezes through when the way round is long, and takes the roomier gap when it is short.
- Ships still aim at least 0.15 from either end of a gap where the gap allows (`AIM_ROOM` in sim/portal.py).
- The goal field is now any-angle, like Theta*. A gap whose straight line to the point after the next gap still passes through the next gap links there directly. Without this, long rock-to-border gaps bent routes and made a tight opening look half as far again as it is.
- Without rock-aware avoidance, every planner now steers round a rock corner that blocks the straight line to its next waypoint. Inside a gap-graph triangle, a rock's corner can stick out between a car and its next gap. With rock-aware avoidance this is left to the avoidance, because doing both fought each other: 2 of 10 cars got home with nh_orca.

Planned routes now match or beat the visibility graph's.

| Cars, fog, no avoidance | gap graph | weighted A* |
|---|---|---|
| no wall, 4 seeds × 2 maps | 64/64 home, 7.5–7.8 s | 64/64 home, 6.2–6.7 s |
| wall across the route, polygons | 24/24 | 23/24 |
| wall across the route, asteroids | 21/24 | 21/24 |

With rollout avoidance on 66 omni ships, 56 got home and flew 1.17 times the straight-line distance. Runs vary by about ±2 ships between repeats.

## Drifting rocks: reuse instead of redo (2026-12-11)

Profiled with 40 omni ships, fog, cone vision, rollout avoidance and half the rocks drifting. Before this change, drifting rocks roughly tripled the replans. Most of them were not needed: whenever the fleet's map changed (several times a second with drifting rocks), every ship parked round its goal planned again. Planning itself was only about 10% of a frame. The rest went to avoidance (about 40%), fog vision (about 20%) and moving the rocks (about 12%).

What changed:
- **Parked ships stay parked.** A ship that has reached its goal plans again only if it is pushed more than 2.0 (`PARK_SLACK`) farther from the goal than where it parked.
- **The planning grid redraws only changed rocks.** Each rock's raster stamp is kept with a per-cell count, so a new map version redraws only the rocks that were discovered, forgotten or seen off their predicted track. The result matches a full redraw cell for cell.
- **Drifting rocks are moved, not rebuilt.** The world translates each rock's polygon with one vectorised shapely call and carries its centroid along. Avoidance keeps each believed rock's hull and inflate directions once per sighting, so each frame needs one add instead of hull + inflate. Grown outlines and edge planes are cached per radius and moved with the rock.
- **Fog vision is cheaper.** The "eye pressed against a rock" check is one vectorised call, and corners are read only for rocks someone actually sees.

| 30 s, seed 2 | before | after |
|---|---|---|
| gap graph, still rocks: frame / plans | 28.3 ms / 747 | 23.4 ms / 765 |
| gap graph, drifting rocks | 31.3 ms / 1634 | 22.1 ms / 816 |
| weighted A*, still rocks | 24.2 ms / 475 | 18.8 ms / 375 |
| weighted A*, drifting rocks | 33.4 ms / 1249 (19 failed) | 17.8 ms / 480 (1 failed) |

Arrivals are unchanged (35–40 of 40). The gap graph's own planning cost barely moved, because parked ships' replans were cheap goal-field lookups. Its remaining cost is the graph rebuild every 0.5 s while rocks drift plus re-growing the goal field. Carrying the goal field over a drift-only rebuild would save at most about 2% of a frame, so it was left out: the field is still exact for the graph it was built on.

## Faster rollout avoidance, parked ships stay put (2026-12-11)

Stan pointed out that ships keep arriving at the goal and push the parked ones outwards, so parked ships should not fight their way back. `PARK_SLACK` is now 15. A parked ship plans again only if it ends up more than 15 units farther from the goal than where it parked.

Rollout avoidance was about 40% of a frame. It now makes exactly the same choices as before, but faster:
- Every ship's candidate paths are scored in one batch. Before, there was a Python loop per ship, with a numpy call per ship.
- The signed distance to each rock is the largest over its edge planes, worked out one edge at a time over all (ship, rock) pairs. That is faster than einsum or matmul for polygons this small.
- Rocks and neighbours that cannot come near a ship's candidate paths are skipped by a bound that is never wrong:
  - For rocks: a point at distance d from the rock's centre is at least κ·d − h outside its edge planes.
  - For neighbours: they are skipped when the fan's reach plus the neighbour's travel cannot close the gap.
- Results are merged per ship with a segmented reduce instead of `np.minimum.at`.
- The rocks the focus ship reacted to, which are only used for the debug view, are no longer gathered for every ship.

| Drifting rocks, fog, weighted A* | before | after |
|---|---|---|
| 40 omni ships: rollout / frame | 10.1 / 23.4 ms | 5.0 / 16.9 ms |
| 40 cars | 12.1 / 25.1 ms | 7.2 / 20.3 ms |
| 100 omni ships | 26.7 / 55.0 ms | 11.7 / 39.5 ms |

A test compares the batched step against a plain per-ship loop with no culling.

## Plan locally, go straight through open space, reuse routes (2026-12-12)

Stan's asks: the gap graph should not work out gaps over space the fleet has not seen, where a straight line is just as good; weighted A* should get fleet reuse; and when new information arrives, only the part of a route it touches should be planned again, because unseen or unchanged parts of the map cannot have changed.

**Gap graph.** The goal field (a backward Dijkstra from the goal, grown until it reached the ship) is replaced by a forward A* over the gaps from the ship. Its heuristic is the straight distance to the goal, or a highway's exact cost to go. It stops at the first gap from which the goal is in clear straight view, so open and unseen space costs nothing. Routes found without traffic become **highways** for that goal: a later ship joins one as soon as joining is within 10% of a lower bound on any route (`JOIN_SLACK`). When the graph is rebuilt (a rock found, or drift every 0.5 s), highways are carried over and re-measured. Where a new rock cut one, the part beyond the cut is kept. The straight-line shortcut now works at any distance (it stopped at 30 units before). Traffic bookings use the search's own distances, so ships compare arrival times on the same scale. The overlay no longer draws triangulation edges that no search has looked at, and white rings mark the gaps this ship's search looked at.

**Weighted A\*** (continuous worlds only; the textbook A*, Dijkstra and greedy planners are unchanged):
- There is no search at all when the straight line to the goal is clear.
- The search stops once the goal is in clear straight view from the cell it expands. This is checked after 1, 8 and 16 expansions, then every 32.
- **Fleet routes:** every route found is shared per goal, and a later search that touches any of its cells follows it from there. The corner cells beside diagonal steps are included, so a search cannot slip between them.
- **Repair:** when the planning grid changes, route cells within 2 cells of a change are cut. Only the part after the last cut is kept, and a ship that has to go round the new rock rejoins it there.

40 omni ships, rollout avoidance, cone vision 10, fog, 2 groups, asteroids at density 0.12, seeds 1-4. Gap-graph "expansions" are gaps settled before and gaps searched after.

| | plan ms / frame | p95 | expansions per run | arrived | mean trip s |
|---|---|---|---|---|---|
| gap graph, still rocks | 0.93 → 0.55 | 6.6 → 3.4 | 3561 → 667 | 159 → 160 of 160 | 15.5 → 15.3 |
| gap graph, drifting rocks | 2.10 → 1.08 | 14.1 → 6.5 | 6016 → 1219 | 160 → 160 | 15.3 → 15.5 |
| weighted A*, still rocks | 0.31 → 0.23 | 1.9 → 1.4 | 29629 → 5396 | 159 → 159 | 16.7 → 16.2 |
| weighted A*, drifting rocks | 0.65 → 0.51 | 3.5 → 2.6 | 78426 → 26874 | 160 → 160 | 14.1 → 14.4 |

Stan's lab setup (8 kinematic ships, circle vision 6, density 0.15, no avoidance, seeds 1-4):
- Gap graph expansions went from 583 to 67 (still rocks) and from 342 to 42 (drifting).
- Weighted A* expansions went from 4881 to 571 and from 2050 to 419.

Trip times are the same within noise. On 8 drifting seeds, one gap-graph ship on seed 3 sat for 30 s under a rock corner next to the map border before it got through. It was a steering and avoidance stall on a valid route, and the old planner had stragglers on other seeds (seeds 2 and 6). The gap graph's remaining planning cost is mostly the graph rebuild itself.

## Dense fields: local graph updates and a cheaper rebuild (2026-12-20)

Stan's asks: improve the gap graph for dense areas, change the graph only locally when the fog reveals a rock (one new rock does not affect most of the others), and test a corridor through a dense field with concave rocks in it, to check that segmentation works there.

**Test maps.** `belt`: a sparse asteroid field cut in two by a vertical band of small rocks (40% of the band covered, rocks 0.6-1.9 across, at least `BELT_GAP` = 0.8 apart; a ship is 0.7 across). Every group starts outside the band, and its goal is on the other side. `belt_lane`: a wider band with an S-shaped open lane through it and an S rock and a U rock inside the band; half the groups head into the concave rocks' bays.

**Segmentation in the dense band works.** The pocket mesh fills both bays, the lane shows up as a strip of wide gaps, and routes enter the bays through their mouths:

![belt_lane segmentation](img/belt-lane-segmentation.png)

**Profile first** (belt, 40 ships, fog, seeds 1-4, still / drifting rocks): the search was 65% / 45% of the gap graph's planning time, graph rebuilds 13% / 41%, and carrying highways over to a rebuilt graph 3% / 6%. Expansions were already low (about 10 gaps per plan), because of the highways. So the ideas that cut expansions (merging rocks a ship can't pass between, doors through dense clusters, a weighted heuristic) had little to win, and were not built.

**Local updates (still fields).** When the fleet finds or forgets rocks and no known rock drifts, the graph is changed in place instead of rebuilt:
- A found rock's site is inserted Bowyer-Watson style: only the triangles whose circumcircle holds it are redone.
- A forgotten rock's triangles are replaced by the Delaunay triangles of their outer corners that lie in the hole.
- Every other triangle and gap keeps its index and its measurement, and gaps a changed rock overlaps are measured again lazily.
- Highways stay where they are still provably the best way. A new rock only makes other ways longer, so a highway stretch survives unless the rock lies on it. A forgotten rock can open a shortcut, so a stretch survives only if its cost to go is no more than the shortest way past the freed space could be. Before, a forgotten rock dropped every highway.
- Concave rocks, rocks next to a pocket mouth, more than 12 changes at once, and any drift still rebuild the whole graph.

On 375 random reveal and forget steps (belt, asteroids, belt_lane), the in-place graph had exactly the same triangles as a fresh build and every route was exactly as long (`tests/test_gap_graph_local.py`).

**Cheaper full rebuild (drift).** The triangles and gaps are set up with numpy instead of a Python loop per triangle, drifting rocks are moved in one call, and gap inheritance does less work. A rebuild went from 11 to 6.4 ms on the drifting belt. Ship positions after 20 s are bit-identical to before on five runs (belt still and drifting, asteroids, caves, belt_lane). Sight checks (`line_clear`) use bounding boxes and prepared rock cores: 15% cheaper, same answers.

40 omni ships, rollout avoidance, cone vision 10, fog, 2 groups, seeds 1-4, before → after:

| | plan ms / frame | p95 | arrived |
|---|---|---|---|
| belt, still (90 s) | 1.77 → 1.16 | 6.9 → 4.6 | 35 → 40 of 160 |
| belt, drifting (90 s) | 2.67 → 2.23 | 16.2 → 12.4 | 160 → 160 |
| belt_lane, still (90 s) | 1.13 → 0.88 | 6.3 → 4.9 | 119 → 116 |
| belt_lane, drifting (90 s) | 2.21 → 1.92 | 15.3 → 12.5 | 158 → 158 |
| asteroids 0.12, still (60 s) | 0.51 → 0.52 | 2.8 → 2.5 | 159 → 160 |
| asteroids 0.12, drifting (60 s) | 1.26 → 1.05 | 7.3 → 5.6 | 160 → 160 |

(The still asteroid runs ended at different times, 34 s and 20 s, so their per-frame numbers aren't comparable; total planning time there fell 41%.)

**Weighted A\* on the same belt:** 0.46 ms per frame and 57/160 arrived (still), 0.86 ms and 160/160 (drifting). In the running sim, with fog and fleet routes, it is cheaper than the gap graph on this belt. The earlier single-route comparison (A* searching 7,040 cells to cross the belt from scratch) did not include fleet reuse.

**Ships stall in a still, dense belt, and that is steering, not planning.** With the rocks at least 0.5 apart, no ship got across in 60 s with either planner, even with only 4 ships. Kinematic ships without avoidance all arrived on the same routes, so the routes are valid. With inertial ships and rollout avoidance, every 1.5 s rollout hits a rock somewhere in a dense band, so the ship picks among bad options and often scrapes along a rock for good. At 0.8 apart a quarter to a third get across. Keeping routes off the tightest gaps (a larger planning margin, a higher squeeze cost) did not help clearly. Drifting belts get everyone across because the rocks spread out. Steering in dense fields is the open problem.

## Gap graph vs weighted A* across scenarios; ships slow down near rocks (2026-12-20)

Stan's asks: let ships slow down for difficult corners, and compare A* with the gap graph on a variety of scenarios, including groups of ships, to understand the strengths of each.

**Slowing near rocks** (`SimConfig.tight_speed` = 1.0, `tight_reach` = 1.5, on by default for the rock-aware avoidance modes). Before avoidance runs, each ship's wished speed is capped by how close the nearest rock is: full speed 1.5 or more from every rock (grown by the ship radius), falling linearly to 1.0 against one. A fast ship in a dense field predicts 1.5 s paths that all hit something and picks among bad options; a slow ship's paths fit the room. On the still dense belt with 4 groups, arrivals within 75 s went from 23 to 91 of 120 (gap graph) and from 16 to 98 (weighted A*). Belt with lane, still: 107 → 115 and 85 → 117 (1 group), 90 → 118 and 104 → 118 (4 groups). Rock hits mostly fell. The cost is on sparse maps, where trips near rocks are slower: about 10% longer trips on the asteroid field and caves.

**The matrix.** 4 maps × 1 or 4 groups × still or drifting × seeds 1-3 × both planners, 40 omni ships, fog, cone vision 10, rollout avoidance with slowing, 75 s:

![planner comparison](img/planner-comparison.png)

What it shows:
- **Weighted A\* was cheaper to run in every scenario** (before the route-check fix in the last section; the chart now shows the gap graph after that fix): 1.3-6x less planning time per frame, and a lower worst 5%. Fleet routes, straight lines through unseen space, and stopping once the goal is in view keep its searches small. (The chart shows A* after the shut-in goal fix in the next section; the gap graph rows were not affected by it.)
- **A\*'s weak spot was a search that fails** (fixed in the next section). Before the fix, on the drifting asteroid field (seed 1), a drifting rock shut the goal in: 213 searches failed, each flooding the whole grid (5 million expansions in 22 s), so the mean was 34 ms per frame and the worst 5% 180 ms. A failed gap-graph search is cheap, because the graph is small.
- **The gap graph's cost is its graph upkeep under drift**: with drifting rocks its worst 5% is 4-16 ms (rebuilds every 0.5 s), against 1-3 ms for A*.
- **The gap graph gives shorter trips in caves and around concave rocks** (10-25% shorter: 11.6 vs 14.2 s and 22.0 vs 27.5 s with one group). It routes through bays and tunnels on exact geometry, while A*'s grid closes gaps narrower than a cell and its paths hug cell corners.
- **Arrivals are the same within noise** on every map once ships slow near rocks. The remaining misses are on the dense belt with 4 groups crossing it at once, still rocks (75-82% arrive): crowds meeting head-on in a maze.
- **Groups**: 4 groups cost both planners more (more goals, fewer shared routes); the gap graph's relative cost grows more under drift (its traffic bookings and highway carry-over are per goal).

So: weighted A* is the cheap default; the gap graph wins where geometry matters (concave rocks, tunnels, exact gap widths for traffic).

## Why A* was slow on sparse drifting asteroids, and which planner to use (2026-12-20)

Stan's question: is there a rule to pick the faster planner per scenario, and why was A* slowest on the sparse asteroid field, which should be the easy case?

**Cause.** On the drifting asteroid field (seed 1), a drifting rock's grown outline covered the goal cell from 6.7 s to 12.3 s. For those 5.6 s the goal was shut in, so every search failed, and a failing A* search expands every open cell before it gives up: 23,370 cells and ~92 ms per search, for each of the 40 ships on every replan (217 failed searches). The emptier the map, the more open cells there are to flood, so sparse fields were the worst case.

**Fix.** Before searching, weighted A* checks whether the goal (or the ship itself) sits in a small shut-in pocket: a flood of at most 128 cells, skipped in one numpy call when no rock is within 2 cells. If the goal is shut in, the ship heads for the nearest open cell outside the pocket, and a later replan reaches the goal once the rock has moved on. If the ship itself is boxed in, the search is skipped. The rest of the planner is unchanged.

Weighted A*, before → after (same matrix as above, slowing near rocks on):

| | ms / frame | worst 5% |
|---|---|---|
| asteroids, 1 group, drifting | 11.29 → 0.65 | 62.2 → 2.8 |
| asteroids, 4 groups, drifting | 3.63 → 0.55 | 43.0 → 2.7 |
| belt + lane, 4 groups, drifting | 1.89 → 0.54 | 2.9 → 2.7 |

Arrivals and trip times are unchanged. Weighted A* now plans more cheaply than the gap graph in all 16 scenarios, by 1.3-6x per frame and 1.5-11x in the worst 5% of frames.

**Rule.** Use weighted A* by default. The gap graph's remaining advantage is route quality round concave rocks and in caves: 10-30% shorter trips (caves 11.6 vs 14.2 s, belt with lane and concave rocks 18.5 vs 26.1 s, one group, still rocks). A pocket larger than 128 cells that is shut in (a big cave whose mouth closes) would still make A* flood the map.

## Why the gap graph planned so often, and spam-clicking (2026-12-20)

Stan's question: the gap graph searches a graph with far fewer steps than A*'s grid, so why is it slower? Is it the rebuilds, or that each plan is used once? Would it win when the graph is reused for many plans, such as players spam-clicking orders?

**Per plan, the two cost about the same.** 40 ships, 4 groups, 60 s, seeds 1-3, ms per plan:

| | gap graph: gaps expanded | µs per gap | A*: cells expanded | µs per cell |
|---|---|---|---|---|
| asteroids, still | 1.6-2.7 | 350 | 70 | 12 |
| belt, still | 3.9 | 240 | 33 | 17 |
| belt, drifting | 21 | 220 | 150 | 9 |

The graph needs 10-25x fewer steps, but each step costs 20-30x more: it measures the gap's free stretch, checks the triangle can be crossed round the shared rock, books traffic, and tests whether the goal is in clear view, all shapely calls from Python (the clear-view test alone is ~40% of search time). A grid step is a few array reads. Highways already make most gap searches only a few steps long.

**The real difference was the number of plans: a bug.** Every second each ship's route is checked against new map info, and that check used the planning grid. The grid's inflated 0.5 cells shut narrow gaps that the gap graph sees as open, so 84% (asteroids) to 96% (belt) of fresh gap routes were flagged as blocked the moment they were made, and every new sighting in fog replanned them all. A* routes are made on that grid and were flagged 0-3% of the time. Gap ships planned twice as often as A* ships on the asteroid field (1191 vs 566 plans).

**Fix.** A gap route is checked with the gap graph's own rock cores (`GapGraphPlanner.route_rocks`). The polyline through slot points still touches a few rocks on purpose (legs round a rock corner, the last leg from where the goal came into view), so the rocks it touches at plan time are kept, and the route is flagged only when another rock cuts it. Plans on the still asteroid field went from 1191 to 548; on the still belt from 2877 to 1807.

Gap graph, ms per frame before → after (75 s matrix above, chart redrawn): asteroids 0.35-1.52 → 0.17-0.42, belt 0.23-3.10 → 0.05-2.02, belt with lane 0.58-3.02 → 0.15-1.16, caves 0.08-0.87 → 0.04-0.25. Arrivals are unchanged within noise. Trips are 0-7% longer in most rows (belt with lane, one group, still: 18.5 → 24.0 s, still shorter than A*'s 26.1 s), since ships no longer pick up a slightly better route on every needless replan.

**Spam-clicking.** One group gets a new goal every 0.5 s (360 orders per run). Planning plus route checks, in seconds over 3 × 60 s:

| | no spam: gap graph | A* | spam: gap graph | A* |
|---|---|---|---|---|
| asteroids, still | 1.18 | 1.37 | 5.82 | 7.51 |
| asteroids, drifting | 3.62 | 3.95 | 14.45 | 17.39 |
| belt, still | 4.32 | 3.86 | 10.34 | 7.69 |
| belt, drifting | 14.88 | 7.99 | 40.55 | 26.60 |

So with the fix the gap graph is the cheaper planner on the sparse asteroid field, with or without spam-clicking (14-23% less), and A* stays cheaper in the dense belt (12-86% less), where the gap search takes 4-24 steps and drift rebuilds the graph every 0.5 s. Spam-clicking doesn't change the winner: both planners reuse their fleet routes or highways for a goal, and every new goal starts both from scratch.

**What would make the gap graph cheaper still:** cache the clear-view test per (gap, goal) and the crossing test per triangle across plans, keep gap geometry in numpy instead of shapely objects, and skip the rebuild under drift when no drifting rock is near a known route.


## Gap graph speedups tried (2026-12-20)

Stan asked for the speedups suggested above. Measured on 40 ships, 4 groups, with and without spam-clicking, still and drifting rocks:
- **Caching the goal-in-view test per graph**: same results bit for bit, but answers were reused only 11-28% of the time (ships reach a gap from slightly different points), and the gain was lost in timing noise (0-8%). Not kept.
- **Classing each gap once per goal** (whole stretch sees the goal / none of it / test each point): 3x slower, since a (gap, goal) pair is rarely asked twice. Not kept.
- **Route check on still rocks testing only newly seen rocks**: no measurable gain, and it changed results. Not kept.
- **Rebuilding the graph every 1.0 s instead of 0.5 s while rocks drift** (`REBUILD_S`): 4-13% less planning plus route checks, with the same arrivals and no more rock hits (asteroids 3.90 → 3.39 s, belt 13.09 → 11.76 s, belt with spam-clicking 33.76 → 32.25 s, 3 seeds × 60 s). Kept.

A gap step is a stack of small shapely calls from Python (clear view, gap measuring, crossing, traffic), so large gains would need a compiled rewrite with our own convex-rock geometry.

## Final comparison: weighted A* vs gap graph (2026-12-21)

Stan asked where the two methods stand, whether one is simply better, and for a final set of experiments with pictures of both on the same map. Code as of PR 40: shut-in goal check for A* (PR 37), no needless gap-route replans (PR 39), gap graph rebuilt every 1.0 s under drift (PR 40). Both planners ran in one batch on the same machine, so their timings compare fairly.

**Same map, same ships, same goal** (`python -m swarmpathfinding.bench.planner_same_map`). Shading shows what the first ship's search looked at: grid cells for A*, gaps for the gap graph. The thick line is its route, and thin lines are 9 more ships sent to the same goal.

![both planners on the same maps](img/planners-same-map.png)

- The gap graph looks at 10-140 gaps where A* looks at 400-2,600 cells, but one gap step costs as much as 20-30 cells (shapely geometry from Python). So a single plan costs about the same either way: 7-18 ms for the first ship on these maps, less for ships that follow.
- Routes are about equally long on open maps. In the caves the gap graph's route is 6% shorter (exact geometry, while A* hugs cell corners); into the U bay on the lane map A*'s is 8% shorter. Over many trips (matrix below) the gap graph's trips are shorter in caves.
- Followers are cheap for both: A* joins the fleet route and the gap graph joins the highway. In the dense field, followers of the gap graph spread over other gaps to avoid queues (traffic bookings), so they cost more than A*'s followers there.

**The matrix** (40 omni ships, fog, cone vision 10, rollout avoidance with slowing near rocks, 75 s, seeds 1-3):

![planner comparison](img/planner-comparison.png)

| | gap graph cheaper or equal | weighted A* cheaper |
|---|---|---|
| sparse asteroids | still 1 and 4 groups (equal, 1.5x); drifting 1 and 4 groups (3x, 1.5x) | none |
| dense belt | still 1 group (1.7x), 4 groups (equal) | drifting: 1.2x (1 group), 2.2x (4 groups) |
| belt + lane + concave | drifting 1 group (equal) | still 1.4x and 1.7x; drifting 4 groups 1.8x |
| caves | 1 group, still and drifting (equal, 1.2x) | 4 groups 1.2-1.5x |

- Every number is small: at most 2.3 ms of planning per frame at 40 ships, against a 33 ms frame. Neither planner is the bottleneck. Vision and avoidance cost more.
- **Arrivals are equal** within noise everywhere. The one gap is the dense belt with 4 groups and still rocks (90 vs 98 of 120), where crowds crossing head-on stall, which is a steering problem.
- **Trips**: the gap graph is 12-20% shorter in caves and 8-10% shorter on still belts. A* is 8-13% shorter on drifting dense fields, where the gap graph's rebuilds lag the drift.
- **Worst frames**: the gap graph's worst 5% is higher under drift in dense fields (up to 12.8 vs 5.0 ms), from rebuilds.

**Verdict.** Neither method is simply better. The gap graph is cheaper on sparse fields (the target scenario) and in caves, and it gives shorter routes round concave rocks. Weighted A* is cheaper in dense fields, especially drifting ones, and its cost is steadier. A mix by local density (gap graph in open space, A* inside dense clusters) would take the better side of each. What's left for the gap graph is a compiled rewrite of its geometry, and for A* a fix for shut-in pockets larger than 128 cells.

## Traffic for weighted A*, and how well the gap graph reuses routes (2026-12-21)

Stan's questions: the gap graph spreads crowds over gaps (traffic bookings), so shouldn't A* do it too? And are gap-graph routes reused well, since in the same-map picture 9 followers on the lane map cost 73 ms?

**A\* traffic** (`WeightedAStarPlanner.traffic`, off by default). A grid has no gaps, so narrow passages are found on the plan grid (`pinch_map`): a free cell whose free run across it (row, column or diagonal, the shortest) is under 3.6 units is in a pinch, and pinch cells are grouped into 2×2-unit squares that are booked like gaps, with the same queue model (`gap_delay`, lanes from the width). The search pays the wait in a booked square, a ship doesn't join a fleet route with a queue ahead, and only routes that met no queue are shared. Full matrix, off → on (3 seeds each, one batch):

| | change with traffic on |
|---|---|
| planning per frame | 1.5-4.7x higher everywhere (pinch map ~3 ms per grid change, bigger searches, fewer shared routes) |
| arrivals | the same within noise (dense belt, 4 groups, still: 98 → 95) |
| trips | 13% shorter on the still dense belt with 4 groups, 20% on the lane map with 1 group; elsewhere within ±5% |
| rock hits | fewer on the dense belt (21 → 13), otherwise the same |

Kept off: it shortens trips only in crowded still belts, doesn't get more ships home, and costs 1.5-4.7x planning.

**Gap-graph reuse.** In the running sim (40 ships, 4 groups), 50-75% of plans join a highway, about half of them without expanding any gap. Full searches are mostly the first ship to a goal, ships far from any highway, and plans after a drift rebuild. The 73 ms in the picture came from 10 ships planned in the same instant: each follower booked behind the others, so the highway had a queue and the search looked for another way round (the crowd spreading working as designed), and ships out of view of the highway proved first that no shorter way existed (70-120 gaps). A short search pulled onto a nearby queue-free highway cut those followers to 18 ms, but made no difference in the running sim (±10%, within noise), so it was not kept.

## Gap-graph traffic, and one order for 50 ships (2026-12-21)

Stan's questions: since traffic didn't pay for A*, does it pay for the gap graph? And when a player selects 50 ships and sends them from one spot to one goal, is any of the planning wasted?

**Gap-graph traffic on vs off** (`GapGraphPlanner.traffic`, full matrix, one batch). With bookings on, planning costs about 1.3x (0-140% more depending on scenario). In return the crowded still belt with 4 groups gets 90 instead of 80 of 120 ships home, ships stand stuck less (asteroids 1 group still: 139 → 65 s; belt 4 groups still: 2096 → 1751 s), rock hits drop 10-25% in several scenarios and some trips are 2-12% shorter. Unlike A*, the gap graph keeps traffic on: its bookings are cheap (one dictionary per gap, no extra map), and its crowds do spread.

**One order for 50 ships.** Before this change every ship of the order searched on its own, in the same instant. Each one booked its place, so the next found a queue on the route and searched for another way round: 50 full searches, up to 12,935 gaps expanded and 2 s for one click. What changed:

- **Route sharing on a fresh order** (`Simulation._plan_dirty`, `SHARE_R = 4`). A ship that was just ordered, within 4 units of a ship already planned in this step for the same goal, with a clear line to that ship and to the route's first point, takes that route instead of searching. It still steers from where it stands, and with the gap graph it books its own place in the route's gaps (`GapGraphPlanner.adopt`). Only ships of a fresh order share: when sharing was also used for ordinary replans, ships jammed in a crowd all kept the same route instead of spreading, and the crowded belt lost 14 of 90 arrivals.
- **Old bookings are dropped on a new order** (`GapGraphPlanner.forget`), so the new routes don't dodge the ships' own old places.
- **A queue is a cost, not a wall.** A search may join a highway that has a queue ahead, paying the wait, instead of looking for a way round every queued highway.
- **Queue dodging is capped**: after 48 gaps expanded (`CROWD_EXP`) the search stops counting queues and finds the plain shortest route, which is stored as a highway for the ships behind.
- **Portal funnel in plain float maths** (`sim/portal.funnel_fractions`), 10x faster (1.0 → 0.1 ms for 20 portals; 3 of 5,000 random cases differ by 1 ulp).

Planning for the whole order (50 omni ships in one clump, sent to the far side of the map, no fog, seeds 1-3, one batch):

| map | gap graph before | gap graph after | weighted A* before | weighted A* after |
|---|---|---|---|---|
| sparse asteroids | 191-1591 ms, 50 searches | 48-146 ms, 6-9 searches | 35-72 ms | 13-37 ms, 7-9 searches |
| dense belt | 806-2001 ms | 141-204 ms, 8-9 | 57-83 ms | 27-32 ms, 6-7 |
| belt + lane + concave | 48-1910 ms | 23-219 ms, 6-12 | 19-65 ms | 8-58 ms, 7-10 |
| caves | 93-569 ms | 33-71 ms, 4-5 | 50-136 ms | 18-39 ms, 4-7 |

What remains for the gap graph is mostly the first ship's search over a part of the map nobody has crossed yet: measuring each new gap (free width, clear views) is shapely geometry from Python, about 20 ms per plan on the dense belt, and building each ship's portal route (0.5 ms per ship). Both are plain array work that a compiled rewrite does in microseconds. A game would also spread such an order over a few frames (the sim's planning budget already does).

**Ordinary play** (full matrix, gap graph, base vs new, one batch, 3 seeds): planning per frame 11% lower in total, 1868 instead of 1852 of 1920 ships home, stuck time 9% lower, rock hits within noise. Weighted A* is unchanged in ordinary play (its only change is the sharing on fresh orders).

**Recommendation for the rewrite.** Both planners stay worth having, with these settings:

- *Weighted A\** (0.5-unit grid, w as now) with fleet routes per goal, the straight-line check, the shut-in pocket check (128 cells), traffic off. Default inside dense fields and wherever rocks drift: cheaper there and its worst frames are steadier.
- *Gap graph* with highways per goal (JOIN_SLACK 0.1), local updates on reveal, rebuild every 1.0 s under drift, traffic bookings on, queue as a cost, CROWD_EXP 48. Default in sparse open space and round concave rocks and caves: cheaper there, and 6-20% shorter routes in caves.
- *For both*: route sharing on a fresh group order (SHARE_R 4), the route check against the planner's own map (no needless replans), slowing near rocks, and planning spread over frames by a budget. A mix by local rock density (gap graph in open space, A* inside dense clusters) is the natural next step, and in a compiled language the gap graph's per-gap geometry stops being its main cost.

## Hybrid: switching planners by rock density (2026-12-21)

Stan asked for the switch the comparison pointed to: the gap graph in open space, weighted A* in dense fields. It is the planner `hybrid` (`planners/hybrid.py`), playable in the lab like the others.

**How it chooses.** Each plan, separately for each ship:

1. Take the believed rocks' centres, moved to where drift has taken them by now (gathered once per map generation).
2. Sample the straight line from the ship to its goal every 2 units (`DENSITY_STEP`).
3. At each sample count the rock centres within 5 units (`DENSITY_R`), as rocks per 100 square units.
4. If the highest count on the line is above 8 (`DENSE`), weighted A* plans the route; otherwise the gap graph does. Grid worlds always use A*.

Rocks are counted, not the area they cover, because the gap graph's cost grows with the number of gaps, so with the number of rocks: one big cave rock is cheap for it, a cloud of pebbles is not. On the test maps sparse asteroids peak at about 5 rocks per 100 u² (drift clumps them to 6-7), belt cores at 8-17. A threshold of 6 sent 12-15% of sparse-asteroid plans to A* for nothing (+24-28% planning), so it is 8.

A plan is wholly one planner's. A* plans use and feed A*'s fleet routes, gap-graph plans the highways and gap traffic; a ship switching to A* drops its gap bookings. A route made by the gap graph is checked against new rocks as the gap graph's (`route_rocks`), one made by A* as A*'s. A ship replans when the map changes under its route, and then chooses again from where it is. Route sharing on group orders works for both. Under fog only believed rocks count, so a belt is found dense once it has been seen.

**Matrix** (16 scenarios, 40 ships, seeds 1-3, all three planners in one batch; plan ms per frame; trip in s):

| scenario | gap graph | weighted A* | hybrid | A* share in hybrid | hybrid trips |
|---|---|---|---|---|---|
| asteroids 1 group still / drift | 0.14 / 0.28 | 0.22 / 0.75 | 0.13 / 0.29 | 0% | as gap graph |
| asteroids 4 groups still / drift | 0.23 / 0.53 | 0.40 / 0.80 | 0.24 / 0.57 | 0% | as gap graph |
| belt 1 group still / drift | 0.05 / 1.00 | 0.13 / 0.76 | 0.06 / 0.66 | 0% / 67% | same |
| belt 4 groups still / drift | 0.40 / 2.10 | 0.44 / 1.02 | 0.41 / 1.17 | 64% / 79% | still 13% longer than A* |
| belt + lane 1 group still / drift | 0.14 / 0.30 | 0.12 / 0.21 | 0.11 / 0.30 | 69% / 39% | between the two |
| belt + lane 4 groups still / drift | 0.86 / 1.29 | 0.40 / 0.86 | 0.49 / 1.34 | 52% / 26% | between / longest |
| caves 1 group still / drift | 0.07 / 0.07 | 0.05 / 0.12 | 0.05 / 0.08 | 0% | as gap graph (16-20% shorter than A*) |
| caves 4 groups still / drift | 0.23 / 0.33 | 0.22 / 0.31 | 0.24 / 0.31 | 0% | as gap graph (7-9% shorter than A*) |

- The hybrid is within 10% of the cheaper planner in 10 of 16 scenarios and cheaper than both in 3. Its worst 5% of frames are as low as the better planner's, except on the lane map with drift.
- Arrivals are the same for all three (1866-1868 of 1920).
- Where it falls short is the lane map with 4 groups (1.2-1.6x the cheaper planner): the straight line to the goal often runs along the open lane while the route itself bends through the belt, so the gap graph gets plans that cross dense rocks. Judging the line is cheap but blind to that; a fix would be to judge the area of the route found, or to let a gap-graph search hand over to A* once it reaches a dense gap.
- Summed over all 16 scenarios A* alone is still the cheapest (27 s of planning vs 31 s hybrid and 37 s gap graph), because the dense drifting belts dominate the total. In the target scenario (sparse fields) and in caves the hybrid costs what the gap graph costs, 30-60% less than A*, with the gap graph's shorter routes round concave rocks.

**For the Godot rewrite:** the rule is three numbers (`DENSITY_R` 5, `DENSITY_STEP` 2, `DENSE` 8) and one array of rock centres per map generation; the check costs about 0.3 ms per plan here for a map-wide line (numpy), small next to a plan and trivially cheap compiled. Both planners keep their own settings from the section above.

## Final check before the rewrite (2026-12-21)

Stan asked for any obvious improvements before the implementation docs. The matrix is now a committed script, `uv run python -m swarmpathfinding.bench.planner_matrix` (all planners in one batch, means over seeds; the hybrid's share of A* plans is in the rows). Two candidates were built and measured; neither paid off, so neither was kept.

**The 20 ships that never arrive on the lane map (4 groups, drifting, seed 2).** Two groups meet head-on in a one-lane pass between the S rock's tip and the map edge and stand there for the rest of the run, with valid routes, for every planner. A "keep right" rule in the rollouts (a cost on swerving left while a ship comes head-on within 4 units) changed nothing: lane map 100/100/100 of 120 at strength 0, 0.3 and 1.0; dense belt with 4 groups, still: 95/97/96 (A*), planning within noise. The pass is too narrow for two ships side by side, so one group has to wait. That needs a direction lock on one-lane gaps (one direction at a time, the other waits at the mouth; already listed as open in docs/09), which is game design as much as pathfinding.

**The hybrid's weak spot (lane map, 4 groups).** The hybrid judges the straight line to the goal, and on the lane map that line often runs along the open lane while the gap route bends through the belt. Tried: after a gap-graph plan, judge the route's own polyline with the same density rule; if it crosses a dense field, plan with A* instead, and send plans to that goal from the same 8-unit area straight to A* for 10 s. Same batch, 48 runs each: planning 19.8 s (hybrid) vs 19.9 s (with the route check), lane map 4 groups drifting 0.84 vs 0.79 ms per frame, dense belt 1 group drifting 0.41 vs 0.48; arrivals 1866 vs 1857 of 1920. The wasted gap searches before each hand-over cost what the cheaper A* plans saved.

Summed over all 48 runs of this batch: weighted A* 18.5 s of planning, gap graph 25.1 s, hybrid 19.8 s; arrivals 1868 / 1868 / 1866. In the sparse fields (the target) the hybrid costs 25-65% less than A*; in caves the three cost the same and the gap graph's trips are 7-20% shorter.

**Implementation spec for the rewrite:** [implementation/README.md](implementation/README.md). It describes the whole stack (belief and vision, both planners, the switch, orders and replanning, steering, avoidance, chassis), every setting, a Godot (C# + C++) layout, and the tests and numbers a port should reproduce.

## Jams: marking stuck passes as blocked for a few seconds (2026-12-21)

Stan's ask: detect head-on blockages in narrow passes and make ships treat the pass as blocked for a few seconds, so they plan round it. His rule for the game: units must never get stuck; extra planning and detours are fine.

**What was stuck.** In the PR 46 matrix 52 of 1920 ships never arrived. Most of them were in two scenarios: the lane map with 4 groups and drifting rocks (two groups meet head-on in a one-lane pass under the S rock and wait for each other until the run ends), and the still dense belt with 4 groups (crowds wedged in narrow belt gaps). A few more were lone ships pressed against a spot their route said was open, often a route hugging the map edge.

**What was built** (spec in implementation/05, 5.7):
- Every 0.25 s, ships held still for 1 s while their route wants them to move are checked. Two such ships close together, wanting opposite ways, each with the other in front: a **jam** at their midpoint. One ship held 3 s with no ship in front of it: a jam 0.8 ahead of it.
- A jam is a 0.6-radius octagon added to the fleet memory as a rock with id `jam:<n>`, for **planning only** (vision, forgetting and avoidance ignore it). It bumps the map generation, so the ships involved replan at once and every other route through the spot is caught by the normal route check. It expires after 5 s.
- Gap graph: a gap at a jam narrower than 1.5 is closed (no squeezing past it), and jams never join concave clusters (that re-meshed the S rock's pockets on every rebuild and made gap plans 2-3x dearer).
- If a plan fails while jams exist (a jam closed the only way, e.g. into a bay), all jams are lifted and the ship plans again; lifted spots are not marked again for 5 s. So a jam can delay a ship but never shut it out.
- Weighted A*: the plan grid now blocks the cells within the ship radius of the map edge (routes no longer hug the edge where avoidance cannot follow), and a ship sitting inside a tiny blocked pocket (at most 4 cells, e.g. inside a jam or a rock's grown margin) plans from the nearest open cell instead of failing.

Tried and dropped: pulling the gap graph's border-gap ends in by the ship radius (the same edge fix for gaps). It made one test's route 9% longer than the shortest and got fewer ships home (1886 vs 1894 with jams).

**Results** (planner matrix: 4 maps x 1/4 groups x still/drifting x seeds 1-3, 40 omni ships, fog, 75 s; arrivals summed over 3 seeds, 120 max; "jams off" includes the A* edge fixes):

| map | groups | rocks | arrived, jams off: A* / gap / hybrid | arrived, jams on: A* / gap / hybrid | jams marked (3 seeds) A* / gap / hybrid |
|---|---|---|---|---|---|
| sparse asteroids | 1 | still | 119 / 120 / 120 | 118 / 120 / 120 | 1 / 0 / 0 |
| sparse asteroids | 1 | drifting | 120 / 120 / 120 | 120 / 120 / 120 | 0 / 0 / 0 |
| sparse asteroids | 4 | still | 120 / 117 / 117 | 120 / 119 / 119 | 0 / 0 / 0 |
| sparse asteroids | 4 | drifting | 117 / 119 / 119 | 120 / 120 / 120 | 1 / 2 / 2 |
| dense belt | 1 | still | 120 / 120 / 120 | 120 / 120 / 120 | 1 / 0 / 0 |
| dense belt | 1 | drifting | 120 / 120 / 120 | 120 / 120 / 120 | 0 / 0 / 0 |
| dense belt | 4 | still | 97 / 97 / 92 | 116 / 106 / 117 | 13 / 34 / 21 |
| dense belt | 4 | drifting | 120 / 119 / 120 | 120 / 119 / 120 | 0 / 3 / 0 |
| belt + lane + concave | 1 | still | 117 / 116 / 117 | 120 / 118 / 120 | 5 / 3 / 5 |
| belt + lane + concave | 1 | drifting | 120 / 120 / 120 | 120 / 120 / 120 | 0 / 0 / 0 |
| belt + lane + concave | 4 | still | 117 / 117 / 118 | 118 / 119 / 119 | 2 / 0 / 5 |
| belt + lane + concave | 4 | drifting | 100 / 103 / 100 | 119 / 114 / 108 | 7 / 21 / 22 |
| caves | 1 | still | 119 / 120 / 120 | 120 / 120 / 120 | 2 / 0 / 0 |
| caves | 1 | drifting | 120 / 120 / 120 | 120 / 120 / 120 | 2 / 0 / 0 |
| caves | 4 | still | 120 / 117 / 117 | 120 / 119 / 119 | 0 / 1 / 1 |
| caves | 4 | drifting | 120 / 120 / 120 | 120 / 120 / 120 | 0 / 0 / 0 |

Totals over the 48 runs per planner:

| planner | arrived (of 1920), jams off -> on | planning s, jams off -> on | plans, off -> on | mean trip s, off -> on |
|---|---|---|---|---|
| weighted A* | 1866 -> **1911** | 18.4 -> 17.6 | 14331 -> 12888 | 22.2 -> 22.4 |
| gap graph | 1865 -> 1894 | 25.3 -> 23.0 | 12877 -> 11763 | 21.7 -> 22.2 |
| hybrid | 1860 -> 1902 | 19.0 -> 17.8 | 12994 -> 11778 | 21.7 -> 22.0 |

- Jams **cost nothing**: planning went down for every planner (stuck ships no longer replan every second for the rest of the run), trips are the same.
- Weighted A* with jams loses 9 ships of 1920, down from 54. The lane deadlock is gone (100 -> 119) and the crowded still belt went 97 -> 116. Jams are rare: 34 in 48 runs, almost all in the two crowded scenarios.
- The gap graph and hybrid gain too, but less on the lane map (114 and 108). The gap graph still finds a way past a jam more often (it sees narrow passes A*'s inflated grid treats as shut), so ships re-enter the pass. Raising `JAM_SHUT` or growing jams for the gap graph is the next thing to try if the gap graph is used in crowded lanes.

**Recommendation update for the rewrite:** jams on, for every planner. With jams, weighted A* is now the best on both counts that matter to Stan: fewest stuck ships (1911 of 1920) and cheapest planning (17.6 s over the batch, gap graph 23.0, hybrid 17.8). The density switch (hybrid) is no longer needed for cost; keep the gap graph only where its 10-20% shorter cave routes matter.

## Why the last ships got stuck (2026-12-22)

Stan's ask: find out why the ships still missing after jams (9 of 1920 with weighted A*) get stuck. Runs were continued past the 75 s limit to 150-200 s, to tell *stuck* ships from *late* ones, and more seeds were added: jams had been tuned on seeds 1-3, and seeds 4-8 turned out worse (71 of 3200 late, 12 of them stuck).

**The 9 ships.** 7 were late, home 0-30 s after the limit, mostly after losing 20-50 s at one spot. 2 were stuck for good (asteroids, 1 group, still, seed 2).

**Causes.** None is a planning failure: every one of these ships had a valid route.

1. **Steering freezes at a bend, in a gap that is wide enough.** The rollout avoidance predicts 1.5 s of straight flight and refuses any path that hits a rock. In a bend every straight path at normal speed does, so "stop" wins every time. The 2 stuck ships stood at a gap 1.31 wide (a ship is 0.70), lone ships in the belt at a gap 1.04 wide.
2. **The stuck detector was fooled by wobbling.** It asked for 1-3 s of standing still. After 1 s the stall rule gives a small nudge, which reset the clock, so the rescue never came: one jam in 200 s.
3. **Crowds circle in front of a one-lane gap.** Ships of one group dodge each other at the entrance, none goes in, and as they keep moving the detector sees nothing. This cost ships 30-40 s on the lane map.
4. **Queues longer than the arrival rule allowed.** In a dead-end cave the parked ships plug the tunnel. Ships behind them with more than 4 units of route left waited forever.
5. **An invisible wall inside the map edge (bug).** The physics border was a line on the edge, 1 unit thick to both sides, so ships were stopped 1 unit further in than plans and avoidance believed. A ship routed between a rock and the edge could shuttle there for good.

**Fixes** (spec: implementation/05, 5.6 and 5.10; `SimConfig.unstick`): judge "stuck" by getting nowhere (within 1.5 units of a spot for 3 s) instead of standing still; such a ship creeps at 1.2 units/s, so its predicted paths fit the bend; after 8 s it marks a jam; a ship circling within 4 units for 12 s marks its next route point; a stalled queue tail counts as arrived; the border walls moved outside the map.

**Results** (the matrix setup, 40 ships per run, run on to 150 s; before = main after PR 48):

| planner | seeds | ships | late at 75 s, before -> after | stuck at 150 s, before -> after | planning s, before -> after |
|---|---|---|---|---|---|
| weighted A* | 1-12 | 7680 | 72 -> 22 | 23 -> **0** | 115 -> 119 |
| gap graph | 4-6 | 1920 | 19 -> 0 | 5 -> **0** | 44 -> 43 |
| hybrid | 4-6 | 1920 | 29 -> 4 | 6 -> **0** | 36 -> 36 |

- The wall fix alone does not help (A*, seeds 1-6: 16 stuck before, 22 after): it opens the edge strips, but ships still freeze in bends. The gain comes from the getting-nowhere rules.
- The 22 late A* ships are all in the still or drifting dense belt (12) and the caves (10), and all are home within 100 s. In the caves many ships file into one tunnel. More jams are marked (429 against 148 over the 192 A* runs), so a ship may now take a detour where it could have waited.
- Mean trip time is unchanged (24 s).
- Tried and dropped: letting creeping ships pass closer to rocks (no fewer late ships, and one stuck).

"0 stuck" is what these 11,520 ship trips show, not a proof. With other maps, fleet sizes or the car chassis, new cases may appear.

## Car ships (2026-12-22)

Stan asked whether the fixes above are needed for car ships too. They already ran for cars, but had only been tested with omni ships. Run on the same maps, a few cars still got stuck in the crowded still belt.

**Causes found.**

1. **Frozen in reverse.** A car told to stop in the middle of a three-point turn stayed in reverse gear. If every way back was blocked, avoidance said stop again, and it never tried a way forward.
2. **Backing up too soon.** The stuck rule backed a car up after 1 s of standing still, which threw it out of the bend it was working through.
3. **The same pass jams again.** Two groups met again in a pass as soon as its 5 s closing ended.

**Fixes.** The reverse clock keeps running while the car is told to stop; a car backs up only after getting nowhere for 2.5 s; a pass that jams again stays closed for 20 s, then 40 s (spec: implementation/05, 5.5 and 5.7; implementation/07, 7.3).

**Each fix on its own** (weighted A*, 40 cars, 4 groups, belt, 12 still seeds + 4 drifting, 640 cars; run on to 240 s):

| variant | late at 75 s | stuck at 240 s |
|---|---|---|
| before | 73 | 1 |
| longer closing | 58 | 2 |
| later backing up | 74 | 1 |
| longer closing + reverse fix | 78 | 0 |
| **all three (kept)** | **43** | **0** |
| 0.1 more room in plans | 120 | 0 |
| all three + room + looser head-on test | 106 | 0 |
| all three + looser head-on test | 71 | 0 |

**On 16 belt maps not used for tuning** (seeds 13-24 still, 5-8 drifting, 640 cars each):

| planner | late at 75 s, before -> after | stuck at 240 s, before -> after |
|---|---|---|
| weighted A* | 98 -> 63 | 2 -> **0** |
| gap graph | 66 -> 45 | 0 -> 0 |
| hybrid | (not run) -> 63 | (not run) -> 0 |

- On all four maps (seeds 7-9, 1920 cars, weighted A*, 300 s): late 61 -> 56, stuck 0 -> 0. The gain is in the crowded belt.
- On the full matrix (seeds 1-3, all three planners): all 5760 cars home by 240 s, 56 of them after 75 s.
- **Omni ships** on the same 16 belt maps: late 4 -> 4 with weighted A* and 6 -> 6 with the gap graph, nobody stuck.
- "Late" is noisy: small changes move single runs by 10 ships or more. The stuck count is the number to trust, and it is small to begin with, so the evidence for the reverse fix is mostly the freeze seen in replays.
- Cars stay slower than omni ships in the crowded still belt (trips 46 s against 35 s). They cannot sidestep.
- **Tried and dropped:** extra room looked best on the first ten runs (26 late against 44), and was worst on the wider set. All cars then queue for the same few wide passes.

The omni and car target numbers for the rewrite are in implementation/09, 9.3.

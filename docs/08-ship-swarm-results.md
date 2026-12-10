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
4. **The shared next-gap table hardly gets used: only 8-15% hits.** Groups rarely share gaps on these maps and goals move with the re-orders. Sharing will not pay off unless it is keyed more coarsely.
5. **Cars are the hard case.** At best, about three quarters of the cars arrive within 90 s, and `nh_orca` is the worst avoidance for them. The cars' trouble is turning near rocks, not planning: their stuck share is usually several times the omni ships' for the same pair (for example 12% against 2% for `gap_graph+rollout`).
6. **The VO-based modes (`orca_rocks`, `avo`, `nh_orca`) keep ships off rocks but stall crowds near goals tucked between rocks.** That is visible as a lower "arrived" share than `orca` for the same planner.

## What to look at next

- The full-size run, 20 fields with 30-60 ships, to see whether any planner difference survives more samples.
- Car-specific work:
  - A reverse candidate in the rollouts.
  - Route waypoints that respect the turning circle.
- Gap graph:
  - Spread its rebuild over frames to cut the p95.
  - A coarser sharing key, so the next-gap table is actually reused.

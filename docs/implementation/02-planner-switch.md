# 2. Planner switch ("hybrid"): A* in dense fields, the gap graph elsewhere

**Optional.** Weighted A* alone (file 3) is the recommended first version; 2.4 says why. This file is for adding the gap graph (file 4) later. Neither planner is cheaper everywhere, so the switch picks one **per plan, per ship**, by how crowded with rocks the way to the goal is.

Python reference: `planners/hybrid.py`; results in `docs/08-ship-swarm-results.md`, sections "Hybrid" and "Final check before the rewrite".

## 2.1 The rule

```
centres = believed rock centres, moved along their drift to now
          (positions, velocities and last-seen times gathered once per belief generation)
samples = points on the straight line ship -> goal, every DENSITY_STEP = 2.0 units (both ends included)
density(sample) = 100 * (number of centres within DENSITY_R = 5.0 of the sample) / (pi * 5^2)
peak = max density over the samples
planner = weighted A* if peak > DENSE = 8.0 rocks per 100 square units, else the gap graph
```

Grid worlds (no rocks) always use A*. Only rocks the fleet believes in count, so under fog a belt is "dense" once it has been seen; finding it triggers a replan (file 5), which chooses again.

**Why rocks, not covered area:** the gap graph's cost grows with the number of gaps, i.e. with the number of rocks. One huge cave rock is cheap for it; a cloud of pebbles is not. On the test maps sparse asteroids peak at about 5 rocks per 100 u² (drift can clump them to 6-7) and belt cores at 8-17. A threshold of 6 sent 12-15% of sparse-field plans to A* for nothing.

Cost of the check: a few hundred distance tests per plan (only rocks within the line's bounding box, grown by `DENSITY_R`, are tested). Negligible compiled.

## 2.2 How the two planners live side by side

- A plan is wholly one planner's. A* plans use and feed A*'s fleet routes; gap-graph plans use and feed the highways and gap traffic.
- A ship switching to A* drops its gap traffic bookings.
- Each route is checked against new rocks by the rule of the planner that made it (gap routes: the gap graph's rock cores; A* routes: the plan grid; file 5, 5.4).
- Route sharing on group orders (file 5, 5.3) works for both; the follower books gap traffic only if the shared route is a gap route.
- Both caches (plan grid with fleet routes, gap graph with highways) stay alive. The gap graph is only built or rebuilt when a gap plan asks for it, so a team that only ever plans through belts never pays for it.

## 2.3 Results

Matrix: 4 maps x 1 or 4 groups x still or drifting rocks, 40 omni ships, fog, cone vision 10, rollout avoidance with slowing near rocks, 75 s, seeds 1-3, all planners in one batch (`uv run python -m swarmpathfinding.bench.planner_matrix`). Planning ms per frame (mean over seeds); arrived out of 120 (3 x 40); A* share = share of the hybrid's plans that went to A*.

| map | groups | rocks | A* | gap graph | hybrid | A* share | arrived A* / gap / hybrid | trip s A* / gap / hybrid |
|---|---|---|---|---|---|---|---|---|
| sparse asteroids | 1 | still | 0.16 | 0.11 | 0.12 | 0% | 119 / 120 / 120 | 20.2 / 20.6 / 20.6 |
| sparse asteroids | 1 | drifting | 0.75 | 0.28 | 0.26 | 0% | 120 / 120 / 120 | 16.3 / 16.8 / 16.8 |
| sparse asteroids | 4 | still | 0.29 | 0.19 | 0.18 | 0% | 120 / 119 / 119 | 15.9 / 15.9 / 15.9 |
| sparse asteroids | 4 | drifting | 0.57 | 0.35 | 0.37 | 0% | 117 / 119 / 119 | 17.4 / 20.3 / 20.3 |
| dense belt | 1 | still | 0.07 | 0.04 | 0.04 | 0% | 120 / 120 / 120 | 12.5 / 12.7 / 12.7 |
| dense belt | 1 | drifting | 0.49 | 0.64 | 0.41 | 51% | 120 / 120 / 120 | 22.5 / 22.9 / 22.0 |
| dense belt | 4 | still | 0.28 | 0.28 | 0.26 | 68% | 98 / 94 / 98 | 37.7 / 35.9 / 42.6 |
| dense belt | 4 | drifting | 0.73 | 1.43 | 0.76 | 79% | 120 / 120 / 120 | 24.1 / 26.8 / 25.6 |
| belt + lane + concave | 1 | still | 0.10 | 0.11 | 0.08 | 38% | 117 / 116 / 117 | 26.1 / 22.6 / 24.6 |
| belt + lane + concave | 1 | drifting | 0.15 | 0.24 | 0.22 | 16% | 120 / 120 / 120 | 14.0 / 15.4 / 14.2 |
| belt + lane + concave | 4 | still | 0.28 | 0.48 | 0.29 | 51% | 118 / 119 / 116 | 26.7 / 28.2 / 26.4 |
| belt + lane + concave | 4 | drifting | 0.52 | 0.89 | 0.84 | 30% | 100 / 103 / 99 | 23.2 / 26.4 / 27.5 |
| caves | 1 | still | 0.03 | 0.04 | 0.04 | 0% | 119 / 120 / 120 | 14.2 / 11.9 / 11.9 |
| caves | 1 | drifting | 0.07 | 0.05 | 0.05 | 0% | 120 / 120 / 120 | 27.5 / 22.1 / 22.1 |
| caves | 4 | still | 0.13 | 0.13 | 0.13 | 0% | 120 / 118 / 118 | 27.7 / 25.1 / 25.1 |
| caves | 4 | drifting | 0.19 | 0.22 | 0.22 | 0% | 120 / 120 / 120 | 29.0 / 27.1 / 27.1 |

These numbers are from before jams and the getting-nowhere rules. They show how the planners' **costs** compare; the arrivals to aim for in the port are in file 9.

Totals over the 48 runs: planning 18.5 s (A*), 25.1 s (gap graph), 19.8 s (hybrid); arrived 1868 / 1868 / 1866 of 1920.

What it says:
- **Sparse fields** (the target scenario): the hybrid costs what the gap graph costs, 25-65% less than A*.
- **Caves**: all three cost about the same; the hybrid (gap graph) gives 7-20% shorter trips than A*.
- **Dense drifting belts**: the hybrid follows A* (79% of plans) and avoids the gap graph's 2x cost and worst frames (p95 4.0 ms vs 8.1 ms).
- **Weak spot**: the lane map with 4 groups and drift (0.84 vs A*'s 0.52 ms). The straight line often runs along the open lane while the route bends through the belt, so the gap graph gets plans that cross dense rocks. Judging the gap route itself and handing dense ones to A* was tried and did not help (docs/08, "Final check before the rewrite").
- Every number is small: at most ~1 ms of planning per frame for 40 ships in Python, against a 33 ms frame. Vision and avoidance cost more. In compiled code the gap graph's per-gap geometry (its main cost in Python) shrinks the most, so expect the balance to move further towards the gap graph.

## 2.4 If you only build one planner

**With jams on (file 5, 5.7; measured after this table), weighted A* is the best single planner on both counts:** 1911 of 1920 ships home (gap graph 1894, hybrid 1902) and the least planning (17.6 s over the batch; gap graph 23.0, hybrid 17.8). The table above is without jams. Full jam results: docs/08, section "Jams". With the getting-nowhere rules (file 5, 5.10) no planner left a ship stuck, omni or car: file 9, 9.2, and docs/08, "Why the last ships got stuck".

Build weighted A* with fleet routes (file 3): summed over every scenario it is the cheapest single planner, it is simpler, and it handles any rock shape. Add the gap graph (file 4) when the game needs exact gap widths for crowd spreading, shorter routes in caves, or cheaper planning in large sparse fields, and then switch between them with this rule.

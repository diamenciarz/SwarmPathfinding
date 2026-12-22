# 9. Verifying the port

How to tell that the rewrite behaves like the lab. Two levels: unit properties (each one has a Python test you can read for the exact setup), and whole-scenario numbers.

## 9.1 Unit properties (port these tests)

| Property | Lab test |
|---|---|
| A sighting where the old record predicts does not bump the generation; one off-track by > 0.3 does | `tests/test_belief_vision.py::test_observe_discrepancy` |
| A rock behind a rock is hidden; ships see into a U's bay | `tests/test_sampled_vision.py`, `tests/test_concave.py::test_vision_sees_into_the_bay` |
| Weighted A*: no search when the line is clear; stops once the goal is in view; joins a fleet route and repairs it after a change; does not flood when the goal is shut in | `tests/test_local_reuse.py` |
| Gap graph: the route uses the only open gap; closed gaps unused and gaps measured lazily; a drifting pair closing a gap is avoided; a clear line needs no gaps; tight gaps open but cost extra | `tests/test_gap_graph.py` |
| Gap graph: a crowd at a narrow gap spreads to a wider one; ships one behind another never wait; only ships ahead count | `tests/test_gap_graph.py` |
| Highways are shared, optimal, cut by a new rock and routed round, kept across far discoveries; a forgotten rock keeps only highways it cannot shorten | `tests/test_gap_graph.py`, `tests/test_gap_graph_local.py`, `tests/test_local_reuse.py` |
| Local updates give the same routes as a full rebuild | `tests/test_gap_graph_local.py::test_local_updates_match_a_full_rebuild` |
| Gap routes pass their own route check, a new rock on the route flags it, one elsewhere does not | `tests/test_gap_route_check.py` |
| Concave rocks: routes into bays and tunnels never cut rock; pockets have mouths; overlapping hulls form one cluster | `tests/test_concave.py` |
| Funnel crossings; slots and string pulling | `tests/test_gap_graph.py::test_funnel_fractions_find_the_taut_crossings`, `::test_portal_route_slots_and_string_pulling` |
| Rollout batch equals the single-ship rollout; rollouts pick a clear path round a rock; cars offer reverse | `tests/test_avoid.py` |
| Chassis: omni acceleration limited; car cannot move sideways, turns on its circle, brakes as specified, three-point turn | `tests/test_chassis.py`, `tests/test_avoid.py::test_car_three_point_turn_backs_up` |
| Slow near rocks: full speed far away, floor against a rock | `tests/test_slow_near_rocks.py` |
| Group order shares routes | `tests/test_avoid.py::test_group_order_shares_routes` |
| Jams: a head-on pair is marked and the mark expires; a queue is not a jam; a lone stuck ship marks the spot ahead; lifted spots are not marked again at once; the plan grid blocks the map border | `tests/test_jams.py` |
| Getting nowhere: wobbling does not reset the clock; a creeping or circling ship marks a jam; a stalled queue tail has arrived; a known stuck pair gets home; a ship can fly along the map edge; a pass that jams again stays closed longer; a car held still in the middle of a three-point turn leaves reverse | `tests/test_unstick.py` |
| Tunnels: spotting a rock from behind reveals only its hull; looking in reveals only what is in sight; ships find goals in unseen bays, dead-end tunnels and through-tunnels with both planners; a ship that starts in a bay finds the way out; a goal in solid rock ends the search; a tunnel that fell in is remembered as open until it is looked at again | `tests/test_tunnel_fog.py` |
| Planner switch: rocks near the line are counted; a line through the belt goes to A*, open space to the gap graph; hybrid ships get home on sparse asteroids | `tests/test_hybrid.py` |

Run the lab's tests with `uv run python -m pytest -q`.

## 9.2 Scenario numbers

Run the same scenarios in the port and compare. The lab produces them with:

```
uv run python -m swarmpathfinding.bench.planner_matrix --limit 150                 # omni table below (A*, gap graph, hybrid)
uv run python -m swarmpathfinding.bench.planner_matrix --chassis car --limit 240   # car table below
uv run python -m swarmpathfinding.bench.planner_same_map out.png # one known map: first ship's search + 9 followers
```

Maps are seeded, so the port can load the lab's exact rock layouts: generate them with `swarmpathfinding.generators.scenarios.make_scenario(world_kind="continuous", map_kind=..., density=..., seed=...)` and export `scenario.world.obstacles` (id, vertices, velocity) and `scenario.agents` (position, group, goal) to JSON.

What should match (within noise; seeds differ in detail between implementations, so compare means over seeds):
- **Nobody stuck.** Run past 75 s (150 s for omni, 240 s for cars): every ship must be home. This is the most important check. A ship that is only late is fine; the crowded still belt is the hard case.
- **Arrivals** by 75 s within a few ships of the tables in 9.3.
- **Trip times** within ~10%.
- **Planning share**: which planner the switch picks per scenario (A* share column in file 2), if you build it.
- **Plans per second** in the same range. Twice as many plans as the lab usually means the route check is wrong (see file 5, 5.4: gap routes must be checked against the gap graph's own rock cores, not the grid).

Planning times will not match: the port should be 10-100x faster. Compare the **ratios** between planners instead, and expect the gap graph's per-step cost to drop the most (it was dominated by Python geometry calls).

## 9.3 Target numbers (final code, 2026-12-22)

40 ships per run, seeds 1-3, fog, cone vision 10, rollout avoidance. Every cell is weighted A* / gap graph / hybrid. Building only A* means comparing the first number.

**Omni.** All 5760 ships home by 150 s.

| map | groups | rocks | home by 75 s (of 120) | trip s | plan ms/frame | plans per s |
|---|---|---|---|---|---|---|
| sparse asteroids | 1 | still | 120 / 120 / 120 | 19.5 / 19.0 / 19.0 | 0.21 / 0.24 / 0.26 | 7.4 / 7.3 / 7.3 |
| sparse asteroids | 1 | drifting | 120 / 120 / 120 | 17.0 / 16.5 / 16.5 | 0.75 / 0.60 / 0.73 | 14.1 / 11.3 / 11.3 |
| sparse asteroids | 4 | still | 120 / 120 / 120 | 15.6 / 15.9 / 15.9 | 0.41 / 0.28 / 0.31 | 7.4 / 7.7 / 7.7 |
| sparse asteroids | 4 | drifting | 120 / 120 / 120 | 18.1 / 19.6 / 19.9 | 0.93 / 0.86 / 0.77 | 11.6 / 10.0 / 8.8 |
| dense belt | 1 | still | 120 / 120 / 120 | 12.2 / 13.4 / 13.4 | 0.09 / 0.10 / 0.11 | 4.3 / 5.1 / 5.1 |
| dense belt | 1 | drifting | 120 / 120 / 120 | 22.0 / 23.2 / 22.5 | 0.76 / 0.94 / 0.69 | 14.7 / 12.9 / 12.8 |
| dense belt | 4 | still | 120 / 120 / 120 | 34.7 / 33.2 / 33.5 | 0.32 / 0.52 / 0.34 | 6.0 / 6.7 / 6.0 |
| dense belt | 4 | drifting | 120 / 120 / 120 | 23.5 / 26.5 / 24.9 | 0.76 / 1.93 / 1.22 | 9.2 / 12.4 / 13.0 |
| belt + lane + concave | 1 | still | 120 / 120 / 120 | 24.4 / 20.3 / 20.8 | 0.15 / 0.58 / 0.31 | 4.9 / 7.6 / 6.4 |
| belt + lane + concave | 1 | drifting | 120 / 120 / 120 | 13.7 / 15.1 / 14.2 | 0.22 / 0.41 / 0.26 | 9.5 / 9.3 / 8.4 |
| belt + lane + concave | 4 | still | 120 / 120 / 120 | 30.1 / 28.5 / 28.6 | 0.77 / 2.10 / 1.31 | 12.6 / 16.6 / 12.4 |
| belt + lane + concave | 4 | drifting | 120 / 120 / 117 | 27.2 / 27.3 / 29.8 | 1.30 / 2.12 / 1.70 | 16.2 / 15.9 / 13.1 |
| caves | 1 | still | 120 / 120 / 120 | 12.6 / 12.1 / 12.1 | 0.18 / 0.20 / 0.24 | 12.1 / 13.2 / 13.2 |
| caves | 1 | drifting | 120 / 120 / 120 | 27.1 / 22.5 / 22.5 | 0.57 / 0.72 / 0.80 | 17.3 / 24.4 / 24.4 |
| caves | 4 | still | 120 / 120 / 120 | 29.2 / 26.2 / 26.2 | 0.71 / 0.91 / 0.91 | 14.7 / 18.4 / 18.4 |
| caves | 4 | drifting | 120 / 120 / 120 | 30.7 / 32.3 / 32.3 | 1.08 / 1.58 / 1.31 | 17.6 / 19.1 / 19.1 |

**Car.** All 5760 ships home by 240 s.

| map | groups | rocks | home by 75 s (of 120) | trip s | plan ms/frame | plans per s |
|---|---|---|---|---|---|---|
| sparse asteroids | 1 | still | 120 / 120 / 120 | 21.5 / 20.6 / 20.6 | 0.28 / 0.30 / 0.26 | 7.0 / 6.8 / 6.8 |
| sparse asteroids | 1 | drifting | 120 / 120 / 120 | 19.8 / 18.9 / 18.9 | 0.89 / 0.86 / 0.88 | 11.6 / 10.8 / 10.3 |
| sparse asteroids | 4 | still | 120 / 120 / 120 | 17.1 / 16.9 / 16.9 | 0.37 / 0.34 / 0.34 | 6.6 / 6.3 / 6.3 |
| sparse asteroids | 4 | drifting | 120 / 120 / 120 | 19.6 / 19.9 / 19.9 | 1.00 / 1.06 / 1.17 | 9.7 / 8.7 / 8.7 |
| dense belt | 1 | still | 120 / 120 / 120 | 13.8 / 13.9 / 13.9 | 0.20 / 0.16 / 0.17 | 5.5 / 4.9 / 4.9 |
| dense belt | 1 | drifting | 118 / 120 / 120 | 24.3 / 25.1 / 24.3 | 0.62 / 1.06 / 0.90 | 8.2 / 10.4 / 12.2 |
| dense belt | 4 | still | 108 / 109 / 111 | 46.0 / 44.0 / 40.8 | 0.29 / 0.37 / 0.23 | 4.9 / 4.6 / 3.9 |
| dense belt | 4 | drifting | 119 / 115 / 119 | 29.3 / 32.8 / 29.5 | 0.83 / 1.32 / 1.08 | 11.1 / 8.3 / 10.5 |
| belt + lane + concave | 1 | still | 119 / 120 / 118 | 29.7 / 27.0 / 29.4 | 0.21 / 0.31 / 0.30 | 6.2 / 6.2 / 6.5 |
| belt + lane + concave | 1 | drifting | 120 / 120 / 120 | 15.1 / 16.8 / 15.2 | 0.23 / 0.33 / 0.21 | 7.5 / 9.0 / 6.2 |
| belt + lane + concave | 4 | still | 119 / 120 / 117 | 32.7 / 32.8 / 34.9 | 0.56 / 1.95 / 1.18 | 9.0 / 13.7 / 8.8 |
| belt + lane + concave | 4 | drifting | 119 / 117 / 116 | 28.9 / 33.7 / 31.3 | 0.64 / 1.44 / 1.28 | 10.7 / 10.5 / 10.4 |
| caves | 1 | still | 120 / 120 / 120 | 14.1 / 14.6 / 14.6 | 0.15 / 0.24 / 0.25 | 13.5 / 12.4 / 12.4 |
| caves | 1 | drifting | 120 / 120 / 120 | 30.3 / 27.9 / 27.9 | 0.37 / 0.62 / 0.49 | 14.8 / 20.0 / 20.0 |
| caves | 4 | still | 120 / 120 / 120 | 30.7 / 28.6 / 28.6 | 0.77 / 0.97 / 1.07 | 12.2 / 16.7 / 16.7 |
| caves | 4 | drifting | 120 / 120 / 120 | 34.8 / 35.0 / 35.0 | 0.76 / 1.45 / 1.52 | 15.3 / 19.3 / 19.3 |

| | home by 75 s (of 1920) A* / gap / hybrid | planning s | plans | jams marked |
|---|---|---|---|---|
| omni | 1920 / 1920 / 1917 | 34.9 / 53.8 / 44.0 | 20378 / 21722 / 21104 | 93 / 68 / 93 |
| car | 1902 / 1901 / 1901 | 41.1 / 65.6 / 55.1 | 23127 / 24975 / 24027 | 288 / 281 / 284 |

Compare planning times only inside one row: the two rows are separate batches, and the machine was busier for the car runs.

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
| Getting nowhere: wobbling does not reset the clock; a creeping or circling ship marks a jam; a stalled queue tail has arrived; a known stuck pair gets home | `tests/test_unstick.py` |
| Tunnels: spotting a rock from behind reveals only its hull; looking in reveals only what is in sight; ships find goals in unseen bays, dead-end tunnels and through-tunnels with both planners; a ship that starts in a bay finds the way out; a goal in solid rock ends the search; a tunnel that fell in is remembered as open until it is looked at again | `tests/test_tunnel_fog.py` |
| Planner switch: rocks near the line are counted; a line through the belt goes to A*, open space to the gap graph; a gap route that bends through a belt is handed to A* | `tests/test_hybrid.py` |

Run the lab's tests with `uv run python -m pytest -q`.

## 9.2 Scenario numbers

Run the same scenarios in the port and compare. The lab produces them with:

```
uv run python -m swarmpathfinding.bench.planner_matrix          # the matrix in file 2 (A*, gap graph, hybrid)
uv run python -m swarmpathfinding.bench.planner_same_map out.png # one known map: first ship's search + 9 followers
```

Maps are seeded, so the port can load the lab's exact rock layouts: generate them with `swarmpathfinding.generators.scenarios.make_scenario(world_kind="continuous", map_kind=..., density=..., seed=...)` and export `scenario.world.obstacles` (id, vertices, velocity) and `scenario.agents` (position, group, goal) to JSON.

What should match (within noise; seeds differ in detail between implementations, so compare means over seeds):
- **Arrivals** per scenario within a few ships of the lab (file 2 tables).
- **Trip times** within ~10%.
- **Planning share**: which planner the switch picks per scenario (A* share column).
- **Plans per second** in the same range. Twice as many plans as the lab usually means the route check is wrong (see file 5, 5.4: gap routes must be checked against the gap graph's own rock cores, not the grid).

Timing will not match: the port should be 10-100x faster. Compare the **ratios** between planners instead, and expect the gap graph's per-step cost to drop the most (it was dominated by Python geometry calls).

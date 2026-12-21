# 5. Orders, replanning and route sharing

How the per-ship plans are scheduled: when a ship plans, when it reuses a neighbour's route, when its route is checked against new map info, and what happens when it gets stuck.

Python reference: `sim/simulation.py` (`order_goal`, `_plan_dirty`, `_check_paths`, `step`, `_watch_stuck`, `_move_agents`).

## 5.1 Per-ship planning state

```
dirty        queue of ship ids waiting to plan (FIFO)
ordered      ships given a new order and not planned since (route sharing)
waypoints    ship -> list of points still ahead (A* routes, or portal slot points)
routes       ship -> PortalRoute (gap-graph routes, file 6)
plan_gen     ship -> belief generation its route was last checked against
route_base   ship -> set of rock ids its gap route touched at plan time (5.4)
retry_at     ship -> time after which a failed ship may plan again
park_d       ship -> its distance to the goal when it parked (arrived)
next_check   ship -> next time its route is checked (staggered)
```

## 5.2 One frame

1. Move ships (steering, avoidance, chassis, physics; file 6). Drifting rocks move.
2. Look round, at most every 0.1 s (file 1); update the belief.
3. Check routes against the belief (5.4); queue ships whose route is now blocked.
4. Plan queued ships within a time budget (5.3).
5. Count arrivals; a ship that arrives is parked (`park_d`).

## 5.3 Planning the queue (budget and group-order sharing)

`PLAN_BUDGET_MS = 8.0` per frame in the live game: keep planning queued ships until the budget is spent (at least one per frame); the rest wait for the next frame. (Benchmarks plan the whole queue at once; both give the same routes.) A ship already planned this frame for the same goal from within half a unit (rounded position) reuses that result.

**Route sharing on a fresh group order** (the 50-ships-one-click case). Inside one planning call:

```
leaders: goal -> list of (position, result) planned in this call
for each queued ship:
    if ship in ordered:
        for (lpos, lres) in leaders[goal]:
            if |ship - lpos| <= SHARE_R (4.0)
               and grid line ship -> lpos is clear (ignoring 1.5 cells at both ends)
               and grid line ship -> lres.path[1] is clear (ignoring 1.5 cells at the ship's end):
                take lres as this ship's route (no search)
                gap graph: book this ship's own place in the route's gaps (adopt, file 4)
                break
    if no route taken: plan normally; on success add (ship position, result) to leaders[goal]
    remove ship from ordered
```

- The ship still steers from where it stands (its own slot across each gap, file 6).
- **Only on a fresh order.** Sharing in ordinary replans (ships jammed in a crowd) kept the whole crowd on one route instead of spreading, and the crowded belt lost 14 of 90 arrivals.
- Measured, 50 ships in one clump sent across the map: gap graph 48-2001 ms -> 23-219 ms for the whole order (50 searches -> 4-12); weighted A* 19-136 ms -> 8-58 ms. In a game, the order is also spread over a few frames by the budget.

## 5.4 Route checks (when to replan)

Every ship's route is checked every `check_every_s = 1.0` s, staggered: a ship's first check is at `now + 1.0 * frac(id * 0.618034)`. A route is checked only when the belief generation changed since its last check.

- **Gap-graph routes**: compute the set of rocks whose **cores** (file 4) the polyline `[ship, slot points..., goal]` touches (`route_rocks`). The route is blocked only if that set is not a subset of the set recorded at plan time (`route_base`). Reason: the polyline through slot points touches a few rocks on purpose (legs round a corner, the last leg from where the goal came into view), and the plan grid's inflated cells shut narrow gaps the gap graph sees as open, so a grid test flagged 84-96% of fresh gap routes and made gap ships replan twice as often.
- **Every other route (A*)**: `segment_blocked` on the plan grid for each leg (ignoring 1.5 cells at the ship's end of the first leg and the goal end of the last leg).
- **Ships with no route**: if `retry_at` has passed and the generation changed, and the ship is not parked near its goal (`> ARRIVE_EPS = 0.5` away, and not pushed more than `PARK_SLACK = 15` farther than where it parked), queue it.
- A blocked route queues the ship; otherwise its `plan_gen` is updated.

With the planner switch (file 2), each route is checked by the rule of the planner that made it (gap routes carry portals; A* routes do not).

## 5.5 Other replan triggers

- **New order** (`order_goal(group, goal)`): set the goal, clear waypoints, route and route_base, add to `ordered` and `dirty`; drop the group's traffic bookings (file 4).
- **Plan failed**: no waypoints; `retry_at = now + RETRY_S (0.5)`.
- **Stuck**: a ship whose route wants it to move (wished speed > 1) but which moves at under 0.3 units/s for `STUCK_S = 1.0` s replans from where it is (and a car backs up for `reverse_s`, file 7). Measured on the route's wish *before* avoidance, because avoidance holding a ship still in front of a rock is exactly the case to catch.
- **Truncated route used up**: a gap route that stopped at a horizon replans when its last portal is passed (the horizon is infinite by default, so this does not happen in the recommended settings).
- **No route and inertial chassis**: while waiting for a retry, drift towards the goal at half speed.

## 5.6 Arrival and parking

- A ship arrives when within `ARRIVE_EPS` of its goal, or when its body covers the goal point, or (crowds) when it touches a ship already parked at the same goal and has at most `QUEUE_REACH = 4.0` of route left (the usual RTS "bump an arrived unit" rule; in a tunnel the queue bends round corners).
- A parked ship stays parked when the map changes, unless pushed more than `PARK_SLACK` farther away.

## 5.7 Engine notes

- Keep the queue and budget in the game's main loop (C#). Planning itself (A*, gap search) can run on a worker thread per frame if the belief caches are read-only during the step; the lab does everything on one thread.
- Stagger everything that is per-ship and periodic (route checks, avoidance, sight checks) by `frac(id * 0.618034)` so the cost spreads over frames.

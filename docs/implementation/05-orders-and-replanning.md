# 5. Orders, replanning and route sharing

How the per-ship plans are scheduled: when a ship plans, when it reuses a neighbour's route, when its route is checked against new map info, and what happens when it gets stuck.

Python reference: `sim/simulation.py` (`order_goal`, `_plan_dirty`, `_frontier`, `_watch_progress`, `_check_paths`, `step`, `_watch_stuck`, `_move_agents`).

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
exploring    ship -> (body, frontier cell) it flies to while its goal is unseen (5.8)
on_grid      ship -> until when it plans with weighted A* instead of the gap graph (5.9)
anchor, mill ship -> (spot, since when) it has got nowhere from there (5.10)
still_s      ship -> how long it has stood still while wanting to move (5.7)
jams         jam id -> when it expires; jam_spots: (spot, when) of recent jams (5.7)
no_jam       (spot, until): lifted jams that may not be marked again yet (5.7)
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
- **Stuck**: a ship whose route wants it to move (wished speed > 1) but which moves at under 0.3 units/s for `STUCK_S = 1.0` s replans from where it is. A car also backs up for `reverse_s` (file 7), but only once it has got nowhere for `BACK_UP_S = 2.5` s (`anchor` clock, 5.10): backing up after every short stop threw cars out of the bend they were working through. Measured on the route's wish *before* avoidance, because avoidance holding a ship still in front of a rock is exactly the case to catch.
- **Truncated route used up**: a gap route that stopped at a horizon replans when its last portal is passed (the horizon is infinite by default, so this does not happen in the recommended settings).
- **Jam**: the ship was part of a jam (5.7), or a jam appeared or expired on its route.
- **No route and inertial chassis**: while waiting for a retry, drift towards the goal at half speed.

## 5.6 Arrival and parking

- A ship arrives when within `ARRIVE_EPS` of its goal, or when its body covers the goal point, or (crowds) when it touches a ship already parked at the same goal and has at most `QUEUE_REACH = 4.0` of route left (the usual RTS "bump an arrived unit" rule; in a tunnel the queue bends round corners).
- **Stalled queue tail**: a queue can fill a dead-end tunnel for longer than `QUEUE_REACH`, and its tail can never get nearer. A ship that touches a parked ship of the same goal and has got nowhere for `CREEP_S` (5.10) also arrives (unless it is searching for an unseen goal, 5.8), if its route left is at most `QUEUE_REACH + 2 * radius * (ships parked at that goal)`.
- A parked ship stays parked when the map changes, unless pushed more than `PARK_SLACK` farther away.

## 5.7 Jams (stuck passes are marked blocked for a few seconds)

Stan's rule for the game: a ship must never stay stuck; detours and extra planning are fine. Two cases kept ships stuck for the rest of a run in the lab: two groups meeting head-on in a one-lane pass (each waits for the other forever), and a lone ship pressed against a spot its route says is open (a pass narrower than the planner thinks, often near the map edge). Both are fixed the same way: put a small temporary rock, a **jam**, into the fleet's memory, so every planner routes round it, then drop it again.

`held` = ships not arrived whose still time (the stuck timer of 5.5: wished speed > 1, moving under 0.3 units/s) is at least `JAM_STILL_S = 1.0`. Every `JAM_CHECK_S = 0.25` s:

1. **Expire**: forget every jam whose time is up (generation + 1, so routes are checked again and ships may take the pass once more).
2. **Lone ship**: a held ship with still time >= `JAM_ALONE_S = 3.0` and a wish direction `u` (route velocity before avoidance) marks a jam at `pos + u * JAM_AHEAD (0.8)`, unless a jam or a recently lifted spot is within 1.0 of that point, or another ship is in front of it within `2 * radius + 0.3` of that point (then it is a queue or a head-on meeting, not a rock).
3. **Head-on pair**: two held ships `a`, `b` within `2 * radius + JAM_TOUCH (2.0)` (avoidance stops them short of touching), wish directions `ua`, `ub` with `ua . ub <= -0.3`, and each has the other in front (`(b - a) . ua > 0`, `(b - a) . ub < 0`): mark a jam at their midpoint, unless a jam or lifted spot is within 2.0.

Marking a jam: a regular octagon of radius `JAM_R = 0.6` stored as an `ObstacleRecord` with id `"jam:<n>"`, velocity 0 (generation + 1). The ships involved get their still time reset and are queued to plan. Everyone else's route through the spot is caught by the normal route check (5.4).

**How long it lasts:** `JAM_S = 5.0` s the first time. A pass that keeps jamming stays closed longer: with `n` = the number of jams marked within 1 unit of this spot in the last `JAM_MEMORY_S = 60` s, it lasts `JAM_S * min(JAM_AGAIN^n, JAM_MAX)` with `JAM_AGAIN = 4`, `JAM_MAX = 8`: 5, 20, 40, 40, ... s. Otherwise two groups meet again in the same pass every few seconds. (Needs `unstick`, 5.10.)

A jam is a rock **for planning only**:
- Vision never sees it and never forgets it (it has no real rock behind it): skip ids with the jam prefix in sight checks and ghost forgetting.
- Avoidance ignores it (a ship already in the pass must be free to back out or squeeze by).
- The gap graph never merges it into a concave cluster (4.9), and closes any gap at a jam narrower than `JAM_SHUT = 1.5` (4.3).

**If a plan fails while jams exist** (the jam closed the only way, e.g. into a bay), lift all jams at once, remember their spots as "no new jam here" for `JAM_S`, and plan that ship again at once. So a jam can delay a ship but never shut it out.

Measured on the matrix (file 2): see docs/08 "Jams". The head-on case appears only where two groups' routes cross a one-lane pass in opposite directions (the lane map with 4 groups); there it turned a permanent deadlock of 20 ships into a few seconds' detour.

## 5.8 Goals in unseen space (searching for a way in)

A goal can lie inside an asteroid nobody has looked into (file 1, 1.6). The planner would see solid rock there. Instead the ship flies to a **frontier**, looks in, and picks again, until the goal's place is known and reachable. Python: `_frontier`, `_ways_in`, `_watch_explorers`.

Before planning, for each queued ship:

```
lost   = the goal lies in an unknown cell of some body
if not lost and (jams exist, or neither goal nor ship is inside any body's hull): plan normally
region = connected open areas of the plan grid (4-neighbours; label once per grid, ~1 ms in Python)
if not lost and goal and ship are in the same region: plan normally
candidates = frontiers with an open plan-grid cell within ENTER_R (1.75), in the ship's region, not left alone
    first those of the bodies whose hull holds the goal;
    if there are none, those of the bodies whose hull holds the ship (it is shut in by unseen space)
pick the lowest   |ship - entry cell| + REST_WEIGHT (1.5) * |frontier - goal| + (RIM_COST (12) if only a rim cell)
plan to that open cell, and mark the ship as searching
```

- **A searching ship has not arrived** when its route ends, and never counts as queued behind parked ships.
- **Pick again** as soon as the frontier's cell is known and the new outline is published, often from far off and by any ship; at most every `EXPLORE_S = 0.3` s per ship.
- **Leave a frontier alone** for 5 s when the planner finds no way to it, or a ship got there and it is still unknown. After the third time, until that body's memory changes. If every candidate is being left alone, wait `RETRY_S`. If none is left at all, plan to the goal as usual: it really is shut in, and the search ends.
- The region test replaces failed searches: without it, ships that started inside a half-seen bay tried every frontier outside it in turn.

Measured, 40 ships, caves map (goals deep in bays and tunnels), 4 seeds x 4 settings, weighted A*: 640 of 640 ships home, against 637 when spotting a rock reveals all of it, with the same trip time (26.6 s).

## 5.9 Gap routes that make no progress

A gap route says which gaps to pass, not how to round a rock inside a triangle. Next to a big concave rock, a leg can cut the rock's corner, and avoidance then mills about there for good. The ship keeps moving, so neither the stuck rule nor the jam rule sees it, and planning again gives the same route.

So, for ships on a gap route: remember the shortest way left so far. If it has not shrunk by 0.5 for `NO_NEARER_S = 3.0` s, the ship plans with weighted A* for `GRID_S = 15` s. (Start over when the goal changes or the way left grows by more than 15.)

## 5.10 Ships that get nowhere

A stuck ship is rarely perfectly still. It wobbles against a corner, or circles in front of a pass it cannot enter. Each nudge resets the still time, so the rules of 5.7 never fire for it. So also measure *getting nowhere*, which wobbling cannot reset. Every ship that wants to move keeps two anchors, each a spot and the time it was set. An anchor is moved to the ship (and its clock restarted) only when the ship is farther from it than its radius. Both are dropped when the ship stops wanting to move or is part of a new jam.

| Clock | Radius | After | Do |
|---|---|---|---|
| `anchor` | `CREEP_R = 1.5` | `CREEP_S = 3.0` s | **Creep** until the ship leaves the circle: cap its wished speed (after 6.5) at `CREEP_SPEED = 1.2`, and treat it as stalled in the rollout (6.6). |
| `anchor` | `CREEP_R` | `JAM_CREEP_S = 8.0` s | Mark a jam ahead of it, exactly like the lone ship of 5.7 (including "not if a ship is in front"). |
| `mill` | `MILL_R = 4.0` | `MILL_S = 12.0` s | Mark a jam at the next route point (0.8 ahead if that point is nearer than 0.8 or farther than 4.0), whoever is in the way. |

Why creeping works: the rollout predicts 1.5 s of straight flight and refuses any path that hits a rock. At 2 to 6 units/s every straight path out of a tight bend hits something, so "stop" wins forever, although the gap is wide enough. At 1.2 units/s the predicted path is short enough to fit the bend.

These clocks need rock-aware avoidance (6.6). Setting: `unstick` (on). The rules are the same for both chassis. Measured: docs/08, "Why the last ships got stuck" (omni) and "Car ships".

Tried for cars and dropped: planning with 0.1 more room, so cars prefer wide passes. It looked good on ten maps and made things worse on the next sixteen (120 ships late instead of 73): everyone then queued for the same few wide passes.

## 5.11 Engine notes

- Keep the queue and budget in the game's main loop (C#). Planning itself (A*, gap search) can run on a worker thread per frame if the belief caches are read-only during the step; the lab does everything on one thread.
- Stagger everything that is per-ship and periodic (route checks, avoidance, sight checks) by `frac(id * 0.618034)` so the cost spreads over frames.

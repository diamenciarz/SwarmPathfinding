# 6. Steering: from a route to a wished velocity, then avoidance

Every frame each ship turns its route into a **wished velocity** (6.1-6.4), the wishes are slowed near rocks (6.5), and **rollout avoidance** picks a safe velocity close to the wish (6.6). The chassis then tracks that velocity with forces (file 7). Local avoidance dominates: the long-range plan is only an intuition.

Python reference: `sim/portal.py`, `sim/simulation.py` (`_move_agents`, `_skip_in_sight`, `_corner_speed`), `sim/avoid.py` (`slow_near_rocks`, `rollout_step`, `Rocks`), `physics/chassis.py` (`approach_speed`, `corner_speed`).

## 6.1 Portal steering (gap-graph routes)

A gap route is a list of portals `(p, q, velocity a, velocity b, width, far)` and a plan time `t0`. Portal ends move with their rocks: `ends(i, now) = (p + va * (now - t0), q + vb * (now - t0))`.

**Slots.** Each ship of a group has a slot fraction: ranks 0, 1, 2, ... in the group get `EDGE_MARGIN + (1 - 2 * EDGE_MARGIN) * frac(0.5 + rank * 0.6180339887)` with `EDGE_MARGIN = 0.15` (golden-ratio spread, 0.5 first).

**Where across each gap** (computed once per route, at plan time, from the ship's own position):
1. Run the funnel algorithm (simple stupid funnel, Mononen) from the ship through every portal narrowed to its middle 70% (`[0.15, 0.85]`), to the goal. Record where the taut path crosses each portal, as a fraction `u` along it (if it passes through a corner, the nearest path point projected on the portal). Portal sides (left/right) are decided from the direction to the next portal's midpoint.
2. Per portal: `lo = min(0.5, max(EDGE_MARGIN, AIM_ROOM / width))` with `AIM_ROOM = 0.15`, `hi = 1 - lo`, `band = min(hi - lo, SPREAD / width)` with `SPREAD = 2.5`. Fraction = `clamp(u + (slot - 0.5) * band, lo, hi)`. So a group fans out over at most 2.5 units round the shortest line (spreading over the whole width of a 20-unit gap made routes ~1.5x longer).

**Each frame:**
- `advance`: while the next portal is passed, move to the following one. Passed = within `max(pass_eps, 0.6)` of its slot point, or **beyond** it: projected within [-0.5, 1.5] of its span and on the same side of its line as the next target (the next slot point, the goal, or for pocket and mouth portals their `far` point moved with the rock).
- `points`: string-pulled: from the current portal, the farthest target (slot point or goal) such that the straight line from the ship threads (inner 80% of) every portal in between; return that target, the following slot points, and the goal as waypoints.

## 6.2 Waypoint following (A* routes, and the common part)

- `pass_eps`: 0.2 for kinematic ships; for physical ships `max(arrive_radius, 0.9 if car else arrive_radius)`; `end_eps` = `arrive_radius` (omni 0.3, car 0.6).
- Pop waypoints within `pass_eps` (keeping the last), and the last within `end_eps`.
- **Look-ahead** (A* routes only, every `SIGHT_EVERY_S = 0.2` s per ship, staggered): skip to the farthest waypoint within `SIGHT_RANGE = 20` whose straight line keeps `radius + SIGHT_MARGIN (0.15)` from every remembered rock (coasted, with uncertainty). A grid path is a chain of short legs; without this a ship pushed off it brakes and turns back.
- **Skip passed waypoints** (with avoidance): while the ship is within 1 unit of waypoint 0 and already past it along the leg to waypoint 1, pop it (being pushed off the path by a neighbour must not make it walk back).

## 6.3 The wish

```
target = first waypoint
dir    = (target - pos) / |target - pos|
speed  = chassis.approach_speed(|target - pos|, corner_speed(turn at target))
wish   = dir * speed
```

- `approach_speed(d, v_end) = min(max_speed, sqrt(v_end^2 + 2 * 0.8 * brake * d))`: the fastest speed from which the ship can still slow to `v_end` within `d`.
- `corner_speed(cos_turn)`: `max_speed * max(0.2, 0.5 * (1 + cos_turn))` where `cos_turn` is the cosine of the bend at the waypoint (1 straight on, -1 U-turn); 0 at the last waypoint. Cars are also capped at `sqrt(0.9 * grip * turn_radius) * (0.5 + 0.5 * max(0, cos_turn))` for bends sharper than cos 0.97.
- An omni ship faces its target (heading only matters for the vision cone).

## 6.4 Rocks for avoidance

Per frame (rebuilt only when records change; coasting is one add per rock):
- Every remembered rock piece (concave rocks: each convex piece), coasted to now and grown by its age uncertainty, as a CCW convex outline with a centre, a reach (max distance centre to corner) and a velocity.
- Four still walls just outside the map (2 units thick).
- `grown(rock, r)`: outline offset by `r` with mitred corners (each edge moves out by exactly r; corners capped at 2r). `planes(rock, r)`: its edge normals and offsets, so "inside" is `n . x - off <= 0` for every edge, and the signed distance outside is `max over edges (n . x - off)`.

## 6.5 Slow near rocks

Before avoidance, cap each active ship's wished speed by its clearance:
`clear` = signed distance outside the nearest rock grown by the ship radius (only rocks with `|pos - centre| - reach < tight_reach + radius`).
`cap = tight_speed + (speed - tight_speed) * clamp(clear / tight_reach, 0, 1)` with `tight_speed = 1.0`, `tight_reach = 1.5`.

On the still dense belt with 4 groups this took arrivals from 23 to 91 of 120 (gap graph) and 16 to 98 (A*). Cost: about 10% longer trips on sparse maps.

A ship that has got nowhere for 3 s is capped further, at `CREEP_SPEED = 1.2` (file 5, 5.10).

## 6.6 Rollout avoidance (the recommended local layer, both chassis)

Each ship re-runs it `avoid_hz = 10` times a second, staggered (ship k runs on frames where `(frame + k) % every == 0`, `every = round(1 / (10 * dt))` = 3 at 30 fps), and holds its last answer in between. Ships with a zero wish stop.

**Candidates** (K per ship), with `dirs = 9` directions:
- directions `0, +-0.35, +-0.8, +-1.4, +-2.2` radians off the wish, each at `1.0` and `0.5` of the wished speed (18);
- stop (zero velocity); keep the current velocity (2 more);
- cars with reverse allowed: back up at `reverse_speed` straight back and at +-0.6 rad (3 more).

**Rollout**: feed each candidate as the wanted velocity into the chassis model (file 7) for `ROLLOUT_S = 1.5` s in steps of `0.1` s (15 positions).

**Clearance** per candidate and step = the minimum over:
- nearby rocks (`|pos - centre| - reach < max_speed * 1.5 + radius + 0.5`): signed distance from the predicted point, in the rock's own moving frame (`point - rock_vel * t`), outside the rock grown by the ship radius. Cheap exact cull first: a point at distance d from the rock centre is at least `kappa * d - h` outside (kappa = cos of half the widest turn between edge normals, h = farthest edge plane from the centre); skip rocks that cannot come within `MARGIN = 0.4`.
- neighbours within 8 units (active ones moving at their current velocity, parked ones still): distance between predicted points minus 2 radii. Skip neighbours that cannot reach the fan.

**Score** (lower is better):
```
progress = ((end point - pos) . wish_dir) / (|wish| * 1.5)          1 = full speed straight on
stray    = |candidate - wish| / |wish|
crowd    = mean over steps of (max(0, MARGIN - clearance))^2 / MARGIN^2
collide  = 4 + 6 * (1 - first_hit_step / 15) if any step has clearance < 0, else 0
cost     = -progress + 0.15 * stray + 1.5 * crowd + collide + 0.1 * |candidate - previous choice| / max_speed
```

**Unfreeze** (narrow bending tunnels): if a ship has stood still for `STALL_S = 1.0` s while wanting to move and the best candidate is "stop", take instead the moving candidate it could still stop from before its first hit (`first_hit_time > speed / brake + stop_time + 0.4`), cheapest after removing its collision penalty. Only stalled ships get this, and creeping ones (nowhere for 3 s, file 5, 5.10), which count as stalled (applied to all ships it pushed some into rocks in open fields).

Cost in Python: ~1 ms per ship per update (vectorised over all ships it is much less per ship). In C++ it is ~20 candidates x 15 steps x a handful of nearby rocks per ship: microseconds.

## 6.7 Other avoidance modes (measured, not recommended)

`orca` (ships only), `orca_rocks` (ORCA + non-reciprocal rock velocity obstacles), `avo` (acceleration-velocity obstacles, omni), `nh_orca` (car fan). Rollouts touched rocks 15-35x less than ship-only ORCA for omni ships and ~4x less for cars, and are the only mode that knows the car's real turning circle (`docs/07`, section 5; `docs/08`). The LP modes stalled crowds near goals tucked between rocks.

## 6.8 Without rock-aware avoidance

If the game ever runs ships without rollouts (e.g. far from the camera), `_round_rock` steers at a corner just off a remembered rock that sits on the line to the target (both legs clear), re-checked 5 times a second. With rollouts on, this is skipped (doing both fought each other: 2/10 cars home).

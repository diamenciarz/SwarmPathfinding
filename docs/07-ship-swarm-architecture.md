# Ship swarms among drifting asteroids: recommended architecture

Short names: [glossary.md](glossary.md). Citations: [references.md](references.md) (new entries are under "Ship swarms").

This is the target problem for the game, and the rest of the lab should now be judged against it.

## 1. The problem, restated

- Up to about **100 ships**, in several **groups** that the player selects and sends from different places, possibly to different goals.
- **Sparse convex polygon asteroids**, a small fraction of the map. Each one is either still or drifting on a **straight line at constant velocity** (predictable).
- **Fog of war.** Vision cones are **blocked by the asteroids themselves**. The whole fleet shares one memory of where each asteroid was, and how fast it was moving, when last seen.
- Two **chassis**, controlled through physics, not by setting velocities:
  - **Car**: has a heading, accelerates forward/back and turns with limited steering and grip (nonholonomic).
  - **Omni**: a ball in space; thrust in any direction, keeps drifting (double integrator, acceleration-limited).
- Ships are slow and orders change often. The long-range plan is an **intuition** that only needs to be roughly right; **local reactions dominate**.
- No need to plan all the way to the goal, nor to replan everyone in the same frame. Reuse anything that two groups could share.

## 2. The answer in one picture

```
 shared fleet memory  ── asteroid records: shape, pos, vel, last-seen time (exists: BeliefMap)
        │                + vision cones clipped by asteroids (missing)
        ▼
 L1  GAP GRAPH (strategic, per group, every 1-3 s, staggered)        ← new planner
     nodes = gaps between neighbouring asteroids (+ fog frontier)
     lazy A* inside a horizon, then "straight at the goal"
     answers: "which 1-3 gaps next", cached by gap id, shared by all groups
        ▼
 L2  PORTAL STEERING (per ship, every frame, trivial cost)            ← new
     aim at your own slot on the next gap segment, not at one corner point
        ▼
 L3  LOCAL AVOIDANCE (per ship, 10-20 Hz, staggered)                  ← partly exists (ORCA)
     ships: reciprocal; asteroids: non-reciprocal moving obstacles
     omni → ORCA/AVO in velocity space;  car → sampled control rollouts
        ▼
 L4  CHASSIS CONTROLLER (per ship, every physics step)                ← new
     omni: acceleration-limited velocity tracking with braking distance
     car:  speed PID + pure-pursuit steering with grip limits
        ▼
     Pymunk forces / torques
```

The key design decision is L1: **plan over gaps, not over corners**. The rest of this document explains why and what each layer needs.

## 3. L1, the long-range "intuition": a lazy, shared gap graph

### Why not the plain visibility graph?

The lab's `visibility_graph` is exact and already lazy, so it is the right **baseline**. But for this game it has four problems:

1. **It hugs corners.** A shortest path touches asteroid corners. That is the worst line for a crowd (100 ships queue on one point) and for inertial ships (they have to brake hard to make the turn).
2. **Its nodes move.** Every corner of a drifting asteroid moves every frame, so every edge's line-of-sight test goes stale. Caching it across frames is unsafe.
3. **Its cost is in line-of-sight tests,** which grow roughly with corners² near the search.
4. **It says nothing about width.** It cannot tell a ship-wide crack from a wide channel, so it cannot route a 40-ship group differently from a scout.

### Gaps instead of corners

Take one point per asteroid (its centre) and triangulate them (Delaunay). Each triangle edge between asteroids A and B is a **gap**: the segment between the closest points of A's and B's hulls. Its **width** is that segment's length. Map borders and the fog frontier add a few extra nodes.

- A route is a **sequence of gaps** to pass through. This is the same idea as triangulation-based pathfinding (TA\*/TRA\*, Demyen & Buro 2006) and navigation-mesh search (Polyanya, Cui et al. 2017), applied to a cloud of convex rocks instead of a walled level.
- The graph is planar: about **3 gaps per asteroid**, not corners². A few hundred asteroids triangulate in about a millisecond (`scipy.spatial.Delaunay`).
- **A gap's identity is the pair (A id, B id)**, and that pair survives motion. Two drifting rocks keep the "same" gap for seconds even while it slides across the map. This is what makes caching work with moving obstacles.
- A gap knows its **width** and, because both rocks have known velocities, its **width over time**. A gap narrower than a ship is simply not an edge; a gap narrower than "group size × ship diameter / lanes" costs extra (congestion).
- When a shortest line is wanted (a single scout), the **funnel algorithm** turns the gap sequence into the exact taut path. So corner paths remain available; they are just not the default.

Caveat: centre-based Delaunay can join two large rocks through a third. Each gap is checked lazily (does the closest-point segment hit another rock?) only when the search actually expands it. If big elongated rocks turn out to be common, switch to a constrained triangulation of hull vertices; that is a drop-in change behind the same interface.

### Lazy and partial: a search horizon

The search is a bounded A\* from the group's centroid:

- **Horizon**: expand only gaps inside the region the fleet has seen (plus a margin, about 1.5× vision range). The cost of leaving the horizon at gap *g* is `dist(g, goal)` with the **freespace assumption**: unknown space is open. This is the standard real-time heuristic search pattern (LRTA\*, TBA\*, Björnsson et al. 2009): commit to the best frontier, move, search again.
- **Time budget**: stop after N expansions and take the best frontier (anytime). A new click gets the first gap within the same frame.
- **Output**: the next 1-3 gaps, then "head at the goal". Nothing further is stored for this group.

### Time-aware, but only roughly

Asteroids move linearly, so each gap can be evaluated **at the group's estimated arrival time** (`t = path length so far / cruise speed`): predict both rocks forward, recompute the width. A gap that will be closed when the group gets there is dropped; one that is opening can be preferred. This is a cheap, one-shot version of safe-interval planning (SIPP; AA-SIPP for any-angle). Remembered rocks that are out of sight are coasted forward with their last velocity and **inflated with age** (uncertainty grows), so the planner prefers gaps it saw recently.

### Sharing and reuse

| What | Shared by | Invalidated when |
|---|---|---|
| Triangulation + gap widths | Every group | Rebuild on belief change or every ~0.5 s; gap ids survive rebuilds |
| Lazy "is this gap really clear" checks | Every group | A rock involved changes its record |
| **Next-gap table toward goal G**: `next[gap] = best next gap` | Every group whose goal falls in the same goal cell | Any gap on the stored route changes width class or closes |
| One route per **group cluster** (not per ship) | All ships in that cluster | Cluster splits, or a gap on the route closes |

The next-gap table is a tiny goal-rooted field (like the flow-field tiles in [03-rts-cache.md](03-rts-cache.md), but over gaps instead of grid cells). A second group that enters a gap already in the table reads its answer with no search. Goals are quantised into cells a few ship lengths wide so that "click near the same place" shares too.

### When to replan

Round-robin, one or two groups per frame, so a group is replanned every 1-3 s. Plus triggers: a new order, a rock on the route seen with a different velocity, a route gap predicted to close, or the group drifting more than one gap off its route. Typical cost estimate: one bounded A\* over 50-300 gaps, well under a millisecond in compiled code; a few ms in Python. That is per group, not per ship.

## 4. L2: portal steering

Ships do not chase a waypoint. Each ship aims at **its own point on the next gap segment**, chosen by its lateral slot in the group (spread across the usable width, minus clearance). When it crosses that gap, it moves on to the next one. Beyond the last planned gap it aims at the goal.

This is the "indicative route" idea from crowd simulation (Karamouzas, Geraerts & Overmars 2009) and corridor maps: the plan gives a corridor, the crowd uses its whole width. It fixes the "everyone queues on the corner" problem for free and gives inertial ships a gentle line.

For the omni chassis the aim point should be **led**: aim where the gap will be when you arrive, and start braking/turning early enough (braking distance `v²/2a`).

## 5. L3: local avoidance, per chassis

The output of L1+L2 is a **preferred velocity**. L3 changes it as little as possible so that nothing is hit in the next 1-2 s.

Common rules for both chassis:

- **Other ships are reciprocal** (each takes half the avoidance; ORCA).
- **Asteroids are not.** They do not dodge, so a ship takes the whole avoidance against a rock's **velocity obstacle** (Fiorini & Shiller 1998). Rocks are convex and their velocity is known, so the VO is exact. The current lab ORCA does not avoid asteroids at all (Pymunk contacts do the work); that is the main gap here.
- Use a time horizon at least as long as the time it takes to stop, `tau ≥ v_max / a_max`. ORCA assumes instant velocity changes; with real inertia a short horizon causes late, useless reactions.

### Omni (double integrator)

- **Default**: ORCA (ships) + VO half-planes (rocks) → a safe velocity → L4 tracks it with limited acceleration.
- **Comparison**: **AVO**, acceleration-velocity obstacles (van den Berg et al. 2011), which builds the acceleration limit into the constraint itself. It is designed exactly for this chassis and is the expected winner when thrust is weak relative to speed.
- **Comparison**: a **control-barrier-function safety filter** (Wang, Ames & Egerstedt 2017): a tiny QP that minimally edits the commanded acceleration so a distance-based barrier stays safe. Very clean for double integrators; good as a last-line guard.

### Car (nonholonomic)

Velocity-space methods assume you can point your velocity anywhere next step; a car cannot. Options:

- **Default: sampled control rollouts** (Dynamic Window Approach, Fox, Burgard & Thrun 1997). Sample ~15-30 (steer, throttle) pairs, forward-simulate the **actual car model** for 1-2 s, score each by progress toward the portal point, clearance from predicted rocks and neighbours (constant-velocity prediction), and smoothness. Cost: N ships × K samples × steps; with K=20 and 10 steps, 100 ships is 20k cheap integrations per avoidance tick, fine when staggered.
  - Same evaluator can run on the omni chassis too, which makes a fair comparison.
  - It is also the most visual method: draw the fan of rollouts coloured by score.
  - Games ship this idea as **context steering** (Fray, *Game AI Pro 2* ch. 18): interest/danger maps over a ring of directions, used for AI-driven cars in combat racing.
- **Comparison: NH-ORCA** (Alonso-Mora et al. 2010). Runs ORCA on a holonomic "virtual" agent and inflates the radius by the car's provable tracking error. Reciprocal and cheap, but conservative in tight packs.
- **Reference: GRCA** (Bareiss & van den Berg 2015) generalises reciprocal avoidance to any linear(ised) dynamics, including car-like. Heavier; read for ideas, not a first implementation.

### What the lab measured (step 6)

The lab now has all four as `Avoidance` options (`sim/avoid.py`): `orca_rocks`, `avo`, `nh_orca` and `rollout`, next to plain `orca` (ships only). Rocks come from the fleet's belief and the map edges count as walls. Each ship re-runs its avoidance every third frame (10 Hz), staggered. The CBF filter is not built yet.

First single runs: 40 ships, 4 groups, `gap_graph`, fog with cone vision, seeds 2 and 3. "Rock" is ship-seconds touching a rock, and "done" is how many ships arrived within 90 s.

| avoidance | omni: time, rock | car: time, rock |
|---|---|---|
| `orca` (ships only) | 29 s / 30 s, rock 35 / 50 | 65 s / 50 s, rock 224 / 200 |
| `orca_rocks` | 19 and 32 of 40 done, rock 39 / 98 | 68 s / 33 of 40, rock 179 / 269 |
| `avo` | 33 s / 81 s, rock 4 / 69 | not meant for cars |
| `nh_orca` | 31 s / 32 of 40, rock 0.2 / 13 | 15 and 32 of 40, rock 313 / 274 |
| `rollout` | **27 s / 47 s, rock 1 / 3** | **67 s** / 26 of 40, **rock 45 / 57** |

What it says so far:

- **Rollouts are the best all-rounder.** Omni ships touch rocks 15-35x less than with ship-only ORCA at a similar arrival time. Cars touch rocks about 4x less. It is the only mode that knows the car's real turning circle. Cost: about 1 ms per ship per update in Python (15 ms per frame for 40 ships at 10 Hz), against about 0.7 ms for `orca_rocks`.
- **The LP modes keep ships off rocks but stall crowds.** A hard rock line plus a crowd of ship lines often leaves no room near a goal tucked between rocks, so ships wait outside instead of being shoved in by the physics as with plain ORCA. Unfinished runs are mostly ships idling 1-3 units from a crowded goal.
- **AVO beats a plain VO for omni ships**, as the paper predicts: fewer rock touches than `orca_rocks`, because it starts turning earlier.
- **NH-ORCA's fan is too narrow for these cars** (turning radius about 1.2) between rocks: cars stop facing a rock and have to back out.
- These are single runs and the swings between seeds are large. Step 7 repeats them over many seeds with proper metrics before anything is concluded.

## 6. L4: chassis controllers

Today the lab **sets body velocity directly** (`Simulation._move_agents`). Both chassis must instead apply forces, so that inertia and handling are real:

- **Omni**: `a = clamp(K·(v_safe − v), a_max)`, plus speed limit. Optional "arrive" behaviour (Reynolds) that starts braking at `v²/2a_max` from the target.
- **Car**: forward force from a speed PID; steering from **pure pursuit** on the portal aim point (or Stanley); steering-angle and steering-rate limits; lateral grip so it skids if it turns too fast. Reverse allowed or not as a parameter.

Each chassis exposes the same interface (`step(desired, dt) → force, torque`) plus a `predict(controls, horizon)` used by L3 rollouts.

## 7. Vision and memory

Already in the lab: shared `BeliefMap` with `ObstacleRecord(position, velocity, last_seen_time)`, coasting ghosts, cone and circle vision.

Missing:

- **Vision clipped by asteroids** (a visibility polygon per ship, cast against the rocks inside its cone). Rocks behind rocks stay unknown.
- **Uncertainty growth**: inflate a ghost by `σ·age` for planning, so old memories are trusted less.
- **Discrepancy-only writes**, already the model in [04-fog-of-war.md](04-fog-of-war.md), so belief generation only bumps when something changes and L1 caches survive.

## 8. Which existing lab pieces fit

| Piece | Fit | Role |
|---|---|---|
| `visibility_graph` | Good baseline | Full-information shortest-path reference; add a horizon-limited mode for a fair fight with the gap graph |
| `BeliefMap` + ghosts + `vision/shapes.py` | Fits | L0 memory; needs LOS clipping and age inflation |
| `sim/orca.py` | Partly fits | Ship-ship layer for omni; add rock VOs and a longer, stop-time-based horizon |
| `swarm/group.py` (`cluster_positions`) | Fits | Turns a selection into route-sharing clusters |
| `swarm/cache.py` (`DirtyTracker`) | Fits | Hit/miss counters for the gap cache |
| Benchmark runner, compare panes, menu | Fits | Unchanged; new scenarios and metrics plug in |
| Theta\*, JPS, A\* family, flow fields, D\* Lite | Contrast only | Grid methods; useful to show why a gap graph is cheaper on sparse rocks, not candidates for the game |
| RRT, RRT\*, BIT\* | Not a fit | Optimise a full path we do not want; cost too high for 1-3 s replans |

## 9. What to build next in the lab (proposed order)

Each item is one PR, with its own debug view.

1. **Chassis models** (omni, car) driven by forces, selectable per scenario. View: velocity, desired velocity, acceleration arrow, braking distance, steering arc.
2. **Asteroid-field scenario**: sparse drifting convex rocks with ranges for count, size and speed; 1-100 ships in 1-6 groups from different starts; an **order-churn script** (re-clicks every few seconds) for benchmarks.
3. **LOS-clipped vision** and ghost age inflation. View: visibility polygons, inflated ghosts with age.
4. **Gap graph planner** (horizon, time-aware widths, shared next-gap table) with portal steering. View: gaps coloured by width and by "closing soon", the chosen gaps, the horizon boundary, cache hits.
5. **Baselines for L1**: horizon-limited visibility graph; straight-at-goal + TangentBug; "no planner, avoidance only".
6. **L3 variants**: ORCA+rock VOs, AVO (omni), sampled rollouts (both chassis), NH-ORCA (car), optional CBF filter. View: the rollout fan or VO half-planes for the selected ship.
7. **Metrics**: ship-ship and ship-rock collisions per ship-minute, time to goal, stuck time, planner ms per frame (mean and p95), avoidance ms, replans per second, gap-cache hit rate, how many ships were replanned per frame.

The headline experiment: **{gap graph, horizon vis-graph, straight+bug} × {ORCA/AVO, rollouts} × {omni, car}** on randomised asteroid fields with fog and order churn, 100 ships. The where-it-wins heatmap then answers "what to ship in the game" directly.

All seven steps are built. The headline experiment is `uv run python -m swarmpathfinding.bench.ship_swarm`, and its first results are in [08-ship-swarm-results.md](08-ship-swarm-results.md).

## 10. Open questions for the game

- Ratio of asteroid speed to ship speed (decides how much time-aware gap evaluation matters).
- Car: can it reverse? Is there drift/grip loss, or only a turning radius?
- Ship-ship contact: acceptable bumping (soft) or must be avoided (hard)?
- Ship sizes: one size, or mixed (gap width checks then depend on the ship class)?

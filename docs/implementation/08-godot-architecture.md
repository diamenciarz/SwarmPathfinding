# 8. Building it in Godot (C# with C++ hot paths)

A suggested layout for the rewrite. The algorithms are engine-independent; this file maps them onto Godot 4 (.NET) with a GDExtension C++ library for the inner loops.

## 8.1 What runs where

| Layer | Language | Why |
|---|---|---|
| Game objects, orders, selection, UI, debug drawing | C# (Godot nodes) | Glue, little CPU |
| Belief (records, generation), planning queue and budget, route checks, route sharing on orders | C# | Bookkeeping, per-ship state |
| Vision (sampled sighting check) | C++ | Batch arithmetic over all ships and rock edges every 0.1 s |
| Plan grid + weighted A* + fleet routes | C++ (or C#) | Tight loops over flat arrays |
| Gap graph, if you build it (shapes, Delaunay, local updates, gap measuring, search, highways, traffic) | C++ | Geometry-heavy; this is where Python spent its time |
| Funnel + portal slots | C# or C++ | Cheap (0.1 ms for 20 portals in Python) |
| Rollout avoidance | C++ | ~20 candidates x 15 steps x nearby rocks and ships, for every ship, 10 times a second |
| Chassis control + physics | C# + Godot physics (or a custom integrator) | Must match the rollout model exactly |

Keep the C++ side free of Godot types in its core (plain structs and `std::vector`), with a thin GDExtension wrapper. Then it can be unit-tested outside the engine against the Python lab's outputs.

## 8.2 Nodes

```
World (Node2D)
├── Rocks (Node2D)                  AnimatableBody2D per rock, convex CollisionPolygon2D per piece; drift velocity
├── Ships (Node2D)                  RigidBody2D (or PhysicsServer2D bodies) per ship, circle r = 0.35
├── TeamBrain (Node)  one per team  owns Belief, Planner, jams, queues; ticks in _PhysicsProcess
│     ├── Vision                    every 0.1 s: sightings -> Belief.Observe / Forget
│     ├── RouteChecker              staggered, every 1.0 s per ship
│     ├── JamWatch                  every 0.25 s: jams (5.7) and getting-nowhere clocks (5.10) -> Belief
│     ├── PlanQueue                 FIFO + 8 ms budget per frame + group-order route sharing
│     └── Steering                  per ship per frame: route -> wish -> slow near rocks -> rollouts (10 Hz, staggered)
└── DebugDraw (Node2D)              optional overlays (8.5)
```

Per physics frame (30 Hz in the lab), in this order: move (chassis forces from last frame's chosen velocities) -> physics step -> vision (if due) -> jam checks (if due) -> route checks -> planning within budget -> steering and avoidance for the next frame. See file 5, section 5.2.

## 8.3 Threading

- Vision, planning and rollouts read the belief and write only per-ship outputs. Run them on worker threads (`WorkerThreadPool` or .NET tasks) after the physics step, with the belief frozen for the duration; apply belief writes (sightings) on the main thread before planning.
- The gap graph and fleet routes are shared, mutable caches (highways, bookings). Either plan ships one after another on one worker, or give each worker its own queue of goals (fleet routes and highways are per goal).

## 8.4 Geometry you need

| Need | Godot 4 built-in | Or |
|---|---|---|
| Polygon offset (grow rocks by the ship radius) | `Geometry2D.OffsetPolygon` | Clipper2 |
| Convex hull | `Geometry2D.ConvexHull` | monotone chain |
| Convex decomposition of concave rocks | `Geometry2D.DecomposePolygonInConvex` | Hertel-Mehlhorn (lab: `core/convex.py`) |
| Delaunay of points | `Geometry2D.TriangulateDelaunay` | own Bowyer-Watson (needed anyway for local updates) |
| Pocket triangulation (constrained) | `Geometry2D.TriangulatePolygon` (ear clipping) + edge flips | CDT library |
| Segment minus convex polygons, polygon distance | `Geometry2D.ClipPolylineWithPolygon`, `IntersectPolylineWithPolygon` | own convex-polygon routines (half-planes) |
| Spatial queries | none suitable for per-frame use | uniform bucket grid over the map (rocks are few and similar in size) |

Check each built-in against the lab on a few maps before relying on it (orientation conventions and degenerate cases differ between libraries).

## 8.5 Debug views worth porting

The lab's views were what made the tuning possible. In order of usefulness:
1. Gap graph: gaps coloured by width (red closed), chosen portals, highways (magenta), gaps the last search looked at, traffic (orange where ships queue).
2. Planner switch: the line the choice was made on (orange: dense, A*; teal: gap graph), and which planner made the focus ship's route.
3. Rollout fan for the focus ship, coloured by cost, chosen path highlighted.
4. A*: closed cells, fleet routes, where the search stopped (joined route / goal in view).
5. Vision cones and remembered ghosts (with their age growth).

## 8.6 Order of work for the rewrite

Steps 1-6 are the complete recommended stack. Each step can be tested before the next (file 9).

1. Belief + vision + rocks (file 1, without 1.6); test against the lab's sighting tests.
2. Chassis + physics (file 7), omni first, then car; test the rollout model against the step model. Physics walls go outside the map edge.
3. Plan grid + weighted A* + fleet routes (file 3), waypoint steering (6.2-6.3), slow near rocks and rollouts (6.4-6.6). Ships now fly.
4. Orders (5.1-5.6): planning queue and budget, route sharing on group orders, route checks, arrival and queue rules.
5. **Never stuck** (5.7 and 5.10): jams, longer closing of passes that jam again, creeping, the circling clock. Do not skip this: without it, ships do get stuck. Test with the crowded belt, 4 groups.
6. Tunnels under fog (1.6, 5.8), if the game has asteroids with bays or tunnels.
7. Port the verification scenarios (file 9) and compare numbers.
8. Optional, later: gap graph (file 4) with portal steering (6.1), highways, traffic, local updates, pockets, and the no-progress rule (5.9); then the planner switch (file 2).

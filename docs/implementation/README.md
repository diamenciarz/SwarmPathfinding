# Implementation spec: ship-swarm navigation for an RTS

This folder is the hand-over to the game project. It describes, completely and in engine-independent terms, the navigation stack this lab settled on for armies of spaceships among asteroids, with every setting, so it can be rebuilt in Godot (C# with C++ hot paths). Read it in order. The Python lab in this repository is the reference implementation: every section names the files to read when a detail is unclear, and the lab's tests (file 9) pin the behaviour down.

## The problem it solves

- About 100 ships per team, in groups the player selects and sends, often 50 at once from one spot to one point.
- Asteroids: convex polygons mostly, some concave (U, S, caves, tunnelled giants). Each is still or drifts on a straight line at constant speed. Sparse fields, dense belts, and caves.
- Fog of war: vision cones blocked by rocks, one shared memory per team of where each rock was and how fast it moved.
- Two ship chassis driven by forces: **omni** (thrust in any direction, keeps drifting) and **car** (heading, steering, grip, can reverse).
- Long-range plans are a cheap intuition, replanned rarely and staggered; local avoidance does most of the work.

## The answer in one picture

```
 fleet memory (belief): rock records + generation              file 1
        │  vision every 0.1 s: sampled sight lines, rocks block
        ▼
 PLANNER SWITCH ("hybrid") per plan: count known rocks near    file 2
 the line to the goal (and near the gap route found);
 more than 8 per 100 square units anywhere?
        │ yes                                │ no
        ▼                                    ▼
 WEIGHTED A* on a 0.5 grid               GAP GRAPH over the gaps
 + fleet routes per goal                 between rocks + highways
 + straight-line stops                   per goal + traffic bookings
 + shut-in goal check        file 3      + pockets for caves      file 4
        └──────────────┬─────────────────────┘
                       ▼
 ORDERS AND REPLANNING: queue + 8 ms budget, route sharing       file 5
 on a fresh group order, staggered route checks, stuck rule
                       ▼
 STEERING: portal slots (gap routes) or waypoints (A*),          file 6
 approach and corner speeds, slow near rocks,
 ROLLOUT AVOIDANCE (10 Hz, staggered)
                       ▼
 CHASSIS: omni / car force models (same model as the rollouts)   file 7
                       ▼
 physics
```

## Files

1. [01-world-and-memory.md](01-world-and-memory.md): units, rocks, the shared belief, what counts as a map change, vision, and how tunnels are discovered through fog.
2. [02-planner-switch.md](02-planner-switch.md): when A* and when the gap graph; the final comparison numbers.
3. [03-weighted-astar.md](03-weighted-astar.md): plan grid, search with early stops, fleet routes and their repair, shut-in check.
4. [04-gap-graph.md](04-gap-graph.md): gaps, lazy measuring, the search, highways, traffic, local updates, concave rocks.
5. [05-orders-and-replanning.md](05-orders-and-replanning.md): planning queue and budget, group-order route sharing, route checks, stuck and arrival rules, jams (stuck passes marked blocked for 5 s so ships plan round them), searching for goals in unseen tunnels.
6. [06-steering-and-avoidance.md](06-steering-and-avoidance.md): portal steering and the funnel, wished velocity, slowing near rocks, rollout avoidance.
7. [07-chassis.md](07-chassis.md): omni and car models, parameters.
8. [08-godot-architecture.md](08-godot-architecture.md): what goes in C# and what in C++, nodes, threading, Godot geometry calls, build order.
9. [09-verification.md](09-verification.md): the tests and scenario numbers the port should reproduce.
10. [10-settings.md](10-settings.md): every setting in one table.

## Background (optional reading)

- [../07-ship-swarm-architecture.md](../07-ship-swarm-architecture.md): the original design reasoning (why gaps, not corners; why rollouts). Parts of it were superseded during the build: the "next-gap table" became per-goal highways, and the search runs forward from each ship.
- [../08-ship-swarm-results.md](../08-ship-swarm-results.md): every experiment and decision, in order, with what was tried and dropped.
- [../09-concave-rocks.md](../09-concave-rocks.md): concave rocks, pockets and mouths; the fog model for tunnels.
- [../glossary.md](../glossary.md): short names.

## What was decided, in one paragraph

Both planners stay. Weighted A* is cheaper inside dense, drifting rock fields and has steadier worst frames; the gap graph is cheaper in sparse space and caves, routes 6-20% shorter round concave rocks, and spreads crowds over gaps by width. A per-plan switch by local rock density takes the better side of each. Both share routes between ships heading to the same goal (fleet routes, highways), plan only near the ship and go straight through open or unseen space, and replan only when a new rock cuts the route. A 50-ship order shares one search among ships standing together. Rollout avoidance with slowing near rocks keeps ships off rocks for both chassis. Slightly longer paths are acceptable; planning cost matters more (Stan, 2026-12-20).

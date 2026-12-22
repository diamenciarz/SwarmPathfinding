# Implementation spec: ship-swarm navigation for an RTS

This folder is the hand-over to the game project. It describes, completely and in engine-independent terms, the navigation stack this lab settled on for armies of spaceships among asteroids, with every setting, so it can be rebuilt in Godot (C# with C++ hot paths). Read it in order. The Python lab in this repository is the reference implementation: every section names the files to read when a detail is unclear, and the lab's tests (file 9) pin the behaviour down.

## The problem it solves

- About 100 ships per team, in groups the player selects and sends, often 50 at once from one spot to one point.
- Asteroids: convex polygons mostly, some concave (U, S, caves, tunnelled giants). Each is still or drifts on a straight line at constant speed. Sparse fields, dense belts, and caves.
- Fog of war: vision cones blocked by rocks, one shared memory per team of where each rock was and how fast it moved.
- Two ship chassis driven by forces: **omni** (thrust in any direction, keeps drifting) and **car** (heading, steering, grip, can reverse).
- Long-range plans are a cheap intuition, replanned rarely and staggered; local avoidance does most of the work.

## What to build

**One planner is enough: weighted A\* (file 3), plus the rules that keep ships from getting stuck (file 5).** In the final tests it got as many ships home as the other two planners, with the cheapest planning, for both chassis, and it is the simplest to build. The gap graph (file 4) and the switch between the two (file 2) are optional: they can give shorter trips round big concave rocks (up to about 20%) and slightly cheaper planning in some sparse fields. Leave them out of the first version.

```
 fleet memory (belief): rock records + generation              file 1
        │  vision every 0.1 s: sampled sight lines, rocks block
        ▼
 PLANNER: WEIGHTED A* on a 0.5 grid                            file 3
   straight line first, fleet routes per goal, shut-in check
   (optional: GAP GRAPH in open space and caves, file 4,
    chosen per plan by the rock-density SWITCH, file 2)
        ▼
 ORDERS AND REPLANNING                                         file 5
   queue + 8 ms budget, route sharing on a fresh group order,
   staggered route checks, arrival rules, search for goals in
   unseen tunnels
   NEVER STUCK: jams (5.7), getting-nowhere clocks (5.10)
        ▼
 STEERING                                                      file 6
   waypoints (A*) or portal slots (gap routes), approach and
   corner speeds, slow near rocks,
   ROLLOUT AVOIDANCE (10 Hz, staggered)
        ▼
 CHASSIS: omni / car force models (same model as the rollouts) file 7
        ▼
 physics
```

**Priorities, in Stan's order:** a ship must never stay stuck; then low planning cost; path length comes last. A detour or some extra planning is always fine if it frees a ship.

## Files

1. [01-world-and-memory.md](01-world-and-memory.md): units, rocks, the shared belief, what counts as a map change, vision, and how tunnels are discovered through fog.
2. [02-planner-switch.md](02-planner-switch.md): when A* and when the gap graph; how the planners compare. Optional, except 2.4 (why A* alone is enough).
3. [03-weighted-astar.md](03-weighted-astar.md): plan grid, search with early stops, fleet routes and their repair, shut-in check.
4. [04-gap-graph.md](04-gap-graph.md): gaps, lazy measuring, the search, highways, traffic, local updates, concave rocks. Optional.
5. [05-orders-and-replanning.md](05-orders-and-replanning.md): planning queue and budget, group-order route sharing, route checks, arrival rules, jams (5.7), searching for goals in unseen tunnels (5.8), gap routes without progress (5.9), ships that get nowhere (5.10).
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

Weighted A* plans every route by default. It shares routes between ships heading to the same goal, plans only until it meets a shared route or sees the goal, goes straight through open or unseen space, and replans only when a new rock cuts the route. A 50-ship order shares one search among ships standing together. Rollout avoidance with slowing near rocks keeps ships off rocks for both chassis. A pass where ships are stuck is marked blocked for a few seconds (longer each time it jams again), and a ship that gets nowhere creeps, then marks a jam. With these rules no ship stayed stuck in the final tests (file 9). Slightly longer paths are acceptable; planning cost matters more, and never being stuck matters most (Stan, 2026-12-20 and 2026-12-21).

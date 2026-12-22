# Concave rocks, caves and tunnels

**Question (Stan, 2026-12-12):** most rocks are convex, but some look like a big U or S, and huge asteroids can have tunnels in them. The goal may be inside. How can ships reach any place cheaply? Should we adapt the gap graph, weighted A*, or combine them?

**Short answer:** keep the gap graph for the open field, and let it see each concave rock as its **convex hull**. The space between the hull and the rock is split into **pockets**. Each pocket gets a tiny triangle mesh, built once per rock shape. Each place where a pocket opens onto the hull is a **mouth**, and a mouth is just one more gap. Goal fields, traffic queues and portal steering then flow through mouths and pocket triangles as they do through gaps today. Weighted A* stays as the correct-but-costly reference.

The simulation underneath has to learn about concave rocks first. Today physics, avoidance and vision all treat every rock as its convex hull, so no ship can get into a U at all, whatever the planner does.

![today vs proposal](img/cave-today-vs-proposal.png)

*Left: today's gap graph routes straight through a cave asteroid. Middle: weighted A* (w=2) finds the right way but expands 14k cells. Right: the proposal. The gap graph flies to the mouth of the hull (cyan), then the pocket mesh (purple, 22 triangles) leads down the tunnel.*

## What happens today (measured on 2026-12-12)

The script used five hand-made cases on the 96x64 map, plus a convex control case. "clear" means the returned route stays out of the rocks.

| case | gap_graph | weighted A* w=1 | w=2 | w=3 |
|---|---|---|---|---|
| U, goal inside, start behind | ok, 10 ms | 5,020 exp, 17 ms | 1,801 exp, 7 ms | 651 exp, 3 ms |
| S, goal in lower bay | **route cuts through rock** | 2,872 exp, 10 ms | 1,652 exp, 8 ms | 1,882 exp, 11 ms |
| cave, end of dead-end tunnel | **route cuts through rock** | 17,171 exp, 50 ms | 14,239 exp, 43 ms | 11,640 exp, 39 ms |
| huge rock cut by a zig-zag tunnel | **route cuts through rock** | 3,281 exp, 12 ms | 490 exp, 2 ms | 461 exp, 2 ms |
| convex rocks only (control) | ok, 6 ms | 1,916 exp, 7 ms | 842 exp, 4 ms | 676 exp, 3 ms |

With 8 ships ordered into the pocket of the existing `utrap` map, **0 of 8 arrived** for both gap_graph and A*, with and without rollout avoidance. The reason is not the planners. The rock is convex in every layer under them:

- **Physics:** `pymunk.Poly` takes the convex hull of the vertices, so the U is a solid block (`physics/bodies.py`).
- **Avoidance:** `sim/avoid.py` hulls every rock before building velocity obstacles and rollouts.
- **Vision:** shadows are cast from each rock's convex hull (`sim/visibility.py`), so ships can never see into a bay or down a tunnel.
- **Gap graph:** it places one Delaunay site per rock, at the centroid. For a U, an S or a cave, the triangles no longer match free space. The centroid can even sit in the cavity, so "gaps" cut through the rock.

Weighted A* is always right, because it plans on a raster of the real outlines. A goal inside a cave is its worst case, though. The heuristic pulls the search into the wall behind the goal, and it floods everything in front of it. That flood is the heuristic depression. Raising w barely helps (cave: 17k to 12k expansions). With 100 ships and staggered replans, 40-50 ms per plan is too much.

## Options considered

| option | idea | verdict |
|---|---|---|
| A. Weighted A* everywhere | the grid handles any shape | correct, but 40-50 ms per plan in caves, no shared highways, no traffic model. Keep as the reference |
| B. Convex pieces as gap-graph sites | split each concave rock into convex parts and give each part a site | rejected: long thin wall pieces make triangles that do not match free space, lots of fake closed gaps, and a cavity is still not one region |
| C. Full navigation mesh | constrained Delaunay triangulation (CDT) of all free space, gaps = free triangle edges (Demyen & Buro TA*, Polyanya) | exact for any shape, but measured 7-34 ms per rebuild and 1,100-1,400 triangles on our field. It is rebuilt every 0.5 s while rocks drift, and it loses the stable rock-pair gap ids that traffic, goal fields and incremental rebuilds (PRs 21-29) are built on |
| **D. Hull + pockets (recommended)** | gap graph on convex hulls, a small CDT mesh per pocket, mouths as gaps | exact inside pockets, costs nothing for convex rocks, keeps every gap-graph feature. Measured: pocket mesh **0.5-0.6 ms once per rock shape**, 6-22 triangles, mouth to tunnel end in ~1 ms in pure Python |

D is option C used only where it is needed. Concave rocks are rare and rigid, and they only translate, so their pockets can be meshed once in the rock's own frame and moved for free.

## The recommended design (D)

### 1. A rock is a rigid body made of convex pieces

This is needed whatever planner wins:

- Each concave outline is split into convex pieces once per shape (Hertel-Mehlhorn: triangulate, then merge triangles while the result stays convex). A huge asteroid with through-tunnels is one body made of several polygons.
- Physics gets one `pymunk.Poly` per piece on the same body.
- Avoidance and rollouts treat the pieces as rocks. They already handle many convex rocks.
- Vision casts a shadow per piece, so ships see into bays and down straight tunnel stretches.
- Belief records keep a `body` id, so pieces are remembered and forgotten together.

### 2. The gap graph sees hulls

Each body gets one site and its grown convex hull as its shape. Convex rocks are their own hull, so nothing changes for them. Ids stay stable, and so do the incremental rebuild and the traffic keys.

### 3. Pockets and mouths

- **Pocket** = grown hull minus grown rock pieces. A bay that is narrower than a ship disappears by itself, because the rock is grown by the ship radius.
- **Mouth** = the part of a pocket's edge that lies on the hull. A U pocket has one mouth. An arch or a through-tunnel pocket has two or more.
- Each pocket gets a CDT mesh, built once in the rock frame. Mouth-to-mouth distances inside the pocket are precomputed too.
- Each mouth becomes a gap with key `(body, pocket, mouth)`. It has a width, a lane count, a traffic queue, and the third-rock check. A drifting rock that parks in front of a mouth closes it, exactly as for gaps today.
- A pocket with two mouths gives a **shortcut edge** through the asteroid. That is how tunnels through huge asteroids get used.
- Rocks that drift *into* a hull (a small rock inside a big bay) are cut out of that pocket's mesh. Only that pocket is re-meshed, at the usual 0.5 s rebuild.

### 4. Goal fields through pockets

When the goal is inside a pocket, its field starts in the goal's pocket triangle. Dijkstra runs over the pocket triangles out to the mouths, then carries on over the gaps as today. When a ship starts inside a pocket, it walks the field out of the pocket in the same way. Fields stay any-angle and shared by every ship with that goal.

### 5. Steering inside pockets

Inside a pocket, the triangle edges crossed become portals for the existing `PortalRoute`. Ships get string-pulled slots and track the rock's drift through its velocity. A ship inside a drifting cave is carried along in the rock frame.

### 6. Visual debugging (lab)

- The hull is drawn dashed, the pocket triangles thin, and mouths are coloured by width and queue like gaps.
- The goal field's cost-to-go is shaded inside pockets.
- A toggle draws the convex pieces and their shadows.

## Fog, moving rocks, tunnels: open points

- **Tunnels are discovered under fog (Stan, 2026-12-12).** Spotting an asteroid does not reveal its tunnels: ships have to look into them. The team remembers the last state it saw, even after a tunnel changes out of sight. How it works is described in *Fog model for tunnels* below (built, see *Status*, step 3).
- **One-lane tunnels with two-way traffic** can deadlock. The traffic queue already handles one direction. The tunnel needs a direction lock: ships wait at the mouth while the tunnel is booked the other way.
- **Cars in dead-end tunnels** cannot turn round. They must reverse out (already supported) or the pocket mesh must flag spots too narrow to turn in. Turning-circle-aware waypoints are already on the open list.
- **Rotation:** pockets move rigidly with drift. Spinning asteroids would need the rock-frame mesh to be rotated per query. That is cheap, but not planned, because rocks only move in straight lines.

## Fog model for tunnels

Stan's rule: spotting an asteroid reveals its outside, not its tunnels. Tunnels are found by looking in. The fleet remembers the last state it saw, even if the tunnel has changed since.

**Belief of one body = its hull, minus the free space seen inside it.**

- **First sighting:** the fleet learns the body's outer outline, meaning the hull and the mouths it can see from outside. Everything inside the hull that nobody has looked at counts as **unknown, treated as rock**. Then no route ever goes through an unseen tunnel. This is the safe side, because a wrong guess inside a giant asteroid costs a long dead end.
- **Looking in:** each time a ship's vision reaches inside the hull, the seen free area is added to the body's **seen-free** region. Rock pieces seen are added too. Both are kept in the rock frame, so a drifting body keeps its memory. Vision already clips by per-piece shadows, so a ship looking down a tunnel sees as far as the first bend.
- **Pocket** = seen-free region inside the hull, minus known rock, grown by the ship radius. It is meshed again only when the body's memory changes. That happens rarely: when a ship sees new tunnel, or sees that a tunnel changed. It costs about 0.5 ms per change.
- **Frontiers:** where the seen-free region meets unknown inside the hull, the pocket gets a **frontier edge**. A goal placed in unknown space inside an asteroid is planned to the nearest frontier that leads towards it, with an estimated cost behind it, like a mouth with a guess. The ships then explore as they fly, and the route is fixed once the tunnel is seen. A goal deep in unknown rock with no frontier gets "no known way in", and the lab shows that clearly.
- **Changes out of sight:** if a tunnel collapses or opens while nobody watches, the memory keeps the old state. The fleet plans on it, finds out on arrival, updates the region, and replans. This is the same discrepancy rule as rocks today (only a sighting that differs from memory bumps the map), so seeing an unchanged tunnel costs nothing.
- **Shared memory:** the regions live in the fleet belief like rock records, so one scout's look into a tunnel helps every group.

The lab debug view gets one more layer: unknown parts of a hull hatched, the seen-free area tinted, and frontiers drawn dotted.

## Build order

1. **Concave rocks in the sim:** compound bodies of convex pieces in physics, avoidance and vision. New `caves` map: an asteroid field plus U, S, cave and tunnelled-giant rocks, seed-synced, with goals inside. Fix `utrap` to put the goal in the pocket. Test: ships reach the goal with weighted A*.
2. **Gap graph pockets:** hull sites, pocket meshes, mouths as gaps, goal fields and portal steering through pockets, lab overlays.
3. **Tunnels under fog:** per-body seen-free memory, frontier edges, multi-mouth pockets as shortcut edges, a one-lane direction lock, through-tunnel giants in the generator, and an editor action to change a tunnel (collapse or open it) so the remembered state can be tested.
4. **Benchmark:** a "reach inside" experiment comparing gap_graph+pockets with weighted A*, for both chassis, with drift and fog, plus a docs/10 write-up.

## References

- Demyen & Buro, *Efficient Triangulation-Based Pathfinding* (TA*/TRA*), AAAI 2006: channels through a constrained triangulation, with widths.
- Cui, Harabor & Grastien, *Compromise-free Pathfinding on a Navigation Mesh* (Polyanya), IJCAI 2017: optimal any-angle search over a mesh.
- Hertel & Mehlhorn, *Fast triangulation of simple polygons*, 1983: the convex-piece decomposition (at most 4x the optimal piece count).
- Kallmann, *Navigation Queries from Triangular Meshes* (Local Clearance Triangulations), 2010: clearance-aware mesh paths.
- Botea, Müller & Schaeffer, *Near Optimal Hierarchical Path-Finding* (HPA*), 2004: why a heuristic alone does not fix grid traps.

## Status

**Step 1 done (2026-12-12).** Concave rocks are split into convex pieces (`core/convex.py`, Hertel-Mehlhorn, cached per shape). The pieces are used by physics (one pymunk body with a shape per piece), by rock avoidance and rollouts, and by vision shadows plus the sampled sighting check.

- New `caves` map (and lab preset `--preset caves`): the asteroid field plus a U, an S, a cave with a winding dead-end tunnel, and a giant cut by a zig-zag through-tunnel, with group goals deep inside them. Drifting pebbles whose track would enter a concave rock's hull within 180 s are made still, so the goals stay reachable.
- `utrap` now puts its goal inside the pocket.
- Two sim fixes the caves exposed:
  - In a tunnel, a ship touching a parked ship counts as arrived with up to 4 units of route left, because the queue bends round corners.
  - A ship held still for 1 s while wanting to move may take the cheapest rollout it can still stop from before its hit, so it no longer freezes in a tunnel bend. Ships with a clear way are unaffected.
- Weighted A* + rollout on caves, 4 seeds x 2 densities x 2 chassis, 16 ships each: **256/256 ships arrived**. The same runs on the plain asteroid field are unchanged (omni 64/64, 5 rock hits; cars 64/64).
- The gap graph still routes through concave rocks; that is step 2.

![caves map](img/caves-map-astar.png)

**Step 2 done (2026-12-12).** The gap graph now handles concave rocks.

- Each concave rock is triangulated as its convex hull. The free space between the hull and the rock is meshed once per shape and moved along with drift. Its inner edges are `POCKET` gaps, and its edges on the hull are `MOUTH` gaps, which also belong to the Delaunay triangles just outside.
- Rocks whose shape overlaps a concave rock's hull join it as one cluster with one hull and shared pockets. This covers both halves of a tunnelled giant, and a pebble in a bay.
- Goal fields, traffic queues and portal steering work through pockets unchanged.
- Each pocket and mouth portal carries a point on its far side. A ship then knows when it has really passed a mouth, because round a bay's corner the next gap can lie on the near side of the mouth's line.
- Runs of nearly identical sliver edges, where a rounded corner meets a mouth, are merged into one.
- The lab overlay draws hulls in yellow, pocket triangles in purple and mouths thicker.

| caves map, rollout, 4 seeds x 2 densities, 16 ships per run | omni | car |
|---|---|---|
| gap graph before step 2 | 38/128 | 40/128 |
| gap graph now | 127/128 | 127/128 |
| weighted A* | 128/128 | 128/128 |

- The two misses are a ship at a tight gap between pebbles and a car at a hull corner. Neither is inside a concave rock.
- On the plain asteroid field the gap graph's results are identical to before: omni 64/64, cars 64/64, same rock hits.
- Route queries into the U, S, cave and tunnelled giant are clear of rock, and take 6-15 ms on a fresh graph.

![gap graph on caves](img/caves-map-gapgraph.png)

**Step 3 done (2026-12-21): tunnels are discovered through fog.** The exact rules are in [implementation/01](implementation/01-world-and-memory.md) (1.6, what a look reveals) and [implementation/05](implementation/05-orders-and-replanning.md) (5.8, how ships search). How the built version differs from the design above:

- The seen-free region is kept as a lattice of 1-unit cells fixed to the rock, not as a free-form polygon. Adding up raw vision shapes leaves hair-thin unseen slivers between sight lines, and every one of them would be a wall to the planners.
- Unseen stretches of a rock's outside are frontiers too, so ships fly round an asteroid to look for a mouth when they know of none.
- A ship senses the inside of a rock 2 units all round, not only in its cone.
- It works for both planners: the believed outline is an ordinary rock to them.
- The two halves of the tunnelled giant now share a `body`, so the tunnel between them is hidden as well.

![discovering tunnels](img/tunnel-fog.png)

*Caves map, seed 2, 6 s in. Hatched: inside parts nobody has seen, which count as rock. Yellow dots: proven openings into the unknown. Yellow lines: searching ships and the spot they are flying to look at.*

In the lab: `--preset caves`, checkbox *Tunnels unseen until looked into*; *Show search* adds the dots and lines. To try a tunnel that changes out of sight, place a rock in it while nobody looks.

Measured with 40 omni ships, rollout avoidance, 1 and 4 groups, still and drifting rocks, 120 s. "Known whole" is the old rule (`tunnel_fog=False`): spotting a rock reveals all of it. Planning is ms per frame.

| map, planner (runs) | known whole: home | planning | trip | discovered: home | planning | trip |
|---|---|---|---|---|---|---|
| caves, weighted A* (16) | 637/640 | 0.13 | 26.6 s | **640/640** | 0.65 | 26.6 s |
| caves, gap graph (12) | 479/480 | 0.21 | 25.5 s | **480/480** | 0.74 | 27.4 s |
| caves, hybrid (12) | 479/480 | 0.21 | 25.5 s | **480/480** | 0.77 | 27.4 s |
| belt with lane, weighted A* (16) | 638/640 | 0.30 | 24.0 s | 629/640 | 0.35 | 25.1 s |
| belt with lane, gap graph (11 / 12) | 438/440 | 0.50 | 24.6 s | 475/480 | 0.72 | 26.3 s |
| belt with lane, hybrid (11) | 439/440 | 0.42 | 23.9 s | 439/440 | 0.57 | 25.0 s |

- The ships still missing on the belt with a lane under weighted A* (the runs with losses were replayed) are not searching for anything: they have a full route and wobble in one-lane gaps of the dense belt. Looking for bays leads more ships through it.
- A look round takes 11-13 ms instead of 6 ms (40 ships, Python, every 0.1 s) while there are unseen insides nearby.
- Fixed on the way: gap-graph ships that mill about at a big rock's corner now switch to weighted A* for a while ([implementation/05](implementation/05-orders-and-replanning.md), 5.9). On the plain belt that took arrivals from 312 to 319 of 320 for 14% more planning; on the asteroid field, where every ship got home before, it costs 45% more planning (0.23 to 0.33 s per run).

Still open: a direction lock for one-lane tunnels.

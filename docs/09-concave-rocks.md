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

- **What does the fleet know about a huge asteroid's inside?** Today a sighting stores the whole outline. That is fine for U and S rocks. For tunnel networks, the game must decide whether seeing the outside reveals the tunnels. If it does not, unknown interior counts as rock until seen, and pockets grow as ships look in. **Question for Stan.**
- **One-lane tunnels with two-way traffic** can deadlock. The traffic queue already handles one direction. The tunnel needs a direction lock: ships wait at the mouth while the tunnel is booked the other way.
- **Cars in dead-end tunnels** cannot turn round. They must reverse out (already supported) or the pocket mesh must flag spots too narrow to turn in. Turning-circle-aware waypoints are already on the open list.
- **Rotation:** pockets move rigidly with drift. Spinning asteroids would need the rock-frame mesh to be rotated per query. That is cheap, but not planned, because rocks only move in straight lines.

## Build order (proposed)

1. **Concave rocks in the sim:** compound bodies of convex pieces in physics, avoidance and vision. New `caves` map: an asteroid field plus U, S, cave and tunnelled-giant rocks, seed-synced, with goals inside. Fix `utrap` to put the goal in the pocket. Test: ships reach the goal with weighted A*.
2. **Gap graph pockets:** hull sites, pocket meshes, mouths as gaps, goal fields and portal steering through pockets, lab overlays.
3. **Tunnels:** multi-mouth pockets, shortcut edges, a one-lane direction lock, through-tunnel giants in the generator.
4. **Benchmark:** a "reach inside" experiment comparing gap_graph+pockets with weighted A*, for both chassis, with drift and fog, plus a docs/10 write-up.

## References

- Demyen & Buro, *Efficient Triangulation-Based Pathfinding* (TA*/TRA*), AAAI 2006: channels through a constrained triangulation, with widths.
- Cui, Harabor & Grastien, *Compromise-free Pathfinding on a Navigation Mesh* (Polyanya), IJCAI 2017: optimal any-angle search over a mesh.
- Hertel & Mehlhorn, *Fast triangulation of simple polygons*, 1983: the convex-piece decomposition (at most 4x the optimal piece count).
- Kallmann, *Navigation Queries from Triangular Meshes* (Local Clearance Triangulations), 2010: clearance-aware mesh paths.
- Botea, Müller & Schaeffer, *Near Optimal Hierarchical Path-Finding* (HPA*), 2004: why a heuristic alone does not fix grid traps.

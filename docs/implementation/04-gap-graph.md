# 4. The gap graph

**Optional** (see file 2, 2.4). The planner for sparse space and caves. A route is a list of **gaps** between rocks to pass through, not a list of corners. It is cheap in open fields (few rocks, so few gaps), gives exact widths for crowd traffic, and leads into bays and down tunnels of concave rocks.

Python reference: `planners/gap_graph.py` (all of it), `sim/portal.py` (`_threads`).

## 4.1 Constants

| Name | Value | Meaning |
|---|---|---|
| `MARGIN` | 0.03 | Rocks are grown by ship radius + this. Any gap with free width > 0 is open. |
| `COMFORT` | 0.24 | Free width below which a gap costs extra (it is tight). |
| `SQUEEZE` | 4.0 | Extra cost (units of distance) of a gap with zero free width, falling linearly to 0 at `COMFORT`. |
| `BORDER_STEP` | 8.0 | Spacing of the border posts along the map edge. |
| `REBUILD_S` | 1.0 | While any known rock drifts, rebuild the graph at least this often (0.5 cost 4-13% more planning for the same arrivals). |
| `CRUISE` | 6.0 | Ship speed used to predict when a ship reaches a gap (traffic). |
| `LANE` | 1.2 | Extra free width each further ship side by side needs. |
| `HEADWAY` | `LANE / CRUISE` = 0.2 s | Time one ship holds one lane of a gap. |
| `TRAFFIC_WINDOW` | 4.0 s | Bookings older than this, relative to a ship's own time, are ignored. |
| `CROWD_EXP` | 48 | Gaps a search may expand while dodging queues before it stops dodging. |
| `JOIN_SLACK` | 0.1 | A ship joins a highway as soon as joining is within 10% of a lower bound on any route. |
| `LOCAL_MAX` | 12 | More rocks found or forgotten at once than this: rebuild instead of a local update. |
| `POCKET_MIN_AREA` | 0.05 | Bays smaller than this (in grown space) are ignored. |
| `SLIVER` | 0.8 | Merge runs of nearly identical pocket edges (4.10). |
| traffic | on | Fleet traffic bookings (4.8). Worth it: 1.3x planning, more ships home in crowded belts. |

## 4.2 Rock shapes at time `now`

For every remembered rock with 3+ vertices:

1. Take the record's outline at its last-seen time, grow it by `radius + MARGIN` (polygon offset, round joins, a coarse arc of ~2 segments per quarter is enough).
2. **Convex rock**: that grown outline is its shape. **Concave rock**: its shape is the grown outline's **convex hull**, and the free space between the hull and the grown rock is cut into **pockets**; each pocket polygon with area >= `POCKET_MIN_AREA` gets a **constrained Delaunay triangulation**. Done once per rock shape and cached.
3. Translate by the drift `velocity * (now - last_seen_time)` (pockets too).
4. Grow by the age uncertainty (file 1), rounded to 0.25 steps so the shape cache keys stay stable.
5. Cache key per record: its **predicted track** `(position - velocity * last_seen_time, velocity, vertex count)`, so a drifting rock seen exactly where expected is not a change.

**Clusters.** A rock whose shape overlaps a concave rock's hull (a pebble in a bay, or the two halves of a tunnelled giant) joins it: every member's shape becomes the hull of all of them, and the pockets (that hull minus all members) belong to the first member. Each member keeps its own site, at a point inside itself.

Also keep per rock a **core**: the grown rock shrunk by `MARGIN + 0.05` (so "rock grown by a bit less than the ship radius"). Clear-view tests use cores, so a ship that drifted into a rock's margin, or a goal parked near a rock, still counts as clear.

## 4.3 Building the graph

```
sites   = one point per rock (shape centroid; clustered rocks: a point inside the rock)
        + border posts: the 4 corners and every BORDER_STEP along each edge
triangles = Delaunay(sites)
gap     = every triangle edge (u, v), u and v site indices
gap key = (id of u, id of v) sorted       <- survives rebuilds and drift
face    = triangle; face_gaps[f] = its 3 gaps; gap.faces = its 1 or 2 triangles
```

Then hook in the pockets: every pocket triangle is a face too. An edge two pocket triangles share is a `POCKET` gap; an edge lying on the hull is a `MOUTH` gap, which also belongs to the Delaunay triangles just outside it (found by probing 0.05 outwards at 20%, 50%, 80% along the edge). An edge against the rock itself is a wall (no gap). Pocket gap keys are `(rock id, "pocket k: edge n")`. A mouth's outward normal is stored (for steering). Pocket gap width = `min(edge length, 2 * distance from edge midpoint to the grown rock)`.

**Jams** (file 5, 5.7): a gap with a jam at one end that is narrower than `JAM_SHUT = 1.5` is closed outright (no squeezing past a jam), however much room the squeeze rule would give it.

**`locate(point)`**: the face holding the point; a pocket triangle wins over the Delaunay triangle that covers the same hull.

## 4.4 Measuring a gap (lazily, when a search first reaches it)

Nothing is measured until a search needs it. Open and unseen space costs nothing.

`build(gap)`:
- Two border posts on the same map edge: a wall (never open).
- Segment between the two sites, minus the union of the two sites' shapes. Empty: closed. Else keep the longest free piece `[p, q]` (p on site a's side). Width = its length, and for two rocks also at most the true distance between the two shapes.

`passable(gap)` = built, open, and (checked once) not crossed by a **third rock**: test the portal segment against every other shape it touches (pocket gaps: against the solid rocks, since the cluster hull covers them by design). If something lies across it, keep the widest free stretch it leaves (closed if under 0.02). (Closing the whole gap instead sealed long rock-to-border edges that a wall only partly covered.)

`squeeze(gap)` = `SQUEEZE * (1 - width / COMFORT)` if `width < COMFORT`, else 0.

`crossable(face, g1, g2)`: can a ship cross triangle `face` from gap g1 to gap g2? They share one corner site X. If X is a rock and X's shape touches the triangle's third edge (the edge opposite X), X splits the triangle and the way round X is shut. Pocket triangles and mouths are always crossable. Cached per (face, X).

`width_at(gap, t)` (predicted width when a ship gets there): the two shapes moved by their velocities to `t`, their distance; for a rock against the border, the width shrinks by how far the rock drifts towards the border post. (Used by drawing and checks; the search uses the width now plus rebuilds.)

## 4.5 Keeping the graph current

`gap_graph(belief, radius, now)` returns one graph shared by every ship. Its cache key is `(number of records, hash of record ids, floor(now / REBUILD_S) if any rock drifts else 0, radius)`. Note: the key does **not** include the generation, so a drifting rock re-sighted slightly off its track waits for the next scheduled rebuild (rebuilding on every bump made most planning frames pay ~20 ms).

- **Still field, rocks found or forgotten** (at most `LOCAL_MAX` at once, no concave rock involved): **update in place**. Insert a new rock's site with Bowyer-Watson (redo only the triangles whose circumcircle holds it); take a forgotten rock's site out by re-triangulating the hole from its outer corners. Every other triangle and gap keeps its index and measurement. Gaps whose triangles touch a changed rock are reset (measured again lazily). Highways are **pruned**, not dropped (4.7).
- **Otherwise**: rebuild. A gap whose two rocks have the same record signatures as in the previous graph **inherits** its measurement (moved along with the drift; width adjusted by how much the two ends moved apart). Closed gaps between drifting rocks are re-measured. Highways are **carried over** (4.7).

## 4.6 Searching from the ship (one plan)

Input: belief, ship position `s`, goal `G`, now, ship id.

1. `graph = gap_graph(...)`; `fs = locate(s)`, `fg = locate(G)`. Either outside, or both in the same face: done, the route is a straight line (no gaps).
2. **Straight line**: if the line s -> G is clear of every rock core, the route is that line (any distance).
3. `field = goal field (highways) for G` (4.7), key = G rounded to 0.5.
4. **A* over gaps, forward from the ship.**
   - Start: every passable gap of `fs`, entered at `closest(gap, s)` (the point of the gap's middle 80% nearest to s). Cost `c = |pt - s| + jam(gap) + squeeze(gap)`.
   - `h(g)` = the highway cost to go if g is on a highway; else `max(|G - at(g)|, togo(k) - |at(k) - at(g)|)` over highway gaps k of g's triangles (triangle inequality). A lower bound, so routes are optimal for the known map.
   - Expanding gap g entered from triangle `came(g)`: let `into` = g's other triangle (none: map edge, skip).
     - **Highway join**: if g is on a highway crossed the same way (`field.exit[g] == into`), check the queue ahead on the highway (`wait_ahead`, sum of `jam` along it). No queue: stop, route = path to g + the highway from g. Queue: offer it as a join with the wait added (a queue is a cost, not a wall).
     - **Goal reached**: if `into == fg`, or the goal is in clear straight view from `at(g)` (core test): stop, route = path to g + straight line to G.
     - Else for each other gap g2 of `into` that is passable and `crossable(into, g, g2)`: entry point `pt2 = closest(g2, at(g))`. **Any-angle shortcut** (Theta*-like): if the straight line from the point before g to `closest(g2, that point)` still threads g's inner 90%, use that line instead of the bend at g. Cost `c2 = c + step + jam(g2, c + step) + squeeze(g2)`. Push with `f = c2 + h(g2)` if cheaper.
   - **Best join**: every time a highway gap is reached, note `cost + togo + wait`. Before each pop, while the best noted join is `<= f * (1 + JOIN_SLACK)` (f = the smallest f on the heap, a lower bound on any route), take it.
   - **Crowd cap**: if more than `CROWD_EXP` gaps were expanded and any `jam` was non-zero, stop dodging: search again with `jam = 0` (plain shortest route) and mark the result "crowded". The ship then waits its turn in the queues.
   - **Sealed start**: if nothing is found from `fs`, search again from every face within `radius + MARGIN + 0.6` of s (a ship pinned in a sliver triangle).
5. If the route met no traffic (no `jam > 0`), add it to the field as a highway (4.7).
6. Book traffic for the route (4.8).
7. Build the result (4.10).

Failure: no route. The ship retries after 0.5 s (file 5).

## 4.7 Highways (goal fields)

```
GoalField (per graph, per goal key)
  togo[g]  exact cost from gap g to the goal along the highway
  nxt[g]   next gap (or GOAL: straight to it)
  at[g]    where the highway crosses g
  exit[g]  the triangle the highway enters after crossing g
```

- `add(route)`: for each gap of a route that met no traffic, store it unless a cheaper entry exists. Only the new part before a joined highway is added (pointing on into it).
- **Carry over on rebuild** (`carry`): if any rock of the old graph was forgotten, start empty (a highway round it may no longer be best). Else walk every stored gap to the goal on the new graph: each gap must still exist (by key), be passable, border the triangle of the next one, and be crossable; the last gap must still see the goal (or open into its triangle). Recompute `at` and `togo` on the new geometry. A gap whose onward walk fails is dropped; the parts beyond a cut are kept.
- **Prune on a local update** (`prune`): a new rock only makes other ways longer, so a stretch survives unless it crosses a reset gap or the new rock lies on its line. A forgotten rock can open a shortcut: a stretch survives only if its `togo` is at most `|at - c| + |G - c| - 2r` for the freed rock's bounding circle (c, r). A stretch whose onward part was dropped is dropped too.
- Keep at most the 32 most recent goal fields across rebuilds.

## 4.8 Fleet traffic (bookings)

```
traffic: gap key -> { ship id -> time it is due through the gap }
```

- **Book**: after a plan, for each gap of the route, `due = now + (distance along the route to the gap, waits left out) / CRUISE`. Replace the ship's earlier bookings.
- **`lanes(width)`** = `1 + floor(width / LANE)`.
- **`gap_delay(ahead, t, lanes)`**: ships due at or before t queue through the lanes; each holds a lane for `HEADWAY`. If fewer ships than lanes are ahead, 0. Else simulate: lanes start free; for each due time in order, take the lane free soonest, it is busy until `max(due, free) + HEADWAY`. Wait = `max(0, earliest free lane - t)`.
- **`jam(g, dist)`** in the search: `t = now + dist / CRUISE`. Ships counted: other ships due in `(t - TRAFFIC_WINDOW, last]`, where `last = t` if this ship already held g, else `t + HEADWAY` (a newcomer also queues behind ships due at the same moment). Cost = `gap_delay * CRUISE` (a wait, as distance). Counting ships due after it too made pairs of ships push each other off a gap on every replan.
- Release: on every plan the ship's old bookings are dropped; every 2 s, bookings older than `TRAFFIC_WINDOW` are swept.
- **New order** (`forget`): drop the bookings of all ships of the ordered group, so their new routes do not dodge their own old places.
- **Adopt**: a ship that takes a neighbour's fresh route in a group order (file 5) books its own place: the route's due distances shifted by (its distance to the first gap - the leader's).

## 4.9 Concave rocks

Handled by the pocket meshes (4.2, 4.3); search, highways, traffic and steering need nothing special, except:
- Jams (file 5, 5.7) never join a concave cluster, even when they overlap a rock's hull: they are small temporary convex rocks. (Letting them join re-meshed the pocket on every rebuild and made gap plans 2-3x dearer on the lane map.)
- `crossable` is always true in pockets.
- **Locating a ship or goal** inside a concave rock's hull: take the pocket triangle that holds it. If none does (it stands in the margin of a wall), take the nearest pocket triangle within `WALL_REACH = 1.0`, never the Delaunay triangle under the hull, which leads straight through rock.
- Under fog the outline of a concave rock changes as ships look into it, and every new outline comes with a new rock id (file 1, 1.6), so its hull and pockets are meshed again and no highway or measured gap of the old outline survives.
- A carried highway stops at pocket and mouth gaps (`side_face` is undefined for them).
- Steering needs a point on the far side of pocket and mouth gaps (4.10), because round a bay's corner the next gap can lie on the near side of the mouth's line.

## 4.10 The result

- Drop sliver runs: a pocket gap followed by another pocket or mouth gap whose both ends are within `SLIVER` of the next one's is skipped (fans of thin triangles at rounded corners).
- `portals` = for each gap: `(p, q, velocity of rock a, velocity of rock b, width, far point)`. `far` is set only for pocket and mouth gaps: for a mouth, `mid +- out * 0.5` (inwards if the next face is a pocket triangle); for a pocket gap, the centroid of the next triangle.
- `path` = start, portal midpoints, goal (for drawing and fallback only; ships steer by portals, file 6).
- Also returned: the plan time (portals move with their rocks from then on), the booking (for adopt), and a route check set (`route_rocks`, file 5).

## 4.11 Cost and engine notes

- Python: ~250 µs per gap expanded (shapely calls: clear-view test ~40%, gap measuring, crossing test, traffic) vs ~12 µs per grid cell for A*. Searches expand 10-25x fewer gaps than A* expands cells, so a plan costs about the same in Python. In C++ with plain arrays (convex polygons as vertex lists, segment-vs-convex tests, no allocation) a gap step is a few microseconds; the gap graph then wins clearly wherever it expands fewer steps.
- The graph needs: polygon offset (Clipper2, or Godot `Geometry2D.offset_polygon`), Delaunay of points (Godot `Geometry2D.triangulate_delaunay`, or a small Bowyer-Watson of your own, which you need anyway for local updates), constrained Delaunay for pockets (once per rock shape: Godot `Geometry2D.triangulate_polygon` gives an ear-clipping triangulation, which is fine for pockets after a few edge flips, or use a CDT library such as CDT (artem-ogre)), segment minus convex polygons, convex-polygon distance, point-in-triangle location (walk from the last face, or a grid bucket index).
- Keep every gap and face in flat arrays with integer indices. Gap keys as 64-bit `(min id, max id)` pairs.

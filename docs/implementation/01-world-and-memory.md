# 1. World, ships and the fleet's shared memory

Everything the planners and steering read comes from one shared memory per team (the **belief**). Nothing downstream reads ground truth. This file describes the world model, the belief, and how vision fills it.

Python reference: `core/belief.py`, `sim/simulation.py` (`reveal`), `sim/visibility.py` (`sampled_in_view`), `core/convex.py`.

## 1.1 Units and the world

| Thing | Value in the lab | Notes for the game |
|---|---|---|
| Length unit | 1 "unit" | All constants below are in units. Rescale them together if a game unit is different (multiply every length by the same factor, speeds and accelerations too). |
| Map | 96 x 64 units, axis-aligned rectangle | The map edge is a wall for avoidance and a border for the gap graph. |
| Ship radius | 0.35 | One ship size. Mixed sizes would need one gap graph and one plan grid per size class (both are keyed by radius). |
| Ship max speed | 6.0 units/s | `ChassisParams.max_speed` |
| Frame | 1/30 s | Physics, steering and avoidance run every frame; planning is budgeted (see file 5). |
| Rocks | Polygons, any shape; most convex | Each rock is still or drifts on a straight line at constant velocity (0.5-1.5 units/s in the tests). Rocks do not rotate. |

A **concave rock** (U, S, cave, tunnelled giant) is split once per shape into convex pieces (Hertel-Mehlhorn: triangulate, then merge neighbouring triangles while the result stays convex). The pieces form one rigid body. Physics, avoidance and vision work on the pieces; the gap graph works on the whole rock (file 4).

## 1.2 The belief: one record per remembered rock

```
ObstacleRecord
  id               stable rock id (string or int)
  vertices         outline when last seen (world coordinates)
  position         centroid when last seen
  velocity         velocity when last seen (0,0 for still rocks)
  last_seen_time   seconds

Belief
  obstacles        id -> ObstacleRecord
  generation       integer, +1 whenever the map "really" changes (see below)
  derived          cache dictionary: planners store their structures here, keyed by generation
```

- **Ghosts.** A record out of sight is "coasted": its predicted position at time `t` is `position + velocity * (t - last_seen_time)`.
- **Age uncertainty.** A drifting record out of sight is grown, for planning and avoidance, by `min(GHOST_MAX_GROWTH, GHOST_GROWTH * age)` with `GHOST_GROWTH = 0.1` units/s and `GHOST_MAX_GROWTH = 2.0`. Still rocks are never grown.
- **Only news bumps the generation.** Re-seeing a rock updates its record, but `generation` goes up only when:
  - the rock is new, or forgotten;
  - a still rock moved or changed shape;
  - a drifting rock's velocity changed, or it was seen more than `SURPRISE = 0.3` from where its old record predicted, or it has drifted `DRIFT_BUMP = 1.5` since the last bump (so cached geometry never lags far behind), or its shape changed (a pure translation is the same shape).

  This rule is what keeps planner caches alive under fog. Seeing a drifting rock where the fleet expected it costs nothing.
- **Jams.** The simulation adds short-lived planning-only records with ids starting `jam:` (file 5, 5.7). Vision, ghost forgetting and avoidance skip them.
- **Forgetting.** If a ghost's predicted centroid lies in plain view of some ship, but the rock itself is not seen, the rock is gone (destroyed, or moved off its track): forget the record (generation + 1).

## 1.3 Vision: which rocks the fleet sees

Every ship has a vision **cone**: radius 10 (tests), half-angle 40 degrees, pointing along the ship's heading. Rocks block sight. The fleet looks round every `VISION_EVERY_S = 0.1` s, not every frame (vision is the costliest part of a step).

The fast check that the lab uses ("sampled", it misses about 2% of sightings of slivers thinner than 0.5):

1. Pre-compute per rock (per convex piece): outward edge normals and offsets (half-planes), a bounding circle, and **sample points** every `SAMPLE_SPACING = 0.5` along each edge, lifted `SAMPLE_LIFT = 0.02` outwards, each with its outward normal (at a corner: the bisector of the two edge normals).
2. For each ship, find rocks whose bounding box is within 0.05 of the cone's bounding box (spatial index).
3. A ship pressed against (or inside) a rock sees that rock.
4. Candidate samples = samples of those rocks that **face the eye** (`(eye - p) . n > 0`) and lie inside the cone polygon.
5. A sample is visible if the segment eye -> sample crosses no nearby rock piece. Cull with bounding circles first, then an exact segment-vs-convex test (Cyrus-Beck clipping against the half-planes).
6. A rock is **seen** if any of its samples is visible. Write its true current record into the belief (`observe`, section 1.2).
7. The same eye -> point test answers "is this ghost centroid in plain view?" for forgetting.

All of this is batched over ships in the lab; in C++ it is a tight loop per ship with an early exit per rock.

The exact alternative (clip each cone by the shadows of the rocks, then test overlap) gives the drawn fog picture. The fog picture is **drawing only**: planners in a rock world never read the fog raster. They plan from the rock records, and space with no known rock is treated as open.

## 1.4 Fog rules the planners rely on

- **Unknown space is open.** Both planners treat space with no remembered rock as free, and a route through unseen space is a straight line. Ships replan when they see something on their route (file 5).
- **Shared memory.** One belief per team. One scout's sighting helps every group at once.
- **Concave rocks under fog.** Today a sighted concave rock is known whole, tunnels included (the planned "tunnels are revealed by looking in" model is in `docs/09-concave-rocks.md`, "Fog model for tunnels", not built).

## 1.5 What to keep in the game engine

- A team-level `Belief` object (C#), with the records in a flat array plus an id -> index map, and an integer `Generation`.
- A per-belief cache keyed by generation for: the plan grid (file 3), the gap graph (file 4), the rock centres for the planner switch (file 2), the avoidance rock table (file 6).
- Vision in C++ (GDExtension) or plain C# over arrays: it is pure arithmetic, no engine calls.
- If the game is networked: the host (or each client for its own team) decides sightings; the belief is the only planning input, so it is what must be synchronised.

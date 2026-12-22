# 7. Chassis: forces that track the chosen velocity

Ships are physics bodies (circle, radius 0.35, mass 1). Each frame the chassis turns the velocity chosen by avoidance into a force (and, for cars, a turn rate). The same model, vectorised, predicts the rollouts in file 6, so the two must stay identical.

Python reference: `physics/chassis.py`, `physics/bodies.py`.

## 7.1 Parameters (`ChassisParams`)

| Name | Value | Used by |
|---|---|---|
| `max_speed` | 6.0 | both |
| `max_accel` | 6.0 units/s² | omni thrust, car engine |
| `max_brake` | 9.0 | car |
| `response` | 0.25 s | both: time to close a velocity error (P gain = 1 / response) |
| `wheelbase` | 0.8 | car |
| `max_steer` | 0.6 rad | car (turning radius = wheelbase / tan(max_steer) ≈ 1.17) |
| `steer_rate` | 3.0 rad/s | car |
| `grip` | 14.0 units/s² | car: sideways acceleration the tyres give before sliding |
| `min_turn_speed` | 1.5 | car: creep speed while turning round |
| `reverse_speed` | 2.0 | car |
| `reverse_s` | 0.8 s | car: back-up after being stuck (when: file 5, 5.5) |
| `allow_reverse` | true | car: three-point turns |
| `rev_on` / `rev_off` / `rev_max_s` | 2.0 rad / 0.9 rad / 1.5 s | car: three-point turn thresholds |

Ship-rock contact in physics: ship friction 0 (hulls slide along rocks instead of sticking), elasticity 0.05. Rocks are kinematic bodies moving at their drift velocity.

## 7.2 Omni (double integrator)

```
w = clamp_length(wanted, max_speed)
a = clamp_length((w - v) / response, max_accel)
a = clamp_length(a, |wanted - v| / dt)      // do not overshoot in one step (keeps a parked ship still)
force = a * mass;  angular velocity = 0
```
Braking acceleration = `max_accel`. `arrive_radius` = 0.3. Heading = direction to the current target (set by steering).

Rollout (per candidate): `a = clamp((w - v) / response, max_accel); v += a dt; x += v dt`.

## 7.3 Car (nonholonomic, with grip)

State per ship: `steer` angle, `gear` (+1 / -1), `rev_t` (time in reverse), `reverse_left` (stuck back-up timer).

Per step, with heading θ, forward speed `fwd = v . h`, lateral `lat = v . n`:

1. **Three-point turn** (if `allow_reverse` and the wish is non-zero): `alpha` = wish angle - θ (wrapped).
   - In gear +1: if `|alpha| > rev_on` and `fwd < min_turn_speed + 0.5`: switch to gear -1, `rev_t = 0`.
   - In gear -1: `rev_t += dt`; back to +1 if `|alpha| < rev_off` or `rev_t > rev_max_s`.
   - With a zero wish in gear -1 (avoidance says stop), `rev_t` keeps counting and the gear returns to +1 after `rev_max_s`. Without this a car whose every way back was blocked stayed in reverse, never tried a way forward, and froze for good.
   - In gear -1 with a non-zero wish: steer command `-sign(alpha) * max_steer` (full lock, so backing up swings the nose towards the wish), target speed `-min(reverse_speed, max(wish speed, 1))`, `a = clamp((target - fwd) / response, -max_brake, max_accel)`.
2. **Forward driving** (pure pursuit):
   - `look = max(1, |fwd| * 0.5)`; steer command `atan2(2 * wheelbase * sin(alpha), look)`, clamped to ±max_steer.
   - target speed = `wish speed * max(0, cos alpha)`; if `|alpha| > 0.5`, at least `min(wish speed, min_turn_speed)` (keep rolling so it can turn).
   - grip limit: `target <= sqrt(0.9 * grip / curvature)`, curvature = `|tan(steer command)| / wheelbase`.
   - zero wish: target 0, steer held.
   - `a = min((target - fwd) / response, max_accel)` if speeding up, else `max((target - fwd) / response, -max_brake)`.
3. Steering moves towards the command at most `steer_rate * dt` per step.
4. **Stuck back-up** (`reverse_left > 0` and gear +1): steer negated, target `-reverse_speed`, `reverse_left -= dt`.
5. Tyres: `a_lat = clamp(-lat / dt, -grip, grip)` (cancel sliding up to the grip limit).
6. `force = (a * h + a_lat * n) * mass`; `angular velocity = fwd / wheelbase * tan(steer)`.

`arrive_radius` = 0.6; braking acceleration = `max_brake`.

The rollout model is the same loop (gear state copied per candidate), integrating `v += (a h + a_lat n) dt`, `θ += fwd / wheelbase * tan(steer) dt`, `x += v dt`.

## 7.4 Engine notes (Godot)

- Use `RigidBody2D` (or `PhysicsServer2D` bodies directly for 100+ ships) with gravity off and linear damping 0, and apply the force in `_IntegrateForces` / per physics tick: `ApplyCentralForce(a * mass)`. For the car, set `AngularVelocity` directly as above. Or integrate ships yourself and use the physics engine only for ship-rock contact; the rollouts assume exactly the integration above, so a custom integrator keeps prediction and motion identical.
- Rocks: `AnimatableBody2D` (kinematic) moving at their drift velocity; concave rocks as several convex `CollisionPolygon2D` pieces on one body.
- Run the physics tick at the same rate as the lab (30 Hz) or adjust `ROLLOUT_DT` and the stagger to your rate.

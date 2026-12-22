"""Ship chassis: how a ship turns a wanted velocity into physics forces.

The planner and the avoidance layer only say which velocity a ship would like
to have. The chassis decides how the ship can actually get there:

- ``kinematic``: the old lab behaviour. The body's velocity is simply set to
  the wanted velocity (no inertia). Kept as the reference for older benchmarks.
- ``omni``: a ball in space. It can thrust in any direction, but only with a
  limited acceleration, and keeps drifting when it stops thrusting (a double
  integrator). To stop at a point it has to start braking v^2 / 2a early.
- ``car``: has a heading. It accelerates forwards (or brakes) along that
  heading and turns by steering, like a bicycle model: yaw rate = v / L *
  tan(steer). The steering angle and how fast it can change are limited, and
  the tyres only grip up to a sideways acceleration limit, so a fast tight
  turn makes it slide.

Each chassis also reports what it did this step (`ChassisDebug`) so the lab
can draw it, and can predict where a sequence of controls takes it
(`rollout`), which the rollout-based avoidance layer will use later.

Every body has mass 1, so a force equals an acceleration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CHASSIS = ("kinematic", "omni", "car")
CHASSIS_LABEL = {
    "kinematic": "kinematic (sets velocity)",
    "omni": "omni (thrust, drifts)",
    "car": "car (steers, grips)",
}


@dataclass(slots=True)
class ChassisParams:
    max_speed: float = 6.0
    max_accel: float = 6.0  # thrust (omni) or engine (car), units / s^2
    max_brake: float = 9.0  # car only: braking is stronger than the engine
    response: float = 0.25  # seconds to close a velocity error (P gain = 1 / response)
    wheelbase: float = 0.8  # car: distance between axles
    max_steer: float = 0.6  # car: radians
    steer_rate: float = 3.0  # car: radians / s
    grip: float = 14.0  # car: sideways acceleration the tyres can give before sliding
    min_turn_speed: float = 1.5  # car: creep speed used to turn round when facing away
    reverse_speed: float = 2.0  # car: speed of the back-up manoeuvre when stuck nose-first
    reverse_s: float = 0.8  # car: how long that manoeuvre lasts
    # car: three-point turns. A wish more than rev_on radians off the nose (at low
    # speed) makes the car back up at full lock, swinging its nose towards the
    # wish, until it is within rev_off (or rev_max_s passes), then drive on.
    allow_reverse: bool = True
    rev_on: float = 2.0
    rev_off: float = 0.9
    rev_max_s: float = 1.5

    def turn_radius(self) -> float:
        return self.wheelbase / math.tan(self.max_steer)


@dataclass(slots=True)
class ChassisDebug:
    """What the chassis did for one ship this step (world units, per second)."""

    wanted: tuple[float, float]  # velocity asked for
    accel: tuple[float, float]  # acceleration applied
    brake_dist: float  # distance needed to stop from the current speed
    steer: float = 0.0  # car: current steering angle
    slip: float = 0.0  # car: sideways speed (sliding)
    target_speed: float = 0.0  # car: forward speed it aims for


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _clamp_len(x: float, y: float, limit: float) -> tuple[float, float]:
    n = math.hypot(x, y)
    if n > limit > 0.0:
        return x * limit / n, y * limit / n
    return x, y


def _clamp_rows(v: np.ndarray, limit: float) -> np.ndarray:
    """Clamp the length of every 2-vector in v (..., 2) to `limit`."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > limit, v * (limit / np.maximum(n, 1e-12)), v)


class Chassis:
    name = "kinematic"
    holonomic = True

    def __init__(self, params: ChassisParams | None = None) -> None:
        self.params = params or ChassisParams()

    def brake_accel(self) -> float:
        return self.params.max_accel

    def braking_distance(self, speed: float) -> float:
        a = self.brake_accel()
        return speed * speed / (2.0 * a) if a > 0 else 0.0

    def approach_speed(self, dist: float, end_speed: float = 0.0) -> float:
        """Fastest speed from which the ship can still slow to `end_speed`
        within `dist` (v^2 = v_end^2 + 2 a d), capped at max speed."""
        a = self.brake_accel() * 0.8  # a little margin
        return min(self.params.max_speed, math.sqrt(end_speed * end_speed + 2.0 * a * max(dist, 0.0)))

    def arrive_radius(self) -> float:
        return 0.2

    def corner_speed(self, cos_turn: float) -> float:
        """Speed to pass a waypoint where the route bends: full speed straight
        on (cos_turn = 1), slower the sharper the bend."""
        return self.params.max_speed * max(0.2, 0.5 * (1.0 + cos_turn))

    def unstick(self, state: dict) -> None:
        """Called when the ship has been pinned for a while. Holonomic ships just
        replan; a car also backs up for a moment."""

    def control(self, body, heading: float, state: dict, wanted: tuple[float, float], dt: float) -> ChassisDebug:
        """Drive `body` towards velocity `wanted` for one step. `state` is this
        ship's private chassis memory (e.g. the car's steering angle)."""
        body.velocity = wanted
        body.angular_velocity = 0.0
        return ChassisDebug(wanted, (0.0, 0.0), 0.0)

    def heading_of(self, body, velocity: tuple[float, float], previous: float) -> float:
        vx, vy = velocity
        return math.atan2(vy, vx) if vx * vx + vy * vy > 1e-6 else previous

    def rollout(self, pos, vel, heading: float, state: dict, wanted: tuple[float, float], horizon: float, dt: float):
        """Positions reached by holding `wanted` for `horizon` seconds (no collisions)."""
        x, y = pos
        out = []
        steps = max(1, int(round(horizon / dt)))
        for _ in range(steps):
            x += wanted[0] * dt
            y += wanted[1] * dt
            out.append((x, y))
        return out

    def rollout_batch(self, pos, vel, heading, steer, wanted, horizon: float, dt: float):
        """Vectorised rollout: ships (n,) each trying K wanted velocities
        (wanted is (n, K, 2)). Returns positions (n, K, S, 2)."""
        steps = max(1, int(round(horizon / dt)))
        t = (np.arange(steps) + 1) * dt
        return pos[:, None, None, :] + wanted[:, :, None, :] * t[None, None, :, None]


class OmniChassis(Chassis):
    name = "omni"
    holonomic = True

    def arrive_radius(self) -> float:
        return 0.3

    def _accel(self, vel, wanted) -> tuple[float, float]:
        p = self.params
        wx, wy = _clamp_len(wanted[0], wanted[1], p.max_speed)
        ax = (wx - vel[0]) / p.response
        ay = (wy - vel[1]) / p.response
        return _clamp_len(ax, ay, p.max_accel)

    def control(self, body, heading, state, wanted, dt) -> ChassisDebug:
        vel = (body.velocity.x, body.velocity.y)
        ax, ay = self._accel(vel, wanted)
        # Do not overshoot the wanted velocity within one step (keeps it still when parked).
        ax, ay = _clamp_len(ax, ay, math.hypot(wanted[0] - vel[0], wanted[1] - vel[1]) / max(dt, 1e-6))
        body.force = (ax * body.mass, ay * body.mass)
        body.angular_velocity = 0.0
        speed = math.hypot(*vel)
        return ChassisDebug(tuple(wanted), (ax, ay), self.braking_distance(speed))

    def heading_of(self, body, velocity, previous):
        return previous  # an omni ship faces where it wants to go, set by the sim

    def rollout(self, pos, vel, heading, state, wanted, horizon, dt):
        x, y = pos
        vx, vy = vel
        out = []
        for _ in range(max(1, int(round(horizon / dt)))):
            ax, ay = self._accel((vx, vy), wanted)
            vx += ax * dt
            vy += ay * dt
            x += vx * dt
            y += vy * dt
            out.append((x, y))
        return out

    def rollout_batch(self, pos, vel, heading, steer, wanted, horizon, dt):
        p = self.params
        steps = max(1, int(round(horizon / dt)))
        n, k = wanted.shape[:2]
        w = _clamp_rows(wanted, p.max_speed)
        x = np.broadcast_to(pos[:, None, :], (n, k, 2)).copy()
        v = np.broadcast_to(vel[:, None, :], (n, k, 2)).copy()
        out = np.empty((n, k, steps, 2))
        for s in range(steps):
            a = _clamp_rows((w - v) / p.response, p.max_accel)
            v += a * dt
            x += v * dt
            out[:, :, s] = x
        return out


class CarChassis(Chassis):
    name = "car"
    holonomic = False

    def brake_accel(self) -> float:
        return self.params.max_brake

    def arrive_radius(self) -> float:
        return 0.6

    def corner_speed(self, cos_turn: float) -> float:
        # a car turns on a circle; the tightest one is only safe below sqrt(grip * r)
        p = self.params
        tight = math.sqrt(0.9 * p.grip * p.turn_radius())
        base = super().corner_speed(cos_turn)
        if cos_turn > 0.97:
            return base
        return min(base, tight * (0.5 + 0.5 * max(0.0, cos_turn)))

    def _plan(self, speed_fwd: float, heading: float, steer: float, wanted, dt, state: dict | None = None):
        """(new steer, target forward speed, forward accel) for one step.
        `state` carries the gear for three-point turns."""
        p = self.params
        wx, wy = wanted
        want_speed = min(math.hypot(wx, wy), p.max_speed)
        if state is not None and p.allow_reverse and want_speed >= 1e-3:
            alpha = _wrap(math.atan2(wy, wx) - heading)
            if state.get("gear", 1) == 1:
                if abs(alpha) > p.rev_on and speed_fwd < p.min_turn_speed + 0.5:
                    state["gear"], state["rev_t"] = -1, 0.0
            else:
                state["rev_t"] = state.get("rev_t", 0.0) + dt
                if abs(alpha) < p.rev_off or state["rev_t"] > p.rev_max_s:
                    state["gear"] = 1
            if state.get("gear", 1) == -1:
                # back up at full lock: with v < 0 this swings the nose towards the wish
                steer_cmd = -math.copysign(p.max_steer, alpha)
                step = p.steer_rate * dt
                steer += max(-step, min(step, steer_cmd - steer))
                target = -min(p.reverse_speed, max(want_speed, 1.0))
                err = target - speed_fwd
                a = max(-p.max_brake, min(p.max_accel, err / p.response))
                return steer, target, a
        if want_speed < 1e-3:
            target, steer_cmd = 0.0, steer
            if state is not None and state.get("gear", 1) == -1:
                # Told to stop during a three-point turn: its clock runs on.
                # Without that, a car whose every way back was blocked stayed
                # in reverse, never tried a way forward, and froze.
                state["rev_t"] = state.get("rev_t", 0.0) + dt
                if state["rev_t"] > p.rev_max_s:
                    state["gear"] = 1
        else:
            alpha = _wrap(math.atan2(wy, wx) - heading)
            # pure pursuit towards a point `look` ahead in the wanted direction
            look = max(1.0, abs(speed_fwd) * 0.5)
            steer_cmd = math.atan2(2.0 * p.wheelbase * math.sin(alpha), look)
            # slow down while pointing the wrong way, but keep rolling so it can turn
            target = want_speed * max(0.0, math.cos(alpha))
            if abs(alpha) > 0.5:
                target = max(target, min(want_speed, p.min_turn_speed))
            # never faster than the tyres allow for the curvature we are about to drive
            curv = abs(math.tan(max(-p.max_steer, min(p.max_steer, steer_cmd)))) / p.wheelbase
            if curv > 1e-6:
                target = min(target, math.sqrt(p.grip * 0.9 / curv))
        steer_cmd = max(-p.max_steer, min(p.max_steer, steer_cmd))
        step = p.steer_rate * dt
        steer += max(-step, min(step, steer_cmd - steer))
        err = target - speed_fwd
        if err >= 0.0:
            a = min(err / p.response, p.max_accel)
        else:
            a = max(err / p.response, -p.max_brake)
        return steer, target, a

    def unstick(self, state: dict) -> None:
        state["reverse_left"] = self.params.reverse_s

    def control(self, body, heading, state, wanted, dt) -> ChassisDebug:
        p = self.params
        heading = body.angle
        hx, hy = math.cos(heading), math.sin(heading)
        nx, ny = -hy, hx
        vx, vy = body.velocity.x, body.velocity.y
        fwd = vx * hx + vy * hy
        lat = vx * nx + vy * ny
        steer, target, a_fwd = self._plan(fwd, heading, state.get("steer", 0.0), wanted, dt, state)
        if state.get("reverse_left", 0.0) > 0.0 and state.get("gear", 1) == 1:
            # Backing out: wheels turned the other way, so the nose swings towards the wish.
            state["reverse_left"] -= dt
            steer = -steer
            target = -p.reverse_speed
            a_fwd = max(-p.max_brake, min(p.max_accel, (target - fwd) / p.response))
        state["steer"] = steer
        # Tyres cancel sideways motion, but only up to the grip limit: beyond it, slide.
        a_lat = max(-p.grip, min(p.grip, -lat / max(dt, 1e-6)))
        ax = a_fwd * hx + a_lat * nx
        ay = a_fwd * hy + a_lat * ny
        body.force = (ax * body.mass, ay * body.mass)
        body.angular_velocity = fwd / p.wheelbase * math.tan(steer)
        return ChassisDebug(tuple(wanted), (ax, ay), self.braking_distance(max(fwd, 0.0)), steer, lat, target)

    def heading_of(self, body, velocity, previous):
        return float(body.angle)

    def rollout(self, pos, vel, heading, state, wanted, horizon, dt):
        p = self.params
        x, y = pos
        vx, vy = vel
        steer = state.get("steer", 0.0)
        gear = {"gear": state.get("gear", 1), "rev_t": state.get("rev_t", 0.0)}
        out = []
        for _ in range(max(1, int(round(horizon / dt)))):
            hx, hy = math.cos(heading), math.sin(heading)
            nx, ny = -hy, hx
            fwd = vx * hx + vy * hy
            lat = vx * nx + vy * ny
            steer, _, a_fwd = self._plan(fwd, heading, steer, wanted, dt, gear)
            a_lat = max(-p.grip, min(p.grip, -lat / dt))
            vx += (a_fwd * hx + a_lat * nx) * dt
            vy += (a_fwd * hy + a_lat * ny) * dt
            heading += fwd / p.wheelbase * math.tan(steer) * dt
            x += vx * dt
            y += vy * dt
            out.append((x, y))
        return out

    def rollout_batch(self, pos, vel, heading, steer, wanted, horizon, dt, gear=None, rev_t=None):
        """Same model as `control` + `_plan`, for many ships and wishes at once.
        `gear` / `rev_t` (n,) carry each ship's three-point-turn state."""
        p = self.params
        steps = max(1, int(round(horizon / dt)))
        n, k = wanted.shape[:2]
        x = np.broadcast_to(pos[:, None, :], (n, k, 2)).copy()
        v = np.broadcast_to(vel[:, None, :], (n, k, 2)).copy()
        th = np.broadcast_to(heading[:, None], (n, k)).copy()
        st = np.broadcast_to(steer[:, None], (n, k)).copy()
        want_speed = np.minimum(np.hypot(wanted[..., 0], wanted[..., 1]), p.max_speed)
        want_ang = np.arctan2(wanted[..., 1], wanted[..., 0])
        moving = want_speed >= 1e-3
        gr = np.broadcast_to((np.ones(n) if gear is None else np.asarray(gear, float))[:, None], (n, k)).copy()
        rt = np.broadcast_to((np.zeros(n) if rev_t is None else np.asarray(rev_t, float))[:, None], (n, k)).copy()
        out = np.empty((n, k, steps, 2))
        for s in range(steps):
            hx, hy = np.cos(th), np.sin(th)
            fwd = v[..., 0] * hx + v[..., 1] * hy
            lat = -v[..., 0] * hy + v[..., 1] * hx
            alpha = (want_ang - th + np.pi) % (2 * np.pi) - np.pi
            if p.allow_reverse:
                rt = np.where(gr < 0, rt + dt, rt)
                to_rev = (gr > 0) & moving & (np.abs(alpha) > p.rev_on) & (fwd < p.min_turn_speed + 0.5)
                to_fwd = (gr < 0) & ((np.abs(alpha) < p.rev_off) | (rt > p.rev_max_s) | ~moving)
                rt = np.where(to_rev, 0.0, rt)
                gr = np.where(to_rev, -1.0, np.where(to_fwd, 1.0, gr))
            rev = gr < 0
            look = np.maximum(1.0, np.abs(fwd) * 0.5)
            cmd = np.where(moving, np.arctan2(2.0 * p.wheelbase * np.sin(alpha), look), st)
            target = want_speed * np.maximum(0.0, np.cos(alpha))
            target = np.where(np.abs(alpha) > 0.5, np.maximum(target, np.minimum(want_speed, p.min_turn_speed)), target)
            cmd = np.clip(cmd, -p.max_steer, p.max_steer)
            curv = np.abs(np.tan(cmd)) / p.wheelbase
            target = np.where(curv > 1e-6, np.minimum(target, np.sqrt(p.grip * 0.9 / np.maximum(curv, 1e-6))), target)
            target = np.where(moving, target, 0.0)
            cmd = np.where(rev, -np.copysign(p.max_steer, alpha), cmd)
            target = np.where(rev, -np.minimum(p.reverse_speed, np.maximum(want_speed, 1.0)), target)
            step = p.steer_rate * dt
            st = st + np.clip(cmd - st, -step, step)
            err = target - fwd
            a_fwd = np.where(err >= 0.0, np.minimum(err / p.response, p.max_accel), np.maximum(err / p.response, -p.max_brake))
            a_fwd = np.where(rev, np.clip(err / p.response, -p.max_brake, p.max_accel), a_fwd)
            a_lat = np.clip(-lat / dt, -p.grip, p.grip)
            v[..., 0] += (a_fwd * hx - a_lat * hy) * dt
            v[..., 1] += (a_fwd * hy + a_lat * hx) * dt
            th = th + fwd / p.wheelbase * np.tan(st) * dt
            x += v * dt
            out[:, :, s] = x
        return out


_KINDS = {"kinematic": Chassis, "omni": OmniChassis, "car": CarChassis}


def make_chassis(kind: str, params: ChassisParams | None = None) -> Chassis:
    return _KINDS.get(kind, Chassis)(params)

"""Debug view for ship physics (omni and car chassis).

For the focus ship (or every ship), drawn on the map:

- grey arrow: the velocity the ship wants (from its route, after avoidance)
- blue arrow: the velocity it actually has
- orange arrow: the acceleration the chassis applies this step
- red bar across the velocity: where it would stop if it braked now (v^2 / 2a)
- dotted line: where the chassis model says it will be over the next
  ROLLOUT_S seconds if it keeps wanting the same velocity. For a car this
  is the curve it can actually drive; for an omni ship it shows the drift.
- car only: the front wheel at its steering angle, and a red sideways arrow
  when the tyres are sliding.
"""

from __future__ import annotations

import math

import pygame

from swarmpathfinding.core.geom import Vec2
from swarmpathfinding.viz.colors import (
    CHASSIS_ACCEL,
    CHASSIS_BRAKE,
    CHASSIS_ROLLOUT,
    CHASSIS_SLIP,
    CHASSIS_VEL,
    CHASSIS_WANT,
    CHASSIS_WHEEL,
)
from swarmpathfinding.viz.orca_view import _arrow

VEL_SCALE = 0.5  # world units drawn per (unit / s)
ACC_SCALE = 0.25  # world units drawn per (unit / s^2)
ROLLOUT_S = 1.5
ROLLOUT_DT = 0.1


def _ship(surface, camera, sim, agent, detailed: bool) -> None:
    dbg = sim.chassis_debug.get(agent.id)
    if dbg is None:
        return
    p = agent.pos
    c = camera.local(p)

    def at(dx: float, dy: float):
        return camera.local(Vec2(p.x + dx, p.y + dy))

    chassis = sim.chassis
    if detailed:
        state = dict(sim.chassis_state.get(agent.id, {}))
        pts = chassis.rollout((p.x, p.y), (agent.vel.x, agent.vel.y), agent.heading, state, dbg.wanted, ROLLOUT_S, ROLLOUT_DT)
        for k, (x, y) in enumerate(pts):
            if k % 2 == 0:
                pygame.draw.circle(surface, CHASSIS_ROLLOUT, camera.local(Vec2(x, y)), 2)
    wx, wy = dbg.wanted
    _arrow(surface, c, at(wx * VEL_SCALE, wy * VEL_SCALE), CHASSIS_WANT, 1)
    vx, vy = agent.vel.x, agent.vel.y
    _arrow(surface, c, at(vx * VEL_SCALE, vy * VEL_SCALE), CHASSIS_VEL, 2)
    ax, ay = dbg.accel
    if ax * ax + ay * ay > 0.04:
        _arrow(surface, c, at(ax * ACC_SCALE, ay * ACC_SCALE), CHASSIS_ACCEL, 2)
    speed = math.hypot(vx, vy)
    if detailed and speed > 0.3 and dbg.brake_dist > 0.05:
        ux, uy = vx / speed, vy / speed
        bx, by = ux * dbg.brake_dist, uy * dbg.brake_dist
        half = agent.radius * 1.2
        pygame.draw.line(surface, CHASSIS_BRAKE, at(bx - uy * half, by + ux * half), at(bx + uy * half, by - ux * half), 2)
    if not chassis.holonomic:
        h = agent.heading
        nose = (math.cos(h) * agent.radius * 1.4, math.sin(h) * agent.radius * 1.4)
        wheel = h + dbg.steer
        half = agent.radius * 0.7
        a = at(nose[0] - math.cos(wheel) * half, nose[1] - math.sin(wheel) * half)
        b = at(nose[0] + math.cos(wheel) * half, nose[1] + math.sin(wheel) * half)
        pygame.draw.line(surface, CHASSIS_WHEEL, a, b, 3)
        if abs(dbg.slip) > 0.3:
            nx, ny = -math.sin(h), math.cos(h)
            _arrow(surface, c, at(nx * dbg.slip * VEL_SCALE, ny * dbg.slip * VEL_SCALE), CHASSIS_SLIP, 2)


def draw_chassis(surface, camera, sim, every_ship: bool = False) -> None:
    """No-op for the kinematic chassis (nothing to show)."""
    if sim.chassis.name == "kinematic" or sim.scenario is None:
        return
    focus = sim.focus_id()
    for agent in sim.scenario.agents:
        if agent.id == focus:
            _ship(surface, camera, sim, agent, detailed=True)
        elif every_ship:
            _ship(surface, camera, sim, agent, detailed=False)

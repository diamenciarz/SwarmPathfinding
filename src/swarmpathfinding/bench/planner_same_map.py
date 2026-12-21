"""Weighted A* and the gap graph on the same known map (docs/08): the first
ship's search, its route, and 9 more ships sent to the same goal.

    uv run python -m swarmpathfinding.bench.planner_same_map out.png
"""

import itertools
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Polygon as MPoly

from swarmpathfinding.core.plan_grid import plan_grid
from swarmpathfinding.core.results import Budget
from swarmpathfinding.generators.scenarios import make_scenario
from swarmpathfinding.planners.best_first import WeightedAStarPlanner
from swarmpathfinding.planners.gap_graph import GapGraphPlanner, gap_graph
from swarmpathfinding.sim.portal import PortalRoute

MAPS = [
    ("asteroids", 0.12, "Sparse asteroids"),
    ("belt", 0.08, "Dense belt"),
    ("belt_lane", 0.08, "Belt with lane and concave rocks"),
    ("caves", 0.08, "Caves"),
]
SEEDS = {
    k: int(v)
    for k, v in (
        s.split("=")
        for s in os.environ.get(
            "SEEDS", "asteroids=1,belt=1,belt_lane=1,caves=1"
        ).split(",")
    )
}


def scen(mp, dens):
    sc = make_scenario(
        world_kind="continuous",
        map_kind=mp,
        n_agents=10,
        groups=1,
        density=dens,
        seed=SEEDS[mp],
        fow=False,
        moving_frac=0.0,
    )
    if (
        mp != "caves"
    ):  # send the ships across the map (caves keep their goal deep in a bay)
        from swarmpathfinding.core.geom import Vec2

        grid = plan_grid(sc.belief, 0.35, 0.5)
        a0 = sc.agents[0]
        tx, ty = sc.world.width - a0.pos.x, a0.pos.y
        best = None
        for dx in np.arange(-4, 4.01, 0.5):
            for dy in np.arange(-4, 4.01, 0.5):
                p = Vec2(float(tx + dx), float(ty + dy))
                c = grid.to_cell(p)
                if (
                    0 <= c.y < grid.blocked.shape[0]
                    and 0 <= c.x < grid.blocked.shape[1]
                    and not grid.blocked[c.y, c.x]
                ):
                    d = dx * dx + dy * dy
                    if best is None or d < best[0]:
                        best = (d, p)
        for a in sc.agents:
            a.goal = best[1]
        sc.belief.derived.clear()
    return sc


def run(mp, dens, which):
    sc = scen(mp, dens)
    b = sc.belief
    b.derived.clear()
    pl = GapGraphPlanner() if which == "gg" else WeightedAStarPlanner()
    t = time.perf_counter()
    if which == "gg":
        gap_graph(b, pl.agent_radius, 0.0)
    else:
        plan_grid(b, pl.agent_radius, pl.resolution)
    build_ms = (time.perf_counter() - t) * 1000
    out = []
    for a in sc.agents:
        t = time.perf_counter()
        r = pl.plan(b, [a.pos], a.goal, Budget(now=0.0, agent_id=a.id))
        ms = (time.perf_counter() - t) * 1000
        out.append((a, r, ms))
    return sc, pl, build_ms, out


def length(pts):
    return float(sum(np.hypot(*(np.subtract(q, p))) for p, q in itertools.pairwise(pts)))


def route_pts(which, a, r):
    if which == "gg" and r.extra.get("portals"):
        pr = PortalRoute(r.extra["portals"], 0.0, a.goal, 0.5, a.pos)
        return [(a.pos.x, a.pos.y)] + [(p.x, p.y) for p in pr.points(0.0, a.pos)]
    return [(p.x, p.y) for p in r.path]


if __name__ == "__main__":
    BG, ROCK, EDGE = "white", "#c9ccd3", "#8a8f99"
    C_A, C_G = "#e8702a", "#2a78d6"
    fig, axes = plt.subplots(len(MAPS), 2, figsize=(16, 6.6 * len(MAPS)), facecolor=BG)
    stats = {}
    for row, (mp, dens, title) in enumerate(MAPS):
        for col, which in enumerate(("astar", "gg")):
            sc, pl, build_ms, out = run(mp, dens, which)
            ax = axes[row, col]
            ax.set_facecolor(BG)
            W, H = sc.world.width, sc.world.height
            ax.add_collection(
                PatchCollection(
                    [
                        MPoly(np.asarray(o.polygon.exterior.coords))
                        for o in sc.world.obstacles
                    ],
                    fc=ROCK,
                    ec=EDGE,
                    lw=0.5,
                    zorder=1,
                )
            )
            a0, r0, ms0 = out[0]
            if which == "astar":
                closed = r0.extra.get("closed")
                if closed is not None and closed.any():
                    cs = r0.extra["cell_size"]
                    ax.imshow(
                        np.ma.masked_where(~closed, closed.astype(float)),
                        origin="lower",
                        extent=(0, closed.shape[1] * cs, 0, closed.shape[0] * cs),
                        cmap=matplotlib.colors.ListedColormap([C_A]),
                        alpha=0.35,
                        zorder=2,
                        interpolation="nearest",
                    )
                col_c = C_A
                effort = f"{r0.expansions} grid cells expanded"
            else:
                graph = r0.extra["graph"]
                segs = [
                    (graph.sites[g.a], graph.sites[g.b])
                    for g in graph.gaps
                    if g.kind == 0
                ]
                ax.add_collection(
                    LineCollection(segs, colors="#b8c4d8", lw=0.4, zorder=2)
                )
                srch = [graph.gaps[g] for g in r0.extra.get("searched", [])]
                ax.add_collection(
                    LineCollection(
                        [(g.p, g.q) for g in srch if g.p is not None],
                        colors=C_G,
                        lw=3.0,
                        alpha=0.55,
                        zorder=3,
                    )
                )
                col_c = C_G
                effort = f"{r0.expansions} gaps expanded"
            for a, r, _ in out[1:]:
                p = route_pts(which, a, r)
                ax.plot(*zip(*p), color=col_c, lw=0.8, alpha=0.45, zorder=4)
            p0 = route_pts(which, a0, r0)
            ax.plot(*zip(*p0), color=col_c, lw=2.4, zorder=5)
            ax.plot(a0.pos.x, a0.pos.y, "o", color="#191919", ms=7, zorder=6)
            ax.plot(a0.goal.x, a0.goal.y, "*", color="#191919", ms=16, zorder=6)
            rest_exp = sum(r.expansions for _, r, _ in out[1:])
            rest_ms = sum(m for *_, m in out[1:])
            name = "Weighted A*" if which == "astar" else "Gap graph"
            ax.set_title(f"{title}: {name}", loc="left", fontsize=13, color="#191919")
            ax.text(
                0.0,
                -0.03,
                f"First ship: {effort}, {ms0:.1f} ms, route length {length(p0):.1f}\n"
                f"Next 9 ships to the same goal: {rest_exp} expanded, {rest_ms:.1f} ms in all\n"
                f"{'Grid' if which == 'astar' else 'Graph'} build, once per map: {build_ms:.1f} ms",
                transform=ax.transAxes,
                fontsize=10.5,
                color="#333",
                va="top",
                linespacing=1.5,
            )
            ax.set_xlim(0, W)
            ax.set_ylim(0, H)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#ddd")
            stats[f"{mp}/{which}"] = dict(  # noqa: C408
                exp=r0.expansions,
                ms=round(ms0, 2),
                len=round(length(p0), 1),
                rest_exp=rest_exp,
                rest_ms=round(rest_ms, 2),
                build_ms=round(build_ms, 1),
            )
    fig.suptitle(
        "Same map, same ships, same goal. Shaded: what the first ship's search looked at. Thick line: its route; thin lines: 9 more ships sent to the same goal.",
        x=0.01,
        ha="left",
        fontsize=13,
        color="#191919",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(
        sys.argv[1] if len(sys.argv) > 1 else "planners-same-map.png",
        dpi=int(os.environ.get("DPI", "80")),
        facecolor=BG,
    )
    print(json.dumps(stats, indent=0))

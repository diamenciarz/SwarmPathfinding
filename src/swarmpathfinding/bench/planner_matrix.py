"""The planner comparison matrix of docs/08: 4 maps x 1 or 4 groups x still or
drifting rocks x seeds, 40 omni ships, fog, cone vision 10, rollout avoidance
with slowing near rocks, 75 s. Every planner runs in the same batch, so their
timings compare fairly (timings from separate runs can differ by up to ~50%).

    uv run python -m swarmpathfinding.bench.planner_matrix                      # A*, gap graph, hybrid
    uv run python -m swarmpathfinding.bench.planner_matrix --planners hybrid gap_graph --seeds 1 2
    uv run python -m swarmpathfinding.bench.planner_matrix --chassis car --limit 240   # car ships, run on until all are home

Prints one markdown table (means over seeds) and writes the rows as JSON next
to the report in benches/out.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from swarmpathfinding.bench.experiment import trial_metrics
from swarmpathfinding.bench.runner import OUT_DIR
from swarmpathfinding.sim.simulation import SimConfig, Simulation

MAPS = [("asteroids", 0.12), ("belt", 0.08), ("belt_lane", 0.08), ("caves", 0.08)]
PLANNERS = ["weighted_a_star", "gap_graph", "hybrid"]
LIMIT = 75.0


def config(mp: str, dens: float, groups: int, drift: bool, seed: int, planner: str, n: int = 40, chassis: str = "omni") -> SimConfig:
    return SimConfig(
        world_kind="continuous", map_kind=mp, density=dens, n_agents=n, seed=seed, groups=groups,
        vision="cone", vision_radius=10.0, fow=True, planner=planner, avoidance="rollout", chassis=chassis,
        moving_frac=0.5 if drift else 0.0, asteroid_speed=1.0, check_every_s=1.0,
    )


def _one(job: tuple) -> dict:
    mp, dens, groups, drift, seed, planner, chassis, limit = job
    t0 = time.perf_counter()
    sim = Simulation(config(mp, dens, groups, drift, seed, planner, chassis=chassis))
    sim.run(max_time=limit)
    row = trial_metrics(sim, limit, time.perf_counter() - t0)
    picks = getattr(sim.planner, "picks", None)
    if picks:  # hybrid: share of plans that went to A*
        row["astar_share"] = round(picks["grid"] / max(1, sum(picks.values())), 3)
    row.update(map=mp, groups=groups, drift=drift, seed=seed, planner=planner,
               arrived=round(row["arrived_frac"] * 40), plans=sim.stats.plans, plan_ms=sim.stats.plan_ms, jams=sim.stats.jams,
               home75=sum(1 for t in sim.stats.arrived_at.values() if t <= LIMIT))
    return row


def table(rows: list[dict], planners: list[str]) -> str:
    cols = [("frame_plan_ms", "plan ms/frame", "{:.2f}"), ("frame_plan_p95", "p95", "{:.1f}"),
            ("home75", "home by 75 s", "{:.0f}"), ("arrived", "home by the limit", "{:.0f}"),
            ("trip_s", "trip s", "{:.1f}")]
    head = "| map | groups | rocks | " + " | ".join(f"{t}: {p}" for _, t, _ in cols for p in planners) + " |"
    lines = [head, "|---|---|---|" + "---|" * (len(cols) * len(planners))]
    keys = sorted({(r["map"], r["groups"], r["drift"]) for r in rows}, key=lambda k: ([m for m, _ in MAPS].index(k[0]), k[1], k[2]))
    for mp, g, d in keys:
        cells = []
        for key, _, fmt in cols:
            for p in planners:
                vals = [r[key] for r in rows if (r["map"], r["groups"], r["drift"], r["planner"]) == (mp, g, d, p)]
                v = sum(vals) if key in ("arrived", "home75") else (sum(vals) / len(vals) if vals else float("nan"))
                cells.append(fmt.format(v))
        lines.append(f"| {mp} | {g} | {'drifting' if d else 'still'} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--planners", nargs="+", default=PLANNERS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--maps", nargs="+", default=[m for m, _ in MAPS])
    ap.add_argument("--chassis", default="omni", choices=["omni", "car"])
    ap.add_argument("--limit", type=float, default=LIMIT, help="seconds a run may last")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args(argv)
    dens = dict(MAPS)
    jobs = [(mp, dens[mp], g, d, s, p, args.chassis, args.limit) for mp in args.maps for g in (1, 4) for d in (False, True)
            for s in args.seeds for p in args.planners]
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(_one, jobs), 1):
            rows.append(row)
            print(f"\r{i}/{len(jobs)}", end="", flush=True)
    print(f"\ndone in {time.perf_counter() - t0:.0f} s")
    t = table(rows, args.planners)
    for p in args.planners:
        r = [x for x in rows if x["planner"] == p]
        t += (f"\n\n{p}: {len(r) * 40} ships, {sum(x['home75'] for x in r)} home by {LIMIT:.0f} s, {sum(x['arrived'] for x in r)} by "
              f"{args.limit:.0f} s, planning {sum(x['plan_ms'] for x in r) / 1000:.1f} s, {sum(x['plans'] for x in r)} plans, {sum(x['jams'] for x in r)} jams")
    print(t)
    out = Path(OUT_DIR) / f"planner-matrix-{time.strftime('%Y%m%d-%H%M%S')}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rows))
    out.with_suffix(".md").write_text(t + "\n")
    print(f"rows: {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

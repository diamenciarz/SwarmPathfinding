"""The headline ship-swarm experiment (docs/07, step 7).

Every long-range planner x every local avoidance, for both ship chassis, on
randomised asteroid fields with fog, cone vision, several groups and the
player re-ordering groups now and then. Run it with

    uv run python -m swarmpathfinding.bench.ship_swarm            # full: 20 fields per chassis
    uv run python -m swarmpathfinding.bench.ship_swarm --quick    # 4 fields, smaller crowds

It writes one CSV per chassis to benches/out (load them in the lab's Results
tab) and prints a table per chassis: one row per planner + avoidance pair,
averaged over the fields.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from swarmpathfinding.bench import analysis as A
from swarmpathfinding.bench.experiment import ExperimentSpec
from swarmpathfinding.bench.runner import OUT_DIR, BenchmarkRunner

PLANNERS = ["gap_graph", "visibility_horizon", "direct", "tangent_bug"]
AVOID = {
    "omni": ["orca", "orca_rocks", "avo", "rollout"],
    "car": ["orca", "orca_rocks", "nh_orca", "rollout"],
}
# (key, column title, format)
COLUMNS = [
    ("success", "all arrived", "{:.0%}"),
    ("arrived_frac", "arrived", "{:.0%}"),
    ("makespan", "makespan s", "{:.1f}"),
    ("trips_pm", "trips/ship-min", "{:.2f}"),
    ("trip_s", "trip s", "{:.1f}"),
    ("rock_hits_pm", "rock hits/ship-min", "{:.2f}"),
    ("ship_hits_pm", "ship hits/ship-min", "{:.2f}"),
    ("stuck_frac", "stuck", "{:.1%}"),
    ("frame_plan_ms", "plan ms/frame", "{:.2f}"),
    ("frame_plan_p95", "plan p95", "{:.2f}"),
    ("frame_avoid_ms", "avoid ms/frame", "{:.2f}"),
    ("replans_per_s", "replans/s", "{:.2f}"),
    ("cache_hit", "gap table hits", "{:.0%}"),
]


def spec_for(chassis: str, n: int, quick: bool, seed: int = 1) -> ExperimentSpec:
    return ExperimentSpec(
        name=f"ship-swarm-{chassis}",
        n_scenarios=n,
        base_seed=seed,
        planners=list(PLANNERS),
        worlds=["continuous"],
        poly_maps=["asteroids"],
        starts=["clump", "scattered"],
        fog=[True],
        changes=["none"],
        vision=["cone"],
        density=(0.08, 0.18),
        agents=(16, 24) if quick else (30, 60),
        vision_radius=(8.0, 12.0),
        avoidance=list(AVOID[chassis]),
        chassis=[chassis],
        groups=(2, 4),
        asteroid_speed=(0.5, 1.5),
        churn_s=(0.0, 20.0),
        check_every_s=1.0,
        time_limit=90.0,
    )


def table(rows: list[dict]) -> str:
    summ = A.summary(rows)
    head = "| planner + avoidance | " + " | ".join(t for _, t, _ in COLUMNS) + " |"
    sep = "|---|" + "---|" * len(COLUMNS)
    lines = [head, sep]
    for name, s in sorted(summ.items(), key=lambda kv: (-kv[1].get("success", 0.0), kv[1].get("makespan", math.inf))):
        cells = []
        for key, _, fmt in COLUMNS:
            v = s.get(key, math.nan)
            if key == "cache_hit":
                vals = [float(r[key]) for r in rows if r["planner"] == name and r.get(key) not in (None, "")]
                v = sum(vals) / len(vals) if vals else math.nan
            cells.append("-" if v is None or (isinstance(v, float) and math.isnan(v)) else fmt.format(v))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="4 fields per chassis, 16-24 ships")
    ap.add_argument("--scenarios", type=int, default=None, help="fields per chassis (default 20, quick 4)")
    ap.add_argument("--chassis", choices=["omni", "car", "both"], default="both")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="", help="markdown report path (default benches/out/ship-swarm-<time>.md)")
    args = ap.parse_args(argv)
    n = args.scenarios or (4 if args.quick else 20)
    kinds = ["omni", "car"] if args.chassis == "both" else [args.chassis]
    report = [f"# Ship swarm headline experiment\n\n{n} asteroid fields per chassis, seed {args.seed}"
              f"{' (quick)' if args.quick else ''}. Means over fields; failures count as the 90 s limit.\n"]
    for kind in kinds:
        spec = spec_for(kind, n, args.quick, args.seed)
        runner = BenchmarkRunner(spec, workers=args.workers)
        t0 = time.perf_counter()
        print(f"{kind}: {len(runner.trials)} trials on {runner.workers} workers ...", flush=True)
        rows = runner.run_all()
        print(f"{kind}: done in {time.perf_counter() - t0:.0f} s, CSV {runner.csv_path}", flush=True)
        t = table(rows)
        print(t, flush=True)
        report += [f"\n## {kind}\n", f"CSV: `{runner.csv_path}`\n", t, ""]
    out = Path(args.out) if args.out else Path(OUT_DIR) / f"ship-swarm-{time.strftime('%Y%m%d-%H%M%S')}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report) + "\n")
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

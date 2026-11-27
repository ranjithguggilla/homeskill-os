"""python -m robot_learning.benchmark --suite nominal --runs ppo_cpu-s0 ppo_cpu-s1 ppo_cpu-s2

Merges per-run telemetry into reports/telemetry.duckdb, attaches the smoke report and reload
parity results, writes metrics.json and the README charts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from robot_learning.common.paths import ASSETS, METRICS, REPORTS, RUNS, TELEMETRY
from robot_learning.common.telemetry import merge_into
from robot_learning.report import plot_checkpoint_diagnostics, write_report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_learning.benchmark")
    ap.add_argument("--suite", default="nominal")
    ap.add_argument("--runs", nargs="*", default=None, help="run ids; default: every run")
    ap.add_argument("--runs-root", default=str(RUNS))
    ap.add_argument("--db", default=str(TELEMETRY))
    ap.add_argument("--metrics", default=str(METRICS))
    ap.add_argument("--assets", default=str(ASSETS))
    ap.add_argument("--smoke-report", default=str(REPORTS / "smoke_report.json"))
    ap.add_argument(
        "--checkpoint-diagnostics",
        action="store_true",
        help="recompute per-checkpoint diagnostics for PPO runs (slow-ish)",
    )
    args = ap.parse_args(argv)

    runs_root = Path(args.runs_root)
    run_dirs = (
        [runs_root / r for r in args.runs]
        if args.runs is not None
        else sorted(p for p in runs_root.iterdir() if (p / "telemetry.duckdb").exists())
    )
    merged = merge_into(args.db, [d / "telemetry.duckdb" for d in run_dirs])

    extra: dict = {}
    smoke = Path(args.smoke_report)
    if smoke.exists():
        s = json.loads(smoke.read_text())
        extra["smoke"] = {
            "passed": s["passed"],
            "checks": s["checks"],
            "termination": s["details"]["termination"],
            "rollout_steps": s["details"]["rollout_steps"],
        }
    parity = {}
    for d in run_dirs:
        ev = d / f"eval_{args.suite}.json"
        if ev.exists():
            data = json.loads(ev.read_text())
            if "reload_parity" in data:
                parity[d.name] = data["reload_parity"]
    if parity:
        extra["reload_parity"] = parity
    diag_path = Path(args.db).parent / "checkpoint_diagnostics.csv"
    if args.checkpoint_diagnostics:
        from robot_learning.evaluation.checkpoints import checkpoint_diagnostics

        frames = [checkpoint_diagnostics(d) for d in run_dirs if (d / "checkpoints").exists()]
        frames = [f for f in frames if not f.empty]
        if frames:
            pd.concat(frames).to_csv(diag_path, index=False)
    if diag_path.exists():
        diag = pd.read_csv(diag_path)
        extra["checkpoint_diagnostics"] = {
            "rows": int(len(diag)),
            "max_kl_between_checkpoints": float(diag["kl_from_previous"].max()),
            "final_action_std_mean": float(
                diag.sort_values("step").groupby("run_id").tail(1)["action_std_mean"].mean()
            ),
        }
        plot_checkpoint_diagnostics(diag, Path(args.assets) / "checkpoint_diagnostics.png")
    metrics = write_report(Path(args.db), args.suite, Path(args.metrics), Path(args.assets), extra)
    print(f"merged {merged} runs; policies: {sorted(metrics['policies'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

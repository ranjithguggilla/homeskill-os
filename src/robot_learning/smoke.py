"""python -m robot_learning.smoke --seed 0 --video reports/smoke.mp4"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from robot_learning.common.ledger import append_ledger, ledger_date, read_ledger
from robot_learning.common.paths import LEDGER, REPORTS
from robot_learning.common.provenance import code_commit, hardware_summary
from robot_learning.envs.smoke import run_smoke


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m robot_learning.smoke",
        description="Schema, determinism and termination checks.",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--video")
    ap.add_argument("--out", default=str(REPORTS / "smoke_report.json"))
    ap.add_argument("--ledger", default=str(LEDGER))
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args(argv)

    report = run_smoke(args.seed, args.steps, args.video)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_dict(), indent=2, default=str))
    for name, ok in report.checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    exp_id = f"smoke-s{args.seed}"
    if not args.no_ledger and exp_id not in {r["experiment_id"] for r in read_ledger(args.ledger)}:
        append_ledger(
            args.ledger,
            {
                "experiment_id": exp_id,
                "date": ledger_date(),
                "hypothesis": "Humanoid-v5 matches its documented schema, is deterministic under a "
                "fixed seed and terminates on a fall",
                "code_commit": code_commit(),
                "seed": args.seed,
                "hardware": hardware_summary(),
                "validation_tier": "S0",
                "training_steps": 0,
                "metrics_path": str(out),
                "artifact_path": report.details.get("video_path", ""),
                "outcome": "passed" if report.passed else "failed",
                "notes": f"{sum(report.checks.values())}/{len(report.checks)} checks",
            },
        )
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

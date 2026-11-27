"""python -m robot_learning.train --config configs/cpu/ppo_humanoid.yaml --seed 0"""

from __future__ import annotations

import argparse
import json

from robot_learning.common.config import load_config
from robot_learning.common.ledger import append_ledger, ledger_date, read_ledger
from robot_learning.common.paths import LEDGER, RUNS
from robot_learning.common.provenance import code_commit, hardware_summary
from robot_learning.common.seeding import set_global_seeds


def run_id_for(cfg) -> str:
    return f"{cfg.name}-s{cfg.seed}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m robot_learning.train",
        description="Train PPO on Humanoid-v5 or HomeStride-v0 with telemetry.",
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--total-timesteps", type=int)
    ap.add_argument("--runs-root", default=str(RUNS))
    ap.add_argument("--ledger", default=str(LEDGER))
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--baseline-id", default="baseline-random;baseline-zero;baseline-pd_stand")
    ap.add_argument("--run-id", help="override the default <name>-s<seed> run id")
    ap.add_argument(
        "--stop-at", type=int, help="pause at this many steps (the run stays resumable)"
    )
    ap.add_argument(
        "--session-budget-s",
        type=float,
        help="stop this invocation after about this many seconds and resume later",
    )
    args = ap.parse_args(argv)

    cfg = load_config(args.config, seed=args.seed, total_timesteps=args.total_timesteps)
    set_global_seeds(cfg.seed)
    from robot_learning.policies.ppo import train

    run_id = args.run_id or run_id_for(cfg)
    print(f"training {run_id}: {cfg.total_timesteps} steps, budget {cfg.wall_clock_budget_s:.0f}s")
    result = train(
        cfg,
        args.runs_root,
        run_id,
        session_budget_s=args.session_budget_s,
        stop_at_timesteps=args.stop_at,
    )
    if not result.finished:
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "timesteps": result.timesteps,
                    "resumable": True,
                    "wall_time_s": round(result.wall_time_s, 1),
                }
            )
        )
        return 0
    if run_id in {r["experiment_id"] for r in read_ledger(args.ledger)}:
        print(json.dumps({"run_id": run_id, "already_finished": True}))
        return 0
    append_ledger(
        args.ledger,
        {
            "experiment_id": run_id,
            "date": ledger_date(),
            "hypothesis": args.hypothesis
            or "PPO with the stock Humanoid-v5 reward learns to stay up "
            "longer than the no-learning baselines",
            "baseline_id": args.baseline_id,
            "code_commit": code_commit(),
            "seed": cfg.seed,
            "hardware": hardware_summary(),
            "config_hash": cfg.config_hash(),
            "data_hash": "",
            "validation_tier": "S1",
            "training_steps": result.timesteps,
            "wall_time": f"{result.wall_time_s:.1f}",
            "metrics_path": f"{args.runs_root}/{run_id}/telemetry.duckdb",
            "artifact_path": f"{args.runs_root}/{run_id}/final",
            "outcome": "budget_stopped" if result.budget_hit else "trained",
            "notes": f"config {args.config}; {result.sessions} resumable sessions",
        },
    )
    print(
        json.dumps(
            {
                "run_id": run_id,
                "timesteps": result.timesteps,
                "wall_time_s": round(result.wall_time_s, 1),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

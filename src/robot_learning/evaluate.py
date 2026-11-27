"""python -m robot_learning.evaluate --run RUN_ID --suite nominal
python -m robot_learning.evaluate --baseline pd_stand --suite nominal"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from robot_learning.common import telemetry
from robot_learning.common.ledger import append_ledger, ledger_date, read_ledger
from robot_learning.common.paths import LEDGER, RUNS
from robot_learning.common.provenance import (
    code_commit,
    hardware_summary,
    library_versions,
    source_hash,
)
from robot_learning.envs.humanoid import ENV_ID, make_env
from robot_learning.evaluation.metrics import summarize_episodes
from robot_learning.evaluation.rollout import run_suite
from robot_learning.evaluation.scenarios import suite_seeds, suite_tier
from robot_learning.policies.baselines import BASELINES


def evaluate_policy(
    policy,
    run_id: str,
    policy_name: str,
    suite: str,
    db_path: Path,
    max_steps: int | None = None,
    kind: str = "ppo",
    seed: int = 0,
) -> dict:
    seeds = suite_seeds(suite)
    t0 = time.perf_counter()
    episodes = run_suite(policy, seeds, max_steps)
    wall = time.perf_counter() - t0
    con = telemetry.connect(db_path)
    if kind == "baseline":
        telemetry.start_run(
            con,
            run_id,
            kind="baseline",
            policy=policy_name,
            env_id=ENV_ID,
            seed=seed,
            versions=library_versions(),
            hardware=hardware_summary(),
        )
        telemetry.finish_run(con, run_id, total_timesteps=0, wall_time_s=wall)
    telemetry.log_eval_episodes(con, run_id, policy_name, suite, episodes)
    con.close()
    summary = summarize_episodes(pd.DataFrame(episodes))
    summary.update(
        run_id=run_id,
        policy=policy_name,
        suite=suite,
        tier=suite_tier(suite),
        eval_wall_time_s=wall,
        source_hash=source_hash(),
    )
    return summary


def reload_parity(checkpoint: Path, seed: int = 1_000_000, n_obs: int = 300) -> dict:
    """Load the same checkpoint twice; actions on a fixed rollout must match exactly."""
    from robot_learning.policies.ppo import LoadedPPO

    a, b = LoadedPPO(checkpoint), LoadedPPO(checkpoint)
    env = make_env(seed)
    obs, _ = env.reset(seed=seed)
    observations = []
    for _ in range(n_obs):
        observations.append(obs)
        obs, _, term, trunc, _ = env.step(a(obs))
        if term or trunc:
            obs, _ = env.reset(seed=seed + len(observations))
    env.close()
    obs_arr = np.asarray(observations)
    act_a = np.asarray([a(o) for o in obs_arr])
    act_b = np.asarray([b(o) for o in obs_arr])
    ep_a = run_suite(a, [seed], None)[0]
    ep_b = run_suite(b, [seed], None)[0]
    return {
        "observations": int(len(obs_arr)),
        "max_abs_action_diff": float(np.abs(act_a - act_b).max()),
        "episode_return_a": ep_a["episode_return"],
        "episode_return_b": ep_b["episode_return"],
        "identical_episode": ep_a == ep_b,
    }


def checkpoint_dir(run_dir: Path, checkpoint: str) -> Path:
    if checkpoint in ("final", "latest"):
        return run_dir / checkpoint
    return run_dir / "checkpoints" / checkpoint


def evaluate_homestride(
    policy, run_id: str, suite: str, out_dir: Path, scenarios: tuple[str, ...] | None = None
) -> dict:
    """Held-out or dev scenarios on HomeStride-v0; per-episode CSV plus a JSON summary."""
    from robot_learning.evaluation import command_eval as ce

    t0 = time.perf_counter()
    frame = ce.run_suite(policy, suite, scenarios)
    wall = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.insert(0, "run_id", run_id)
    frame.to_csv(out_dir / f"hs_eval_{suite}.csv", index=False)
    summary = {
        "run_id": run_id,
        "suite": suite,
        "tier": ce.SUITES[suite]["tier"],
        "scenarios": ce.summarize(frame),
        "dev_score": ce.dev_score(frame[frame["scenario"].isin(["stand", "walk_0.5"])]),
        "dev_score_se": ce.dev_score_se(frame[frame["scenario"].isin(["stand", "walk_0.5"])]),
        "hacking_flags": ce.hacking_flags(frame),
        "term_shares": ce.term_shares(frame),
        "eval_wall_time_s": wall,
        "source_hash": source_hash(),
    }
    (out_dir / f"hs_eval_{suite}.json").write_text(json.dumps(summary, indent=2))
    return summary


def _homestride_main(args, runs_root: Path) -> int:
    from robot_learning.policies.command_baselines import COMMAND_BASELINES, SkillSwitcher
    from robot_learning.policies.ppo import LoadedPPO

    if args.switcher:
        parts = dict(item.split("=", 1) for item in args.switcher.split(","))
        policies = {
            float(k.split("_")[-1]) if k != "stand" else 0.0: LoadedPPO(
                checkpoint_dir(runs_root / v, args.checkpoint)
            )
            for k, v in parts.items()
        }
        policy = SkillSwitcher(policies)
        run_id = args.name or "separate"
    elif args.run:
        policy = LoadedPPO(checkpoint_dir(runs_root / args.run, args.checkpoint))
        run_id = args.run
    else:
        policy = COMMAND_BASELINES[args.baseline]()
        run_id = f"hs-baseline-{args.baseline}"
    out_dir = runs_root / run_id
    if args.checkpoint not in ("final",):
        out_dir = out_dir / f"eval_{args.checkpoint}"
    summary = evaluate_homestride(policy, run_id, args.suite, out_dir)
    if not args.run and run_id not in {r["experiment_id"] for r in read_ledger(args.ledger)}:
        what = (
            f"no-learning reference on HomeStride-v0: {args.baseline}"
            if args.baseline
            else f"separate per-skill policies behind a command switcher: {args.switcher}"
        )
        append_ledger(
            args.ledger,
            {
                "experiment_id": run_id,
                "date": ledger_date(),
                "hypothesis": what,
                "code_commit": code_commit(),
                "seed": 0,
                "hardware": hardware_summary(),
                "validation_tier": summary["tier"],
                "training_steps": 0,
                "wall_time": f"{summary['eval_wall_time_s']:.1f}",
                "metrics_path": str(out_dir / f"hs_eval_{args.suite}.json"),
                "artifact_path": "",
                "outcome": "evaluated",
                "notes": f"suite {args.suite}",
            },
        )
    print(
        json.dumps(
            {
                "run_id": run_id,
                "suite": args.suite,
                "dev_score": round(summary["dev_score"], 4),
                "success": {k: v["successes"] for k, v in summary["scenarios"].items()},
                "flags": [f["flag"] for f in summary["hacking_flags"]],
            }
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m robot_learning.evaluate",
        description="Evaluate a trained run or a baseline on a suite.",
    )
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", help="run id under --runs-root")
    group.add_argument("--baseline", help="random, zero, pd_stand (Humanoid-v5) or pd_hold")
    group.add_argument(
        "--switcher",
        help="HomeStride per-skill runs: stand=RUN,walk_0.5=RUN,walk_1.0=RUN",
    )
    ap.add_argument("--name", help="run id for --switcher results")
    ap.add_argument("--suite", default="nominal")
    ap.add_argument("--checkpoint", default="final", help="final, latest or step_N")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--runs-root", default=str(RUNS))
    ap.add_argument("--ledger", default=str(LEDGER))
    ap.add_argument("--check-reload", action="store_true")
    args = ap.parse_args(argv)
    runs_root = Path(args.runs_root)
    from robot_learning.evaluation.command_eval import SUITES as HS_SUITES

    if args.suite in HS_SUITES:
        return _homestride_main(args, runs_root)
    if args.baseline and args.baseline not in BASELINES:
        ap.error(f"--baseline must be one of {sorted(BASELINES)} for suite {args.suite}")

    if args.run:
        from robot_learning.policies.ppo import LoadedPPO

        run_dir = runs_root / args.run
        ckpt = run_dir / (
            "final" if args.checkpoint == "final" else f"checkpoints/{args.checkpoint}"
        )
        meta = run_dir / "run.json"
        policy_name = json.loads(meta.read_text())["config"]["name"] if meta.exists() else "ppo"
        summary = evaluate_policy(
            LoadedPPO(ckpt),
            args.run,
            policy_name,
            args.suite,
            run_dir / "telemetry.duckdb",
            args.max_steps,
        )
        summary["checkpoint"] = str(ckpt)
        if args.check_reload:
            summary["reload_parity"] = reload_parity(ckpt)
        out = run_dir / f"eval_{args.suite}.json"
    else:
        run_id = f"baseline-{args.baseline}"
        run_dir = runs_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        summary = evaluate_policy(
            BASELINES[args.baseline](),
            run_id,
            args.baseline,
            args.suite,
            run_dir / "telemetry.duckdb",
            args.max_steps,
            kind="baseline",
        )
        out = run_dir / f"eval_{args.suite}.json"
        if run_id not in {r["experiment_id"] for r in read_ledger(args.ledger)}:
            append_ledger(
                args.ledger,
                {
                    "experiment_id": run_id,
                    "date": ledger_date(),
                    "hypothesis": f"no-learning reference: {args.baseline}",
                    "code_commit": code_commit(),
                    "seed": 0,
                    "hardware": hardware_summary(),
                    "validation_tier": suite_tier(args.suite),
                    "training_steps": 0,
                    "wall_time": f"{summary['eval_wall_time_s']:.1f}",
                    "metrics_path": str(out),
                    "artifact_path": "",
                    "outcome": "evaluated",
                    "notes": f"suite {args.suite}",
                },
            )
    out.write_text(json.dumps(summary, indent=2))
    print(
        json.dumps(
            {k: summary[k] for k in ("run_id", "suite", "episodes", "falls")}
            | {
                "mean_return": round(summary["return"]["mean"], 1),
                "seconds_upright": round(summary["seconds_upright"], 2),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

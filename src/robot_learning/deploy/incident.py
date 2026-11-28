"""Sensor-delay incident: reproduce, isolate, fix, check, all through the exported runtime.

    python -m robot_learning.deploy.incident reproduce --runs hs_long_kl8-s0,hs_long_kl8-s1
    python -m robot_learning.deploy.incident isolate   --runs ... --delay 2
    python -m robot_learning.deploy.incident fix       --runs ... --delay 2

Every episode runs the ONNX policy (``runs/<id>/export/policy.onnx``) through
``deploy.runtime.run_episode`` on the held-out stand and walk_0.5 scenarios (30 episodes each,
the evaluator's seeds), so a delay-free row is the same episode the held-out evaluation scored.

``reproduce`` delays every sensor group by 0 to 3 control steps (0 to 45 ms). ``isolate`` delays
one group at a time by ``--delay`` steps and also all groups but one. ``fix`` compares, at the
same delay, no compensation, joint and IMU compensation (``ObservationPipeline(compensate=True)``)
and the freshness guard (the safety monitor's maximum observation age set to the largest delay
the reproduction showed the policy tolerates, so a later packet stops the robot instead of
feeding it stale data). The decision rule, written before the fix runs: compensation is adopted
when it raises pooled success at the injected delay by at least 10 points over no
compensation and costs no more than 2 points at zero delay.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from robot_learning.common.paths import REPORTS, RUNS
from robot_learning.deploy.runtime import (
    SENSOR_GROUPS,
    ObservationPipeline,
    run_episode,
)
from robot_learning.envs.backend import SafetyLimits
from robot_learning.envs.command import CONTROL_DT, CommandHumanoidEnv
from robot_learning.evaluation.command_eval import scenario_seeds
from robot_learning.evaluation.metrics import bootstrap_ci

SCENARIOS = ("stand", "walk_0.5")
OUT = REPORTS / "step4" / "incident"


def run_condition(
    run_id: str,
    condition: str,
    delays: dict[str, int],
    compensate: bool = False,
    max_age_s: float | None = None,
    episodes: int = 30,
    runs_root: Path = RUNS,
) -> list[dict[str, Any]]:
    from robot_learning.export import load_bundle

    policy = load_bundle(runs_root / run_id / "export")
    env = CommandHumanoidEnv(mode="scenario")
    limits = SafetyLimits() if max_age_s is None else SafetyLimits(max_telemetry_age_s=max_age_s)
    rows = []
    for scenario in SCENARIOS:
        for seed in scenario_seeds("heldout", scenario)[:episodes]:
            pipe = ObservationPipeline(dict(delays), compensate)
            res = run_episode(policy, env, scenario, seed, pipe, limits)
            row = res.row()
            row.update(run_id=run_id, condition=condition, compensate=compensate)
            row["delay_ms"] = 1000 * CONTROL_DT * max([0, *delays.values()])
            rows.append(row)
    env.close()
    return rows


def summarise(frame: pd.DataFrame) -> list[dict[str, Any]]:
    out = []
    for (cond, scen), g in frame.groupby(["condition", "scenario"], sort=False):
        succ = g["success"].to_numpy(dtype=float)
        lo, hi = bootstrap_ci(succ)
        per_seed = g.groupby("run_id")["success"].mean().round(4).to_dict()
        out.append(
            {
                "condition": cond,
                "scenario": scen,
                "episodes": int(len(g)),
                "successes": int(succ.sum()),
                "success_rate": float(succ.mean()),
                "success_ci95": [lo, hi],
                "falls": int(g["fell"].sum()),
                "stops": int(g["stop_reason"].notna().sum()),
                "mean_seconds": float(g["seconds"].mean()),
                "per_seed_success": per_seed,
            }
        )
    return out


def pooled(frame: pd.DataFrame, condition: str) -> float:
    g = frame[frame["condition"] == condition]
    return float(g["success"].mean()) if len(g) else float("nan")


def conditions_for(stage: str, delay: int, tolerated: int) -> list[tuple[str, dict, bool, Any]]:
    groups = list(SENSOR_GROUPS)
    if stage == "reproduce":
        return [(f"all_{k}", dict.fromkeys(groups, k), False, None) for k in range(4)]
    if stage == "isolate":
        out = [(f"only_{g}_{delay}", {g: delay}, False, None) for g in groups]
        out += [
            (f"all_but_{g}_{delay}", {h: delay for h in groups if h != g}, False, None)
            for g in groups
        ]
        return out
    if stage == "fix":
        every = dict.fromkeys(groups, delay)
        age = (tolerated + 0.5) * CONTROL_DT
        return [
            ("fix_none_0", {}, False, None),
            ("fix_comp_0", {}, True, None),
            (f"fix_none_{delay}", every, False, None),
            (f"fix_comp_{delay}", every, True, None),
            (f"fix_guard_{delay}", every, False, age),
            # per-group checks of the compensation: does it help where it applies?
            (f"fix_comp_imu_{delay}", {"imu": delay}, True, None),
            (f"fix_comp_joints_{delay}", {"joints": delay}, True, None),
        ]
    raise ValueError(stage)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m robot_learning.deploy.incident", description=__doc__
    )
    ap.add_argument("stage", choices=["reproduce", "isolate", "fix"])
    ap.add_argument("--runs", required=True, help="comma list of run ids with an ONNX export")
    ap.add_argument("--delay", type=int, default=2, help="injected delay in control steps")
    ap.add_argument("--tolerated", type=int, default=1, help="largest harmless delay (steps)")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--only", help="comma list of condition names to run (default all)")
    ap.add_argument("--runs-root", type=Path, default=RUNS)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    conds = conditions_for(args.stage, args.delay, args.tolerated)
    if args.only:
        keep = set(args.only.split(","))
        conds = [c for c in conds if c[0] in keep]
    if not conds:
        ap.error("no condition matches --only for this stage and --delay")
    rows = []
    for run_id in args.runs.split(","):
        for name, delays, comp, age in conds:
            rows += run_condition(run_id, name, delays, comp, age, args.episodes, args.runs_root)
    frame = pd.DataFrame(rows)
    tag = f"{args.stage}_{args.only.replace(',', '+')}" if args.only else args.stage
    csv_path = args.out / f"{tag}.csv"
    if csv_path.exists():  # several invocations (machines, seeds) append to one table
        frame = pd.concat([pd.read_csv(csv_path), frame], ignore_index=True)
        frame = frame.drop_duplicates(["run_id", "condition", "scenario", "scenario_seed"])
    frame.to_csv(csv_path, index=False)
    summary = {
        "stage": args.stage,
        "runs": sorted(frame["run_id"].unique().tolist()),
        "conditions": summarise(frame),
        "pooled_success": {c: pooled(frame, c) for c in frame["condition"].unique()},
    }
    (args.out / f"{tag}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["pooled_success"], indent=2))
    return 0


def decide(fix: dict[str, float], delay: int) -> dict[str, Any]:
    """Apply the adoption rule written in the module docstring."""
    gain = fix[f"fix_comp_{delay}"] - fix[f"fix_none_{delay}"]
    cost = fix["fix_none_0"] - fix["fix_comp_0"]
    return {
        "gain_points": round(100 * gain, 1),
        "cost_points_at_zero_delay": round(100 * cost, 1),
        "adopt_compensation": bool(gain >= 0.10 and cost <= 0.02),
    }


if __name__ == "__main__":
    raise SystemExit(main())

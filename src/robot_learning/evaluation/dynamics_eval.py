"""Evaluation under changed dynamics and sensing (validation tier S2 for everything off nominal).

    python -m robot_learning.evaluation.dynamics_eval --run hs_dr_kl-s0
    python -m robot_learning.evaluation.dynamics_eval --baseline pd_hold
    python -m robot_learning.evaluation.dynamics_eval --run hs_dr_kl-s0 --sobol 32

Conditions (written before any policy was scored):

    nominal         stock dynamics, no sensor corruption (S1)
    train_range     every parameter drawn from its training range (S2: unseen draws)
    heldout_all     every parameter drawn from its held-out band, outside the training range (S2)
    heldout_<p>     only parameter p drawn from its held-out band, the rest nominal (S2)

Scenarios are the step-two stand, walk_0.5 and walk_1.0 with their success rules. The first three
conditions use 30 episodes per scenario, the eleven one-at-a-time conditions 10 per scenario.
Scenario seeds start at 5,000,000 and are never used for training; the one-at-a-time conditions
reuse the first ten nominal seeds of each scenario so they pair with nominal episodes. The
dynamics of an episode depend only on its condition and scenario seed, so every policy meets
exactly the same robots
and comparisons are paired episode by episode.

The randomisation gate compares success on ``heldout_all`` (randomised minus nominal-only, in
points). Success is near zero for every policy so far, so upright seconds (capped at the
scenario's 10 s window) are reported next to it as the continuous measure.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from robot_learning.common.paths import RUNS
from robot_learning.evaluation import command_eval as ce
from robot_learning.physics import randomization as rz

SCENARIOS = ("stand", "walk_0.5", "walk_1.0")
SEED0 = 5_000_000
MAIN_CONDITIONS = ("nominal", "train_range", "heldout_all")
ONE_AT_A_TIME = tuple(f"heldout_{p}" for p in rz.PARAMS)
CONDITIONS = MAIN_CONDITIONS + ONE_AT_A_TIME
EPISODES = {c: 30 for c in MAIN_CONDITIONS} | {c: 10 for c in ONE_AT_A_TIME}
UPRIGHT_CAP_S = 10.0


def condition_seeds(condition: str, scenario: str) -> list[int]:
    """One-at-a-time conditions reuse the first 10 nominal seeds, so each of their episodes
    starts from exactly the same initial state as a nominal episode (paired comparison)."""
    if condition in ONE_AT_A_TIME:
        return condition_seeds("nominal", scenario)[: EPISODES[condition]]
    ci, si = CONDITIONS.index(condition), SCENARIOS.index(scenario)
    start = SEED0 + 100_000 * ci + 1_000 * si
    return [start + i for i in range(EPISODES[condition])]


def condition_dynamics(condition: str, seed: int) -> rz.Dynamics:
    rng = np.random.default_rng([seed, 11])
    if condition == "nominal":
        return rz.Dynamics(seed=seed)
    if condition == "train_range":
        return rz.sample(rng, "train", seed=seed)
    if condition == "heldout_all":
        return rz.sample(rng, "heldout", seed=seed)
    if condition.startswith("heldout_"):
        return rz.sample(rng, "heldout", only=(condition.removeprefix("heldout_"),), seed=seed)
    raise KeyError(f"unknown condition {condition!r}")


def tier(condition: str) -> str:
    return "S1" if condition == "nominal" else "S2"


def run_episode(policy, env, scenario: str, seed: int, dyn: rz.Dynamics) -> dict[str, Any]:
    env.dynamics = dyn
    try:
        ep = ce.run_scenario_episode(policy, env, scenario, seed)
    finally:
        env.dynamics = None
    ep["upright_s"] = min(ep["seconds"], UPRIGHT_CAP_S)
    ep.update({p: float(dyn[p]) for p in rz.PARAMS})
    return ep


def run_conditions(policy, conditions: tuple[str, ...] = CONDITIONS) -> pd.DataFrame:
    from robot_learning.envs.command import CommandHumanoidEnv

    env = CommandHumanoidEnv(mode="scenario")
    rows = []
    for cond in conditions:
        for sc in SCENARIOS:
            for seed in condition_seeds(cond, sc):
                ep = run_episode(policy, env, sc, seed, condition_dynamics(cond, seed))
                ep["condition"] = cond
                ep["tier"] = tier(cond)
                rows.append(ep)
    env.close()
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Sobol design for the data analyst
# --------------------------------------------------------------------------------------------

SOBOL_SCENARIO = "walk_0.5"
SOBOL_SEED0 = 6_000_000


def sobol_problem() -> dict[str, Any]:
    """The full span the policies are judged on: held-out band edges on both sides."""
    bounds = []
    for p in rz.PARAMS:
        lo, hi = rz.HELDOUT_BANDS[p]
        if p in rz.INTEGER:
            hi = hi + 0.499  # rounded later, so 2 keeps the same width as 0 and 1
            lo = lo - 0.499
        bounds.append([lo, hi])
    return {"num_vars": len(rz.PARAMS), "names": list(rz.PARAMS), "bounds": bounds}


def sobol_design(n: int, seed: int = 0) -> np.ndarray:
    from SALib.sample import sobol as sobol_sample

    return sobol_sample.sample(sobol_problem(), n, calc_second_order=False, seed=seed)


def run_sobol(policy, n: int) -> pd.DataFrame:
    from robot_learning.envs.command import CommandHumanoidEnv

    X = sobol_design(n)
    env = CommandHumanoidEnv(mode="scenario")
    rows = []
    for i, x in enumerate(X):
        vals = {}
        for p, v in zip(rz.PARAMS, x, strict=True):
            vals[p] = float(np.clip(round(v), 0, None)) if p in rz.INTEGER else float(max(v, 0.0))
        # one fixed start state for every design row: Sobol indices assume the output is a
        # deterministic function of the inputs. A first pass gave each row its own start seed,
        # and the start-state noise swamped the parameters (every total index came out near 1
        # with intervals of +-0.5 to 0.8).
        seed = SOBOL_SEED0
        ep = run_episode(policy, env, SOBOL_SCENARIO, seed, rz.Dynamics(vals, seed, "fixed"))
        ep["design_row"] = i
        rows.append(ep)
    env.close()
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------------


def summarize(frame: pd.DataFrame) -> dict[str, Any]:
    from robot_learning.evaluation.metrics import bootstrap_ci

    out: dict[str, Any] = {}
    for (cond, sc), g in frame.groupby(["condition", "scenario"], sort=False):
        succ = g["success"].to_numpy(dtype=float)
        up = g["upright_s"].to_numpy(dtype=float)
        out.setdefault(cond, {})[sc] = {
            "episodes": int(len(g)),
            "successes": int(succ.sum()),
            "success_rate": float(succ.mean()),
            "success_ci95": list(bootstrap_ci(succ)),
            "falls": int(g["fell"].sum()),
            "upright_s": float(up.mean()),
            "upright_s_ci95": list(bootstrap_ci(up)),
            "survive_3s": float((up >= 3.0).mean()),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m robot_learning.evaluation.dynamics_eval",
        description="Evaluate a HomeStride policy under nominal, randomised and held-out dynamics.",
    )
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--run", help="run id under runs/ (uses its final checkpoint)")
    who.add_argument("--baseline", choices=["pd_hold", "zero", "random"])
    ap.add_argument("--runs-root", default=str(RUNS))
    ap.add_argument("--conditions", default="all", help="comma list or 'all'")
    ap.add_argument("--sobol", type=int, default=0, help="Saltelli base sample size (0 = skip)")
    args = ap.parse_args(argv)

    from robot_learning.policies.command_baselines import COMMAND_BASELINES
    from robot_learning.policies.ppo import LoadedPPO

    runs_root = Path(args.runs_root)
    if args.run:
        policy = LoadedPPO(runs_root / args.run / "final")
        run_id = args.run
    else:
        policy = COMMAND_BASELINES[args.baseline]()
        run_id = f"hs-baseline-{args.baseline}"
    out_dir = runs_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = CONDITIONS if args.conditions == "all" else tuple(args.conditions.split(","))
    t0 = time.perf_counter()
    if args.sobol:
        frame = run_sobol(policy, args.sobol)
        frame.insert(0, "run_id", run_id)
        frame.to_csv(out_dir / "dyn_sobol.csv", index=False)
        print(json.dumps({"run_id": run_id, "sobol_rows": len(frame)}))
        return 0
    frame = run_conditions(policy, conds)
    frame.insert(0, "run_id", run_id)
    frame.to_csv(out_dir / "dyn_eval.csv", index=False)
    summary = {
        "run_id": run_id,
        "conditions": summarize(frame),
        "episodes": int(len(frame)),
        "eval_wall_time_s": time.perf_counter() - t0,
    }
    (out_dir / "dyn_eval.json").write_text(json.dumps(summary, indent=2))
    main_view = {
        c: round(float(frame[frame.condition == c]["upright_s"].mean()), 3)
        for c in MAIN_CONDITIONS
        if c in set(frame.condition)
    }
    print(json.dumps({"run_id": run_id, "episodes": len(frame), "upright_s": main_view}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

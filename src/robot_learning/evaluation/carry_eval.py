"""Closed-loop evaluation of HomeCarry learners on fixed scenario seeds at several assist caps.

Agents: a saved policy (``runs/<id>/final.pt`` or a checkpoint), ``expert`` (the expert's arm
logic over the same frozen low level), ``ready`` (arms held at the ready posture: the
no-learning baseline) and ``random`` (uniform actions). Every episode is the whole task from
t 0 (stage ``full``) unless asked otherwise, scored by the written rule. Rows are cached in
``runs/step8/eval/<agent>.jsonl`` keyed by split, stage, cap and scenario seed, so a rerun only
adds what is missing.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..envs.carry import SEED_BASE, CarryScene, sample_scenario
from ..envs.carry_learn import (
    POOL_DIR,
    STAGES,
    CarryLearnEnv,
    leg_schedule,
    make_plan,
    pool_path,
)
from ..motion.carry_expert import ExpertConfig

EVAL_DIR = Path("runs/step8/eval")
CAPS = (0.25, 0.15, 0.1, 0.0)


def ensure_legs(seed: int, band: str, mode: str = "carry", hold: float = 0.6) -> None:
    """Cache the open-loop leg schedule of an evaluation scenario (no expert run, no state)."""
    p = pool_path(seed, mode, hold)
    if p.exists():
        return
    sc = sample_scenario(seed, band)
    scene = CarryScene(sc)
    scene.reset()
    plan = make_plan(sc, mode, hold)
    legs, q0 = leg_schedule(scene, plan, ExpertConfig())
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(
            {
                "seed": seed,
                "mode": mode,
                "hold": hold,
                "legs": legs,
                "q0": q0,
                "snapshots": {},
                "q_arm_ref": None,
                "summary": None,
            },
            f,
        )
    tmp.replace(p)


def _agent(agent: str, n_act: int):
    if agent in ("expert", "ready", "random"):
        return None
    from ..policies.carry_rl import Policy

    path = Path(agent)
    if path.is_dir():
        path = path / "final.pt"
    return Policy.load(path)


def episode(
    agent: str,
    seed: int,
    band: str,
    cap: float,
    stage: str = "full",
    policy=None,
    rng_seed: int = 0,
) -> dict:
    leg = policy is not None and policy.net.log_std.shape[0] > 14
    env = CarryLearnEnv(
        stage=stage, band=band, assist_cap=cap, leg_residual=0.1 if leg else 0.0, rng_seed=rng_seed
    )
    env.want_expert = agent == "expert"
    rng = np.random.default_rng(rng_seed)
    t0 = time.perf_counter()
    obs, _ = env.reset(seed=rng_seed, options={"stage": stage, "scenario_seed": seed})
    done = False
    while not done:
        if agent == "expert":
            obs, _, te, tr, info = env.step(np.zeros(env.n_act), arm_targets=env.expert_target)
        elif agent == "ready":
            obs, _, te, tr, info = env.step(np.zeros(env.n_act))
        elif agent == "random":
            obs, _, te, tr, info = env.step(rng.uniform(-1, 1, env.n_act))
        else:
            obs, _, te, tr, info = env.step(policy(obs))
        done = te or tr
    s = info["episode_summary"]
    bpos, _ = env.scene.box_pose()
    on_dest = env.last_info.box_table == env.monitor.dest
    s["place_error_m"] = (
        float(np.linalg.norm(bpos[:2] - env.plan.place_target)) if on_dest else None
    )
    s["wall_s"] = time.perf_counter() - t0
    s["sim_s"] = s["steps"] * 0.02
    return s


_POLICY = {}


def _job(args) -> dict:
    agent, seed, band, split, cap, stage = args
    if agent not in _POLICY:
        _POLICY[agent] = _agent(agent, 14)
    stg = STAGES[stage]
    ensure_legs(seed, band, stg.mode, stg.hold)
    s = episode(agent, seed, band, cap, stage, _POLICY[agent], rng_seed=seed)
    return {"agent": agent, "split": split, "cap": cap, "seed": seed, **s}


def agent_key(agent: str) -> str:
    return agent.replace("runs/", "").replace("/", "__").replace(".pt", "")


def evaluate(
    agents: list[str],
    split: str,
    n: int,
    caps,
    stage: str = "full",
    procs: int = 2,
    offset: int = 0,
) -> list[dict]:
    band = "heldout" if split == "heldout" else "nominal"
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [SEED_BASE[split] + offset + i for i in range(n)]
    done: dict[str, set] = {}
    for a in agents:
        f = EVAL_DIR / f"{agent_key(a)}.jsonl"
        rows = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
        done[a] = {(r["split"], r["stage"], r["cap"], r["seed"]) for r in rows}
    jobs = [
        (a, s, band, split, c, stage)
        for a in agents
        for c in caps
        for s in seeds
        if (split, stage, c, s) not in done[a]
    ]
    # legs first, once per scenario, so workers do not race on the same file
    for s in seeds:
        ensure_legs(s, band, STAGES[stage].mode, STAGES[stage].hold)
    out = []

    def record(r: dict) -> None:
        out.append(r)
        with (EVAL_DIR / f"{agent_key(r['agent'])}.jsonl").open("a") as f:
            f.write(json.dumps(r) + "\n")

    if jobs:
        if procs == 1:
            for job in jobs:
                record(_job(job))
        else:
            with Pool(procs) as p:
                for r in p.imap_unordered(_job, jobs, chunksize=1):
                    record(r)
    return out


def load_rows(agent: str) -> list[dict]:
    f = EVAL_DIR / f"{agent_key(agent)}.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="robot_learning.evaluation.carry_eval")
    ap.add_argument("agents", nargs="+")
    ap.add_argument("--split", default="nominal")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--caps", default="0.25")
    ap.add_argument("--stage", default="full")
    ap.add_argument("--procs", type=int, default=int(os.environ.get("HOMESKILL_PROCS", "2")))
    a = ap.parse_args(argv)
    caps = [float(c) for c in a.caps.split(",")]
    rows = evaluate(a.agents, a.split, a.n, caps, a.stage, a.procs)
    print(json.dumps({"episodes": len(rows), "success": sum(r["success"] for r in rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

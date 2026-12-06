"""Reset pool and demonstrations for step eight, recorded by running the expert in the learning
env (so observations and labels are exactly what the learners see).

For each training scenario seed and each of the three plans (pick-place, pick-place with a 4 s
hold, full carry) the expert runs once from t 0. Saved per (seed, plan): the cached leg
schedule, the crouch start state, expert snapshots at every phase start (the resets of the
curriculum stages), the expert's arm joint trajectory (the reference of the tracking reward)
and the run summary. The demonstration arrays (observation, normalised expert arm targets,
phase, time) go to ``runs/step8/demos/``. Labels from failed runs are kept but flagged; BC uses
the successful ones only, as in step seven.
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

from ..envs.carry_learn import (
    FROM_START,
    PLAN_KEYS,
    POOL_DIR,
    CarryLearnEnv,
    pool_path,
    run_expert,
)

TRAIN_SEED = 7_300_000  # same split as the step-seven demonstrations
DEV_SEED = 7_100_000  # dev scenarios: stage starts for evaluation only, never trained on
DEMO_DIR = Path("runs/step8/demos")
DEV_DEMO_DIR = Path("runs/step8/demos_dev")


def build_one(args: tuple) -> dict:
    seed, mode, hold = args[:3]
    demo_dir = Path(args[3]) if len(args) > 3 else DEMO_DIR
    t0 = time.perf_counter()
    env = CarryLearnEnv(stage=FROM_START[(mode, hold)], assist_cap=0.25)
    scene, plan, legs, q0, _ = env._scene_for(seed, mode, hold)
    out = run_expert(env, seed, FROM_START[(mode, hold)], record=True, rng_seed=seed)
    entry = {
        "seed": seed,
        "mode": mode,
        "hold": hold,
        "legs": legs,
        "q0": q0,
        "snapshots": out["snapshots"],
        "q_arm_ref": out["q_arm_ref"],
        "summary": out["summary"],
    }
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    with pool_path(seed, mode, hold).open("wb") as f:
        pickle.dump(entry, f)
    demo_dir.mkdir(parents=True, exist_ok=True)
    demo = out["demo"]
    np.savez_compressed(
        demo_dir / f"{seed}_{mode}_{hold:.1f}.npz",
        success=np.array(out["summary"]["success"]),
        **demo,
    )
    wall = time.perf_counter() - t0
    s = out["summary"]
    return {
        "seed": seed,
        "mode": mode,
        "hold": hold,
        "success": s["success"],
        "failure": s["failure"],
        "steps": s["steps"],
        "expert_wall_s": wall,
    }


def build_pool(n: int, procs: int, split: str = "train") -> list[dict]:
    base, demo_dir = (TRAIN_SEED, DEMO_DIR) if split == "train" else (DEV_SEED, DEV_DEMO_DIR)
    jobs = [(base + i, m, h, str(demo_dir)) for i in range(n) for (m, h) in sorted(PLAN_KEYS)]
    with Pool(procs) as p:
        rows = p.map(build_one, jobs, chunksize=1)
    return rows


def pool_seeds(mode: str, hold: float, success_only: bool = True) -> list[int]:
    rows = [json.loads(x) for x in Path("runs/step8/pool_manifest.jsonl").read_text().splitlines()]
    return sorted(
        r["seed"]
        for r in rows
        if r["mode"] == mode and r["hold"] == hold and (r["success"] or not success_only)
    )


def train_seeds() -> list[int]:
    """Training scenarios: seeds where the expert succeeded on all three plans, so every
    curriculum stage has a recorded start state and an expert reference."""
    sets = [set(pool_seeds(m, h)) for (m, h) in sorted(PLAN_KEYS)]
    return sorted(set.intersection(*sets))


def load_demos(success_only: bool = True) -> dict[str, np.ndarray]:
    obs, act, ph, key = [], [], [], []
    good = set(train_seeds()) if success_only else set()
    for f in sorted(DEMO_DIR.glob("*.npz")):
        z = np.load(f)
        seed = int(f.stem.split("_")[0])
        if success_only and (not bool(z["success"]) or seed not in good):
            continue
        obs.append(z["obs"])
        act.append(z["action"])
        ph.append(z["phase"])
        key += [f.stem] * len(z["obs"])
    return {
        "obs": np.concatenate(obs),
        "action": np.concatenate(act),
        "phase": np.concatenate(ph),
        "episode": np.array(key),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="robot_learning.policies.carry_data")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--split", default="train", choices=["train", "dev"])
    ap.add_argument("--procs", type=int, default=int(os.environ.get("HOMESKILL_PROCS", "2")))
    a = ap.parse_args(argv)
    rows = build_pool(a.n, a.procs, a.split)
    Path("runs/step8").mkdir(parents=True, exist_ok=True)
    name = "pool_manifest.jsonl" if a.split == "train" else "pool_manifest_dev.jsonl"
    Path("runs/step8", name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps({"runs": len(rows), "success": sum(r["success"] for r in rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

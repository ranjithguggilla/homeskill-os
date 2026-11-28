"""A small synthetic analysis database with the real schema, for the SQL assistant tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from robot_learning.common import telemetry
from robot_learning.physics import randomization as rz

RUNS = [
    "hs_dr_kl-s0",
    "hs_dr_kl-s1",
    "hs_dr_kl-s2",
    "hs_unified_kl-s0",
    "hs_unified_kl-s1",
    "hs_unified_kl-s2",
]


def make_db(path: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    con = telemetry.connect(path)
    con.execute("DROP TABLE eval_episodes; DROP TABLE train_terms")
    for i, r in enumerate(RUNS):
        telemetry.start_run(
            con,
            r,
            kind="ppo",
            policy=r.split("-")[0],
            env_id="HomeStride-v0",
            seed=i % 3,
            hardware="x86_64 2cpu" if i < 4 else "aarch64 4cpu",
        )
        telemetry.finish_run(
            con,
            r,
            total_timesteps=921600 + i,
            wall_time_s=100.0 * (i + 1),
            status="finished" if i != 2 else "budget_stopped",
        )
        for t in range(1, 6):
            telemetry.log_train_row(
                con,
                r,
                {
                    "timesteps": t * 204800,
                    "wall_time_s": t * 10.0,
                    "fps": 400 + i,
                    "ep_rew_mean": float(rng.normal(100, 10)),
                    "ep_len_mean": 100.0,
                    "approx_kl": float(rng.uniform(0.005, 0.05)),
                    "clip_fraction": float(rng.random()),
                    "entropy_loss": float(rng.normal(-5, 1)),
                    "value_loss": 1.0,
                    "policy_gradient_loss": 0.0,
                    "explained_variance": float(rng.random()),
                    "std": 0.3,
                    "learning_rate": float(rng.uniform(1e-5, 1e-3)),
                },
            )
        rows = []
        for _ in range(60):
            d = rz.sample(rng, "train")
            rows.append(
                {
                    "timesteps": int(rng.integers(0, 921600)),
                    "stage": str(rng.choice(["stand", "slow_walk", "rough_and_push"])),
                    "length": int(rng.integers(20, 300)),
                    "fell": bool(rng.random() < 0.9),
                    "rms_speed_err": float(rng.random()),
                    **d.values,
                }
            )
        telemetry.log_train_episodes(con, r, rows)
    con.execute("ALTER TABLE runs DROP COLUMN started_at; ALTER TABLE runs DROP COLUMN finished_at")
    dyn = []
    for r in RUNS + ["hs-baseline-pd_hold"]:
        arm = "randomised" if "dr" in r else ("pd_hold" if "pd" in r else "nominal_only")
        for cond in ("nominal", "train_range", "heldout_all", "heldout_payload_kg"):
            for sc in ("stand", "walk_0.5", "walk_1.0"):
                for k in range(4):
                    d = rz.sample(rng, "heldout" if "heldout" in cond else "train")
                    up = float(rng.uniform(0.5, 10))
                    dyn.append(
                        {
                            "run_id": r,
                            "arm": arm,
                            "seed": int(r[-1]) if r[-1].isdigit() else 0,
                            "condition": cond,
                            "tier": "S2",
                            "scenario": sc,
                            "scenario_seed": 5_000_000 + k,
                            "seconds": up,
                            "upright_s": up,
                            "fell": bool(up < 9),
                            "success": bool(up > 9.5),
                            "rms_speed_err": float(rng.random()),
                            "episode_return": float(rng.normal(50, 5)),
                            **d.values,
                        }
                    )
    con.register("f", pd.DataFrame(dyn))
    con.execute("CREATE TABLE dyn_episodes AS SELECT * FROM f")
    con.unregister("f")
    sob = pd.DataFrame(
        [
            {
                "run_id": r,
                "arm": "x",
                "seed": int(r[-1]),
                "design_row": j,
                "upright_s": float(rng.uniform(0, 5)),
                "fell": bool(rng.random() < 0.8),
                **rz.sample(rng, "train").values,
            }
            for r in RUNS[:2]
            for j in range(10)
        ]
    )
    con.register("f", sob)
    con.execute("CREATE TABLE sobol_episodes AS SELECT * FROM f")
    con.unregister("f")
    params = pd.DataFrame(
        [
            {
                "case_seed": c,
                "param": p,
                "experiment": e,
                "hidden": 1.0,
                "estimate": 1.0,
                "grid_estimate": 1.0,
                "abs_error": float(rng.random()),
                "grid_abs_error": 0.5,
                "visible": True,
            }
            for c in (1, 2)
            for p, e in (
                ("mass_scale", "gantry"),
                ("friction_scale", "drag"),
                ("payload_kg", "floor"),
            )
        ]
    )
    traces = pd.DataFrame(
        [
            {"case_seed": c, "trace": t, "model": m, "rms": float(rng.random())}
            for c in (1, 2)
            for t in ("gantry_steps", "floor_multisine")
            for m in ("nominal", "grid", "fitted", "true")
        ]
    )
    for name, frame in (("sysid_params", params), ("sysid_traces", traces)):
        con.register("f", frame)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM f")
        con.unregister("f")
    con.close()
    return path

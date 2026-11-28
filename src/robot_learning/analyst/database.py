"""The step-three analysis database: one DuckDB file the analyst and the SQL assistant read.

Tables

    runs, train_metrics, train_episodes   merged from the per-run telemetry databases
    dyn_episodes      one row per dynamics-evaluation episode (dynamics_eval.py), with arm
                      (randomised, nominal_only, pd_hold) and training seed
    sobol_episodes    one row per Sobol design point
    sysid_params      one row per (hidden case, parameter): truth, grid and fitted estimates,
                      absolute error, and whether its own experiment could see it
    sysid_traces      one row per (hidden case, held-out trace, model): RMS trace error
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from robot_learning.common import telemetry
from robot_learning.physics import sysid as sid

ARMS = (
    ("hs_dr_kl-", "randomised"),
    ("hs_unified_kl-", "nominal_only"),
    ("hs-baseline-pd_hold", "pd_hold"),
)
PARAM_EXPERIMENT = {
    **{p: "gantry" for p in sid.GANTRY_PARAMS},
    **{p: "drag" for p in sid.DRAG_PARAMS},
    **{p: "floor" for p in sid.FLOOR_PARAMS},
}


def arm_of(run_id: str) -> str:
    for prefix, arm in ARMS:
        if run_id.startswith(prefix):
            return arm
    return "other"


def seed_of(run_id: str) -> int:
    tail = run_id.rsplit("-s", 1)
    return int(tail[1]) if len(tail) == 2 and tail[1].isdigit() else 0


def sysid_frames(sysid: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    prow, trow = [], []
    for case in sysid["cases"]:
        for p in sid.ALL_PARAMS:
            exp_name = PARAM_EXPERIMENT[p]
            prow.append(
                {
                    "case_seed": case["case_seed"],
                    "param": p,
                    "experiment": exp_name,
                    "hidden": case["hidden"][p],
                    "estimate": case["estimate"][p],
                    "grid_estimate": case["grid_estimate"][p],
                    "abs_error": case["abs_error"][p],
                    "grid_abs_error": case["grid_abs_error"][p],
                    "visible": bool(case["sensitivity"][exp_name]["visible"][p]),
                }
            )
        for model, traces in case["heldout_rms"].items():
            for trace, value in traces.items():
                trow.append(
                    {"case_seed": case["case_seed"], "trace": trace, "model": model, "rms": value}
                )
    return pd.DataFrame(prow), pd.DataFrame(trow)


def build(
    out: str | Path,
    runs_root: str | Path,
    run_ids: list[str],
    sysid_path: str | Path | None = None,
) -> Path:
    out = Path(out)
    if out.exists():
        out.unlink()
    runs_root = Path(runs_root)
    telemetry.merge_into(
        out, [runs_root / r / "telemetry.duckdb" for r in run_ids if r.startswith("hs_")]
    )
    con = duckdb.connect(str(out))
    for table in ("eval_episodes", "train_terms"):
        con.execute(f"DROP TABLE IF EXISTS {table}")
    con.execute(
        "ALTER TABLE runs DROP COLUMN IF EXISTS started_at; "
        "ALTER TABLE runs DROP COLUMN IF EXISTS finished_at;"
    )
    for name, fname in (("dyn_episodes", "dyn_eval.csv"), ("sobol_episodes", "dyn_sobol.csv")):
        frames = []
        for r in run_ids:
            p = runs_root / r / fname
            if p.exists():
                f = pd.read_csv(p)
                f.insert(1, "arm", arm_of(r))
                f.insert(2, "seed", seed_of(r))
                frames.append(f)
        if frames:
            frame = pd.concat(frames, ignore_index=True)
            keep = [c for c in frame.columns if not c.startswith("term_")]
            frame = frame[keep]
            con.register("tmp_frame", frame)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM tmp_frame")
            con.unregister("tmp_frame")
    if sysid_path and Path(sysid_path).exists():
        params, traces = sysid_frames(json.loads(Path(sysid_path).read_text()))
        for name, frame in (("sysid_params", params), ("sysid_traces", traces)):
            con.register("tmp_frame", frame)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM tmp_frame")
            con.unregister("tmp_frame")
    con.close()
    return out

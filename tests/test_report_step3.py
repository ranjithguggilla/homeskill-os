"""Step-three report on synthetic run folders and result files."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from robot_learning import report_step3 as rep
from robot_learning.analyst import findings as fd
from robot_learning.analyst import sql_assistant as sa
from robot_learning.analyst.__main__ import QUESTIONS
from robot_learning.common import telemetry
from robot_learning.evaluation.command_eval import HELD_OUT
from robot_learning.physics import sysid as sid

sys.path.insert(0, str(Path(__file__).parent))
from sql_fixture import make_db  # noqa: E402


def _run(root, run_id, seconds, lr=True):
    d = root / run_id
    d.mkdir(parents=True)
    con = telemetry.connect(d / "telemetry.duckdb")
    for i in range(80):
        row = {
            "timesteps": 2048 * (i + 1),
            "ep_rew_mean": 50.0 + i,
            "ep_len_mean": 100.0 + i,
            "approx_kl": 0.02 + 0.001 * (i % 5),
            "clip_fraction": 0.2,
            "std": 0.3,
        }
        if lr:
            row["learning_rate"] = 3e-4 / (1 + i)
        telemetry.log_train_row(con, run_id, row)
    con.close()
    rng = np.random.default_rng(len(run_id))
    rows = []
    for sc in HELD_OUT:
        for k in range(6):
            s = float(seconds + rng.uniform(-0.3, 0.3))
            rows.append(
                {
                    "scenario": sc,
                    "scenario_seed": 3_000_000 + k,
                    "seconds": s,
                    "success": False,
                    "fell": True,
                    "rms_speed_err": 0.4,
                    "rms_yaw_err": 0.3,
                    "aerial_per_s": 0.0,
                    "max_settle_s": np.inf,
                    "effort": 0.1,
                }
            )
    pd.DataFrame(rows).to_csv(d / "hs_eval_heldout.csv", index=False)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    for s in rep.SEEDS:
        _run(runs, f"hs_unified-s{s}", 1.7, lr=False)
        _run(runs, f"hs_unified_kl-s{s}", 2.2)
        _run(runs, f"hs_dr_kl-s{s}", 2.0)
    _run(runs, "hs-baseline-pd_hold", 1.4, lr=False)
    out = tmp_path / "reports" / "step3"
    out.mkdir(parents=True)
    db = make_db(tmp_path / "analysis.duckdb")
    res = fd.run_all(db)
    res["narrative"] = fd.narrative(res)
    (out / "findings.json").write_text(json.dumps(res))
    items = json.loads(QUESTIONS.read_text())
    ev = {"dev": {p: sa.evaluate(db, items["dev"][:6], p) for p in ("grounded", "keyword")}}
    (out / "sql_eval.json").write_text(json.dumps(ev, default=str))
    case = sid.identify(sid.hidden_dynamics(1), 1, quick=True)
    from robot_learning.sysid import summarize

    (out / "sysid.json").write_text(
        json.dumps(
            {
                "cases": [case],
                "summary": summarize([case]),
                "wall_time_s": 1.0,
                "meas_noise": {"rad": 0.002, "m": 0.002},
            }
        )
    )
    (out / "sysid_2s_traces.json").write_text(json.dumps({"summary": summarize([case])}))
    (out / "timestep_check.json").write_text(
        json.dumps(
            {
                "control_dt": 0.015,
                "cases": [
                    {"kind": k, "seed": 0, "rms_3ms_vs_0p75ms": 0.004, "rms_1p5ms_vs_0p75ms": 0.002}
                    for k in ("gantry", "floor")
                ],
            }
        )
    )
    (tmp_path / "metrics.json").write_text("{}")
    (tmp_path / "assets").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rep, "RUNS", Path("runs"))
    monkeypatch.setattr(rep, "OUT", Path("reports/step3"))
    monkeypatch.setattr(rep, "ASSETS", Path("assets"))
    return tmp_path


def test_report_writes_summary_metrics_and_charts(workspace):
    assert rep.main([]) == 0
    s = json.loads((workspace / "reports/step3/summary.json").read_text())
    kl = s["kl_fix"]
    assert kl["paired_seconds_kl_minus_fixed"]["pairs"] == 3 * 6 * len(HELD_OUT)
    assert kl["paired_seconds_kl_minus_fixed"]["mean"] > 0.3
    assert kl["gates"]["kl_adaptive"]["stand_10s"] == "0/18"
    assert kl["telemetry"]["fixed_lr_step2"]["0"]["lr_last"] == 3e-4
    assert kl["telemetry"]["kl_adaptive"]["0"]["lr_last"] < 3e-4
    assert s["randomisation"]["gate"]["verdict"].startswith(("met", "missed"))
    assert "ratios" in s["sysid"]["summary"]
    assert s["sysid"]["identifiability"]["gantry"]["invisible"] == ["friction_scale", "payload_kg"]
    assert s["sql"]["dev"]["grounded"]["answerable"] == 6
    m = json.loads((workspace / "metrics.json").read_text())
    assert "homestride_step3" in m and "table" in m["homestride_step3"]["kl_fix"]
    for name in ("hs3_kl_fix", "hs3_heldout_seconds", "hs3_randomisation", "hs3_sysid", "hs3_sql"):
        assert (workspace / "assets" / f"{name}.png").stat().st_size > 1000
    assert s["slip_replication"] is None

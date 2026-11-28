"""Step-four report on synthetic run folders and result files."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from robot_learning import report_step4 as rep
from robot_learning.common import telemetry
from robot_learning.evaluation.command_eval import HELD_OUT

VM = "aarch64-4cpu-py3.10.12"


def _run(root, run_id, ok: float, length: float, hardware="x86_64 2cpu 7.8GB Linux"):
    d = root / run_id
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"hardware": hardware, "source_hash": "abc"}))
    (d / "state.json").write_text(
        json.dumps({"timesteps": 921600, "wall_time_s": 800.0, "sessions": 1})
    )
    con = telemetry.connect(d / "telemetry.duckdb")
    for i in range(40):
        telemetry.log_train_row(
            con,
            run_id,
            {
                "timesteps": 2048 * (i + 1),
                "wall_time_s": 20.0 * (i + 1),
                "fps": 100.0,
                "ep_rew_mean": 10.0 + i,
                "ep_len_mean": length * (i + 1) / 40,
                "approx_kl": 0.02,
                "learning_rate": 1e-4,
            },
        )
    con.close()
    rng = np.random.default_rng(len(run_id))
    rows, dyn = [], []
    for sc in HELD_OUT:
        for k in range(30):
            good = rng.random() < ok
            rows.append(
                {
                    "run_id": run_id,
                    "scenario": sc,
                    "scenario_seed": 3_000_000 + k,
                    "seconds": 10.0 if good else 2.0,
                    "success": good,
                    "fell": not good,
                    "rms_speed_err": 0.2,
                    "rms_yaw_err": 0.3,
                    "mean_speed": 0.4,
                    "aerial_per_s": 1.0,
                    "max_settle_s": 1.0 if good else np.inf,
                    "max_segment_rms": 0.3,
                }
            )
    for cond in ("nominal", "train_range", "heldout_all"):
        for sc in ("stand", "walk_0.5"):
            for k in range(10):
                good = rng.random() < ok / 2
                dyn.append(
                    {
                        "run_id": run_id,
                        "condition": cond,
                        "scenario": sc,
                        "scenario_seed": 5_000_000 + k,
                        "success": good,
                        "upright_s": 10.0 if good else 1.5,
                    }
                )
    pd.DataFrame(rows).to_csv(d / "hs_eval_heldout.csv", index=False)
    pd.DataFrame(dyn).to_csv(d / "dyn_eval.csv", index=False)
    succ = {sc: int(sum(r["success"] for r in rows if r["scenario"] == sc)) for sc in HELD_OUT}
    (d / "hs_eval_heldout.json").write_text(
        json.dumps(
            {
                "hacking_flags": [],
                "scenarios": {sc: {"successes": n, "episodes": 30} for sc, n in succ.items()},
            }
        )
    )


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    for s in rep.SEEDS:
        _run(runs, f"hs_long_kl8-s{s}", 0.8, 900, hardware="aarch64 4cpu 3.8GB Linux")
        _run(runs, f"hs_unified_kl-s{s}", 0.0, 120)
        _run(runs, f"hs_dr_kl-s{s}", 0.1, 125)
        _run(runs, f"hs_unified-s{s}", 0.0, 110)
        _run(runs, f"separate-s{s}", 0.0, 100)
        exp = runs / f"hs_long_kl8-s{s}" / "export"
        exp.mkdir()
        (exp / "bundle.json").write_text(
            json.dumps(
                {
                    "onnx_sha256": "f" * 64,
                    "onnx_bytes": 1000,
                    "opset": 17,
                    "parity": {"observations": 100, "max_abs_diff": 1e-6, "passed": True},
                    "normalisation_sha256": "a" * 64,
                }
            )
        )
        lat = {"p50": 0.01, "p90": 0.01, "p99": 0.02, "p99.9": 0.03, "mean": 0.01, "count": 9}
        blocks = {"joint_pos": 0.5, "joint_vel": 0.5}
        (exp / "probe.json").write_text(
            json.dumps(
                {
                    "run_id": f"hs_long_kl8-s{s}",
                    "latency_ms": {"onnx": lat, "torch": {**lat, "p99": 0.2}},
                    "drift": {
                        "nominal": {"blocks": blocks, "clipped_frac": 0.0, "success_rate": 1.0},
                        "heldout_dynamics": {
                            "blocks": {"joint_pos": 1.4, "joint_vel": 0.6},
                            "clipped_frac": 0.01,
                            "success_rate": 0.0,
                        },
                    },
                }
            )
        )
    for s in (0, 1, 2):
        _run(runs, f"hs_unified_kl8-s{s}", 0.0, 125)
    out = tmp_path / "reports" / "step4"
    (out / "incident").mkdir(parents=True)
    lines = []
    for cfg in ("hs_unified_kl", "hs_unified_kl+nojit"):
        for r in range(3):
            for mode, base in (
                ("sequential", 100),
                ("dummy1", 98),
                ("dummy4", 150),
                ("dummy8", 170),
                ("subproc4", 190),
                ("subproc8", 230),
            ):
                for measure in ("collect", "ppo"):
                    sps = base * (0.15 if "nojit" in cfg else 1.0) + r
                    lines.append(
                        {"host": VM, "config": cfg, "measure": measure, "mode": mode, "sps": sps}
                    )
    (out / "throughput_lines.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    inc = []
    for s in rep.SEEDS:
        for cond, p in (
            ("all_0", 0.8),
            ("all_1", 0.2),
            ("fix_comp_0", 0.8),
            ("fix_comp_1", 0.25),
            ("fix_guard_1", 0.0),
            ("only_joints_1", 0.3),
        ):
            for k in range(10):
                stop = "stale_telemetry" if cond == "fix_guard_1" else None
                inc.append(
                    {
                        "run_id": f"hs_long_kl8-s{s}",
                        "condition": cond,
                        "scenario": "stand",
                        "scenario_seed": 3_000_000 + k,
                        "success": k < 10 * p,
                        "fell": stop is None and k >= 10 * p,
                        "stop_reason": stop,
                        "seconds": 10.0,
                    }
                )
    pd.DataFrame(inc).to_csv(out / "incident" / "reproduce.csv", index=False)
    (out / "incident_ft").mkdir()
    ft = pd.DataFrame(inc[:20]).assign(run_id="hs_long_delay_ft-s1")
    ft.to_csv(out / "incident_ft" / "reproduce.csv", index=False)
    (tmp_path / "metrics.json").write_text("{}")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_report_writes_gates_charts_and_metrics(workspace):
    summary = rep.run_all()
    g = summary["gates"]
    assert g["stand"]["episodes"] == 150 and g["walk"]["episodes"] == 300
    assert g["episode_counts"]["verdict"] == "met" and g["episode_counts"]["seeds"] == 5
    assert g["throughput"]["dummy8_ppo_speedup"] == pytest.approx(1.7, abs=0.02)
    assert g["throughput"]["verdict"] == "met"
    assert g["onnx_parity"]["verdict"] == "met"
    assert summary["throughput"]["terrain_jit"]["collect"]["speedup"] > 5
    assert summary["incident"]["decision"]["adopt_compensation"] is False
    assert summary["incident"]["delay_fine_tune"]["all_0"]["runs"] == ["hs_long_delay_ft-s1"]
    lc = summary["learning_curves"]
    assert lc["long"]["hs_long_kl8-s0"]["samples_to_threshold"] is not None
    assert lc["n1"]["hs_unified_kl-s0"]["samples_to_threshold"] is None
    assert "matched_wall_clock" in lc
    rules = {a["rule"] for a in summary["monitor"]["alerts"]}
    assert {"stale_stops", "drift_ratio"} <= rules
    metrics = json.loads((workspace / "metrics.json").read_text())
    assert "homestride_step4" in metrics
    for name in ("final_gates", "learning_curves", "throughput", "incident", "monitor"):
        assert (workspace / "assets" / f"hs4_{name}.png").exists()
    assert (workspace / "reports" / "step4" / "policy_metrics.prom").exists()


def test_report_cli(workspace, capsys):
    assert rep.main([]) == 0
    assert '"stand"' in capsys.readouterr().out


def test_paired_upright_pairs_by_seed_and_episode():
    a = pd.DataFrame(
        {
            "run_id": ["x-s0", "x-s1"],
            "scenario": ["stand"] * 2,
            "scenario_seed": [1, 1],
            "seconds": [2.0, 3.0],
        }
    )
    b = a.assign(run_id=["y-s0", "y-s1"], seconds=[12.0, 4.0])
    res = rep.paired_upright(a, b)
    assert res["pairs"] == 2 and res["effect_s"] == pytest.approx(4.5)  # capped at 10 s

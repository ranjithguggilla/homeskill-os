from __future__ import annotations

import json

import pytest

from robot_learning import report_step7 as rep


def _ep(seed, cap, ok, variant="expert", failure=""):
    return {
        "seed": seed,
        "assist_cap": cap,
        "success": ok,
        "failure": "" if ok else (failure or "fall"),
        "variant": variant,
        "place_error_m": 0.01 if ok else None,
        "completion_s": 30.0 if ok else None,
        "assist_mean_frac": 0.1,
        "assist_peak_frac": 0.2,
        "foot_slip_m": 0.1,
        "ik_fail_frac": 0.0,
        "ctrl_clipped_frac": 0.0,
        "arm_box_contact_steps": 0,
        "wall_seconds": 1.0,
    }


def test_wilson_bounds():
    lo, hi = rep.wilson(45, 50)
    assert 0.78 < lo < 0.9 < hi < 0.97
    assert rep.wilson(0, 0) == [0.0, 0.0]


def test_summaries_and_pairing():
    rs = [_ep(i, 0.25, i % 5 != 0) for i in range(10)] + [_ep(i, 0.0, False) for i in range(10)]
    caps = rep.by_cap(rs)
    assert caps["0.25"]["success"] == 8 and caps["0.0"]["failures"] == {"fall": 10}
    p = rep.paired(
        [_ep(i, 0.25, False, "x") for i in range(10)], [r for r in rs if r["assist_cap"] == 0.25]
    )
    assert p["n"] == 10 and p["diff"] == pytest.approx(-0.8)


def test_gate_block_counts_groups():
    g = [
        {
            "kind": "stand",
            "assist_cap": 0.0,
            "group": gr,
            "passed": True,
            "upright_s": 10.0,
            "assist_mean_frac": 0.0,
        }
        for gr in range(5)
        for _ in range(3)
    ] + [
        {
            "kind": "walk",
            "assist_cap": 0.0,
            "group": 0,
            "passed": False,
            "upright_s": 1.0,
            "assist_mean_frac": 0.0,
            "rms_speed_error_mps": None,
            "commanded_mps": 0.2,
        }
    ]
    b = rep.gates_block(g)
    assert b["stand_cap0.0"]["groups_passing"] == 5 and b["stand_cap0.0"]["rate"] == 1.0
    assert (
        b["walk_cap0.0"]["rate"] == 0.0 and b["walk_cap0.0"]["rms_speed_error_median_mps"] is None
    )


def test_published_summary_matches_metrics_if_present():
    from pathlib import Path

    s, m = Path("reports/step7/summary.json"), Path("metrics.json")
    if not s.exists():
        pytest.skip("step-seven summary not built")
    assert json.loads(m.read_text())["motionbridge_step7"] == json.loads(s.read_text())


def _fixture(tmp_path):
    runs = tmp_path / "runs"
    (runs / "demos").mkdir(parents=True)
    nom = [_ep(i, c, c >= 0.25 and i % 4 != 0) for c in (1.0, 0.25, 0.0) for i in range(8)]
    dev = [_ep(i, c, c >= 0.25) for c in (1.0, 0.25, 0.0) for i in range(4)]
    held = [_ep(i, c, i % 2 == 0, failure="drop") for c in (1.0, 0.25) for i in range(6)]
    abl = [_ep(i, 0.25, i % 3 != 0, v) for v in ("no_target_ramp", "weld_debug") for i in range(8)]
    gates = [
        {
            "kind": k,
            "assist_cap": c,
            "group": gr,
            "passed": k == "stand" or c > 0,
            "upright_s": 10.0,
            "assist_mean_frac": c,
            "rms_speed_error_mps": 0.1,
            "commanded_mps": 0.2,
        }
        for k, c in (("stand", 0.0), ("walk", 0.0), ("walk", 0.25))
        for gr in range(5)
        for _ in range(2)
    ]
    demos = [_ep(i, 0.25, True) for i in range(2)]
    for name, rows in (
        ("dev_sweep", dev),
        ("nominal_sweep", nom),
        ("heldout", held),
        ("ablations", abl),
        ("gates", gates),
        ("demos", demos),
    ):
        (runs / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return runs


def test_run_all_builds_summary_charts_and_metrics(tmp_path, monkeypatch):
    runs = _fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rep, "RUNS", runs)
    monkeypatch.setattr(rep, "REPORT", tmp_path / "reports")
    monkeypatch.setattr(rep, "ASSETS", tmp_path / "assets")
    test = {
        "n": 4,
        "parsers": {
            n: {
                "exact_match": 0.5,
                "exact_match_ci95": [0.2, 0.8],
                "unsafe_executions": 1,
                "not_execute_gold": 2,
                "exact_count": 2,
                "n": 4,
            }
            for n in ("rules", "choice")
        },
    }
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "planner_test.json").write_text(json.dumps(test))
    (tmp_path / "reports" / "planner_e2e_test.json").write_text(
        json.dumps({"parsers": {n: {"completion_rate": 0.5} for n in ("rules", "choice", "gold")}})
    )
    b = rep.run_all()
    assert b["chosen_cap"] == 0.25
    assert b["gates"]["homestride_stand_cap0.0"]["status"] == "met"
    assert b["gates"]["homestride_walk_cap0.25"]["status"] == "reference only (assisted)"
    assert b["gates"]["full_task_nominal_unassisted"]["status"] == "missed"
    for png in ("mb7_assist.png", "mb7_ablations.png", "mb7_planner.png"):
        assert (tmp_path / "assets" / png).stat().st_size > 1000
    assert json.loads((tmp_path / "metrics.json").read_text())["motionbridge_step7"] == b
    assert (tmp_path / "reports" / "episodes" / "gates.jsonl").exists()

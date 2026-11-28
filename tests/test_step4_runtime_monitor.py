"""Step four: runtime observation pipeline, delay compensation, freshness guard, monitoring."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from robot_learning.deploy import incident, monitor
from robot_learning.deploy.runtime import (
    JOINT_VEL_SCALE,
    DriftTracker,
    ObservationPipeline,
    obs_slices,
    rotate_gravity,
    run_episode,
)
from robot_learning.envs.backend import SafetyLimits
from robot_learning.envs.command import CONTROL_DT, CommandHumanoidEnv
from robot_learning.throughput import parse_mode, read_lines, summarise


def _obs(value: float) -> np.ndarray:
    return np.full(64, float(value))


def test_pipeline_without_delay_passes_the_newest_packet_through():
    pipe = ObservationPipeline()
    for t in range(3):
        out, stamp = pipe.push(t * CONTROL_DT, _obs(t))
        assert np.array_equal(out, _obs(t)) and stamp == t * CONTROL_DT


def test_pipeline_delays_only_the_named_group():
    sl = obs_slices()
    pipe = ObservationPipeline({"joints": 2})
    outs = [pipe.push(t * CONTROL_DT, _obs(t)) for t in range(5)]
    out, stamp = outs[-1]
    assert np.all(out[sl["joint_pos"]] == 2) and np.all(out[sl["joint_vel"]] == 2)
    assert np.all(out[sl["projected_gravity"]] == 4) and np.all(out[sl["foot_contact"]] == 4)
    assert stamp == pytest.approx(2 * CONTROL_DT)
    # the first packets have no history yet: the oldest available one is used
    first, _ = outs[0]
    assert np.all(first == 0)


def test_pipeline_rejects_unknown_groups_and_negative_delays():
    with pytest.raises(ValueError):
        ObservationPipeline({"lidar": 1})
    with pytest.raises(ValueError):
        ObservationPipeline({"imu": -1})


def test_joint_compensation_is_exact_for_constant_velocity():
    sl = obs_slices()
    vel = 0.8  # rad/s
    pipe = ObservationPipeline({"joints": 2}, compensate=True)
    out = None
    for t in range(6):
        o = np.zeros(64)
        o[sl["joint_pos"]] = vel * t * CONTROL_DT
        o[sl["joint_vel"]] = vel * JOINT_VEL_SCALE
        out, _ = pipe.push(t * CONTROL_DT, o)
    assert np.allclose(out[sl["joint_pos"]], vel * 5 * CONTROL_DT)


def test_gravity_rotation_matches_the_kinematic_equation_and_keeps_length():
    g = np.array([0.1, -0.2, -0.97])
    g /= np.linalg.norm(g)
    w = np.array([0.4, -0.3, 1.1])
    h = 1e-5
    deriv = (rotate_gravity(g, w, h) - g) / h
    assert np.allclose(deriv, -np.cross(w, g), atol=1e-4)
    assert np.linalg.norm(rotate_gravity(g, w, 0.5)) == pytest.approx(1.0)
    assert np.array_equal(rotate_gravity(g, np.zeros(3), 0.1), g)


def test_imu_compensation_moves_gravity_forward():
    sl = obs_slices()
    pipe = ObservationPipeline({"imu": 1}, compensate=True)
    a = np.zeros(64)
    a[sl["projected_gravity"]] = [0.0, 0.0, -1.0]
    a[sl["base_ang_vel"]] = [1.0, 0.0, 0.0]
    pipe.push(0.0, a)
    out, _ = pipe.push(CONTROL_DT, a)
    assert np.allclose(
        out[sl["projected_gravity"]], rotate_gravity([0, 0, -1.0], [1, 0, 0], CONTROL_DT)
    )


class _Zero:
    def reset(self, env, seed):
        pass

    def __call__(self, obs, env=None):
        return np.zeros(17)


def test_runtime_matches_the_evaluator_when_nothing_is_delayed():
    from robot_learning.evaluation.command_eval import run_scenario_episode, scenario_seeds

    env = CommandHumanoidEnv(mode="scenario")
    seed = scenario_seeds("heldout", "walk_0.5")[0]
    ep = run_scenario_episode(_Zero(), env, "walk_0.5", seed)
    res = run_episode(_Zero(), env, "walk_0.5", seed)
    assert res.steps == ep["steps"] and res.fell == ep["fell"]
    assert res.success == ep["success"] and res.stop_reason is None
    row = res.row()
    assert row["lat_p99_ms"] >= row["lat_p50_ms"] >= 0


def test_freshness_guard_stops_instead_of_feeding_stale_data():
    env = CommandHumanoidEnv(mode="scenario")
    tracker = DriftTracker(np.zeros(64), np.ones(64), 1e-8, 10.0)
    res = run_episode(
        _Zero(),
        env,
        "stand",
        3_000_000,
        ObservationPipeline({"imu": 2}),
        SafetyLimits(max_telemetry_age_s=0.5 * CONTROL_DT),
        drift=tracker,
    )
    assert res.stop_reason == "stale_telemetry"
    assert not res.success and not res.fell
    # it stops on the first tick whose oldest sensor is a step old
    assert res.steps == 1
    blocks, clipped = tracker.summary()
    assert set(blocks) >= {"joint_pos", "projected_gravity"} and 0 <= clipped <= 1


def test_incident_conditions_and_decision_rule():
    rep = incident.conditions_for("reproduce", 2, 0)
    assert [c[0] for c in rep] == ["all_0", "all_1", "all_2", "all_3"]
    iso = incident.conditions_for("isolate", 1, 0)
    assert len(iso) == 8 and iso[0][1] == {"imu": 1}
    fix = incident.conditions_for("fix", 1, 0)
    assert len(fix) == 7
    guard = [c for c in fix if c[0] == "fix_guard_1"][0]
    assert guard[3] == pytest.approx(0.5 * CONTROL_DT)
    with pytest.raises(ValueError):
        incident.conditions_for("nope", 1, 0)
    adopt = incident.decide(
        {"fix_none_1": 0.1, "fix_comp_1": 0.3, "fix_none_0": 0.9, "fix_comp_0": 0.9}, 1
    )
    assert adopt["adopt_compensation"] and adopt["gain_points"] == 20.0
    reject = incident.decide(
        {"fix_none_1": 0.1, "fix_comp_1": 0.3, "fix_none_0": 0.9, "fix_comp_0": 0.8}, 1
    )
    assert not reject["adopt_compensation"]


def test_incident_summary_counts_per_condition():
    frame = pd.DataFrame(
        {
            "run_id": ["a", "a", "b", "b"],
            "condition": ["all_1"] * 4,
            "scenario": ["stand"] * 4,
            "success": [True, False, False, False],
            "fell": [False, True, True, False],
            "stop_reason": [None, None, None, "stale_telemetry"],
            "seconds": [15.0, 2.0, 2.0, 0.0],
        }
    )
    (row,) = incident.summarise(frame)
    assert row["successes"] == 1 and row["falls"] == 2 and row["stops"] == 1
    assert row["per_seed_success"] == {"a": 0.5, "b": 0.0}
    assert incident.pooled(frame, "all_1") == 0.25


# ---- throughput ------------------------------------------------------------------------------
def test_parse_mode():
    assert parse_mode("sequential") == ("sequential", 1)
    assert parse_mode("dummy8") == ("dummy", 8)
    assert parse_mode("subproc4") == ("subproc", 4)
    for bad in ("dummy", "dummy0", "threads4"):
        with pytest.raises(ValueError):
            parse_mode(bad)


def test_summary_gives_medians_spread_and_speedups(tmp_path):
    lines = []
    for r, (seq, vec) in enumerate([(100, 180), (110, 170), (90, 190)]):
        for mode, sps in (("sequential", seq), ("dummy8", vec)):
            lines.append(
                {
                    "host": "h",
                    "config": "c",
                    "measure": "ppo",
                    "mode": mode,
                    "sps": sps,
                    "repeat": r,
                }
            )
    path = tmp_path / "l.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in lines))
    s = summarise(read_lines(path))["h"]["c"]["ppo"]
    assert s["sequential"]["median_sps"] == 100 and s["dummy8"]["median_sps"] == 180
    assert s["dummy8"]["speedup_vs_sequential"] == 1.8 and s["dummy8"]["repeats"] == 3
    assert s["dummy8"]["min"] == 170 and s["dummy8"]["max"] == 190
    assert read_lines(tmp_path / "missing.jsonl") == []


def test_throughput_measurements_run_end_to_end(tmp_path, tiny_hs_config):
    from robot_learning.throughput import main

    out = tmp_path / "lines.jsonl"
    rc = main(
        [
            "run",
            "--config",
            str(tiny_hs_config),
            "--modes",
            "sequential,dummy2",
            "--repeats",
            "1",
            "--warmup",
            "16",
            "--measure",
            "64",
            "--ppo-iterations",
            "1",
            "--out",
            str(out),
            "--tag",
            "t",
        ]
    )
    assert rc == 0
    rows = read_lines(out)
    assert {r["mode"] for r in rows} == {"sequential", "dummy2"}
    assert {r["measure"] for r in rows} == {"collect", "ppo"}
    assert all(r["sps"] > 0 and r["config"] == "tiny_hs+t" for r in rows)
    assert main(["summarise", "--lines", str(out), "--out", str(tmp_path / "s.json")]) == 0


# ---- monitoring rules: one quiet and one firing case each ----------------------------------
RULES = monitor.MonitorRules()


def test_parity_rule():
    quiet = pd.DataFrame({"run_id": ["a"], "max_abs_diff": [1e-6]})
    loud = pd.DataFrame({"run_id": ["a"], "max_abs_diff": [3e-4]})
    assert monitor.check_exports(quiet, RULES) == []
    assert monitor.check_exports(loud, RULES)[0]["severity"] == "critical"


def test_latency_rule():
    frame = pd.DataFrame(
        {
            "run_id": ["a", "b", "c", "d"],
            "backend": ["onnx", "onnx", "onnx", "torch"],
            "p99": [0.2, 9.0, 20.0, 50.0],
        }
    )
    alerts = monitor.check_latency(frame, RULES)
    assert [(a["subject"], a["severity"]) for a in alerts] == [("b", "warning"), ("c", "critical")]


def test_throughput_rule():
    ref = pd.DataFrame(
        {
            "host": ["h"] * 2,
            "config": ["c"] * 2,
            "measure": ["ppo"] * 2,
            "mode": ["dummy8"] * 2,
            "sps": [1000, 1000],
        }
    )
    assert monitor.check_throughput(ref, ref, RULES) == []
    slow = ref.assign(sps=[700, 700])
    (alert,) = monitor.check_throughput(slow, ref, RULES)
    assert alert["rule"] == "throughput" and alert["threshold"] == 800


def test_closed_loop_rule():
    assert monitor.check_closed_loop({"a": 0.9}, {"a": 0.95}, RULES) == []
    (alert,) = monitor.check_closed_loop({"a": 0.5}, {"a": 0.95}, RULES)
    assert alert["subject"] == "a"
    assert monitor.check_closed_loop({"x": 0.0}, {}, RULES) == []


def test_drift_rule():
    frame = pd.DataFrame(
        {
            "run_id": ["a", "a"],
            "condition": ["nominal", "heldout_dynamics"],
            "block": ["joint_vel", "joint_vel"],
            "mean_abs_z": [0.8, 4.2],
        }
    )
    (alert,) = monitor.check_drift(frame, RULES)
    assert alert["subject"] == "a/heldout_dynamics/joint_vel"


def test_drift_ratio_rule():
    frame = pd.DataFrame(
        {
            "run_id": ["a"] * 4,
            "condition": ["nominal", "nominal", "shift", "shift"],
            "block": ["g", "j", "g", "j"],
            "mean_abs_z": [0.5, 0.5, 0.9, 1.2],
        }
    )
    (alert,) = monitor.check_drift_ratio(frame, RULES)
    assert alert["subject"] == "a/shift/j" and alert["value"] == pytest.approx(2.4)
    assert monitor.check_drift_ratio(frame[frame.condition == "shift"], RULES) == []


def test_stale_stop_rule():
    assert monitor.check_stale(pd.DataFrame()) == []
    frame = pd.DataFrame(
        {"run_id": ["a", "a"], "condition": ["x", "x"], "stop_reason": [None, "stale_telemetry"]}
    )
    (alert,) = monitor.check_stale(frame)
    assert alert["severity"] == "info" and alert["value"] == 1


def test_latency_sketch_and_prometheus_file(tmp_path):
    sketch = monitor.latency_sketch(lambda o: o * 2, np.ones((4, 3)), calls=300, warmup=10)
    row = monitor.sketch_row(sketch)
    assert row["count"] == 300 and row["p99"] >= row["p50"] >= 0
    probes = [
        {
            "run_id": "a",
            "latency_ms": {"onnx": row, "torch": row},
            "drift": {
                "nominal": {
                    "blocks": {"joint_pos": 0.5},
                    "clipped_frac": 0.0,
                    "success_rate": 1.0,
                    "episodes": 1,
                }
            },
        }
    ]
    lat, drift = monitor.frames_from_probes(probes)
    assert len(lat) == 2 and len(drift) == 1
    exports = pd.DataFrame({"run_id": ["a"], "max_abs_diff": [1e-6]})
    tp = pd.DataFrame(
        {"host": ["h"], "config": ["c"], "measure": ["ppo"], "mode": ["dummy8"], "sps": [10.0]}
    )
    alerts = pd.DataFrame([monitor._alert("drift", "warning", "a", 4, 3)])
    path = tmp_path / "m.prom"
    monitor.write_prometheus(path, exports, lat, tp, drift, alerts)
    text = path.read_text()
    assert 'homestride_policy_parity_max_abs_diff{run_id="a"}' in text
    assert 'homestride_monitor_alerts{rule="drift",severity="warning"} 1.0' in text

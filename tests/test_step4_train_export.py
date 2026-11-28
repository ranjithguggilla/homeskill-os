"""Step four: vectorised training config, fine-tuning, ONNX export, parity and replay."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from robot_learning.common.config import load_config
from robot_learning.policies import ppo


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One tiny HomeStride run with 2 in-process envs, trained once for the whole module."""
    root = tmp_path_factory.mktemp("runs")
    cfg_path = root / "tiny_vec.yaml"
    cfg_path.write_text(
        "name: tiny_vec\nenv_id: HomeStride-v0\ntotal_timesteps: 1024\nn_envs: 2\n"
        "vec_env: dummy\ncheckpoint_every: 512\nwall_clock_budget_s: 120\n"
        "eval_suite: hs_smoke\nenv_kwargs:\n  mode: unified\n  max_steps: 200\n"
        "ppo:\n  n_steps: 128\n  batch_size: 128\n  n_epochs: 1\n  net_arch: [16, 16]\n"
        "  kl_adaptive_target: 0.02\n"
    )
    cfg = load_config(cfg_path)
    result = ppo.train(cfg, root, "tiny_vec-s0")
    return root, cfg_path, result


def test_old_config_hashes_are_unchanged():
    # the step-three hashes recorded in runs/*/run.json; new fields must not move them
    assert load_config("configs/cpu/hs_unified_kl.yaml").config_hash() == "561c8d098410"
    assert load_config("configs/cpu/hs_dr_kl.yaml").config_hash() == "eac3344ceea9"
    assert load_config("configs/cpu/hs_unified.yaml").config_hash() == "274517ceecfe"


def test_new_fields_change_the_hash_and_are_validated(tmp_path):
    a = load_config("configs/cpu/hs_unified_kl.yaml")
    b = load_config("configs/cpu/hs_unified_kl.yaml", vec_env="dummy")
    assert a.config_hash() != b.config_hash()
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nvec_env: threads\n")
    with pytest.raises(ValueError, match="vec_env"):
        load_config(bad)


def test_each_env_gets_its_share_of_the_curriculum_budget():
    cfg = load_config("configs/cpu/hs_long_kl8.yaml")
    assert ppo.env_kwargs_for(cfg)["total_timesteps"] == 3_686_400 // 8
    single = load_config("configs/cpu/hs_unified_kl.yaml")
    assert ppo.env_kwargs_for(single)["total_timesteps"] == 921_600


def test_long_and_vectorised_configs_keep_the_update_size():
    for name in ("hs_long_kl8", "hs_unified_kl8", "hs_long_delay_ft"):
        cfg = load_config(f"configs/cpu/{name}.yaml")
        assert cfg.ppo.n_steps * cfg.n_envs == 2048
        assert cfg.vec_env == "dummy"


def test_vectorised_run_trains_and_saves_every_curriculum(trained):
    root, _, result = trained
    assert result.finished and result.timesteps == 1024
    states = json.loads((root / "tiny_vec-s0" / "final" / "curriculum.json").read_text())
    assert len(states) == 2


def test_fine_tune_starts_from_the_source_run(trained, tmp_path):
    root, cfg_path, _ = trained
    text = cfg_path.read_text().replace("name: tiny_vec", "name: tiny_ft")
    text += "init_from: tiny_vec-s{seed}\n"
    ft_path = root / "tiny_ft.yaml"
    ft_path.write_text(text.replace("total_timesteps: 1024", "total_timesteps: 256"))
    cfg = load_config(ft_path)
    src = ppo.LoadedPPO(root / "tiny_vec-s0" / "final")
    out = ppo.train(cfg, root, "tiny_ft-s0", stop_at_timesteps=0)  # load only, no update
    assert out.timesteps == 0
    loaded = ppo.LoadedPPO(root / "tiny_ft-s0" / "latest")
    obs = np.random.default_rng(0).normal(size=(5, 64))
    for o in obs:
        assert np.allclose(src(o), loaded(o))
    done = ppo.train(cfg, root, "tiny_ft-s0")
    assert done.finished and done.timesteps == 256


def test_fine_tune_needs_a_finished_source(tmp_path, trained):
    root, cfg_path, _ = trained
    ft_path = root / "tiny_missing.yaml"
    ft_path.write_text(
        cfg_path.read_text().replace("name: tiny_vec", "name: tiny_missing")
        + "init_from: nowhere-s{seed}\n"
    )
    with pytest.raises(FileNotFoundError):
        ppo.train(load_config(ft_path), root, "tiny_missing-s0")


def test_onnx_export_matches_pytorch(trained):
    from robot_learning import export

    root, _, _ = trained
    bundle = export.write_bundle("tiny_vec-s0", root, parity_episodes=1)
    assert bundle["parity"]["passed"]
    assert bundle["parity"]["max_abs_diff"] <= export.PARITY_GATE
    assert bundle["obs_dim"] == 64 and bundle["act_dim"] == 17
    assert len(bundle["joint_order"]) == 17
    out = root / "tiny_vec-s0" / "export"
    assert (out / "MODEL_CARD.md").read_text().startswith("# Model card: tiny_vec-s0")
    assert export.sha256(out / "policy.onnx") == bundle["onnx_sha256"]
    # extreme inputs: the frozen clip and the action clip are inside the graph
    pol = export.OnnxPolicy(out / "policy.onnx")
    ref = ppo.LoadedPPO(root / "tiny_vec-s0" / "final")
    wild = np.full(64, 1e3)
    assert np.abs(pol(wild) - ref(wild)).max() <= 1e-4
    assert np.all(np.abs(pol(wild)) <= 1.0)


def test_bundle_loader_refuses_a_changed_model(trained, tmp_path):
    import shutil

    from robot_learning import export

    root, _, _ = trained
    src = root / "tiny_vec-s0" / "export"
    if not (src / "bundle.json").exists():
        export.write_bundle("tiny_vec-s0", root, parity_episodes=1)
    copy = tmp_path / "export"
    shutil.copytree(src, copy)
    assert export.load_bundle(copy)(np.zeros(64)).shape == (17,)
    with open(copy / "policy.onnx", "ab") as fh:
        fh.write(b"\0")
    with pytest.raises(export.BundleMismatch):
        export.load_bundle(copy)


def test_export_cli_returns_nonzero_only_on_parity_failure(trained, monkeypatch):
    from robot_learning import export

    root, _, _ = trained
    assert export.main(["--run", "tiny_vec-s0", "--runs-root", str(root)]) == 0
    real = export.parity

    def broken(*a, **k):
        out = real(*a, **k)
        return {**out, "max_abs_diff": 1.0, "passed": False}

    monkeypatch.setattr(export, "parity", broken)
    assert export.main(["--run", "tiny_vec-s0", "--runs-root", str(root)]) == 1


def test_replay_is_the_evaluated_episode(trained, tmp_path):
    from robot_learning import replay
    from robot_learning.envs.command import CommandHumanoidEnv
    from robot_learning.evaluation.command_eval import run_scenario_episode, scenario_seeds

    root, _, _ = trained
    out = replay.replay(
        "tiny_vec-s0", "stand", 0, "torch", runs_root=root, trace=tmp_path / "t.csv"
    )
    env = CommandHumanoidEnv(mode="scenario")
    seed = scenario_seeds("heldout", "stand")[0]
    ep = run_scenario_episode(ppo.LoadedPPO(root / "tiny_vec-s0" / "final"), env, "stand", seed)
    assert out["steps"] == ep["steps"] and out["fell"] == ep["fell"]
    assert len((tmp_path / "t.csv").read_text().splitlines()) == out["steps"] + 1
    onnx_out = replay.replay("tiny_vec-s0", "stand", 0, "onnx", runs_root=root)
    assert onnx_out["backend"] == "onnx"


def test_replay_helpers():
    from robot_learning import replay

    assert replay.parse_delays(["imu=2", "joints=1"]) == {"imu": 2, "joints": 1}
    with pytest.raises(ValueError):
        replay.parse_delays(["imu"])
    frame = replay.label_frame(np.zeros((64, 64, 3), dtype=np.uint8), "SIMULATION x", size=64)
    assert frame.shape == (64, 64, 3) and frame[:18].any()


def test_monitor_probe_and_build(trained, tmp_path):
    import duckdb

    from robot_learning import export
    from robot_learning.deploy import monitor

    root, _, _ = trained
    if not (root / "tiny_vec-s0" / "export" / "bundle.json").exists():
        export.write_bundle("tiny_vec-s0", root, parity_episodes=1)
    probe = monitor.probe_run("tiny_vec-s0", root, episodes=2)
    assert set(probe["latency_ms"]) == {"onnx", "torch"}
    assert set(probe["drift"]) == {"nominal", "heldout_dynamics"}
    lines = tmp_path / "tp.jsonl"
    lines.write_text(
        json.dumps({"host": "h", "config": "c", "measure": "ppo", "mode": "dummy8", "sps": 5.0})
    )
    runtime = tmp_path / "rt.csv"
    pd_rows = "run_id,condition,scenario,success,stop_reason\ntiny_vec-s0,all_0,stand,False,\n"
    runtime.write_text(pd_rows)
    res = monitor.build(
        ["tiny_vec-s0"],
        root,
        throughput_lines=lines,
        runtime_csv=runtime,
        db=tmp_path / "m.duckdb",
        prom=tmp_path / "m.prom",
    )
    con = duckdb.connect(str(tmp_path / "m.duckdb"), read_only=True)
    tables = {r[0] for r in con.execute("show tables").fetchall()}
    con.close()
    assert {"exports", "latency", "drift", "throughput", "runtime_episodes"} <= tables
    assert (tmp_path / "m.prom").exists() and res["runtime_success"] == {"tiny_vec-s0": 0.0}


def test_dashboard_frames_and_snapshot(tmp_path):
    import duckdb

    from robot_learning.deploy import dashboard

    db = tmp_path / "m.duckdb"
    con = duckdb.connect(str(db))
    con.execute(
        "CREATE TABLE throughput AS SELECT * FROM (VALUES "
        "('h','hs_unified_kl','ppo','sequential',100.0),('h','hs_unified_kl','ppo','dummy8',170.0))"
        " t(host, config, measure, mode, sps)"
    )
    con.execute(
        "CREATE TABLE runtime_episodes AS SELECT * FROM (VALUES "
        "('a','all_0',true,false,NULL),('a','all_1',false,false,'stale_telemetry'))"
        " t(run_id, condition, success, fell, stop_reason)"
    )
    con.close()
    frames = dashboard.monitor_frames(db)
    assert frames["exports"].empty and len(frames["throughput_summary"]) == 2
    rs = frames["runtime_summary"].set_index("condition")
    assert rs.loc["all_1", "stops"] == 1 and rs.loc["all_0", "success"] == 1.0
    out = tmp_path / "snap.png"
    assert dashboard.main(["--db", str(db), "--png", str(out)]) == 0
    assert out.stat().st_size > 1000


def test_incident_cli_appends_and_summarises(trained, tmp_path):
    from robot_learning import export
    from robot_learning.deploy import incident

    root, _, _ = trained
    if not (root / "tiny_vec-s0" / "export" / "policy.onnx").exists():
        export.write_bundle("tiny_vec-s0", root, parity_episodes=1)
    args = ["--runs", "tiny_vec-s0", "--episodes", "1", "--runs-root", str(root)]
    out = tmp_path / "inc"
    assert incident.main(["reproduce", *args, "--only", "all_0,all_2", "--out", str(out)]) == 0
    assert incident.main(["reproduce", *args, "--only", "all_0,all_2", "--out", str(out)]) == 0
    frame = pd.read_csv(out / "reproduce_all_0+all_2.csv")
    assert len(frame) == 4  # 2 conditions x 2 scenarios x 1 episode, no duplicates
    summary = json.loads((out / "reproduce_all_0+all_2.json").read_text())
    assert set(summary["pooled_success"]) == {"all_0", "all_2"}
    with pytest.raises(SystemExit):
        incident.main(["fix", *args, "--only", "fix_guard_1", "--out", str(out)])  # delay 2
    fix = ["fix", *args, "--delay", "1", "--tolerated", "0", "--only", "fix_guard_1"]
    assert incident.main([*fix, "--out", str(out)]) == 0
    guard = pd.read_csv(out / "fix_fix_guard_1.csv")
    assert (guard["stop_reason"] == "stale_telemetry").all()

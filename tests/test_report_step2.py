"""Step-two report on synthetic run folders: decision rules, tables, gates and charts."""

import json

import numpy as np
import pandas as pd
import pytest

from robot_learning import report_step2 as rep
from robot_learning.agents import replicate
from robot_learning.common import telemetry
from robot_learning.evaluation.command_eval import HELD_OUT


def _train_db(run_dir, run_id, kl=0.1, std0=0.35, n=60, ep_len=100.0):
    run_dir.mkdir(parents=True, exist_ok=True)
    con = telemetry.connect(run_dir / "telemetry.duckdb")
    telemetry.start_run(con, run_id, kind="ppo", policy=run_id, env_id="HomeStride-v0", seed=0)
    for i in range(n):
        std = std0 - 0.001 * i
        telemetry.log_train_row(
            con,
            run_id,
            {
                "timesteps": 2048 * (i + 1),
                "wall_time_s": 3.0 * (i + 1),
                "fps": 600.0,
                "ep_rew_mean": 100.0,
                "ep_len_mean": ep_len + i,
                "approx_kl": kl / std**2 * 0.1,
                "clip_fraction": 0.5,
                "entropy_loss": -1.0,
                "value_loss": 1.0,
                "policy_gradient_loss": 0.0,
                "explained_variance": 0.9,
                "std": std,
            },
        )
        telemetry.log_term_rows(
            con, run_id, 2048 * (i + 1), "stand", 3, {"alive": 100.0, "slip": -1.0}
        )
    con.close()
    (run_dir / "state.json").write_text(
        json.dumps({"timesteps": 2048 * n, "wall_time_s": 3.0 * n, "finished": True})
    )


def _frame(seconds=1.5, rms=0.6, scenarios=HELD_OUT, n=30):
    rows = []
    for sc in scenarios:
        for i in range(n):
            rows.append(
                {
                    "scenario": sc,
                    "scenario_seed": i,
                    "steps": int(seconds / 0.015),
                    "seconds": seconds,
                    "fell": True,
                    "nonfinite": False,
                    "episode_return": 10.0,
                    "rms_speed_err": rms,
                    "rms_yaw_err": 0.5,
                    "max_segment_rms": rms,
                    "mean_speed": 0.2,
                    "aerial_per_s": 1.0,
                    "flight_fraction": 0.1,
                    "contact_steps_nonfoot": 0.0,
                    "effort": 0.2,
                    "max_settle_s": np.inf,
                    "end_speed": 0.5,
                    "term_alive": 50.0,
                    "term_slip": -1.0,
                    "success": False,
                }
            )
    return pd.DataFrame(rows)


def _dev_json(d, score, se=0.01, sub=""):
    p = d / sub
    p.mkdir(parents=True, exist_ok=True)
    (p / "hs_eval_dev.json").write_text(
        json.dumps(
            {
                "dev_score": score,
                "dev_score_se": se,
                "scenarios": {"stand": {"mean_seconds": 1.5}, "walk_0.5": {"mean_seconds": 1.4}},
            }
        )
    )


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rep, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(rep, "OUT", tmp_path / "reports/step2")
    monkeypatch.setattr(rep, "ASSETS", tmp_path / "assets")
    (tmp_path / "reports/step2").mkdir(parents=True)
    (tmp_path / "assets").mkdir()
    return tmp_path


def test_update_rule_prefers_calmer_update_within_one_se(fake):
    runs = fake / "runs"
    for v, score, kl in (("a", 0.030, 0.3), ("b", 0.025, 0.02), ("c", 0.0, 0.03)):
        for s in (0, 1):
            _train_db(runs / f"hs_update_{v}-s{s}", f"hs_update_{v}-s{s}", kl=kl)
            _dev_json(runs / f"hs_update_{v}-s{s}", score, se=0.01)
    out = rep.update_study(runs)
    assert out["best_by_score"] == "a" and out["choice"] == "b"
    assert "within one SE" in out["reason"]
    assert (fake / "assets/hs_update_size.png").exists()


def test_unified_vs_separate_tables_and_gates(fake):
    runs = fake / "runs"
    for s in rep.SEEDS:
        for rid in (f"hs_unified-s{s}", *(f"{r}-s{s}" for r in rep.SKILL_RUNS.values())):
            _train_db(runs / rid, rid)
        (runs / f"hs_unified-s{s}" / "final").mkdir()
        (runs / f"hs_unified-s{s}" / "final" / "curriculum.json").write_text(
            json.dumps(
                [
                    {
                        "history": [
                            {
                                "from": "stand",
                                "to": "slow_walk",
                                "at_total_steps": 5000,
                                "reason": "forced",
                            }
                        ]
                    }
                ]
            )
        )
        for rid, secs in ((f"hs_unified-s{s}", 1.8), (f"separate-s{s}", 1.6)):
            (runs / rid).mkdir(parents=True, exist_ok=True)
            _frame(secs).to_csv(runs / rid / "hs_eval_heldout.csv", index=False)
        _dev_json(runs / f"hs_unified-s{s}", 0.05, sub="eval_step_2048")
    for b in ("random", "zero", "pd_hold"):
        (runs / f"hs-baseline-{b}").mkdir(parents=True)
        _frame(0.5).to_csv(runs / f"hs-baseline-{b}" / "hs_eval_heldout.csv", index=False)
    out = rep.unified_vs_separate(runs)
    g = out["gates"]
    assert not g["stand_10s"]["met"] and g["stand_10s"]["episodes"] == 90
    assert g["episode_counts"]["min_per_seed"] == 30 and g["episode_counts"]["met"]
    assert out["table"]["unified"]["stand"]["mean_seconds"] == pytest.approx(1.8)
    assert out["table"]["separate"]["stand"]["per_seed_success"] == [0.0, 0.0, 0.0]
    assert (fake / "reports/step2/heldout_episodes.csv").exists()
    trend = rep.checkpoint_trend(runs)
    assert trend["0"][2048]["dev_score"] == 0.05
    kl = rep.kl_vs_std(runs)
    assert kl["0"]["corr_inv_std2_kl"] > 0.99
    assert kl["0"]["std_last_100k"] < kl["0"]["std_first_100k"]
    for name in ("hs_unified_vs_separate", "hs_curriculum_terms", "hs_checkpoints", "hs_kl_vs_std"):
        assert (fake / f"assets/{name}.png").exists()


def test_replication_adoption_rule(tmp_path):
    root = tmp_path / "sweeps"
    for v, scores in (("full", (0.01, 0.012, 0.011)), ("no_slip", (0.08, 0.07, 0.09))):
        for name, sc in zip((f"grid-{v}", f"rep-{v}-s1", f"rep-{v}-s2"), scores, strict=True):
            (root / name).mkdir(parents=True)
            _frame(10.0 * sc / 0.4 * 1.0, rms=0.3, scenarios=("stand", "walk_0.5"), n=4).to_csv(
                root / name / "hs_eval_heldout.csv", index=False
            )
    out = replicate.summarize(["full", "no_slip"], [1, 2], root)
    assert out["variants"]["no_slip"]["adopt"] is True
    assert out["variants"]["no_slip"]["diff_vs_full"] > 0


def test_sweep_compare_ranks_picks_against_held_out(fake):
    from robot_learning.agents import sweep

    root = fake / "runs/sweeps"
    states = fake / "experiments/sweeps"
    states.mkdir(parents=True)
    names = list(sweep.CANDIDATES)
    for kind in ("grid", "agent"):
        st = sweep.new_state(kind, 0)
        for i, n in enumerate(names):
            c = st["candidates"][n]
            c["evals"]["0"] = {"dev_score": 0.01 * i, "dev_score_se": 0.001}
            (root / c["run"]).mkdir(parents=True)
            (root / c["run"] / "state.json").write_text(
                json.dumps({"timesteps": 61440, "wall_time_s": 100.0})
            )
            _frame(1.0 + 0.1 * i, rms=0.3, scenarios=("stand", "walk_0.5"), n=4).to_csv(
                root / c["run"] / "hs_eval_heldout.csv", index=False
            )
        st["choice"] = names[-1] if kind == "grid" else names[0]
        st["candidates"][names[2]]["rejected"] = "reward-hacking flag (crawling=0.30)"
        st["confirm"] = {"scenarios": {"stand": {"successes": 0}}}
        st["decisions"] = [{"round": 0, "kept": [st["choice"]]}]
        (states / f"{kind}_state.json").write_text(json.dumps(st))
        (states / f"{kind}_state.tools.jsonl").write_text(
            json.dumps({"tool": "train", "ok": True, "latency_s": 1.5}) + "\n"
        )
    out = rep.sweep_compare(root, states)
    assert out["grid"]["choice_rank_among_grid_policies"] == 1
    assert out["agent"]["choice_rank_among_grid_policies"] == len(names)
    assert out["agent"]["rejected"] == {names[2]: "reward-hacking flag (crawling=0.30)"}
    assert out["grid"]["steps_spent"] == 61440 * len(names)
    assert out["term_effect_dev"]["no_air_time"] == pytest.approx(0.07)
    assert (fake / "assets/hs_sweeps.png").exists()

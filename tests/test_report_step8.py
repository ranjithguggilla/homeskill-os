"""Step-eight report: tables, curves, gates, tracking database and charts on a fake run tree."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import robot_learning.report_step8 as R


def _w(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _ep(stage, seed, success, split="dev", cap=0.25, agent="x"):
    return {
        "agent": agent,
        "split": split,
        "stage": stage,
        "cap": cap,
        "seed": seed,
        "success": success,
        "failure": "" if success else "drop",
        "events": {"grasp": 1.0, "lift": 2.0} if success else {},
        "fell": False,
        "dropped": not success,
        "assist_mean_frac": 0.1,
        "place_error_m": 0.02 if success else None,
        "steps": 100,
    }


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(R, "EVAL", Path("runs/step8/eval"))
    monkeypatch.setattr(R, "OUT", Path("reports/step8"))
    rng = np.random.default_rng(0)
    for prefix, p in (("mb8_ppo", 0.1), ("mb8_dagger", 0.6)):
        for s in range(3):
            d = Path("runs") / f"{prefix}-s{s}"
            d.mkdir(parents=True)
            (d / "run.json").write_text(
                json.dumps(
                    {
                        "run_id": d.name,
                        "config": {"algo": "ppo" if "ppo" in prefix else "dagger"},
                        "config_hash": "abc",
                        "code_hash": "def",
                        "env_steps": 200_000,
                        "wall_s": 10.0,
                        "hardware": "x86_64",
                        "expert_queries": 200_000 if "dagger" in prefix else None,
                    }
                )
            )
            tele = [
                {
                    "env_steps": 4096 * (i + 1),
                    "approx_kl": 0.02,
                    "explained_var": 0.5,
                    "reward_mean": 0.1 * i,
                    "stage_idx": i,
                    "success/reach": 0.1 * i,
                    "success/payload_stand": None,
                    "success/full": 0.0,
                }
                for i in range(3)
            ]
            _w(d / "telemetry.jsonl", tele)
            eps = [
                {
                    "env_steps": i,
                    "stage": "reach",
                    "success": bool(i % 2),
                    "failure": "",
                    "steps": 10,
                    "scenario_seed": 1,
                    "fell": False,
                    "dropped": False,
                    "assist_mean_frac": 0.0,
                    "terms": {"reach": 1.0},
                }
                for i in range(4)
            ]
            _w(d / "episodes.jsonl", eps)
            from torch.utils.tensorboard import SummaryWriter

            w = SummaryWriter(str(d / "tb"))
            for r in tele:
                for k in ("approx_kl", "explained_var", "reward_mean"):
                    w.add_scalar(k, r[k], r["env_steps"])
            w.close()
            rows = []
            for st in R.STAGES4:
                rows += [_ep(st, 7_100_000 + i, bool(rng.random() < p)) for i in range(10)]
            for c in R.CAPS:
                rows += [_ep("full", 7_000_000 + i, False, "nominal", c) for i in range(5)]
            _w(R.EVAL / f"{d.name}.jsonl", rows)
            for ck in (50_000, 100_000):
                ckrows = []
                for st in R.STAGES4:
                    ckrows += [_ep(st, 7_100_000 + i, bool(rng.random() < p)) for i in range(10)]
                _w(R.EVAL / f"{d.name}__ckpt_{ck}.jsonl", ckrows)
    for k in ("nominal_fixed", "nominal_retreat_only", "heldout_fixed"):
        _w(
            R.OUT / "episodes" / f"carried_{k}.jsonl",
            [
                {
                    "seed": 7_000_000 + i,
                    "success": i % 3 != 0,
                    "failure": "" if i % 3 else "drop",
                    "robot_table_contact_steps": 0,
                    "ik_fail_frac": 0.2,
                    "ik_fail_by_phase": {"lift": {"steps": 10, "leg_over": 0, "arm_over": 2}},
                }
                for i in range(6)
            ],
        )
    for name in ("nominal_sweep", "heldout"):
        _w(
            Path("reports/step7/episodes") / f"{name}.jsonl",
            [
                {
                    "seed": 7_000_000 + i,
                    "assist_cap": 0.25,
                    "success": i % 2 == 0,
                    "failure": "" if i % 2 == 0 else "prohibited_contact",
                    "robot_table_contact_steps": 0 if i % 2 == 0 else 3,
                }
                for i in range(6)
            ],
        )
    return tmp_path


def test_tables_curves_and_gates(tree, monkeypatch):
    monkeypatch.setattr(R, "ALL", {"ppo": "mb8_ppo", "dagger": "mb8_dagger"})
    keys = R.variant_keys("mb8_dagger")
    assert keys == ["mb8_dagger-s0", "mb8_dagger-s1", "mb8_dagger-s2"]
    s = R.agent_summary(keys)
    assert s["stages"]["reach"]["n"] == 30 and s["full"]["0.25"]["n"] == 15
    assert s["full"]["0.0"]["rate"] == 0.0
    dev = [7_100_000 + i for i in range(10)]
    curve = R.ckpt_curve("mb8_dagger", 0, dev)
    assert [p["steps"] for p in curve] == [50_000, 100_000, 200_000]
    stt = {
        "ppo": {f"s{s}": R.steps_to_threshold(R.ckpt_curve("mb8_ppo", s, dev)) for s in range(3)},
        "dagger": {
            f"s{s}": R.steps_to_threshold(R.ckpt_curve("mb8_dagger", s, dev)) for s in range(3)
        },
    }
    assert all(v == 50_000 for v in stt["dagger"].values())
    tr = {"dagger": R.training_block("mb8_dagger")}
    assert tr["dagger"]["s0"]["train_success_any"]["reach"] == 2
    gate = R.imitation_gate(stt, tr)
    assert gate["dagger"]["met"] and not gate["ppo_track"]["met"]
    c = R.carried()
    assert c["nominal_fixed"]["success"] == 4 and "lift" in c["ik_by_phase"]
    assert "nominal_fixed_minus_nominal_step7" in c["paired"]
    rl = R.rliable_block({"ppo": R.variant_keys("mb8_ppo"), "dagger": keys})
    assert rl["aggregates"]["dagger"]["mean"] > rl["aggregates"]["ppo"]["mean"]
    assert "P(dagger > ppo)" in rl["probability_of_improvement"]
    variants = {"ppo": R.agent_summary(R.variant_keys("mb8_ppo")), "dagger": s}
    summ = {"variants": variants, "best_full_task_variant": "dagger", "imitation_gate": gate}
    g = R.gates(summ)
    assert g["full_task_nominal_learned"]["status"] == "missed"
    assert g["imitation_fewer_steps"]["variants_meeting"] == ["dagger"]
    counts = R.tracking_db(Path("t.duckdb"))
    assert counts["runs"] == 6 and counts["evals"] > 0
    cc = R.tb_crosscheck("mb8_ppo-s0")
    assert cc["compared"] == 9 and cc["max_abs_diff"] < 1e-6
    Path("assets").mkdir()
    R.chart_carried(c, Path("assets/c.png"))
    R.chart_monitor(Path("assets/m.png"))
    R.chart_sample_efficiency({"dagger": {"s0": curve}}, Path("assets/s.png"))
    R.chart_final(variants, Path("assets/f.png"))
    R.chart_rliable(rl, Path("assets/r.png"))
    assert len(list(Path("assets").glob("*.png"))) == 5

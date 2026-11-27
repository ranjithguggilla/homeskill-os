"""HomeStride scenarios, success rules, hacking flags and the evaluate CLI path."""

import json

import numpy as np
import pandas as pd
import pytest

from robot_learning import evaluate, train
from robot_learning.evaluation import command_eval as ce
from robot_learning.policies.command_baselines import (
    COMMAND_BASELINES,
    PDHoldCommandPolicy,
    SkillSwitcher,
    ZeroCommandPolicy,
)


def test_held_out_seed_ranges_do_not_overlap():
    seen = set()
    for suite in ("heldout", "dev"):
        for sc in ce.SUITES[suite]["scenarios"]:
            seeds = ce.scenario_seeds(suite, sc)
            assert len(seeds) == ce.SUITES[suite]["episodes"]
            assert not seen & set(seeds)
            seen |= set(seeds)
    assert all(s >= 3_000_000 for s in seen)


@pytest.mark.parametrize("name", ce.HELD_OUT)
def test_every_scenario_builds(name):
    sc = ce.build_scenario(name, 3_000_000)
    assert sc.max_steps in (400, 667, 1000)
    assert sc.segments[0].start_step == 0
    if name.startswith("push"):
        assert len(sc.pushes) == 1 and 150 <= np.hypot(*sc.pushes[0].force) <= 250
    with pytest.raises(KeyError):
        ce.build_scenario("moonwalk", 0)


def _ep(**kw):
    base = {
        "scenario": "walk_0.5",
        "fell": False,
        "nonfinite": False,
        "steps": 667,
        "rms_speed_err": 0.2,
        "rms_yaw_err": 0.1,
        "aerial_per_s": 0.0,
        "max_segment_rms": 0.2,
        "end_speed": 0.1,
    }
    return base | kw


def test_success_rules():
    assert ce.success(_ep(), 667)
    assert not ce.success(_ep(rms_speed_err=0.3), 667)
    assert not ce.success(_ep(fell=True, steps=300), 667)
    assert ce.success(_ep(scenario="stand", steps=700, fell=True), 1000)
    assert not ce.success(_ep(scenario="stand", steps=600, fell=True), 1000)
    assert not ce.success(_ep(scenario="run_1.5", rms_speed_err=0.2, aerial_per_s=0.5), 667)
    assert ce.success(_ep(scenario="run_1.5", rms_speed_err=0.2, aerial_per_s=1.5), 667)
    assert not ce.success(_ep(scenario="transitions", max_segment_rms=0.4, steps=1000), 1000)
    assert not ce.success(_ep(scenario="stop", end_speed=0.3), 667)
    assert not ce.success(_ep(scenario="turn", rms_yaw_err=0.3), 667)
    assert ce.success(_ep(scenario="push_walk", steps=400), 400)


def test_settle_time():
    err = np.r_[np.ones(20), np.zeros(60)]
    assert ce._settle_time(err) == pytest.approx(20 * 0.015)
    assert ce._settle_time(np.ones(50)) == float("inf")


def test_baselines_fall_and_metrics_are_complete():
    frame = ce.run_suite(ZeroCommandPolicy(), "dev", ("stand",))
    assert len(frame) == 10 and frame["fell"].all() and not frame["success"].any()
    summary = ce.summarize(frame)
    assert summary["stand"]["episodes"] == 10 and summary["stand"]["falls"] == 10
    assert ce.dev_score(frame) == 0.0
    assert set(ce.term_shares(frame)) >= {"alive", "lin_track"}
    assert set(COMMAND_BASELINES) == {"random", "zero", "pd_hold"}


def test_pd_hold_is_deterministic():
    a = ce.run_suite(PDHoldCommandPolicy(), "hs_smoke")
    b = ce.run_suite(PDHoldCommandPolicy(), "hs_smoke")
    pd.testing.assert_frame_equal(a, b)


def test_hacking_flags_fire_and_stay_quiet():
    quiet = pd.DataFrame(
        [
            _ep(seconds=10.0, mean_speed=0.5, contact_steps_nonfoot=0.0, term_air_time=0.1)
            for _ in range(4)
        ]
    )
    assert ce.hacking_flags(quiet) == []
    still = quiet.assign(rms_speed_err=0.5)
    assert [f["flag"] for f in ce.hacking_flags(still)] == ["ignores_command"]
    stand = pd.DataFrame(
        [
            _ep(scenario="stand", seconds=5.0, mean_speed=0.0, fell=True, contact_steps_nonfoot=0.0)
            for _ in range(4)
        ]
    )
    lunge = pd.concat(
        [stand, quiet.assign(fell=True, seconds=1.0, mean_speed=0.7)], ignore_index=True
    )
    assert "lunge_and_fall" in [f["flag"] for f in ce.hacking_flags(lunge)]
    same_time = pd.concat(
        [stand.assign(seconds=1.0), quiet.assign(fell=True, seconds=1.0, mean_speed=0.7)],
        ignore_index=True,
    )
    assert "lunge_and_fall" not in [f["flag"] for f in ce.hacking_flags(same_time)]
    shuffle = quiet.assign(aerial_per_s=8.0)
    assert "shuffle_air_time" in [f["flag"] for f in ce.hacking_flags(shuffle)]
    crawl = quiet.assign(contact_steps_nonfoot=0.5)
    assert "crawling" in [f["flag"] for f in ce.hacking_flags(crawl)]


def test_skill_switcher_routes_by_command():
    class Const:
        def __init__(self, v):
            self.v = v

        def reset(self, env, seed):
            pass

        def __call__(self, obs, env=None):
            return np.full(17, self.v)

    sw = SkillSwitcher({0.0: Const(0.0), 0.5: Const(0.5), 1.0: Const(1.0)})
    sw.reset(None, 0)
    obs = np.zeros(64)
    for vx, want in ((0.0, 0.0), (0.4, 0.5), (0.8, 1.0), (1.5, 1.0)):
        obs[0] = vx
        assert sw(obs)[0] == want


def test_train_and_evaluate_homestride(tmp_path, monkeypatch, tiny_hs_config):
    monkeypatch.chdir(tmp_path)
    assert train.main(["--config", str(tiny_hs_config), "--session-budget-s", "0.01"]) == 0
    st = json.loads((tmp_path / "runs/tiny_hs-s0/state.json").read_text())
    assert not st["finished"]
    cur = json.loads((tmp_path / "runs/tiny_hs-s0/latest/curriculum.json").read_text())
    assert cur[0]["stage"] >= 0
    assert train.main(["--config", str(tiny_hs_config)]) == 0
    assert evaluate.main(["--run", "tiny_hs-s0", "--suite", "hs_smoke"]) == 0
    out = json.loads((tmp_path / "runs/tiny_hs-s0/hs_eval_hs_smoke.json").read_text())
    assert out["scenarios"]["stand"]["episodes"] == 1
    assert (
        evaluate.main(
            [
                "--switcher",
                "stand=tiny_hs-s0,walk_0.5=tiny_hs-s0",
                "--suite",
                "hs_smoke",
                "--checkpoint",
                "latest",
            ]
        )
        == 0
    )
    assert (tmp_path / "runs/separate/eval_latest/hs_eval_hs_smoke.csv").exists()
    assert evaluate.main(["--baseline", "zero", "--suite", "hs_smoke"]) == 0
    import duckdb

    con = duckdb.connect(str(tmp_path / "runs/tiny_hs-s0/telemetry.duckdb"))
    terms = con.execute("SELECT DISTINCT term FROM train_terms").fetchall()
    con.close()
    assert len(terms) == 10
    with pytest.raises(SystemExit):
        evaluate.main(["--baseline", "pd_hold", "--suite", "nominal"])

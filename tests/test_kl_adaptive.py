"""KL-adaptive learning rate: the rule, config hashes, telemetry and resume."""

import json
from types import SimpleNamespace

import duckdb
import pytest

from robot_learning.common.config import PPOParams, load_config
from robot_learning.policies import ppo


def test_rule_shrinks_grows_and_clamps():
    p = PPOParams(kl_adaptive_target=0.02)
    assert ppo.adapt_learning_rate(3e-4, 0.05, p) == pytest.approx(2e-4)
    assert ppo.adapt_learning_rate(3e-4, 0.005, p) == pytest.approx(4.5e-4)
    assert ppo.adapt_learning_rate(3e-4, 0.03, p) == pytest.approx(3e-4)
    assert ppo.adapt_learning_rate(1e-5, 1.0, p) == pytest.approx(1e-5)
    assert ppo.adapt_learning_rate(1e-3, 0.0, p) == pytest.approx(1e-3)
    assert ppo.adapt_learning_rate(3e-4, None, p) == 3e-4
    assert ppo.adapt_learning_rate(3e-4, float("nan"), p) == 3e-4
    assert ppo.adapt_learning_rate(3e-4, 1.0, PPOParams()) == 3e-4


def test_step_two_config_hash_is_unchanged():
    # hs_unified.yaml trained in step two under this hash; adding the KL fields must not move it
    assert load_config("configs/cpu/hs_unified.yaml").config_hash() == "274517ceecfe"
    kl = load_config("configs/cpu/hs_unified_kl.yaml")
    dr = load_config("configs/cpu/hs_dr_kl.yaml")
    assert kl.ppo.kl_adaptive_target == 0.02
    assert dr.env_kwargs["randomize"] == "train"
    assert len({kl.config_hash(), dr.config_hash(), "274517ceecfe"}) == 3


def test_tiny_kl_adaptive_run_logs_rates_episodes_and_resumes(tmp_path, tiny_hs_config):
    text = tiny_hs_config.read_text().replace("target_kl: 0.02", "kl_adaptive_target: 0.02")
    text = text.replace("mode: unified", "mode: unified\n  randomize: train")
    tiny_hs_config.write_text(text)
    cfg = load_config(tiny_hs_config)
    first = ppo.train(cfg, tmp_path, "tiny_hs-s0", stop_at_timesteps=512)
    assert not first.finished
    state = json.loads((tmp_path / "tiny_hs-s0" / "state.json").read_text())
    assert state["learning_rate"] > 0
    done = ppo.train(cfg, tmp_path, "tiny_hs-s0")
    assert done.finished and done.sessions == 2
    con = duckdb.connect(str(tmp_path / "tiny_hs-s0" / "telemetry.duckdb"), read_only=True)
    rates = [
        r[0]
        for r in con.execute(
            "SELECT learning_rate FROM train_metrics ORDER BY timesteps"
        ).fetchall()
    ]
    eps = con.execute(
        "SELECT count(*), min(payload_kg), max(payload_kg), sum(fell::INT) FROM train_episodes"
    ).fetchone()
    con.close()
    assert len(rates) == 4 and all(r is not None for r in rates)
    # the second session starts from the rate the first one saved
    assert rates[2] == pytest.approx(state["learning_rate"])
    assert eps[0] > 0 and 0.0 <= eps[1] <= eps[2] <= 3.0


def test_current_lr_reads_the_schedule():
    model = SimpleNamespace(lr_schedule=lambda _: 1.5e-4)
    assert ppo.current_lr(model) == 1.5e-4


def test_truncate_after_drops_rows_from_a_lost_session(tmp_path):
    from robot_learning.common import telemetry

    con = telemetry.connect(tmp_path / "t.duckdb")
    for t in (2048, 4096, 6144):
        telemetry.log_train_row(con, "r", {"timesteps": t})
        telemetry.log_train_episodes(con, "r", [{"timesteps": t, "length": 10}])
    telemetry.log_train_row(con, "other", {"timesteps": 9000})
    assert telemetry.truncate_after(con, "r", 4096) == 2
    left = con.execute("SELECT max(timesteps) FROM train_metrics WHERE run_id = 'r'").fetchone()
    assert left[0] == 4096
    assert telemetry.truncate_after(con, "r", 4096) == 0
    assert con.execute("SELECT count(*) FROM train_metrics WHERE run_id = 'other'").fetchone()[0]
    con.close()

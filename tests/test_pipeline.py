"""End to end on a tiny budget: train in two sessions, reload, evaluate, merge, report."""

import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from robot_learning import benchmark, cli, evaluate, smoke, train
from robot_learning.common import telemetry
from robot_learning.common.ledger import read_ledger
from robot_learning.evaluation.dashboard import dashboard_frames, learning_curve_band


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_full_loop(workdir, tiny_config):
    assert smoke.main(["--steps", "30"]) == 0
    # first session stops early; second resumes and finishes
    assert train.main(["--config", str(tiny_config), "--session-budget-s", "0.01"]) == 0
    state = json.loads((workdir / "runs/tiny-s0/state.json").read_text())
    assert state["finished"] is False and 0 < state["timesteps"] < 1024
    assert train.main(["--config", str(tiny_config)]) == 0
    state = json.loads((workdir / "runs/tiny-s0/state.json").read_text())
    assert state["finished"] and state["timesteps"] == 1024 and state["sessions"] == 2
    assert (workdir / "runs/tiny-s0/final/model.zip").exists()
    assert (workdir / "runs/tiny-s0/checkpoints/step_512/vecnormalize.pkl").exists()
    # every update, including the first one after a resume, must carry its optimiser stats
    con = duckdb.connect(str(workdir / "runs/tiny-s0/telemetry.duckdb"))
    n_rows, n_kl, n_ev = con.execute(
        "SELECT count(*), count(approx_kl), count(explained_variance) FROM train_metrics"
    ).fetchone()
    con.close()
    assert n_rows == 4 and n_kl == 4 and n_ev == 4

    assert (
        evaluate.main(
            ["--run", "tiny-s0", "--suite", "smoke", "--max-steps", "50", "--check-reload"]
        )
        == 0
    )
    parity = json.loads((workdir / "runs/tiny-s0/eval_smoke.json").read_text())["reload_parity"]
    assert parity["max_abs_action_diff"] == 0.0 and parity["identical_episode"]
    for name in ("random", "pd_stand"):
        assert evaluate.main(["--baseline", name, "--suite", "smoke", "--max-steps", "50"]) == 0

    assert benchmark.main(["--suite", "smoke", "--checkpoint-diagnostics"]) == 0
    diag = pd.read_csv(workdir / "reports/checkpoint_diagnostics.csv")
    assert list(diag["step"]) == [512, 1024] and np.isnan(diag["kl_from_previous"].iloc[0])
    assert diag["kl_from_previous"].iloc[1] >= 0 and diag["diag_episodes"].iloc[0] == 5
    metrics = json.loads((workdir / "metrics.json").read_text())
    assert metrics["checkpoint_diagnostics"]["rows"] == 2
    assert set(metrics["policies"]) == {"tiny", "random", "pd_stand"}
    assert metrics["policies"]["tiny"]["across_seeds"]["return"]["n_seeds"] == 1
    assert metrics["main_family"] == "tiny"
    fam = metrics["families"]["tiny"]
    assert fam["updates_logged"] == fam["updates_with_optimiser_stats"] == 4
    assert (workdir / "assets/training_health.png").exists()
    assert metrics["smoke"]["passed"] is True
    assert (workdir / "assets/eval_comparison.png").exists()

    ids = [r["experiment_id"] for r in read_ledger(workdir / "experiments/ledger.csv")]
    assert ids == ["smoke-s0", "tiny-s0", "baseline-random", "baseline-pd_stand"]

    frames = dashboard_frames(workdir / "reports/telemetry.duckdb")
    assert len(frames["runs"]) == 3
    assert set(frames["policy_summary"]["policy"]) == {"tiny", "random", "pd_stand"}
    assert frames["curves"]["n_runs"].iloc[0] == 1

    # rerunning a finished run is a no-op and does not duplicate the ledger row
    assert train.main(["--config", str(tiny_config)]) == 0
    assert len(read_ledger(workdir / "experiments/ledger.csv")) == 4


def test_config_change_blocks_resume(workdir, tiny_config):
    train.main(["--config", str(tiny_config), "--session-budget-s", "0.01"])
    with pytest.raises(ValueError, match="config changed"):
        train.main(["--config", str(tiny_config), "--total-timesteps", "4096"])


def test_merge_and_curve_band(tmp_path):
    for i, run in enumerate(("a", "b")):
        con = telemetry.connect(tmp_path / f"{run}.duckdb")
        telemetry.start_run(con, run, kind="ppo", policy="ppo", env_id="Humanoid-v5", seed=i)
        for t in range(1, 6):
            telemetry.log_train_row(
                con, run, {"timesteps": t * 100 + i, "wall_time_s": t, "ep_rew_mean": t * (i + 1)}
            )
        con.close()
    target = tmp_path / "all.duckdb"
    assert (
        telemetry.merge_into(
            target, [tmp_path / "a.duckdb", tmp_path / "b.duckdb", tmp_path / "missing.duckdb"]
        )
        == 2
    )
    # merging twice must not duplicate rows
    telemetry.merge_into(target, [tmp_path / "a.duckdb"])
    con = duckdb.connect(str(target))
    assert con.execute("SELECT count(*) FROM train_metrics").fetchone()[0] == 10
    train_df = con.execute("SELECT * FROM train_metrics").df()
    con.close()
    band = learning_curve_band(train_df)
    assert band["n_runs"].iloc[0] == 2
    assert np.all(band["min"] <= band["mean"]) and np.all(band["mean"] <= band["max"])


def test_cli_dispatch(capsys):
    assert cli.main(["--help"]) == 0
    assert cli.main(["unknown"]) == 2
    assert "usage" in capsys.readouterr().out


def test_dashboard_app_builds(workdir, tiny_config):
    pytest.importorskip("panel")
    from robot_learning.evaluation.dashboard import build_app

    train.main(["--config", str(tiny_config)])
    evaluate.main(["--run", "tiny-s0", "--suite", "smoke", "--max-steps", "20"])
    benchmark.main(["--suite", "smoke"])
    app = build_app(workdir / "reports/telemetry.duckdb")
    assert len(app.objects) == 2


def test_merge_drops_timestamps_unless_asked(tmp_path, monkeypatch):
    monkeypatch.delenv("HOMESKILL_LEDGER_DATES", raising=False)
    con = telemetry.connect(tmp_path / "a.duckdb")
    telemetry.start_run(con, "a", kind="ppo", policy="ppo", env_id="Humanoid-v5", seed=0)
    telemetry.finish_run(con, "a", total_timesteps=1, wall_time_s=1.0)
    con.close()
    telemetry.merge_into(tmp_path / "all.duckdb", [tmp_path / "a.duckdb"])
    con = duckdb.connect(str(tmp_path / "all.duckdb"))
    assert con.execute("SELECT started_at, finished_at FROM runs").fetchone() == (None, None)
    con.close()


def test_run_budget_counts_prior_sessions_once(workdir, tiny_config):
    # Regression: the remaining budget used to be subtracted twice, so every run stopped at
    # half its wall-clock budget once resumed.
    train.main(["--config", str(tiny_config), "--session-budget-s", "0.01"])
    state_path = workdir / "runs/tiny-s0/state.json"
    state = json.loads(state_path.read_text())
    state["wall_time_s"] = 70.0  # budget is 120 s: 70 s used must leave room to finish
    state_path.write_text(json.dumps(state))
    train.main(["--config", str(tiny_config)])
    state = json.loads(state_path.read_text())
    assert state["finished"] and not state["budget_hit"] and state["timesteps"] == 1024

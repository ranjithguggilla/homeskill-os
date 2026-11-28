"""Dynamics evaluation suites: seeds, pairing, conditions, Sobol design, CLI."""

import json

import numpy as np
import pandas as pd
import pytest

from robot_learning.evaluation import dynamics_eval as de
from robot_learning.physics import randomization as rz


def test_seed_blocks_are_disjoint_and_one_at_a_time_pairs_with_nominal():
    seen = set()
    for c in de.MAIN_CONDITIONS:
        for sc in de.SCENARIOS:
            s = de.condition_seeds(c, sc)
            assert len(s) == 30 and not (set(s) & seen)
            seen |= set(s)
            assert min(s) >= de.SEED0
    for c in de.ONE_AT_A_TIME:
        assert de.condition_seeds(c, "walk_0.5") == de.condition_seeds("nominal", "walk_0.5")[:10]


def test_condition_dynamics_are_deterministic_and_in_the_right_place():
    assert de.condition_dynamics("nominal", 1).is_nominal
    a = de.condition_dynamics("heldout_all", 5_000_123)
    assert a.values == de.condition_dynamics("heldout_all", 5_000_123).values
    assert not any(rz.in_train_range(a).values())
    t = de.condition_dynamics("train_range", 7)
    assert all(rz.in_train_range(t).values())
    one = de.condition_dynamics("heldout_motor_tau_s", 3)
    assert one["motor_tau_s"] > 0.02 and one["payload_kg"] == 0.0
    with pytest.raises(KeyError):
        de.condition_dynamics("mystery", 1)
    assert de.tier("nominal") == "S1" and de.tier("heldout_all") == "S2"


class Zero:
    def reset(self, env, seed):
        pass

    def __call__(self, obs, env=None):
        return np.zeros(17)


def test_run_conditions_small(monkeypatch):
    monkeypatch.setattr(de, "SCENARIOS", ("walk_0.5",))
    monkeypatch.setattr(de, "EPISODES", {**de.EPISODES, "nominal": 2, "heldout_payload_kg": 2})
    frame = de.run_conditions(Zero(), ("nominal", "heldout_payload_kg"))
    assert len(frame) == 4
    assert (frame.upright_s <= de.UPRIGHT_CAP_S).all()
    held = frame[frame.condition == "heldout_payload_kg"]
    assert (held.payload_kg > 3.0).all()
    # paired: identical start seeds as nominal
    assert list(held.scenario_seed) == list(frame[frame.condition == "nominal"].scenario_seed)
    s = de.summarize(frame)
    assert s["nominal"]["walk_0.5"]["episodes"] == 2


def test_sobol_design_shape_and_bounds():
    X = de.sobol_design(4)
    assert X.shape == (4 * (len(rz.PARAMS) + 2), len(rz.PARAMS))
    prob = de.sobol_problem()
    assert prob["names"] == list(rz.PARAMS)
    i = rz.PARAMS.index("obs_delay_steps")
    assert prob["bounds"][i][0] < 0 < 2 < prob["bounds"][i][1]


def test_run_sobol_rounds_integers(monkeypatch):
    row = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.6]
    monkeypatch.setattr(de, "sobol_design", lambda n, seed=0: np.tile(row, (2, 1)))
    frame = de.run_sobol(Zero(), 1)
    assert len(frame) == 2 and set(frame.obs_delay_steps) == {2.0}


def test_cli_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(de, "SCENARIOS", ("stand",))
    monkeypatch.setattr(de, "EPISODES", {c: 1 for c in de.CONDITIONS})
    assert (
        de.main(
            [
                "--baseline",
                "zero",
                "--runs-root",
                str(tmp_path),
                "--conditions",
                "nominal,heldout_all",
            ]
        )
        == 0
    )
    out = json.loads((tmp_path / "hs-baseline-zero" / "dyn_eval.json").read_text())
    assert out["episodes"] == 2
    assert len(pd.read_csv(tmp_path / "hs-baseline-zero" / "dyn_eval.csv")) == 2

from pathlib import Path

import pytest

from robot_learning.common.config import load_config
from robot_learning.common.ledger import LEDGER_COLUMNS, append_ledger, read_ledger
from robot_learning.common.provenance import library_versions, source_hash
from robot_learning.common.seeding import derive_seed

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("tier", ["smoke", "cpu", "gpu"])
def test_shipped_configs_load(tier):
    cfg = load_config(ROOT / "configs" / tier / "ppo_humanoid.yaml")
    assert cfg.env_id == "Humanoid-v5"
    assert cfg.total_timesteps > 0 and cfg.ppo.n_steps > 0


def test_config_hash_ignores_seed_but_not_budget(tiny_config):
    a = load_config(tiny_config, seed=0)
    b = load_config(tiny_config, seed=7)
    c = load_config(tiny_config, total_timesteps=2048)
    assert a.config_hash() == b.config_hash()
    assert a.config_hash() != c.config_hash()


def test_unknown_keys_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nlearning_rate: 0.1\n")
    with pytest.raises(ValueError, match="unknown keys"):
        load_config(bad)
    bad.write_text("name: x\nppo:\n  lr: 0.1\n")
    with pytest.raises(ValueError, match="unknown ppo keys"):
        load_config(bad)


def test_ledger_roundtrip_and_guards(tmp_path):
    path = tmp_path / "ledger.csv"
    row = append_ledger(
        path, {"experiment_id": "e1", "seed": 3, "validation_tier": "S1", "notes": None}
    )
    assert list(row) == list(LEDGER_COLUMNS)
    assert row["notes"] == "" and row["code_commit"] == ""
    assert read_ledger(path)[0]["seed"] == "3"
    with pytest.raises(ValueError, match="already"):
        append_ledger(path, {"experiment_id": "e1"})
    with pytest.raises(ValueError, match="unknown"):
        append_ledger(path, {"experiment_id": "e2", "score": 1})
    with pytest.raises(ValueError, match="S4/S5"):
        append_ledger(path, {"experiment_id": "e3", "validation_tier": "S4"})
    with pytest.raises(ValueError, match="validation_tier"):
        append_ledger(path, {"experiment_id": "e4", "validation_tier": "S9"})


def test_provenance_and_seeds():
    versions = library_versions()
    assert versions["gymnasium"] and versions["mujoco"]
    assert len(source_hash()) == 12
    assert derive_seed(1, 2) == derive_seed(1, 2) != derive_seed(1, 3)


def test_ledger_date_is_opt_in(monkeypatch):
    from robot_learning.common.ledger import ledger_date

    monkeypatch.delenv("HOMESKILL_LEDGER_DATES", raising=False)
    assert ledger_date() == ""
    monkeypatch.setenv("HOMESKILL_LEDGER_DATES", "1")
    assert len(ledger_date()) == 10

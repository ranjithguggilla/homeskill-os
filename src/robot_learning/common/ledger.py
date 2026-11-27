"""Append-only experiment ledger (experiments/ledger.csv).

Every training run, baseline and smoke check gets one row. Empty fields stay empty: a missing
code commit is written as "" rather than guessed.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

LEDGER_COLUMNS = (
    "experiment_id",
    "date",
    "hypothesis",
    "baseline_id",
    "code_commit",
    "seed",
    "hardware",
    "config_hash",
    "data_hash",
    "validation_tier",
    "training_steps",
    "wall_time",
    "metrics_path",
    "artifact_path",
    "outcome",
    "notes",
)

VALIDATION_TIERS = ("S0", "S1", "S2", "S3", "S4", "S5")


def ledger_date() -> str:
    """Calendar date for the ``date`` column, only when HOMESKILL_LEDGER_DATES=1.

    The published ledger leaves the column empty (commit history already carries time), while a
    private working ledger can opt in.
    """
    import datetime as dt
    import os

    return dt.date.today().isoformat() if os.environ.get("HOMESKILL_LEDGER_DATES") == "1" else ""


def read_ledger(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def append_ledger(path: str | Path, row: dict[str, Any]) -> dict[str, str]:
    """Validate and append one row; returns the row as written."""
    unknown = set(row) - set(LEDGER_COLUMNS)
    if unknown:
        raise ValueError(f"unknown ledger columns: {sorted(unknown)}")
    if not row.get("experiment_id"):
        raise ValueError("experiment_id is required")
    tier = row.get("validation_tier", "")
    if tier and tier not in VALIDATION_TIERS:
        raise ValueError(f"validation_tier must be one of {VALIDATION_TIERS}, got {tier!r}")
    if tier in ("S4", "S5"):
        raise ValueError(
            "S4/S5 rows need submitted hardware evidence and are never written by runs"
        )
    path = Path(path)
    existing = {r["experiment_id"] for r in read_ledger(path)}
    if row["experiment_id"] in existing:
        raise ValueError(f"experiment_id {row['experiment_id']} already in ledger")
    out = {col: "" if row.get(col) is None else str(row.get(col, "")) for col in LEDGER_COLUMNS}
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(out)
    return out

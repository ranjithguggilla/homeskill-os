"""Default locations, overridable from the command line."""

from __future__ import annotations

from pathlib import Path

RUNS = Path("runs")
REPORTS = Path("reports")
ASSETS = Path("assets")
LEDGER = Path("experiments/ledger.csv")
TELEMETRY = REPORTS / "telemetry.duckdb"
METRICS = Path("metrics.json")

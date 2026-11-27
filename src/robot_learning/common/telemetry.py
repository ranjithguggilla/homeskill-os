"""Run telemetry in DuckDB: runs, per-rollout training stats and per-episode evaluations.

Training processes write their own small DuckDB file (parallel seeds would fight over one
writer lock); ``merge_into`` folds those into the shared monitoring database afterwards.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id VARCHAR PRIMARY KEY,
    kind VARCHAR,            -- ppo | baseline | smoke
    policy VARCHAR,
    env_id VARCHAR,
    seed INTEGER,
    config_hash VARCHAR,
    config_json VARCHAR,
    versions_json VARCHAR,
    hardware VARCHAR,
    started_at TIMESTAMP,
    finished_at TIMESTAMP,
    total_timesteps BIGINT,
    wall_time_s DOUBLE,
    status VARCHAR
);
CREATE TABLE IF NOT EXISTS train_metrics (
    run_id VARCHAR,
    timesteps BIGINT,
    wall_time_s DOUBLE,
    fps DOUBLE,
    ep_rew_mean DOUBLE,
    ep_len_mean DOUBLE,
    approx_kl DOUBLE,
    clip_fraction DOUBLE,
    entropy_loss DOUBLE,
    value_loss DOUBLE,
    policy_gradient_loss DOUBLE,
    explained_variance DOUBLE,
    std DOUBLE
);
CREATE TABLE IF NOT EXISTS train_terms (
    run_id VARCHAR,
    timesteps BIGINT,
    stage VARCHAR,           -- curriculum stage at the end of the iteration ('' without one)
    episodes INTEGER,        -- episodes that finished during the iteration
    term VARCHAR,
    mean_per_episode DOUBLE  -- weighted reward term summed over an episode, averaged
);
CREATE TABLE IF NOT EXISTS eval_episodes (
    run_id VARCHAR,
    policy VARCHAR,
    suite VARCHAR,
    scenario_seed BIGINT,
    episode_return DOUBLE,
    episode_length INTEGER,
    fell BOOLEAN,
    truncated BOOLEAN,
    mean_x_velocity DOUBLE,
    x_distance DOUBLE,
    ctrl_cost DOUBLE,
    min_torso_height DOUBLE,
    nonfinite BOOLEAN
);
"""

TRAIN_COLUMNS = (
    "timesteps",
    "wall_time_s",
    "fps",
    "ep_rew_mean",
    "ep_len_mean",
    "approx_kl",
    "clip_fraction",
    "entropy_loss",
    "value_loss",
    "policy_gradient_loss",
    "explained_variance",
    "std",
)

EVAL_COLUMNS = (
    "scenario_seed",
    "episode_return",
    "episode_length",
    "fell",
    "truncated",
    "mean_x_velocity",
    "x_distance",
    "ctrl_cost",
    "min_torso_height",
    "nonfinite",
)


def connect(path: str | Path, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    path = Path(path)
    if not read_only:
        path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path), read_only=read_only)
    if not read_only:
        con.execute(SCHEMA)
    return con


def start_run(
    con,
    run_id: str,
    *,
    kind: str,
    policy: str,
    env_id: str,
    seed: int,
    config_hash: str = "",
    config: dict[str, Any] | None = None,
    versions: dict[str, str] | None = None,
    hardware: str = "",
) -> None:
    con.execute(
        "INSERT OR REPLACE INTO runs VALUES "
        "(?, ?, ?, ?, ?, ?, ?, ?, ?, now(), NULL, 0, 0, 'running')",
        [
            run_id,
            kind,
            policy,
            env_id,
            seed,
            config_hash,
            json.dumps(config or {}),
            json.dumps(versions or {}),
            hardware,
        ],
    )


def finish_run(
    con, run_id: str, *, total_timesteps: int, wall_time_s: float, status: str = "finished"
) -> None:
    con.execute(
        "UPDATE runs SET finished_at = now(), total_timesteps = ?, wall_time_s = ?, status = ? "
        "WHERE run_id = ?",
        [total_timesteps, wall_time_s, status, run_id],
    )


def log_train_row(con, run_id: str, row: dict[str, float]) -> None:
    values = [row.get(col) for col in TRAIN_COLUMNS]
    placeholders = ", ".join(["?"] * (len(TRAIN_COLUMNS) + 1))
    con.execute(f"INSERT INTO train_metrics VALUES ({placeholders})", [run_id, *values])


def log_term_rows(
    con,
    run_id: str,
    timesteps: int,
    stage: str,
    episodes: int,
    means: dict[str, float],
) -> None:
    con.executemany(
        "INSERT INTO train_terms VALUES (?, ?, ?, ?, ?, ?)",
        [[run_id, timesteps, stage, episodes, k, float(v)] for k, v in sorted(means.items())],
    )


def log_eval_episodes(
    con, run_id: str, policy: str, suite: str, episodes: list[dict[str, Any]]
) -> None:
    con.execute("DELETE FROM eval_episodes WHERE run_id = ? AND suite = ?", [run_id, suite])
    if not episodes:
        return
    frame = pd.DataFrame(episodes)[list(EVAL_COLUMNS)]
    frame.insert(0, "suite", suite)
    frame.insert(0, "policy", policy)
    frame.insert(0, "run_id", run_id)
    con.register("eval_frame", frame)
    con.execute("INSERT INTO eval_episodes SELECT * FROM eval_frame")
    con.unregister("eval_frame")


def merge_into(target: str | Path, sources: list[str | Path]) -> int:
    """Copy runs/train_metrics/eval_episodes from per-run databases into ``target``."""
    con = connect(target)
    merged = 0
    for src in sources:
        src = Path(src)
        if not src.exists():
            continue
        con.execute(f"ATTACH '{src.as_posix()}' AS src (READ_ONLY)")
        run_ids = [r[0] for r in con.execute("SELECT run_id FROM src.runs").fetchall()]
        tables = [
            r[0]
            for r in con.execute(
                "SELECT table_name FROM duckdb_tables() WHERE database_name = 'src'"
            ).fetchall()
        ]
        for table in [
            t for t in ("runs", "train_metrics", "train_terms", "eval_episodes") if t in tables
        ]:
            con.execute(f"DELETE FROM {table} WHERE run_id IN (SELECT run_id FROM src.runs)")
            con.execute(f"INSERT INTO {table} SELECT * FROM src.{table}")
        con.execute("DETACH src")
        merged += len(run_ids)
    if os.environ.get("HOMESKILL_LEDGER_DATES") != "1":
        # the shared database is published; wall-clock timestamps stay in the per-run files
        con.execute("UPDATE runs SET started_at = NULL, finished_at = NULL")
    con.close()
    return merged

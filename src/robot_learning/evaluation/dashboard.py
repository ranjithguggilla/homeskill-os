"""Training and evaluation monitoring dashboard over the DuckDB telemetry store.

``dashboard_frames`` does all the querying and is unit-tested; ``build_app`` only lays the frames
out with Panel. Serve it with ``python -m robot_learning.dashboard --db reports/telemetry.duckdb``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from robot_learning.common import telemetry
from robot_learning.evaluation.health import check_training_health
from robot_learning.evaluation.metrics import bootstrap_ci

CURVE_GRID = 50


def dashboard_frames(db_path: str | Path) -> dict[str, pd.DataFrame]:
    con = telemetry.connect(db_path, read_only=True)
    try:
        runs = con.execute(
            "SELECT run_id, kind, policy, seed, total_timesteps, round(wall_time_s, 1) AS wall_s, "
            "status, config_hash FROM runs ORDER BY kind, policy, seed"
        ).df()
        train = con.execute("SELECT * FROM train_metrics ORDER BY run_id, timesteps").df()
        evals = con.execute(
            """
            SELECT policy, suite, run_id,
                   count(*) AS episodes,
                   avg(episode_return) AS mean_return,
                   avg(episode_length) AS mean_length,
                   avg(CAST(fell AS DOUBLE)) AS fall_rate,
                   avg(mean_x_velocity) AS mean_x_velocity,
                   sum(CAST(nonfinite AS INTEGER)) AS nonfinite
            FROM eval_episodes GROUP BY policy, suite, run_id ORDER BY policy, run_id
            """
        ).df()
        episodes = con.execute("SELECT * FROM eval_episodes").df()
    finally:
        con.close()
    return {
        "runs": runs,
        "train": train,
        "curves": learning_curve_band(train),
        "evals": evals,
        "policy_summary": policy_summary(episodes),
        "alerts": check_training_health(train) if not train.empty else pd.DataFrame(),
    }


def learning_curve_band(
    train: pd.DataFrame, x: str = "timesteps", y: str = "ep_rew_mean"
) -> pd.DataFrame:
    """Interpolate each run onto a shared grid and report mean, min and max across seeds."""
    if train.empty:
        return pd.DataFrame(columns=[x, "mean", "min", "max", "n_runs"])
    data = train.dropna(subset=[y])
    hi = data.groupby("run_id")[x].max().min()
    lo = data.groupby("run_id")[x].min().max()
    if not np.isfinite(hi) or hi <= lo:
        return pd.DataFrame(columns=[x, "mean", "min", "max", "n_runs"])
    grid = np.linspace(lo, hi, CURVE_GRID)
    curves = np.vstack(
        [
            np.interp(grid, g[x].to_numpy(float), g[y].to_numpy(float))
            for _, g in data.groupby("run_id")
        ]
    )
    return pd.DataFrame(
        {
            x: grid,
            "mean": curves.mean(0),
            "min": curves.min(0),
            "max": curves.max(0),
            "n_runs": curves.shape[0],
        }
    )


def policy_summary(episodes: pd.DataFrame) -> pd.DataFrame:
    if episodes.empty:
        return pd.DataFrame()
    rows = []
    for (policy, suite), g in episodes.groupby(["policy", "suite"]):
        lo, hi = bootstrap_ci(g["episode_return"].to_numpy(float))
        rows.append(
            {
                "policy": policy,
                "suite": suite,
                "runs": g["run_id"].nunique(),
                "episodes": len(g),
                "mean_return": g["episode_return"].mean(),
                "return_ci_low": lo,
                "return_ci_high": hi,
                "seconds_upright": g["episode_length"].mean() * 0.015,
                "fall_rate": g["fell"].mean(),
                "mean_x_velocity": g["mean_x_velocity"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("mean_return", ascending=False).reset_index(drop=True)


def build_app(db_path: str | Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import panel as pn

    pn.extension("tabulator")
    frames = dashboard_frames(db_path)

    def curve_fig(y: str, title: str):
        fig, ax = plt.subplots(figsize=(6, 3.2))
        for run_id, g in frames["train"].groupby("run_id"):
            ax.plot(g["timesteps"], g[y], lw=1, label=run_id)
        ax.set_title(title)
        ax.set_xlabel("environment steps")
        ax.legend(fontsize=7)
        fig.tight_layout()
        plt.close(fig)
        return pn.pane.Matplotlib(fig, dpi=110, tight=True)

    n_alerts = len(frames["alerts"])
    header = pn.pane.Markdown(
        f"## HomeStride training monitor\n{len(frames['runs'])} runs, "
        f"{len(frames['train'])} PPO updates logged, {n_alerts} health alerts"
    )
    training = pn.Column(
        pn.Row(
            curve_fig("ep_rew_mean", "episode return (training)"),
            curve_fig("ep_len_mean", "episode length (training)"),
        ),
        pn.Row(
            curve_fig("approx_kl", "approx KL"),
            curve_fig("explained_variance", "value explained variance"),
        ),
        pn.Row(curve_fig("fps", "throughput (steps/s)"), curve_fig("std", "action std")),
    )
    tabs = pn.Tabs(
        ("Training", training),
        ("Evaluation", pn.widgets.Tabulator(frames["policy_summary"], disabled=True)),
        ("Per run", pn.widgets.Tabulator(frames["evals"], disabled=True)),
        ("Alerts", pn.widgets.Tabulator(frames["alerts"], disabled=True)),
        ("Runs", pn.widgets.Tabulator(frames["runs"], disabled=True)),
    )
    return pn.Column(header, tabs)

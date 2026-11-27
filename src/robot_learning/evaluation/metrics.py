"""Summary statistics with bootstrap intervals; per-seed values are always kept."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

CONTROL_DT = 0.015


def bootstrap_ci(
    values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0, stat=np.mean
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return (float("nan"), float("nan"))
    if values.size == 1:
        return (float(values[0]), float(values[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    stats = stat(values[idx], axis=1)
    return (float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2)))


def summarize_episodes(episodes: pd.DataFrame) -> dict[str, Any]:
    """Episode-level summary for one policy (or one seed of a policy)."""
    n = len(episodes)
    out: dict[str, Any] = {"episodes": n}
    for col, key in (
        ("episode_return", "return"),
        ("episode_length", "length"),
        ("mean_x_velocity", "x_velocity"),
        ("x_distance", "x_distance"),
        ("ctrl_cost", "ctrl_cost"),
    ):
        vals = episodes[col].to_numpy(dtype=float)
        lo, hi = bootstrap_ci(vals)
        out[key] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if n > 1 else 0.0,
            "ci95": [lo, hi],
        }
    fell = episodes["fell"].to_numpy(dtype=float)
    out["falls"] = int(fell.sum())
    lo, hi = bootstrap_ci(fell)
    out["fall_rate"] = {"mean": float(fell.mean()), "ci95": [lo, hi]}
    survived = (episodes["episode_length"] >= 1000).to_numpy(dtype=float)
    out["full_episode_rate"] = float(survived.mean())
    out["seconds_upright"] = float(episodes["episode_length"].mean() * CONTROL_DT)
    out["nonfinite_episodes"] = int(episodes["nonfinite"].sum())
    return out


def summarize_across_seeds(per_seed_means: dict[int, float]) -> dict[str, Any]:
    """Mean, std and a seed-level bootstrap interval of one metric across training seeds."""
    vals = np.array(list(per_seed_means.values()), dtype=float)
    lo, hi = bootstrap_ci(vals)
    return {
        "per_seed": {str(k): float(v) for k, v in per_seed_means.items()},
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
        "ci95": [lo, hi],
        "n_seeds": int(vals.size),
    }

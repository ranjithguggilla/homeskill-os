"""Training health checks over the telemetry table. Each alert names the run, step and rule."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HealthRules:
    max_approx_kl: float = 0.05
    max_clip_fraction: float = 0.35
    min_explained_variance: float = 0.0
    warmup_updates: int = 5
    fps_drop_ratio: float = 0.5
    plateau_window: int = 30
    plateau_min_gain: float = 0.0


def check_training_health(df: pd.DataFrame, rules: HealthRules | None = None) -> pd.DataFrame:
    """Return one row per alert: run_id, timesteps, rule, value, threshold."""
    rules = rules or HealthRules()
    alerts: list[dict] = []
    for run_id, g in df.sort_values("timesteps").groupby("run_id"):
        g = g.reset_index(drop=True)
        numeric = g.drop(columns=["run_id"]).apply(pd.to_numeric, errors="coerce")
        for col in numeric.columns:
            bad = numeric[col].notna() & ~np.isfinite(numeric[col].astype(float))
            for i in np.flatnonzero(bad.to_numpy()):
                alerts.append(_alert(run_id, g, i, f"non_finite_{col}", numeric[col][i], None))
        after = g.index >= rules.warmup_updates
        for i in np.flatnonzero(after & (g["approx_kl"] > rules.max_approx_kl)):
            alerts.append(_alert(run_id, g, i, "kl_spike", g["approx_kl"][i], rules.max_approx_kl))
        for i in np.flatnonzero(after & (g["clip_fraction"] > rules.max_clip_fraction)):
            alerts.append(
                _alert(
                    run_id,
                    g,
                    i,
                    "clip_fraction_high",
                    g["clip_fraction"][i],
                    rules.max_clip_fraction,
                )
            )
        for i in np.flatnonzero(after & (g["explained_variance"] < rules.min_explained_variance)):
            alerts.append(
                _alert(
                    run_id,
                    g,
                    i,
                    "value_fit_poor",
                    g["explained_variance"][i],
                    rules.min_explained_variance,
                )
            )
        inst_fps = _instant_fps(g)
        if inst_fps.notna().sum() > rules.warmup_updates:
            median = float(inst_fps.median())
            for i in np.flatnonzero(after & (inst_fps < rules.fps_drop_ratio * median)):
                alerts.append(
                    _alert(
                        run_id,
                        g,
                        i,
                        "throughput_drop",
                        float(inst_fps[i]),
                        rules.fps_drop_ratio * median,
                    )
                )
        rew = g["ep_rew_mean"].dropna()
        if len(rew) >= 2 * rules.plateau_window:
            recent = rew.iloc[-rules.plateau_window :].mean()
            before = rew.iloc[-2 * rules.plateau_window : -rules.plateau_window].mean()
            if recent - before <= rules.plateau_min_gain:
                alerts.append(
                    _alert(
                        run_id,
                        g,
                        len(g) - 1,
                        "return_plateau",
                        recent - before,
                        rules.plateau_min_gain,
                    )
                )
    cols = ["run_id", "timesteps", "rule", "value", "threshold"]
    return pd.DataFrame(alerts, columns=cols)


def _instant_fps(g: pd.DataFrame) -> pd.Series:
    dt = g["wall_time_s"].diff()
    ds = g["timesteps"].diff()
    return (ds / dt).where(dt > 0)


def _alert(run_id, g, i, rule, value, threshold) -> dict:
    return {
        "run_id": run_id,
        "timesteps": int(g["timesteps"][i]),
        "rule": rule,
        "value": float(value),
        "threshold": threshold,
    }

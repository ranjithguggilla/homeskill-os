"""Step-one follow-up: is the late drop in training return after ~650k steps real, and why?

Reads the step-one telemetry (per-update training return, 3 seeds x 1M steps) and the checkpoint
diagnostics (action std, KL between consecutive checkpoints, 5-episode diagnostic return), and
writes reports/step2/late_decline.json plus assets/hs_late_decline.png.

    python scripts/late_decline.py
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def slope_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """OLS slope per 100k steps with a moving-block bootstrap interval (blocks of 10 updates)."""
    x = (x - x.mean()) / 1e5
    beta = float(np.polyfit(x, y, 1)[0])
    rng = np.random.default_rng(seed)
    n, block = len(x), 10
    starts = np.arange(0, n - block + 1)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, n // block)])
        boots.append(np.polyfit(x[idx], y[idx], 1)[0])
    return beta, [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]


def main(
    db: str = "reports/telemetry.duckdb",
    diag: str = "reports/checkpoint_diagnostics.csv",
    out_dir: str = "reports/step2",
    asset: str = "assets/hs_late_decline.png",
) -> dict:
    con = duckdb.connect(db, read_only=True)
    tm = con.execute(
        "SELECT run_id, timesteps, ep_rew_mean FROM train_metrics "
        "WHERE run_id LIKE 'ppo_cpu-s%' ORDER BY run_id, timesteps"
    ).df()
    con.close()
    dg = pd.read_csv(diag)
    dg = dg[dg["run_id"].str.match(r"ppo_cpu-s\d$")]
    result: dict = {"seeds": {}}
    for run, g in tm.groupby("run_id"):
        early = g[(g.timesteps > 250_000) & (g.timesteps <= 650_000)]
        late = g[g.timesteps > 650_000]
        b_early, ci_early = slope_ci(early.timesteps.to_numpy(float), early.ep_rew_mean.to_numpy())
        b_late, ci_late = slope_ci(late.timesteps.to_numpy(float), late.ep_rew_mean.to_numpy())
        d = dg[dg.run_id == run].set_index("step")
        result["seeds"][run] = {
            "slope_250k_650k_per_100k": b_early,
            "slope_250k_650k_ci95": ci_early,
            "slope_650k_1m_per_100k": b_late,
            "slope_650k_1m_ci95": ci_late,
            "peak_train_return": float(g.ep_rew_mean.max()),
            "peak_at_steps": int(g.loc[g.ep_rew_mean.idxmax(), "timesteps"]),
            "final_train_return": float(g.ep_rew_mean.iloc[-10:].mean()),
            "action_std_600k": float(d.loc[600_000, "action_std_mean"]),
            "action_std_1m": float(d.loc[1_000_000, "action_std_mean"]),
            "kl_step_600k": float(d.loc[600_000, "kl_from_previous"]),
            "kl_step_1m": float(d.loc[1_000_000, "kl_from_previous"]),
            "diag_return_600k": float(d.loc[600_000, "diag_return_mean"]),
            "diag_return_1m": float(d.loc[1_000_000, "diag_return_mean"]),
        }
    seeds = result["seeds"].values()
    result["declining_seeds"] = sum(s["slope_650k_1m_ci95"][1] < 0 for s in seeds)
    result["n_seeds"] = len(result["seeds"])
    result["mean_late_slope_per_100k"] = float(
        np.mean([s["slope_650k_1m_per_100k"] for s in seeds])
    )
    result["std_shrink_600k_to_1m"] = float(
        np.mean([1 - s["action_std_1m"] / s["action_std_600k"] for s in seeds])
    )
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "late_decline.json").write_text(json.dumps(result, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for run, g in tm.groupby("run_id"):
        roll = g.ep_rew_mean.rolling(15, min_periods=1).mean()
        axes[0].plot(g.timesteps / 1e6, roll, label=run.replace("ppo_cpu-", "seed "))
    axes[0].axvline(0.65, color="grey", ls=":", lw=1)
    axes[0].set_xlabel("environment steps (millions)")
    axes[0].set_ylabel("training return (15-update rolling mean)")
    axes[0].set_title("Step-one runs: return flattens or drops after 650k")
    axes[0].legend(frameon=False)
    for run, g in dg.groupby("run_id"):
        axes[1].plot(
            g.step / 1e6,
            g.kl_from_previous,
            marker="o",
            ms=3,
            label=run.replace("ppo_cpu-", "seed "),
        )
    ax2 = axes[1].twinx()
    mean_std = dg.groupby("step").action_std_mean.mean()
    ax2.plot(mean_std.index / 1e6, mean_std.values, color="black", ls="--", label="action std")
    ax2.set_ylabel("mean action std (dashed)")
    axes[1].set_xlabel("environment steps (millions)")
    axes[1].set_ylabel("KL from previous 100k checkpoint")
    axes[1].set_title("Policy keeps moving while exploration shrinks")
    axes[1].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    Path(asset).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(asset, dpi=130)
    plt.close(fig)
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))

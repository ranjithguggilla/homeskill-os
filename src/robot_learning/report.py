"""Charts and metrics.json from the merged telemetry database."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from robot_learning.common import telemetry  # noqa: E402
from robot_learning.evaluation.dashboard import learning_curve_band  # noqa: E402
from robot_learning.evaluation.health import check_training_health  # noqa: E402
from robot_learning.evaluation.metrics import (  # noqa: E402
    summarize_across_seeds,
    summarize_episodes,
)

STAND_SECONDS = 10.0
STAND_STEPS = int(round(STAND_SECONDS / 0.015))  # 667 control steps
BASELINE_ORDER = ("random", "zero", "pd_stand")
COLORS = {"pd_stand": "#c97c1d", "zero": "#8d8d8d", "random": "#b23a48"}
LABELS = {"pd_stand": "PD hold (privileged)", "zero": "zero torque", "random": "random"}
PPO_COLOR = "#2a6f97"
FAMILY_COLORS = ("#2a6f97", "#6a4c93", "#2b9348", "#d1495b")


def color(policy: str) -> str:
    return COLORS.get(policy, PPO_COLOR)


def label(policy: str) -> str:
    return LABELS.get(policy, f"PPO ({policy})")


def family(run_id: str) -> str:
    """Run family: the config name, i.e. the run id without its -s<seed> suffix."""
    return run_id.rsplit("-s", 1)[0]


def main_family(runs: pd.DataFrame) -> str | None:
    """The PPO family with the largest per-run step budget (the headline runs)."""
    ppo = runs[runs["kind"] == "ppo"]
    if ppo.empty:
        return None
    sizes = ppo.assign(fam=ppo["run_id"].map(family)).groupby("fam")["total_timesteps"].mean()
    return str(sizes.idxmax())


def load(db: Path) -> dict[str, pd.DataFrame]:
    con = telemetry.connect(db, read_only=True)
    try:
        return {
            t: con.execute(f"SELECT * FROM {t}").df()
            for t in ("runs", "train_metrics", "eval_episodes")
        }
    finally:
        con.close()


def stand_rate(ep: pd.DataFrame) -> float:
    return float((ep["episode_length"] >= STAND_STEPS).mean())


def build_metrics(frames: dict[str, pd.DataFrame], suite: str, extra: dict) -> dict:
    ev = frames["eval_episodes"]
    ev = ev[ev["suite"] == suite]
    out: dict = {"suite": suite, "policies": {}}
    for policy, g in ev.groupby("policy"):
        entry = {"pooled": summarize_episodes(g), "stand_10s_rate": stand_rate(g)}
        if policy not in BASELINE_ORDER:
            per_seed = {}
            for run_id, gr in g.groupby("run_id"):
                s = summarize_episodes(gr)
                s["stand_10s_rate"] = stand_rate(gr)
                per_seed[run_id] = s
            entry["per_seed"] = per_seed
            seeds = {int(r.rsplit("-s", 1)[1]): v for r, v in per_seed.items()}
            entry["across_seeds"] = {
                "return": summarize_across_seeds(
                    {k: v["return"]["mean"] for k, v in seeds.items()}
                ),
                "seconds_upright": summarize_across_seeds(
                    {k: v["seconds_upright"] for k, v in seeds.items()}
                ),
                "fall_rate": summarize_across_seeds(
                    {k: v["fall_rate"]["mean"] for k, v in seeds.items()}
                ),
                "stand_10s_rate": summarize_across_seeds(
                    {k: v["stand_10s_rate"] for k, v in seeds.items()}
                ),
                "x_velocity": summarize_across_seeds(
                    {k: v["x_velocity"]["mean"] for k, v in seeds.items()}
                ),
            }
        out["policies"][policy] = entry
    runs = frames["runs"]
    ppo_runs = runs[runs["kind"] == "ppo"]
    out["training"] = {
        "runs": ppo_runs[["run_id", "seed", "total_timesteps", "wall_time_s", "status"]].to_dict(
            orient="records"
        ),
        "mean_wall_time_s": float(ppo_runs["wall_time_s"].mean()) if len(ppo_runs) else None,
        "mean_steps_per_s": float((ppo_runs["total_timesteps"] / ppo_runs["wall_time_s"]).mean())
        if len(ppo_runs)
        else None,
    }
    tm = frames["train_metrics"]
    out["main_family"] = main_family(runs)
    out["families"] = family_summary(tm, runs)
    alerts = check_training_health(tm) if not tm.empty else pd.DataFrame(columns=["rule"])
    out["health_alerts"] = {
        "total": int(len(alerts)),
        "by_rule": alerts["rule"].value_counts().to_dict(),
    }
    out.update(extra)
    return out


def family_summary(tm: pd.DataFrame, runs: pd.DataFrame) -> dict:
    """Per PPO family: update statistics and end-of-training return, averaged over seeds."""
    out: dict = {}
    if tm.empty:
        return out
    tm = tm.assign(fam=tm["run_id"].map(family))
    for fam, g in tm.groupby("fam"):
        last = g.sort_values("timesteps").groupby("run_id").tail(1)
        fam_runs = runs[runs["run_id"].map(family) == fam]
        out[fam] = {
            "seeds": int(g["run_id"].nunique()),
            "updates_logged": int(len(g)),
            "updates_with_optimiser_stats": int(g["approx_kl"].notna().sum()),
            "mean_approx_kl": _nanmean(g["approx_kl"]),
            "mean_clip_fraction": _nanmean(g["clip_fraction"]),
            "final_explained_variance": _nanmean(last["explained_variance"]),
            "final_training_return": float(last["ep_rew_mean"].mean()),
            "final_training_return_per_seed": {
                r: float(v) for r, v in zip(last["run_id"], last["ep_rew_mean"], strict=True)
            },
            "final_training_ep_len": float(last["ep_len_mean"].mean()),
            "steps_per_run": float(fam_runs["total_timesteps"].mean()),
            "wall_time_s_per_run": float(fam_runs["wall_time_s"].mean()),
        }
    return out


def _nanmean(series: pd.Series) -> float | None:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    return float(vals.mean()) if len(vals) else None


def _savefig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def chart_learning_curves(tm: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, x, xlabel in (
        (axes[0], "timesteps", "environment steps"),
        (axes[1], "wall_time_s", "wall-clock seconds"),
    ):
        for _run_id, g in tm.groupby("run_id"):
            ax.plot(g[x], g["ep_rew_mean"], lw=0.8, alpha=0.45, color=PPO_COLOR)
        band = learning_curve_band(tm, x=x)
        if not band.empty:
            ax.plot(
                band[x],
                band["mean"],
                lw=2.2,
                color=PPO_COLOR,
                label=f"mean of {int(band['n_runs'].iloc[0])} seeds",
            )
            ax.fill_between(band[x], band["min"], band["max"], alpha=0.15, color=PPO_COLOR)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("training episode return (100-ep mean)")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_title("PPO on Humanoid-v5 against steps")
    axes[1].set_title("same runs against wall time (4-core aarch64 CPU)")
    _savefig(fig, path)


def _order(ev: pd.DataFrame, main: str | None) -> list[str]:
    present = set(ev["policy"])
    return [p for p in (*BASELINE_ORDER, main) if p in present]


def chart_eval(ev: pd.DataFrame, path: Path, main: str | None) -> None:
    order = _order(ev, main)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, col, title in (
        (axes[0], "episode_return", "episode return"),
        (axes[1], "episode_length", "seconds upright"),
        (axes[2], "mean_x_velocity", "mean forward speed (m/s)"),
    ):
        for i, p in enumerate(order):
            vals = ev.loc[ev["policy"] == p, col].to_numpy(float)
            if col == "episode_length":
                vals = vals * 0.015
            jitter = np.random.default_rng(i).uniform(-0.15, 0.15, vals.size)
            ax.scatter(np.full(vals.size, i) + jitter, vals, s=8, alpha=0.4, color=color(p))
            ax.errorbar(
                i,
                vals.mean(),
                yerr=vals.std(ddof=1) if vals.size > 1 else 0,
                fmt="o",
                color="black",
                capsize=4,
                ms=5,
            )
        ax.set_xticks(range(len(order)), [label(p) for p in order], rotation=20, fontsize=8)
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
    axes[1].axhline(STAND_SECONDS, ls="--", color="grey", lw=1)
    axes[1].text(0, STAND_SECONDS + 0.2, "10 s stand gate", fontsize=7, color="grey")
    _savefig(fig, path)


def chart_health(tm: pd.DataFrame, path: Path) -> None:
    """Update statistics per family (mean over seeds), only where they were logged."""
    tm = tm.assign(fam=tm["run_id"].map(family)).dropna(subset=["approx_kl"])
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    panels = (
        ("approx_kl", "approx KL per update"),
        ("clip_fraction", "clip fraction per update"),
        ("explained_variance", "value explained variance"),
        ("ep_rew_mean", "training episode return"),
    )
    for ax, (col, title) in zip(axes, panels, strict=True):
        for i, (fam, g) in enumerate(tm.groupby("fam")):
            mean = g.groupby("timesteps")[col].mean()
            lo = g.groupby("timesteps")[col].min()
            hi = g.groupby("timesteps")[col].max()
            c = FAMILY_COLORS[i % len(FAMILY_COLORS)]
            ax.plot(mean.index, mean.values, lw=1.5, color=c, label=fam)
            ax.fill_between(mean.index, lo.values, hi.values, alpha=0.15, color=c)
        ax.set_title(title)
        ax.set_xlabel("environment steps")
        ax.grid(alpha=0.3)
    axes[0].axhline(0.05, ls="--", color="grey", lw=1)
    axes[1].axhline(0.35, ls="--", color="grey", lw=1)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=7)
    _savefig(fig, path)


def chart_survival(ev: pd.DataFrame, path: Path, main: str | None) -> None:
    """Share of episodes still upright at each second (a Kaplan-Meier style curve)."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    t = np.arange(0, 1001)
    for p in _order(ev, main):
        lengths = ev.loc[ev["policy"] == p, "episode_length"].to_numpy()
        alive = (lengths[None, :] >= t[:, None]).mean(1)
        ax.step(t * 0.015, alive, where="post", color=color(p), label=label(p), lw=1.8)
    ax.axvline(STAND_SECONDS, ls="--", color="grey", lw=1)
    ax.set_xlabel("seconds into the episode")
    ax.set_ylabel("share of episodes still upright")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _savefig(fig, path)


def plot_checkpoint_diagnostics(diag: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    panels = (
        ("diag_return_mean", "deterministic return, diagnostic suite"),
        ("action_std_mean", "policy action std"),
        ("kl_from_previous", "KL from previous checkpoint"),
    )
    for ax, (col, title) in zip(axes, panels, strict=True):
        for run_id, g in diag.sort_values("step").groupby("run_id"):
            ax.plot(g["step"], g[col], marker="o", ms=3, lw=1.2, label=run_id)
        ax.set_title(title)
        ax.set_xlabel("environment steps at checkpoint")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    _savefig(fig, path)


def write_report(db: Path, suite: str, metrics_path: Path, assets: Path, extra: dict) -> dict:
    frames = load(db)
    metrics = build_metrics(frames, suite, extra)
    tm = frames["train_metrics"]
    ev = frames["eval_episodes"]
    ev = ev[ev["suite"] == suite]
    main = metrics["main_family"]
    if not tm.empty:
        main_tm = tm[tm["run_id"].map(family) == main] if main else tm
        chart_learning_curves(main_tm, assets / "learning_curves.png")
        if tm["approx_kl"].notna().any():
            chart_health(tm, assets / "training_health.png")
    if not ev.empty:
        chart_eval(ev, assets / "eval_comparison.png", main)
        chart_survival(ev, assets / "upright_survival.png", main)
    metrics_path.write_text(json.dumps(metrics, indent=2, default=float))
    return metrics

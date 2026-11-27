"""Step-two results: update-size decision, reward sweeps, unified vs separate, gates, charts.

    python -m robot_learning.report_step2 update     # decide the PPO update size
    python -m robot_learning.report_step2 all        # everything, after all runs are evaluated

Writes reports/step2/*.json, assets/hs_*.png and the ``homestride_step2`` block of metrics.json.
Every number the README quotes for step two comes from these files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS = Path("runs")
OUT = Path("reports/step2")
ASSETS = Path("assets")
UPDATE_VARIANTS = {
    "a": "lr 3e-4, 10 epochs (stock)",
    "b": "lr 1e-4, 5 epochs",
    "c": "lr 3e-4, 10 epochs, target_kl 0.02",
}
SEEDS = (0, 1, 2)
SKILL_RUNS = {
    "stand": "hs_skill_stand",
    "walk_0.5": "hs_skill_walk05",
    "walk_1.0": "hs_skill_walk10",
}
BLUE, ORANGE, GREY, GREEN = "#2f6db5", "#d9822b", "#8a8a8a", "#3a9a5b"


def _read_train(run_dir: Path, run_id: str) -> pd.DataFrame:
    con = duckdb.connect(str(run_dir / "telemetry.duckdb"), read_only=True)
    df = con.execute(
        "SELECT * FROM train_metrics WHERE run_id = ? ORDER BY timesteps", [run_id]
    ).df()
    con.close()
    return df


def _dev(run_dir: Path, sub: str = "") -> dict[str, Any]:
    return json.loads((run_dir / sub / "hs_eval_dev.json").read_text())


# --------------------------------------------------------------------------------------------
# 1. PPO update size (carried over from step one)
# --------------------------------------------------------------------------------------------


def update_study(runs: Path = RUNS, seeds=(0, 1)) -> dict[str, Any]:
    """Decision rule, fixed before the runs: take the variant with the best mean development
    score over its seeds; if another variant is within one standard error of it (the larger of
    the two seed-pooled SEs) and has a lower mean approx KL, take that one instead, because it
    reaches the same place with steadier updates."""
    rows = {}
    for v, label in UPDATE_VARIANTS.items():
        per_seed = {}
        for s in seeds:
            rid = f"hs_update_{v}-s{s}"
            tm = _read_train(runs / rid, rid)
            dev = _dev(runs / rid)
            per_seed[s] = {
                "dev_score": dev["dev_score"],
                "dev_score_se": dev["dev_score_se"],
                "approx_kl": float(tm.approx_kl.mean()),
                "clip_fraction": float(tm.clip_fraction.mean()),
                "explained_variance": float(tm.explained_variance.mean()),
                "ep_len_last10": float(tm.ep_len_mean.tail(10).mean()),
                "seconds_upright_dev": {k: d["mean_seconds"] for k, d in dev["scenarios"].items()},
                "wall_time_s": float(tm.wall_time_s.iloc[-1]),
            }
        dev_scores = [p["dev_score"] for p in per_seed.values()]
        ses = [p["dev_score_se"] for p in per_seed.values()]
        rows[v] = {
            "label": label,
            "per_seed": per_seed,
            "dev_score": float(np.mean(dev_scores)),
            "dev_score_se": float(np.sqrt(np.sum(np.square(ses))) / len(ses)),
            "approx_kl": float(np.mean([p["approx_kl"] for p in per_seed.values()])),
            "clip_fraction": float(np.mean([p["clip_fraction"] for p in per_seed.values()])),
            "ep_len_last10": float(np.mean([p["ep_len_last10"] for p in per_seed.values()])),
        }
    best = max(rows, key=lambda v: rows[v]["dev_score"])
    choice, note = best, f"{best} has the best mean development score"
    for v in rows:
        if v == best:
            continue
        se = max(rows[v]["dev_score_se"], rows[best]["dev_score_se"])
        close = rows[best]["dev_score"] - rows[v]["dev_score"] <= se
        if close and rows[v]["approx_kl"] < rows[choice]["approx_kl"]:
            choice = v
            note = (
                f"{v} is within one SE of {best} ({rows[v]['dev_score']:.4f} vs "
                f"{rows[best]['dev_score']:.4f}, SE {se:.4f}) with lower approx KL "
                f"({rows[v]['approx_kl']:.3f} vs {rows[best]['approx_kl']:.3f})"
            )
    out = {
        "variants": rows,
        "best_by_score": best,
        "choice": choice,
        "reason": note,
        "steps_per_seed": 143_360,
        "seeds": list(seeds),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "update_size.json").write_text(json.dumps(out, indent=2))
    _chart_update(runs, seeds)
    return out


def _chart_update(runs: Path, seeds) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"a": ORANGE, "b": BLUE, "c": GREEN}
    for v, label in UPDATE_VARIANTS.items():
        for s in seeds:
            rid = f"hs_update_{v}-s{s}"
            tm = _read_train(runs / rid, rid)
            kw = {
                "color": colors[v],
                "alpha": 0.9 if s == 0 else 0.5,
                "label": label if s == 0 else None,
            }
            axes[0].plot(tm.timesteps / 1e3, tm.ep_len_mean * 0.015, **kw)
            axes[1].plot(tm.timesteps / 1e3, tm.approx_kl, **kw)
    axes[0].set_xlabel("environment steps (thousands)")
    axes[0].set_ylabel("mean training episode length (s)")
    axes[0].set_title("Time upright while training")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("environment steps (thousands)")
    axes[1].set_ylabel("approx KL per update (log)")
    axes[1].set_title("Update size")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / "hs_update_size.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------------
# 2. Reward sweeps: planning agent against the fixed grid
# --------------------------------------------------------------------------------------------


def _heldout(run_dir: Path, sub: str = "") -> dict[str, Any]:
    return json.loads((run_dir / sub / "hs_eval_heldout.json").read_text())


def _heldout_frame(run_dir: Path, sub: str = "") -> pd.DataFrame:
    return pd.read_csv(run_dir / sub / "hs_eval_heldout.csv")


def heldout_dev_score(run_dir: Path) -> tuple[float, float]:
    """The development score computed on the held-out stand and walk_0.5 episodes (30 each)."""
    from robot_learning.evaluation.command_eval import dev_score, dev_score_se

    f = _heldout_frame(run_dir)
    f = f[f["scenario"].isin(["stand", "walk_0.5"])]
    return dev_score(f), dev_score_se(f)


def sweep_compare(
    sweep_root: Path = RUNS / "sweeps", state_dir: Path = Path("experiments/sweeps")
) -> dict[str, Any]:
    from robot_learning.agents.sweep import CANDIDATES, planned_steps, tool_stats

    out: dict[str, Any] = {"candidates": {k: v for k, v in CANDIDATES.items()}}
    oracle = {}
    for name in CANDIDATES:
        score, se = heldout_dev_score(sweep_root / f"grid-{name}")
        oracle[name] = {"heldout_score": score, "heldout_se": se}
    order = sorted(oracle, key=lambda n: oracle[n]["heldout_score"], reverse=True)
    for rank, n in enumerate(order, start=1):
        oracle[n]["heldout_rank"] = rank
    out["grid_policies_on_heldout"] = oracle
    for kind in ("grid", "agent"):
        st = json.loads((state_dir / f"{kind}_state.json").read_text())
        tools = tool_stats(state_dir / f"{kind}_state.tools.jsonl")
        rows = [
            json.loads(line)
            for line in (state_dir / f"{kind}_state.tools.jsonl").read_text().splitlines()
        ]
        train_wall = 0.0
        steps = 0
        for c in st["candidates"].values():
            s_ = json.loads((sweep_root / c["run"] / "state.json").read_text())
            train_wall += s_["wall_time_s"]
            steps += s_["timesteps"]
        choice = st["choice"]
        chosen_run = st["candidates"][choice]["run"]
        score, se = heldout_dev_score(sweep_root / chosen_run)
        dev_by_round = {
            n: {r: round(e["dev_score"], 4) for r, e in c["evals"].items()}
            for n, c in st["candidates"].items()
        }
        out[kind] = {
            "choice": choice,
            "choice_steps": json.loads((sweep_root / chosen_run / "state.json").read_text())[
                "timesteps"
            ],
            "choice_heldout_score": score,
            "choice_heldout_se": se,
            "choice_rank_among_grid_policies": oracle[choice]["heldout_rank"],
            "steps_spent": steps,
            "steps_planned": planned_steps(kind),
            "train_wall_s": train_wall,
            "tool_wall_s": float(sum(r["latency_s"] for r in rows)),
            "tool_calls": tools,
            "decisions": st["decisions"],
            "rejected": {n: c["rejected"] for n, c in st["candidates"].items() if c["rejected"]},
            "dev_by_round": dev_by_round,
            "confirm_success": {k: v["successes"] for k, v in st["confirm"]["scenarios"].items()},
        }
    full = out["grid"]["dev_by_round"]["full"]["0"]
    out["term_effect_dev"] = {
        n: round(out["grid"]["dev_by_round"][n]["0"] - full, 4) for n in CANDIDATES if n != "full"
    }
    (OUT / "sweeps.json").write_text(json.dumps(out, indent=2))
    _chart_sweeps(out)
    return out


def _chart_sweeps(out: dict[str, Any]) -> None:
    names = list(out["candidates"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(names))
    grid_dev = [out["grid"]["dev_by_round"][n]["0"] for n in names]
    held = [out["grid_policies_on_heldout"][n]["heldout_score"] for n in names]
    held_se = [out["grid_policies_on_heldout"][n]["heldout_se"] for n in names]
    axes[0].bar(x - 0.2, grid_dev, 0.4, color=GREY, label="dev suite (what the grid ranked on)")
    axes[0].bar(
        x + 0.2, held, 0.4, yerr=held_se, color=BLUE, capsize=3, label="held-out (30+30 episodes)"
    )
    axes[0].set_xticks(x, names, rotation=30, ha="right")
    axes[0].set_ylabel("score (survival x tracking)")
    axes[0].set_title("Grid: every variant at 61,440 steps")
    axes[0].legend(frameon=False, fontsize=8)
    for n in names:
        rounds = out["agent"]["dev_by_round"][n]
        xs = [int(r) for r in rounds]
        axes[1].plot(
            xs,
            list(rounds.values()),
            marker="o",
            color=BLUE if n == out["agent"]["choice"] else GREY,
            alpha=0.9 if n == out["agent"]["choice"] else 0.5,
        )
        if rounds and not (
            n == "no_collision" and rounds == out["agent"]["dev_by_round"].get("full")
        ):
            axes[1].annotate(
                n,
                (xs[-1], list(rounds.values())[-1]),
                fontsize=7,
                xytext=(4, 0),
                textcoords="offset points",
            )
    axes[1].set_xticks([0, 1, 2], ["20,480", "61,440", "143,360"])
    axes[1].set_xlabel("agent round (steps per surviving variant)")
    axes[1].set_ylabel("dev score")
    axes[1].set_title("Agent: successive halving with inspection")
    fig.tight_layout()
    fig.savefig(ASSETS / "hs_sweeps.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------------
# 3. Unified policy against separate per-skill policies, gates
# --------------------------------------------------------------------------------------------


def _policy_table(frames: dict[str, list[pd.DataFrame]]) -> dict[str, Any]:
    from robot_learning.evaluation.command_eval import HELD_OUT
    from robot_learning.evaluation.metrics import bootstrap_ci

    table: dict[str, Any] = {}
    for pol, seed_frames in frames.items():
        rows = {}
        pooled = pd.concat(seed_frames, ignore_index=True)
        for sc in HELD_OUT:
            g = pooled[pooled["scenario"] == sc]
            succ = g["success"].to_numpy(dtype=float)
            per_seed = [float(f[f["scenario"] == sc]["success"].mean()) for f in seed_frames]
            lo, hi = bootstrap_ci(succ)
            rms = g["rms_speed_err"].dropna()
            rows[sc] = {
                "episodes": int(len(g)),
                "successes": int(succ.sum()),
                "success_rate": float(succ.mean()),
                "success_ci95": [lo, hi],
                "per_seed_success": per_seed,
                "falls": int(g["fell"].sum()),
                "mean_seconds": float(g["seconds"].mean()),
                "per_seed_seconds": [
                    float(f[f["scenario"] == sc]["seconds"].mean()) for f in seed_frames
                ],
                "rms_speed_err": float(rms.mean()) if len(rms) else None,
                "rms_yaw_err": float(g["rms_yaw_err"].dropna().mean())
                if g["rms_yaw_err"].notna().any()
                else None,
                "aerial_per_s": float(g["aerial_per_s"].mean()),
                "max_settle_s": float(g["max_settle_s"].replace(np.inf, np.nan).mean())
                if g["max_settle_s"].replace(np.inf, np.nan).notna().any()
                else None,
                "effort": float(g["effort"].mean()),
            }
        table[pol] = rows
    return table


def unified_vs_separate(runs: Path = RUNS, seeds=SEEDS) -> dict[str, Any]:
    from robot_learning.evaluation.command_eval import hacking_flags, term_shares

    frames: dict[str, list[pd.DataFrame]] = {
        "unified": [_heldout_frame(runs / f"hs_unified-s{s}") for s in seeds],
        "separate": [_heldout_frame(runs / f"separate-s{s}") for s in seeds],
    }
    for b in ("random", "zero", "pd_hold"):
        frames[b] = [_heldout_frame(runs / f"hs-baseline-{b}")]
    table = _policy_table(frames)
    wall = {}
    for s in seeds:
        u = json.loads((runs / f"hs_unified-s{s}" / "state.json").read_text())
        sep = [
            json.loads((runs / f"{r}-s{s}" / "state.json").read_text()) for r in SKILL_RUNS.values()
        ]
        wall[str(s)] = {
            "unified_steps": u["timesteps"],
            "unified_wall_s": u["wall_time_s"],
            "separate_steps": sum(x["timesteps"] for x in sep),
            "separate_wall_s": sum(x["wall_time_s"] for x in sep),
        }
    curriculum = {}
    for s in seeds:
        cur = json.loads((runs / f"hs_unified-s{s}" / "final" / "curriculum.json").read_text())
        curriculum[str(s)] = cur[0]["history"]
    flags = {pol: hacking_flags(pd.concat(f, ignore_index=True)) for pol, f in frames.items()}
    shares = {pol: term_shares(pd.concat(f, ignore_index=True)) for pol, f in frames.items()}
    u = table["unified"]
    gates = {
        "stand_10s": {
            "target": ">= 90% of nominal episodes",
            "unified": u["stand"]["success_rate"],
            "separate": table["separate"]["stand"]["success_rate"],
            "episodes": u["stand"]["episodes"],
            "met": u["stand"]["success_rate"] >= 0.9,
        },
        "walk_rms": {
            "target": "RMS speed error <= 0.25 m/s in >= 80% of 10 s episodes",
            "unified_0.5": u["walk_0.5"]["success_rate"],
            "unified_1.0": u["walk_1.0"]["success_rate"],
            "separate_0.5": table["separate"]["walk_0.5"]["success_rate"],
            "separate_1.0": table["separate"]["walk_1.0"]["success_rate"],
            "episodes": u["walk_0.5"]["episodes"] + u["walk_1.0"]["episodes"],
            "met": min(u["walk_0.5"]["success_rate"], u["walk_1.0"]["success_rate"]) >= 0.8,
        },
        "running": {
            "target": "10 s at 1.5 m/s, RMS <= 0.3 m/s, >= 1 aerial phase per second",
            "unified": u["run_1.5"]["success_rate"],
            "separate": table["separate"]["run_1.5"]["success_rate"],
            "unified_aerial_per_s": u["run_1.5"]["aerial_per_s"],
            "met": u["run_1.5"]["success_rate"] > 0,
        },
        "episode_counts": {
            "target": ">= 30 per scenario per final seed",
            "min_per_seed": int(
                min(
                    (f["scenario"] == sc).sum()
                    for fs in (frames["unified"], frames["separate"])
                    for f in fs
                    for sc in f["scenario"].unique()
                )
            ),
            "met": True,
        },
    }
    gates["episode_counts"]["met"] = gates["episode_counts"]["min_per_seed"] >= 30
    overall = {}
    rng = np.random.default_rng(0)
    pooled = {p: pd.concat(frames[p], ignore_index=True) for p in ("unified", "separate")}
    for p, f in pooled.items():
        per_seed = [float(x["seconds"].mean()) for x in frames[p]]
        overall[p] = {
            "mean_seconds": float(f["seconds"].mean()),
            "per_seed": per_seed,
            "episodes": int(len(f)),
        }
    a, b = pooled["unified"]["seconds"].to_numpy(), pooled["separate"]["seconds"].to_numpy()
    diffs = [rng.choice(a, a.size).mean() - rng.choice(b, b.size).mean() for _ in range(2000)]
    overall["diff_unified_minus_separate"] = float(a.mean() - b.mean())
    overall["diff_ci95"] = [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]
    overall["scenarios_unified_longer"] = int(
        sum(
            table["unified"][sc]["mean_seconds"] > table["separate"][sc]["mean_seconds"]
            for sc in table["unified"]
        )
    )
    out = {
        "overall": overall,
        "table": table,
        "budget": wall,
        "curriculum": curriculum,
        "hacking_flags": flags,
        "term_shares": shares,
        "gates": gates,
        "tier": "S1",
        "seeds": list(seeds),
    }
    (OUT / "unified_vs_separate.json").write_text(json.dumps(out, indent=2))
    all_eps = []
    for pol, fs in frames.items():
        for f in fs:
            all_eps.append(f.assign(policy=pol))
    pd.concat(all_eps, ignore_index=True).to_csv(OUT / "heldout_episodes.csv", index=False)
    _chart_unified(table)
    _chart_curriculum(runs, seeds)
    return out


def _chart_unified(table: dict[str, Any]) -> None:
    from robot_learning.evaluation.command_eval import HELD_OUT

    pols = [("unified", BLUE), ("separate", ORANGE), ("pd_hold", GREY)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(HELD_OUT))
    for i, (pol, color) in enumerate(pols):
        secs = [table[pol][sc]["mean_seconds"] for sc in HELD_OUT]
        per = np.array([table[pol][sc]["per_seed_seconds"] for sc in HELD_OUT])
        err = (per.max(axis=1) - per.min(axis=1)) / 2 if per.shape[1] > 1 else None
        axes[0].bar(
            x + (i - 1) * 0.27,
            secs,
            0.27,
            color=color,
            yerr=err,
            capsize=2,
            label=pol.replace("_", " "),
        )
        rms = [table[pol][sc]["rms_speed_err"] or 0.0 for sc in HELD_OUT]
        axes[1].bar(x + (i - 1) * 0.27, rms, 0.27, color=color, label=pol.replace("_", " "))
    for ax in axes:
        ax.set_xticks(x, HELD_OUT, rotation=30, ha="right")
    axes[0].set_ylabel("mean seconds before fall or end")
    axes[0].set_title("Time on its feet per held-out scenario (bars: seed range)")
    axes[1].axhline(0.25, color="black", lw=0.8, ls="--")
    axes[1].text(len(HELD_OUT) - 0.5, 0.27, "walk gate 0.25", ha="right", fontsize=8)
    axes[1].set_ylabel("RMS forward-speed error (m/s), while upright")
    n_succ = sum(table[p][sc]["successes"] for p, _ in pols for sc in HELD_OUT)
    axes[1].set_title(f"Speed tracking (successes across all bars: {n_succ})")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "hs_unified_vs_separate.png", dpi=130)
    plt.close(fig)


def _chart_curriculum(runs: Path, seeds) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    con_frames = []
    for s in seeds:
        rid = f"hs_unified-s{s}"
        con = duckdb.connect(str(runs / rid / "telemetry.duckdb"), read_only=True)
        terms = con.execute("SELECT * FROM train_terms WHERE run_id = ?", [rid]).df()
        tm = con.execute(
            "SELECT timesteps, ep_len_mean FROM train_metrics WHERE run_id = ? ORDER BY timesteps",
            [rid],
        ).df()
        con.close()
        con_frames.append(terms)
        axes[0].plot(tm.timesteps / 1e3, tm.ep_len_mean * 0.015, label=f"seed {s}")
        cur = json.loads((runs / rid / "final" / "curriculum.json").read_text())[0]
        for h in cur["history"]:
            axes[0].axvline(
                h["at_total_steps"] / 1e3,
                color="grey",
                lw=0.6,
                ls="-" if h["reason"] == "earned" else ":",
            )
    axes[0].set_xlabel("environment steps (thousands)")
    axes[0].set_ylabel("mean training episode length (s)")
    axes[0].set_title("Unified policy: time upright; promotions (dotted = forced)")
    axes[0].legend(frameon=False, fontsize=8)
    t0 = con_frames[0]
    pivot = t0.pivot_table(index="timesteps", columns="term", values="mean_per_episode")
    pivot = pivot.div(pivot.abs().sum(axis=1), axis=0).rolling(10, min_periods=1).mean()
    for col in pivot.columns:
        axes[1].plot(pivot.index / 1e3, pivot[col], label=col, lw=1.2)
    axes[1].axhline(0, color="black", lw=0.5)
    axes[1].set_xlabel("environment steps (thousands)")
    axes[1].set_ylabel("signed share of |episode reward|")
    axes[1].set_title("Reward terms over training (seed 0)")
    axes[1].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(ASSETS / "hs_curriculum_terms.png", dpi=130)
    plt.close(fig)


def checkpoint_trend(runs: Path = RUNS, seeds=SEEDS) -> dict[str, Any]:
    """Dev score of every 102,400-step checkpoint of the unified runs: is there a late drop?"""
    out: dict[str, Any] = {}
    for s in seeds:
        rid = f"hs_unified-s{s}"
        rows = {}
        for d in sorted((runs / rid).glob("eval_step_*")):
            step = int(d.name.split("_")[-1])
            dev = _dev(d)
            rows[step] = {
                "dev_score": dev["dev_score"],
                "dev_score_se": dev["dev_score_se"],
                "stand_seconds": dev["scenarios"]["stand"]["mean_seconds"],
                "walk_seconds": dev["scenarios"]["walk_0.5"]["mean_seconds"],
            }
        out[str(s)] = dict(sorted(rows.items()))
    (OUT / "checkpoint_trend.json").write_text(json.dumps(out, indent=2))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for s, rows in out.items():
        steps = list(rows)
        ax.plot(
            np.array(steps) / 1e3,
            [rows[k]["stand_seconds"] for k in steps],
            marker="o",
            label=f"seed {s}, stand",
        )
        ax.plot(
            np.array(steps) / 1e3,
            [rows[k]["walk_seconds"] for k in steps],
            marker="x",
            ls="--",
            label=f"seed {s}, walk 0.5",
        )
    ax.set_xlabel("checkpoint (thousand steps)")
    ax.set_ylabel("mean seconds on dev scenarios")
    ax.set_title("Unified checkpoints on the dev suite")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(ASSETS / "hs_checkpoints.png", dpi=130)
    plt.close(fig)
    return out


def kl_vs_std(runs: Path = RUNS, seeds=SEEDS) -> dict[str, Any]:
    """The step-one question, answered on the unified runs (full update statistics).

    With a fixed learning rate, a parameter step of the same size is a bigger step in KL when
    the Gaussian policy's standard deviation is smaller (KL between two Gaussians with the same
    sigma grows as 1/sigma^2 in the mean shift). If that is what happens, approx KL per update
    should track 1/std^2 across training.
    """
    out: dict[str, Any] = {}
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for s in seeds:
        rid = f"hs_unified-s{s}"
        tm = _read_train(runs / rid, rid)
        first = tm[tm.timesteps <= 102_400]
        last = tm[tm.timesteps > tm.timesteps.max() - 102_400]
        out[str(s)] = {
            "corr_inv_std2_kl": float(np.corrcoef(1 / tm["std"] ** 2, tm.approx_kl)[0, 1]),
            "std_first_100k": float(first["std"].mean()),
            "std_last_100k": float(last["std"].mean()),
            "kl_first_100k": float(first.approx_kl.mean()),
            "kl_last_100k": float(last.approx_kl.mean()),
            "clip_first_100k": float(first.clip_fraction.mean()),
            "clip_last_100k": float(last.clip_fraction.mean()),
            "seconds_first_100k": float(first.ep_len_mean.mean() * 0.015),
            "seconds_last_100k": float(last.ep_len_mean.mean() * 0.015),
        }
        ax.scatter(1 / tm["std"] ** 2, tm.approx_kl, s=4, alpha=0.5, label=f"seed {s}")
    ax.set_xlabel("1 / action std^2")
    ax.set_ylabel("approx KL per update")
    ax.set_title("Fixed learning rate: KL per update grows as std shrinks")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "hs_kl_vs_std.png", dpi=130)
    plt.close(fig)
    (OUT / "kl_vs_std.json").write_text(json.dumps(out, indent=2))
    return out


def merge_telemetry(runs: Path = RUNS) -> int:
    from robot_learning.common import telemetry

    sources = sorted(runs.glob("hs_*/telemetry.duckdb")) + sorted(
        (runs / "sweeps").glob("*/telemetry.duckdb")
    )
    return telemetry.merge_into(Path("reports/telemetry.duckdb"), sources)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_learning.report_step2")
    ap.add_argument("part", choices=["update", "sweeps", "unified", "checkpoints", "all"])
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(exist_ok=True)
    if args.part == "update":
        out = update_study()
        print(json.dumps({k: out[k] for k in ("best_by_score", "choice", "reason")}, indent=2))
        return 0
    if args.part == "sweeps":
        out = sweep_compare()
        print(
            json.dumps(
                {
                    k: {
                        kk: out[k][kk]
                        for kk in (
                            "choice",
                            "choice_heldout_score",
                            "choice_rank_among_grid_policies",
                        )
                    }
                    for k in ("grid", "agent")
                },
                indent=2,
            )
        )
        return 0
    if args.part == "unified":
        out = unified_vs_separate()
        print(json.dumps(out["gates"], indent=2))
        return 0
    if args.part == "checkpoints":
        checkpoint_trend()
        return 0
    return run_all()


def _action_check() -> dict[str, Any]:
    from robot_learning.envs.command import OBS_DIM, CommandHumanoidEnv, action_joint_check

    env = CommandHumanoidEnv(mode="stand")
    rows = action_joint_check(env)
    env.close()
    out = {"actions": len(rows), "ok": sum(r["ok"] for r in rows), "obs_dim": OBS_DIM, "rows": rows}
    (OUT / "action_joint_check.json").write_text(json.dumps(out, indent=2))
    return {k: out[k] for k in ("actions", "ok", "obs_dim")}


def run_all() -> int:
    from robot_learning.common.paths import METRICS

    sys_path = Path("scripts/late_decline.py")
    block = {
        "update_size": update_study(),
        "sweeps": sweep_compare(),
        "unified_vs_separate": unified_vs_separate(),
        "checkpoint_trend": checkpoint_trend(),
        "kl_vs_std": kl_vs_std(),
        "replication": json.loads(Path("experiments/sweeps/replicate.json").read_text())
        if Path("experiments/sweeps/replicate.json").exists()
        else None,
        "late_decline_step_one": json.loads((OUT / "late_decline.json").read_text())
        if (OUT / "late_decline.json").exists()
        else None,
        "action_joint_check": _action_check(),
        "merged_runs": merge_telemetry(),
        "late_decline_script": str(sys_path),
    }
    metrics = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    metrics["homestride_step2"] = block
    METRICS.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(block["unified_vs_separate"]["gates"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

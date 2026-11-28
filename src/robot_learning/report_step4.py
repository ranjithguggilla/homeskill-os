"""Step-four results: the long-run fix attempt, five-seed gates, throughput, export, incident.

    python -m robot_learning.report_step4

Reads the step-four runs and their evaluations (runs/hs_long_kl8-s*, hs_unified_kl8-s*, the
five-seed sets of hs_unified_kl, hs_dr_kl, hs_unified and separate-s*), the throughput lines,
the export bundles and probes, and the incident tables, then writes reports/step4/summary.json,
assets/hs4_*.png and the ``homestride_step4`` block of metrics.json. Every step-four number in
the README, the model cards and the research note comes from here.

Rules written before the final evaluations were scored (s2 to s4 of the long run and every
five-seed set):

- Stand gate: at least 90% of the 150 pooled nominal stand episodes (5 seeds x 30) reach 10 s.
- Walk gate: at least 80% of the 300 pooled walk_0.5 and walk_1.0 episodes survive 10 s with
  RMS speed error at most 0.25 m/s.
- Running gate: the step-two gait criterion per episode; the plan never fixed a rate for it, so
  this step uses the walking gate's 80%.
- Learning-curve threshold: the training episode length (SB3's 100-episode mean) first reaching
  150 control steps (2.25 s). Samples-to-threshold and time-to-threshold are reported
  separately; a run that never reaches it is reported as not reached, never imputed.
- Throughput gate: the median PPO-iteration speedup of 8 vectorised environments over the
  sequential loop on the same machine, at least 1.5x.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from robot_learning.evaluation.metrics import bootstrap_ci  # noqa: E402
from robot_learning.throughput import read_lines, summarise  # noqa: E402

RUNS = Path("runs")
OUT = Path("reports/step4")
ASSETS = Path("assets")
SEEDS = (0, 1, 2, 3, 4)
LEN_THRESHOLD = 150  # control steps, 2.25 s
BLUE, ORANGE, GREY, GREEN, RED, PURPLE = (
    "#2f6db5",
    "#d9822b",
    "#8a8a8a",
    "#3a9a5b",
    "#b83b3b",
    "#7a4fa3",
)
SCEN = (
    "stand",
    "walk_0.5",
    "walk_1.0",
    "run_1.5",
    "transitions",
    "stop",
    "turn",
    "push_stand",
    "push_walk",
)


def _ci(x) -> list[float]:
    return [round(v, 4) for v in bootstrap_ci(np.asarray(x, dtype=float))]


def heldout(run_ids: list[str]) -> pd.DataFrame:
    frames = []
    for r in run_ids:
        path = RUNS / r / "hs_eval_heldout.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def train_curve(run_id: str) -> pd.DataFrame:
    con = duckdb.connect(str(RUNS / run_id / "telemetry.duckdb"), read_only=True)
    df = con.execute(
        "SELECT timesteps, wall_time_s, fps, ep_len_mean, ep_rew_mean, approx_kl, learning_rate "
        "FROM train_metrics WHERE run_id = ? ORDER BY timesteps",
        [run_id],
    ).df()
    con.close()
    return df


def run_meta(run_id: str) -> dict[str, Any]:
    meta = json.loads((RUNS / run_id / "run.json").read_text())
    state = json.loads((RUNS / run_id / "state.json").read_text())
    return {
        "hardware": meta["hardware"],
        "source_hash": meta.get("source_hash"),
        "timesteps": state["timesteps"],
        "wall_time_s": round(state["wall_time_s"], 1),
        "sessions": state["sessions"],
    }


# --------------------------------------------------------------------------------------------
# per-scenario tables and gates
# --------------------------------------------------------------------------------------------
def scenario_table(frame: pd.DataFrame) -> dict[str, Any]:
    out = {}
    for name in SCEN:
        g = frame[frame["scenario"] == name]
        if g.empty:
            continue
        succ = g["success"].astype(float)
        settle = g["max_settle_s"].replace([np.inf, -np.inf], np.nan)
        out[name] = {
            "episodes": int(len(g)),
            "successes": int(succ.sum()),
            "success_rate": round(float(succ.mean()), 4),
            "success_ci95": _ci(succ),
            "falls": int(g["fell"].sum()),
            "mean_seconds": round(float(g["seconds"].mean()), 3),
            "rms_speed_err": round(float(g["rms_speed_err"].mean()), 4),
            "rms_yaw_err": round(float(g["rms_yaw_err"].mean()), 4),
            "mean_speed": round(float(g["mean_speed"].mean()), 4),
            "aerial_per_s": round(float(g["aerial_per_s"].mean()), 3),
            "settled_share": round(float(settle.notna().mean()), 4),
            "max_settle_s_median": (
                round(float(settle.median()), 3) if settle.notna().any() else None
            ),
            "per_seed_success": {
                str(k): int(v) for k, v in g.groupby("run_id")["success"].sum().items()
            },
            "per_seed_episodes": {
                str(k): int(v) for k, v in g.groupby("run_id")["success"].count().items()
            },
        }
    return out


def gates(frame: pd.DataFrame) -> dict[str, Any]:
    stand = frame[frame["scenario"] == "stand"]["success"].astype(float)
    walk = frame[frame["scenario"].isin(["walk_0.5", "walk_1.0"])]["success"].astype(float)
    run = frame[frame["scenario"] == "run_1.5"]["success"].astype(float)
    counts = frame.groupby(["run_id", "scenario"]).size()

    def verdict(rate: float, target: float) -> str:
        return "met" if rate >= target else "missed"

    return {
        "stand": {
            "target": ">= 90% of nominal stand episodes reach 10 s",
            "episodes": int(len(stand)),
            "successes": int(stand.sum()),
            "rate": round(float(stand.mean()), 4),
            "ci95": _ci(stand),
            "verdict": verdict(float(stand.mean()), 0.9),
        },
        "walk": {
            "target": ">= 80% of 10 s walk episodes with RMS speed error <= 0.25 m/s",
            "episodes": int(len(walk)),
            "successes": int(walk.sum()),
            "rate": round(float(walk.mean()), 4),
            "ci95": _ci(walk),
            "verdict": verdict(float(walk.mean()), 0.8),
        },
        "running": {
            "target": "gait criterion (aerial phase >= 1/s, RMS <= 0.3 m/s, no fall); 80% used",
            "episodes": int(len(run)),
            "successes": int(run.sum()),
            "rate": round(float(run.mean()), 4),
            "verdict": verdict(float(run.mean()), 0.8),
        },
        "episode_counts": {
            "target": ">= 30 episodes per scenario per final seed",
            "min": int(counts.min()),
            "max": int(counts.max()),
            "seeds": int(frame["run_id"].nunique()),
            "verdict": "met" if counts.min() >= 30 else "missed",
        },
    }


def paired_upright(a: pd.DataFrame, b: pd.DataFrame, cap_s: float = 10.0) -> dict[str, Any]:
    """Upright seconds (capped) of b minus a, paired by run seed index and scenario seed."""

    def prep(f):
        f = f.copy()
        f["seed_idx"] = f["run_id"].str.extract(r"-s(\d+)$")[0].astype(int)
        f["upright"] = f["seconds"].clip(upper=cap_s)
        return f.set_index(["seed_idx", "scenario", "scenario_seed"])["upright"]

    joined = pd.concat([prep(a).rename("a"), prep(b).rename("b")], axis=1).dropna()
    d = (joined["b"] - joined["a"]).to_numpy()
    return {"pairs": int(len(d)), "effect_s": round(float(d.mean()), 3), "ci95": _ci(d)}


# --------------------------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------------------------
def long_run() -> dict[str, Any]:
    long_ids = [
        f"hs_long_kl8-s{s}" for s in SEEDS if (RUNS / f"hs_long_kl8-s{s}" / "state.json").exists()
    ]
    kl_ids = [f"hs_unified_kl-s{s}" for s in SEEDS]
    long_f, kl_f = heldout(long_ids), heldout(kl_ids)
    out = {
        "runs": {r: run_meta(r) for r in long_ids},
        "table": scenario_table(long_f),
        "gates": gates(long_f),
        "baseline_kl_921600": {"table": scenario_table(kl_f), "gates": gates(kl_f)},
        "upright_vs_kl_921600": paired_upright(kl_f, long_f),
        "per_seed": {
            r: {
                sc: int(long_f[(long_f.run_id == r) & (long_f.scenario == sc)]["success"].sum())
                for sc in SCEN
            }
            for r in long_ids
        },
    }
    out["hacking_flags"] = {
        r: json.loads((RUNS / r / "hs_eval_heldout.json").read_text()).get("hacking_flags", [])
        for r in long_ids
        if (RUNS / r / "hs_eval_heldout.json").exists()
    }
    trans = long_f[long_f["scenario"] == "transitions"]
    out["transitions"] = {
        "episodes": int(len(trans)),
        "survived_15s": int((~trans["fell"]).sum()),
        "all_changes_settled": int(np.isfinite(trans["max_settle_s"]).sum()),
        "max_settle_s_median_when_settled": (
            round(float(trans.loc[np.isfinite(trans["max_settle_s"]), "max_settle_s"].median()), 3)
            if np.isfinite(trans["max_settle_s"]).any()
            else None
        ),
        "max_segment_rms_mean": round(float(trans["max_segment_rms"].mean()), 4),
    }
    pushes = long_f[long_f["scenario"].isin(["push_stand", "push_walk"])]
    out["push_recovery"] = {
        sc: {
            "episodes": int(len(g)),
            "recovered": int(g["success"].sum()),
            "mean_seconds": round(float(g["seconds"].mean()), 3),
        }
        for sc, g in pushes.groupby("scenario")
    }
    return out


def unified_vs_separate() -> dict[str, Any]:
    uni = heldout([f"hs_unified-s{s}" for s in SEEDS])
    sep = heldout([f"separate-s{s}" for s in SEEDS])
    out = {
        "unified": scenario_table(uni),
        "separate": scenario_table(sep),
        "upright_separate_minus_unified": paired_upright(uni, sep),
    }
    per = {}
    for name in SCEN:
        a = uni[uni.scenario == name]["seconds"].clip(upper=10).mean()
        b = sep[sep.scenario == name]["seconds"].clip(upper=10).mean()
        per[name] = {"unified_s": round(float(a), 3), "separate_s": round(float(b), 3)}
    out["upright_by_scenario"] = per
    out["seeds"] = 5
    return out


def randomisation() -> dict[str, Any]:
    def dyn(prefix):
        frames = []
        for s in SEEDS:
            p = RUNS / f"{prefix}-s{s}" / "dyn_eval.csv"
            if p.exists():
                f = pd.read_csv(p)
                frames.append(f[f["condition"].isin(["nominal", "train_range", "heldout_all"])])
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    nom, dr = dyn("hs_unified_kl"), dyn("hs_dr_kl")
    out = {
        "seeds": {"nominal_only": int(nom.run_id.nunique()), "randomised": int(dr.run_id.nunique())}
    }
    for cond in ("nominal", "train_range", "heldout_all"):
        a, b = nom[nom.condition == cond], dr[dr.condition == cond]
        out[cond] = {
            "nominal_only_success": int(a["success"].sum()),
            "randomised_success": int(b["success"].sum()),
            "episodes_each": [int(len(a)), int(len(b))],
            "success_points": round(100 * (b["success"].mean() - a["success"].mean()), 2),
            "upright": paired_upright(
                a.assign(seconds=a["upright_s"]), b.assign(seconds=b["upright_s"])
            ),
        }
    pts = out["heldout_all"]["success_points"]
    out["gate"] = {
        "target": "randomised held-out success +10 points over nominal-only, or a reported "
        "no gain with the nominal trade-off",
        "success_points_heldout": pts,
        "upright_heldout": out["heldout_all"]["upright"],
        "nominal_tradeoff": out["nominal"]["upright"],
        "verdict": "met" if pts >= 10 else "missed (no success gain; trade-off reported)",
    }
    long = []
    for s in SEEDS:
        p = RUNS / f"hs_long_kl8-s{s}" / "dyn_eval.csv"
        if p.exists():
            long.append(pd.read_csv(p))
    if long:
        lf = pd.concat(long, ignore_index=True)
        out["final_policy_s2"] = {
            cond: {
                sc: {
                    "episodes": int(len(g)),
                    "successes": int(g["success"].sum()),
                    "upright_s": round(float(g["upright_s"].mean()), 3),
                }
                for sc, g in lf[lf.condition == cond].groupby("scenario")
            }
            for cond in ("nominal", "train_range", "heldout_all")
        }
    return out


def learning_curves() -> dict[str, Any]:
    groups = {
        "n1": [f"hs_unified_kl-s{s}" for s in SEEDS],
        "n8": [f"hs_unified_kl8-s{s}" for s in (0, 1, 2)],
        "long": [f"hs_long_kl8-s{s}" for s in SEEDS],
    }
    out: dict[str, Any] = {}
    curves: dict[str, dict[str, pd.DataFrame]] = {}
    for g, ids in groups.items():
        out[g] = {}
        curves[g] = {}
        for r in ids:
            if not (RUNS / r / "state.json").exists():
                continue
            c = train_curve(r)
            curves[g][r] = c
            hit = c[c["ep_len_mean"] >= LEN_THRESHOLD]
            meta = run_meta(r)
            out[g][r] = {
                "hardware": meta["hardware"],
                "same_code_as_step4": meta["source_hash"],
                "final_fps": round(float(c["fps"].iloc[-1]), 1) if len(c) else None,
                "wall_time_s": meta["wall_time_s"],
                "samples_to_threshold": int(hit["timesteps"].iloc[0]) if len(hit) else None,
                "time_to_threshold_s": round(float(hit["wall_time_s"].iloc[0]), 1)
                if len(hit)
                else None,
                "final_ep_len": round(float(c["ep_len_mean"].iloc[-1]), 1) if len(c) else None,
            }
    # matched wall clock: each n8 run's ep_len at the wall time the median n1 (step-four code,
    # same machine) needed for its whole run, and n1's ep_len at n8's finish time
    n1_new = {r: v for r, v in out["n1"].items() if r.endswith(("-s3", "-s4"))}
    if n1_new and out["n8"]:
        t_n1 = float(np.median([v["wall_time_s"] for v in n1_new.values()]))
        t_n8 = float(np.median([v["wall_time_s"] for v in out["n8"].values()]))

        def at(c: pd.DataFrame, t: float, col: str = "ep_len_mean") -> float:
            sub = c[c["wall_time_s"] <= t]
            return float(sub[col].iloc[-1]) if len(sub) else float("nan")

        out["matched_wall_clock"] = {
            "n1_median_wall_s": round(t_n1, 1),
            "n8_median_wall_s": round(t_n8, 1),
            "n8_ep_len_at_n8_finish": round(
                float(np.mean([at(curves["n8"][r], t_n8) for r in curves["n8"]])), 1
            ),
            "n1_ep_len_at_n8_finish": round(
                float(np.mean([at(curves["n1"][r], t_n8) for r in n1_new])), 1
            ),
            "n1_steps_at_n8_finish": int(
                np.mean([at(curves["n1"][r], t_n8, "timesteps") for r in n1_new])
            ),
            "wall_speedup_n8_over_n1": round(t_n1 / t_n8, 3),
        }
    n8 = heldout(groups["n8"])
    n1 = heldout([f"hs_unified_kl-s{s}" for s in (0, 1, 2)])
    out["heldout_matched_steps"] = {
        "n1_seeds_0_2": scenario_table(n1),
        "n8_seeds_0_2": scenario_table(n8),
        "upright_n8_minus_n1": paired_upright(n1, n8),
    }
    _chart_curves(curves)
    return out


def throughput() -> dict[str, Any]:
    lines = read_lines(OUT / "throughput_lines.jsonl")
    summary = summarise(lines)
    (OUT / "throughput.json").write_text(json.dumps(summary, indent=2))
    vm = next((h for h in summary if h.startswith("aarch64")), None)
    out: dict[str, Any] = {"summary": summary, "host": vm}
    if vm:
        step3 = summary[vm]["hs_unified_kl"]
        sp = step3["ppo"]["dummy8"]["speedup_vs_sequential"]
        out["gate"] = {
            "target": ">= 1.5x step throughput from vectorisation (PPO iterations, 8 envs)",
            "dummy8_ppo_speedup": sp,
            "subproc8_ppo_speedup": step3["ppo"]["subproc8"]["speedup_vs_sequential"],
            "dummy8_collect_speedup": step3["collect"]["dummy8"]["speedup_vs_sequential"],
            "subproc8_collect_speedup": step3["collect"]["subproc8"]["speedup_vs_sequential"],
            "verdict": "met" if sp >= 1.5 else "missed",
        }
        nj = summary[vm].get("hs_unified_kl+nojit")
        if nj:
            out["terrain_jit"] = {
                m: {
                    "with_jit": step3[m]["sequential"]["median_sps"],
                    "without_jit": nj[m]["sequential"]["median_sps"],
                    "speedup": round(
                        step3[m]["sequential"]["median_sps"] / nj[m]["sequential"]["median_sps"], 2
                    ),
                }
                for m in ("collect", "ppo")
            }
    _chart_throughput(summary, vm)
    return out


def exports() -> dict[str, Any]:
    out = {}
    for s in SEEDS:
        r = f"hs_long_kl8-s{s}"
        b = RUNS / r / "export" / "bundle.json"
        if not b.exists():
            continue
        bundle = json.loads(b.read_text())
        probe_p = RUNS / r / "export" / "probe.json"
        probe = json.loads(probe_p.read_text()) if probe_p.exists() else {}
        out[r] = {
            "max_abs_diff": bundle["parity"]["max_abs_diff"],
            "parity_observations": bundle["parity"]["observations"],
            "onnx_bytes": bundle["onnx_bytes"],
            "opset": bundle["opset"],
            "onnx_sha256": bundle["onnx_sha256"][:16],
            "latency_ms": probe.get("latency_ms"),
            "drift": probe.get("drift"),
        }
    worst = max((v["max_abs_diff"] for v in out.values()), default=float("nan"))
    return {
        "per_run": out,
        "gate": {
            "target": "ONNX max abs action difference <= 1e-4 (FP32)",
            "worst_max_abs_diff": worst,
            "verdict": "met" if worst <= 1e-4 else "missed",
        },
    }


def incident() -> dict[str, Any]:
    from robot_learning.deploy.incident import decide

    base = OUT / "incident"
    frames = [pd.read_csv(p) for p in sorted(base.glob("*.csv"))]
    if not frames:
        return {}
    f = pd.concat(frames, ignore_index=True)
    f = f[f["run_id"].str.startswith("hs_long_kl8-")]
    f = f.drop_duplicates(["run_id", "condition", "scenario", "scenario_seed"])
    f.to_csv(base / "all_rows.csv", index=False)
    rates = {}
    for cond, g in f.groupby("condition"):
        rates[cond] = {
            "episodes": int(len(g)),
            "success_rate": round(float(g["success"].mean()), 4),
            "ci95": _ci(g["success"].astype(float)),
            "falls": int(g["fell"].sum()),
            "stops": int(g["stop_reason"].notna().sum()),
            "mean_seconds": round(float(g["seconds"].mean()), 3),
            "seeds": int(g["run_id"].nunique()),
        }
    pooled = {c: v["success_rate"] for c, v in rates.items()}
    # the no-fix rows of the fix comparison are the reproduction rows (same episodes)
    for k in (0, 1):
        if f"all_{k}" in pooled:
            pooled.setdefault(f"fix_none_{k}", pooled[f"all_{k}"])
    out: dict[str, Any] = {"conditions": rates}
    if all(k in pooled for k in ("fix_none_0", "fix_comp_0", "fix_none_1", "fix_comp_1")):
        out["decision"] = decide(pooled, 1)
    ft = OUT / "incident_ft"
    ft_frames = [pd.read_csv(p) for p in sorted(ft.glob("*.csv"))] if ft.exists() else []
    if ft_frames:
        g = pd.concat(ft_frames, ignore_index=True).drop_duplicates(
            ["run_id", "condition", "scenario", "scenario_seed"]
        )
        g = g[g["run_id"].str.startswith("hs_long_delay_ft")]
        out["delay_fine_tune"] = {
            c: {
                "episodes": int(len(h)),
                "success_rate": round(float(h["success"].mean()), 4),
                "mean_seconds": round(float(h["seconds"].mean()), 3),
                "runs": sorted(h["run_id"].unique().tolist()),
            }
            for c, h in g.groupby("condition")
        }
    _chart_incident(rates)
    return out


# --------------------------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------------------------
def _chart_curves(curves: dict[str, dict[str, pd.DataFrame]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    style = {
        "n1": (GREY, "1 env, 921,600 steps"),
        "n8": (BLUE, "8 envs, 921,600 steps"),
        "long": (ORANGE, "8 envs, 3,686,400 steps (final)"),
    }
    for g, runs in curves.items():
        color, label = style[g]
        for i, (r, c) in enumerate(runs.items()):
            if c.empty:
                continue
            lab = label if i == 0 else None
            ls = "--" if g == "n1" and not r.endswith(("-s3", "-s4")) else "-"
            axes[0].plot(
                c["timesteps"] / 1e6, c["ep_len_mean"] * 0.015, color=color, lw=1, ls=ls, label=lab
            )
            if g == "n1" and not r.endswith(("-s3", "-s4")):
                continue  # step-three wall times ran on slower code; not comparable
            axes[1].plot(
                c["wall_time_s"] / 60, c["ep_len_mean"] * 0.015, color=color, lw=1, label=lab
            )
    for ax in axes:
        ax.axhline(LEN_THRESHOLD * 0.015, color=RED, lw=0.8, ls=":")
        ax.set_ylabel("training episode length [s]")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_xlabel("environment steps [M]")
    axes[0].set_title("Against samples (dashed: step-three seeds 0-2)")
    axes[1].set_xlabel("wall time [min], 2-core x86_64, two runs at a time")
    axes[1].set_title("Against wall time (step-four code only)")
    fig.tight_layout()
    fig.savefig(ASSETS / "hs4_learning_curves.png", dpi=130)
    plt.close(fig)


def _chart_throughput(summary: dict[str, Any], vm: str | None) -> None:
    if not vm:
        return
    modes = ["sequential", "dummy1", "dummy4", "dummy8", "subproc4", "subproc8"]
    data = summary[vm]["hs_unified_kl"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, measure, title in (
        (axes[0], "collect", "Rollout only (policy picks every action)"),
        (axes[1], "ppo", "Whole PPO iterations (rollout + update)"),
    ):
        med = [data[measure][m]["median_sps"] for m in modes]
        lo = [data[measure][m]["median_sps"] - data[measure][m]["min"] for m in modes]
        hi = [data[measure][m]["max"] - data[measure][m]["median_sps"] for m in modes]
        colors = [GREY, GREY, BLUE, BLUE, ORANGE, ORANGE]
        ax.bar(modes, med, color=colors, yerr=[lo, hi], capsize=3)
        for i, m in enumerate(modes):
            ax.text(
                i,
                med[i],
                f"{data[measure][m]['speedup_vs_sequential']:.2f}x",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_title(title)
        ax.set_ylabel("env steps / s (median of 5, min-max bars)")
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle(
        "Throughput on the 4-core aarch64 VM, last curriculum stage, rendering off", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(ASSETS / "hs4_throughput.png", dpi=130)
    plt.close(fig)


def _chart_gates(lr: dict[str, Any]) -> None:
    table, base = lr["table"], lr["baseline_kl_921600"]["table"]
    x = np.arange(len(SCEN))
    fig, ax = plt.subplots(figsize=(11, 3.8))
    a = [100 * base.get(s, {}).get("success_rate", 0) for s in SCEN]
    b = [100 * table.get(s, {}).get("success_rate", 0) for s in SCEN]
    ax.bar(x - 0.2, a, 0.4, color=GREY, label="KL-adaptive, 921,600 steps, 1 env (step three)")
    ax.bar(x + 0.2, b, 0.4, color=ORANGE, label="KL-adaptive, 3,686,400 steps, 8 envs (final)")
    for i, v in enumerate(b):
        ax.text(i + 0.2, v + 1, f"{v:.0f}", ha="center", fontsize=8)
    ax.axhline(90, color=RED, lw=0.8, ls=":")
    ax.set_xticks(x, SCEN, rotation=15)
    ax.set_ylabel("success [% of 150 episodes]")
    ax.set_ylim(0, 105)
    ax.set_title("Held-out scenarios, five seeds x 30 episodes each")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(ASSETS / "hs4_final_gates.png", dpi=130)
    plt.close(fig)


def _chart_incident(rates: dict[str, Any]) -> None:
    order = [c for c in ("all_0", "all_1", "all_2", "all_3") if c in rates]
    iso = sorted(c for c in rates if c.startswith("only_"))
    fix = [c for c in ("all_1", "fix_comp_1", "fix_guard_1") if c in rates]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [4, 4, 3]})
    for ax, conds, title in (
        (axes[0], order, "Delay on every sensor"),
        (axes[1], iso, "One sensor group delayed 15 ms"),
        (axes[2], fix, "Fixes at 15 ms on every sensor"),
    ):
        vals = [100 * rates[c]["success_rate"] for c in conds]
        stops = [100 * rates[c]["stops"] / rates[c]["episodes"] for c in conds]
        labels = [
            c.replace("all_1", "none").replace("only_", "").replace("fix_", "").removesuffix("_1")
            for c in conds
        ]
        if conds is order:
            labels = [f"{15 * int(c[-1])} ms" for c in conds]
        ax.bar(labels, vals, color=BLUE, label="success")
        if any(stops):
            ax.bar(labels, stops, bottom=vals, color=GREEN, label="controlled stop")
            ax.legend(frameon=False, fontsize=8)
        for i, v in enumerate(vals):
            ax.text(i, v + 1, f"{v:.0f}", ha="center", fontsize=8)
        ax.set_ylim(0, 105)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", rotation=20)
    axes[0].set_ylabel("% of stand + walk_0.5 episodes")
    fig.tight_layout()
    fig.savefig(ASSETS / "hs4_incident.png", dpi=130)
    plt.close(fig)


def monitor_store(curves: dict[str, Any]) -> dict[str, Any]:
    """Build reports/step4/monitor.duckdb, the Prometheus file and the dashboard snapshot."""
    from robot_learning.deploy import dashboard, monitor

    rows = []
    for group in ("n1", "n8", "long"):
        for run_id, v in curves.get(group, {}).items():
            rows.append({"group": group, "run_id": run_id, **v})
    finals = [
        f"hs_long_kl8-s{s}" for s in SEEDS if (RUNS / f"hs_long_kl8-s{s}" / "export").exists()
    ]
    res = monitor.build(
        finals,
        RUNS,
        throughput_lines=OUT / "throughput_lines.jsonl",
        runtime_csv=OUT / "incident" / "all_rows.csv",
        train_speed=pd.DataFrame(rows),
    )
    dashboard.snapshot(dashboard.monitor_frames(res["db"]), ASSETS / "hs4_monitor.png")
    return {
        "alerts": res["alerts"],
        "runtime_success_nominal": res["runtime_success"],
        "evaluator_success_stand_walk05": res["evaluator_success"],
    }


# --------------------------------------------------------------------------------------------
def run_all() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(exist_ok=True)
    lr = long_run()
    _chart_gates(lr)
    summary = {
        "long_run": lr,
        "unified_vs_separate": unified_vs_separate(),
        "randomisation": randomisation(),
        "learning_curves": learning_curves(),
        "throughput": throughput(),
        "export": exports(),
        "incident": incident(),
    }
    summary["gates"] = {
        "stand": lr["gates"]["stand"],
        "walk": lr["gates"]["walk"],
        "running": lr["gates"]["running"],
        "episode_counts": lr["gates"]["episode_counts"],
        "randomisation": summary["randomisation"]["gate"],
        "throughput": summary["throughput"].get("gate"),
        "onnx_parity": summary["export"]["gate"],
    }
    summary["monitor"] = monitor_store(summary["learning_curves"])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    metrics_path = Path("metrics.json")
    metrics = json.loads(metrics_path.read_text())
    compact = json.loads(json.dumps(summary, default=float))
    compact["throughput"].pop("summary", None)
    metrics["homestride_step4"] = compact
    metrics_path.write_text(json.dumps(metrics, indent=2, default=float))
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    argparse.ArgumentParser(
        prog="python -m robot_learning.report_step4", description=__doc__
    ).parse_args(argv)
    s = run_all()
    print(json.dumps(s["gates"], indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

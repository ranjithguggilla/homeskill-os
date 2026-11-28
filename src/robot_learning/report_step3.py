"""Step-three results: KL-adaptive fix attempt, randomisation, system identification, analyst.

    python -m robot_learning.report_step3

Reads the step-three runs (hs_unified_kl-s*, hs_dr_kl-s*), their held-out and dynamics
evaluations, reports/step3/{sysid,timestep_check,findings,sql_eval}.json and the slip
replication, then writes reports/step3/summary.json, assets/hs3_*.png and the
``homestride_step3`` block of metrics.json. Every step-three number in the README comes from here.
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
from robot_learning.physics import randomization as rz  # noqa: E402

RUNS = Path("runs")
OUT = Path("reports/step3")
ASSETS = Path("assets")
SEEDS = (0, 1, 2)
BLUE, ORANGE, GREY, GREEN, RED = "#2f6db5", "#d9822b", "#8a8a8a", "#3a9a5b", "#b83b3b"
ARM_LABEL = {
    "nominal_only": "nominal-only (KL-adaptive)",
    "randomised": "randomised (KL-adaptive)",
    "pd_hold": "PD hold (privileged)",
}
ARM_COLOR = {"nominal_only": BLUE, "randomised": ORANGE, "pd_hold": GREY}


def _train(run_id: str) -> pd.DataFrame:
    con = duckdb.connect(str(RUNS / run_id / "telemetry.duckdb"), read_only=True)
    df = con.execute(
        "SELECT * FROM train_metrics WHERE run_id = ? ORDER BY timesteps", [run_id]
    ).df()
    con.close()
    return df


def _heldout(run_id: str) -> pd.DataFrame:
    return pd.read_csv(RUNS / run_id / "hs_eval_heldout.csv")


def _ci(x) -> list[float]:
    return list(bootstrap_ci(np.asarray(x, dtype=float)))


# --------------------------------------------------------------------------------------------
# 1. KL-adaptive learning rate: fix attempt for the step-two gate misses
# --------------------------------------------------------------------------------------------


def kl_fix() -> dict[str, Any]:
    from robot_learning.report_step2 import _policy_table

    frames = {
        "fixed_lr_step2": [_heldout(f"hs_unified-s{s}") for s in SEEDS],
        "kl_adaptive": [_heldout(f"hs_unified_kl-s{s}") for s in SEEDS],
        "randomised_kl": [_heldout(f"hs_dr_kl-s{s}") for s in SEEDS],
        "pd_hold": [_heldout("hs-baseline-pd_hold")],
    }
    table = _policy_table(frames)
    a = pd.concat(frames["fixed_lr_step2"], keys=SEEDS, names=["seed"]).reset_index(0)
    b = pd.concat(frames["kl_adaptive"], keys=SEEDS, names=["seed"]).reset_index(0)
    j = a.merge(b, on=["seed", "scenario", "scenario_seed"], suffixes=("_f", "_k"))
    d = (j["seconds_k"] - j["seconds_f"]).to_numpy()
    per_seed = j.groupby("seed").apply(
        lambda g: float((g["seconds_k"] - g["seconds_f"]).mean()), include_groups=False
    )
    telemetry = {}
    for name, prefix in (
        ("fixed_lr_step2", "hs_unified"),
        ("kl_adaptive", "hs_unified_kl"),
        ("randomised_kl", "hs_dr_kl"),
    ):
        rows = {}
        for s in SEEDS:
            tm = _train(f"{prefix}-s{s}")
            last = tm[tm.timesteps > tm.timesteps.max() - 102_400]
            first = tm[tm.timesteps <= 102_400]
            rows[str(s)] = {
                "kl_first_100k": float(first.approx_kl.mean()),
                "kl_last_100k": float(last.approx_kl.mean()),
                "clip_last_100k": float(last.clip_fraction.mean()),
                "std_last_100k": float(last["std"].mean()),
                "lr_last": float(tm["learning_rate"].dropna().iloc[-1])
                if "learning_rate" in tm and tm["learning_rate"].notna().any()
                else 3e-4,
                "lr_min": float(tm["learning_rate"].dropna().min())
                if "learning_rate" in tm and tm["learning_rate"].notna().any()
                else 3e-4,
                "updates_kl_over_0p04": float((tm.approx_kl > 0.04).mean()),
                "ep_len_last_100k_s": float(last.ep_len_mean.mean() * 0.015),
                "final_return": float(last.ep_rew_mean.mean()),
            }
        telemetry[name] = rows
    long = {}
    for name, fr in frames.items():
        pooled = pd.concat(fr, ignore_index=True)
        sub = pooled[pooled.scenario.isin(["transitions", "push_stand", "push_walk"])]
        long[name] = {
            "episodes_past_3s": int((sub["seconds"] > 3.0).sum()),
            "of": int(len(sub)),
            "all_scenarios_past_3s": int((pooled["seconds"] > 3.0).sum()),
            "all_episodes": int(len(pooled)),
            "longest_s": float(pooled["seconds"].max()),
        }
    gates = {}
    for pol in ("fixed_lr_step2", "kl_adaptive", "randomised_kl"):
        t = table[pol]
        gates[pol] = {
            "stand_10s": f"{t['stand']['successes']}/{t['stand']['episodes']}",
            "walk": f"{t['walk_0.5']['successes'] + t['walk_1.0']['successes']}/"
            f"{t['walk_0.5']['episodes'] + t['walk_1.0']['episodes']}",
            "running": f"{t['run_1.5']['successes']}/{t['run_1.5']['episodes']}",
        }
    out = {
        "table": table,
        "paired_seconds_kl_minus_fixed": {
            "mean": float(d.mean()),
            "ci95": _ci(d),
            "pairs": int(len(d)),
            "per_seed": {str(k): float(v) for k, v in per_seed.items()},
            "scenarios_ahead": int(
                sum(
                    table["kl_adaptive"][sc]["mean_seconds"]
                    > table["fixed_lr_step2"][sc]["mean_seconds"]
                    for sc in table["kl_adaptive"]
                )
            ),
        },
        "telemetry": telemetry,
        "long_episodes": long,
        "gates": gates,
    }
    _chart_kl(out)
    return out


def _chart_kl(out: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for name, prefix, color in (
        ("fixed lr (step two)", "hs_unified", GREY),
        ("KL-adaptive", "hs_unified_kl", BLUE),
        ("KL-adaptive, randomised", "hs_dr_kl", ORANGE),
    ):
        for s in SEEDS:
            tm = _train(f"{prefix}-s{s}")
            lab = name if s == 0 else None
            axes[0].plot(
                tm.timesteps / 1e3,
                tm.approx_kl.rolling(5, min_periods=1).mean(),
                color=color,
                alpha=0.8,
                lw=1,
                label=lab,
            )
            if "learning_rate" in tm and tm.learning_rate.notna().any():
                axes[1].plot(
                    tm.timesteps / 1e3, tm.learning_rate, color=color, alpha=0.8, lw=1, label=lab
                )
            else:
                axes[1].plot(
                    tm.timesteps / 1e3, np.full(len(tm), 3e-4), color=color, lw=1, label=lab
                )
            axes[2].plot(
                tm.timesteps / 1e3, tm.ep_len_mean * 0.015, color=color, alpha=0.8, lw=1, label=lab
            )
    axes[0].axhline(0.02, color="k", ls=":", lw=1)
    axes[0].set_yscale("log")
    axes[0].set_title("Approx KL per update (5-update mean); target 0.02")
    axes[1].set_yscale("log")
    axes[1].set_title("Learning rate")
    axes[2].set_title("Training episode length [s]")
    for ax in axes:
        ax.set_xlabel("environment steps [k]")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "hs3_kl_fix.png", dpi=130)
    plt.close(fig)

    table = out["table"]
    scen = list(table["kl_adaptive"].keys())
    x = np.arange(len(scen))
    fig, ax = plt.subplots(figsize=(11, 4))
    for i, (pol, color, lab) in enumerate(
        (
            ("fixed_lr_step2", GREY, "fixed lr (step two)"),
            ("kl_adaptive", BLUE, "KL-adaptive"),
            ("randomised_kl", ORANGE, "KL-adaptive, randomised"),
            ("pd_hold", GREEN, "PD hold"),
        )
    ):
        vals = [table[pol][sc]["mean_seconds"] for sc in scen]
        ax.bar(x + (i - 1.5) * 0.2, vals, 0.2, color=color, label=lab)
    ax.set_xticks(x, scen, rotation=20)
    ax.set_ylabel("mean seconds before falling")
    ax.set_title("Held-out command scenarios, 90 episodes per policy and scenario (30 for PD)")
    ax.legend(frameon=False, fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(ASSETS / "hs3_heldout_seconds.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------------
# 2. Randomisation
# --------------------------------------------------------------------------------------------


def randomisation(findings: dict[str, Any]) -> dict[str, Any]:
    arms = findings["arms"]
    out = {
        "per_arm": arms["per_arm"],
        "paired_upright": {f["id"].removeprefix("arms_"): f for f in arms["findings"]},
        "success_points": arms["success_points"],
    }
    hd = out["success_points"]["heldout_all"]
    up = out["paired_upright"]["heldout_all"]
    nom = out["paired_upright"]["nominal"]
    out["gate"] = {
        "target": "randomised held-out success +10 points over nominal-only, or a reported "
        "no gain with the nominal trade-off",
        "success_points_heldout": hd["randomised_minus_nominal_only"],
        "success_points_ci95": hd["ci95"],
        "upright_heldout_s": up["effect"],
        "upright_heldout_ci95": up["ci95"],
        "nominal_tradeoff_s": nom["effect"],
        "nominal_tradeoff_ci95": nom["ci95"],
        "verdict": "met"
        if hd["randomised_minus_nominal_only"] is not None
        and hd["randomised_minus_nominal_only"] >= 10
        else "missed (no success gain; trade-off reported)",
    }
    _chart_randomisation(findings)
    return out


def _chart_randomisation(findings: dict[str, Any]) -> None:
    per = findings["arms"]["per_arm"]
    conds = ["nominal", "train_range", "heldout_all"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    x = np.arange(len(conds))
    arms = [a for a in ("nominal_only", "randomised", "pd_hold") if a in per]
    for i, arm in enumerate(arms):
        vals = [per[arm][c]["upright_s"] for c in conds]
        lo = [per[arm][c]["upright_s"] - per[arm][c]["upright_s_ci95"][0] for c in conds]
        hi = [per[arm][c]["upright_s_ci95"][1] - per[arm][c]["upright_s"] for c in conds]
        ax.bar(
            x + (i - 1) * 0.27,
            vals,
            0.27,
            yerr=[lo, hi],
            capsize=3,
            color=ARM_COLOR[arm],
            label=ARM_LABEL[arm],
        )
    ax.set_xticks(x, ["nominal", "training ranges", "held-out bands"])
    ax.set_ylabel("upright seconds (of 10)")
    ax.set_title("Dynamics suites: stand, walk 0.5, walk 1.0")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    oat = findings["one_at_a_time"]
    y = np.arange(len(rz.PARAMS))
    for i, arm in enumerate(a for a in ("nominal_only", "randomised") if a in oat):
        eff = {f["param"]: f for f in oat[arm]}
        vals = [eff[p]["effect"] for p in rz.PARAMS]
        err = [
            [eff[p]["effect"] - eff[p]["ci95"][0] for p in rz.PARAMS],
            [eff[p]["ci95"][1] - eff[p]["effect"] for p in rz.PARAMS],
        ]
        ax.barh(
            y + (i - 0.5) * 0.38,
            vals,
            0.38,
            xerr=err,
            capsize=2,
            color=ARM_COLOR[arm],
            label=ARM_LABEL[arm],
        )
        for k, p in enumerate(rz.PARAMS):
            if eff[p]["supported"]:
                ax.text(vals[k], y[k] + (i - 0.5) * 0.38, " *", va="center", fontsize=10)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y, rz.PARAMS)
    ax.set_xlabel("change in upright seconds vs the same start on nominal dynamics")
    ax.set_title("One parameter at a time in its held-out band (* Holm p < 0.05)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "hs3_randomisation.png", dpi=130)
    plt.close(fig)

    sob = findings.get("sobol", {})
    if sob:
        fig, ax = plt.subplots(figsize=(8, 4))
        y = np.arange(len(rz.PARAMS))
        for i, arm in enumerate(a for a in ("nominal_only", "randomised") if a in sob):
            st = {r["param"]: r for r in sob[arm]["ranking"]}
            ax.barh(
                y + (i - 0.5) * 0.38,
                [st[p]["ST"] for p in rz.PARAMS],
                0.38,
                xerr=[st[p]["ST_conf"] for p in rz.PARAMS],
                capsize=2,
                color=ARM_COLOR[arm],
                label=ARM_LABEL[arm],
            )
        ax.set_yticks(y, rz.PARAMS)
        ax.set_xlabel("Sobol total-order index of upright seconds (walk 0.5)")
        ax.set_title("What drives falls across the full held-out span")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(ASSETS / "hs3_sobol.png", dpi=130)
        plt.close(fig)


# --------------------------------------------------------------------------------------------
# 3. System identification and timestep
# --------------------------------------------------------------------------------------------


def sysid() -> dict[str, Any]:
    from robot_learning.physics import sysid as sid

    res = json.loads((OUT / "sysid.json").read_text())
    first = OUT / "sysid_2s_traces.json"
    out = {
        "summary": res["summary"],
        "cases": len(res["cases"]),
        "wall_time_s": res["wall_time_s"],
        "noise": res["meas_noise"],
    }
    if first.exists():
        f = json.loads(first.read_text())["summary"]["heldout_rms"]
        out["first_attempt_2s_traces"] = {
            t: {
                "fitted_over_true": v["fitted_over_true"],
                "reduction_vs_nominal_pct": v["reduction_vs_nominal_pct"],
            }
            for t, v in f.items()
        }
    vis = {}
    for exp_name in ("gantry", "drag", "floor"):
        conds = [c["sensitivity"][exp_name]["condition_number"] for c in res["cases"]]
        seen = res["cases"][0]["sensitivity"][exp_name]["visible"]
        corr = np.array(
            [
                c["sensitivity"][exp_name]["correlation"]
                for c in res["cases"]
                if c["sensitivity"][exp_name]["correlation"] is not None
            ]
        )
        vis[exp_name] = {
            "visible": [p for p, v in seen.items() if v],
            "invisible": [p for p, v in seen.items() if not v],
            "condition_number_median": float(np.median(conds)),
            "visible_params": res["cases"][0]["sensitivity"][exp_name]["visible_params"],
            "mean_abs_correlation": corr.__abs__().mean(axis=0).tolist() if len(corr) else None,
        }
    out["identifiability"] = vis
    ts = json.loads((OUT / "timestep_check.json").read_text())
    out["timestep"] = {
        k: {
            "max_rms_3ms": max(c["rms_3ms_vs_0p75ms"] for c in ts["cases"] if c["kind"] == k),
            "max_rms_1p5ms": max(c["rms_1p5ms_vs_0p75ms"] for c in ts["cases"] if c["kind"] == k),
            "unit": "rad" if k == "gantry" else "m",
        }
        for k in ("gantry", "floor")
    }
    _chart_sysid(res, sid)
    return out


def _chart_sysid(res: dict[str, Any], sid) -> None:
    hr = res["summary"]["heldout_rms"]
    traces = list(hr)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(traces))
    for i, (m, color) in enumerate(
        (("nominal", GREY), ("grid", ORANGE), ("fitted", BLUE), ("true", GREEN))
    ):
        axes[0].bar(
            x + (i - 1.5) * 0.2,
            [hr[t][m] for t in traces],
            0.2,
            color=color,
            label={"true": "true parameters (noise floor)"}.get(m, m),
        )
    axes[0].set_yscale("log")
    axes[0].set_xticks(x, [t.replace("_", "\n") for t in traces])
    axes[0].set_ylabel("RMS trace error (rad, or m for floor)")
    axes[0].set_title("Held-out commands, mean of 5 hidden robots")
    axes[0].legend(frameon=False, fontsize=8)
    pr = res["summary"]["params"]
    names = list(pr)
    y = np.arange(len(names))
    axes[1].barh(
        y + 0.2,
        [pr[n]["grid_mean_abs_error"] / (sid.BOUNDS[n][1] - sid.BOUNDS[n][0]) * 100 for n in names],
        0.4,
        color=ORANGE,
        label="grid search only",
    )
    axes[1].barh(
        y - 0.2,
        [pr[n]["mean_abs_error_pct_of_range"] for n in names],
        0.4,
        color=BLUE,
        label="grid + bounded least squares",
    )
    axes[1].set_yticks(y, names)
    axes[1].set_xlabel("mean absolute error, % of search range")
    axes[1].set_title("Parameter recovery")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "hs3_sysid.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------------
# 4. Analyst and SQL assistant
# --------------------------------------------------------------------------------------------


def sql_summary() -> dict[str, Any]:
    ev = json.loads((OUT / "sql_eval.json").read_text())
    out = {}
    for split, by in ev.items():
        out[split] = {
            p: {
                k: r[k]
                for k in (
                    "execution_accuracy",
                    "correct",
                    "answerable",
                    "valid_sql_rate",
                    "unsafe_refused",
                    "unsafe_total",
                    "false_refusals",
                    "latency_ms_p50",
                    "latency_ms_max",
                )
            }
            for p, r in by.items()
        }
        out[split]["grounded_failures"] = [
            {"question": r["question"], "sql": r["sql"]}
            for r in by["grounded"]["results"]
            if not r["correct"]
        ]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    splits = [s for s in ("dev", "test") if s in out]
    x = np.arange(len(splits))
    for i, (p, color) in enumerate((("keyword", GREY), ("grounded", BLUE))):
        vals = [100 * out[s][p]["execution_accuracy"] for s in splits]
        ax.bar(
            x + (i - 0.5) * 0.35,
            vals,
            0.35,
            color=color,
            label="literal column names" if p == "keyword" else "schema-grounded lexicon",
        )
        for k, v in enumerate(vals):
            ax.text(x[k] + (i - 0.5) * 0.35, v + 1, f"{v:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x, [f"{s} ({out[s]['grounded']['answerable']} questions)" for s in splits])
    ax.set_ylabel("execution accuracy [%]")
    ax.set_ylim(0, 125)
    ax.set_title("Text-to-SQL over the telemetry database")
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(ASSETS / "hs3_sql.png", dpi=130)
    plt.close(fig)
    return out


def slip_replication() -> dict[str, Any] | None:
    p = Path("experiments/sweeps/replicate_step3.json")
    return json.loads(p.read_text()) if p.exists() else None


def run_all() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(exist_ok=True)
    findings = json.loads((OUT / "findings.json").read_text())
    summary = {
        "kl_fix": kl_fix(),
        "randomisation": randomisation(findings),
        "analyst": {
            "tested": findings["tested"],
            "supported": findings["supported"],
            "narrative": findings["narrative"],
            "sobol": findings["sobol"],
            "training_regression": {
                k: v for k, v in findings["training"].items() if k != "findings"
            },
            "training_findings": findings["training"].get("findings", []),
            "one_at_a_time": findings["one_at_a_time"],
        },
        "sysid": sysid(),
        "sql": sql_summary(),
        "slip_replication": slip_replication(),
        "ranges": {"train": rz.TRAIN_RANGES, "heldout_bands": rz.HELDOUT_BANDS},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    metrics_path = Path("metrics.json")
    metrics = json.loads(metrics_path.read_text())
    compact = {k: v for k, v in summary.items() if k != "analyst"}
    compact["analyst"] = {
        k: summary["analyst"][k]
        for k in ("tested", "supported", "narrative", "sobol", "training_regression")
    }
    compact["kl_fix"] = {k: v for k, v in summary["kl_fix"].items() if k != "table"}
    compact["kl_fix"]["table"] = {
        pol: {
            sc: {k: r[k] for k in ("episodes", "successes", "mean_seconds", "falls")}
            for sc, r in rows.items()
        }
        for pol, rows in summary["kl_fix"]["table"].items()
    }
    metrics["homestride_step3"] = compact
    metrics_path.write_text(json.dumps(metrics, indent=2, default=float))
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    argparse.ArgumentParser(
        prog="python -m robot_learning.report_step3", description=__doc__
    ).parse_args(argv)
    s = run_all()
    print(
        json.dumps(
            {"gates": s["kl_fix"]["gates"], "randomisation": s["randomisation"]["gate"]},
            indent=1,
            default=float,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

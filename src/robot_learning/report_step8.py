"""MotionBridge step eight: merge training telemetry, evaluations and the carried items into
``reports/step8/summary.json``, ``metrics.json`` (key ``motionbridge_step8``), a DuckDB
tracking database, the monitoring dashboard and the charts.

Decision rules written before the evaluation runs they judge:

* samples-to-threshold: the first checkpoint (about 50k, 100k, 150k and the final 200k
  environment steps) whose mean dev success over the four partial stages (reach, pick-place,
  stand with payload, walk with payload; 10 dev scenarios each) reaches ``THRESHOLD``; runs that
  never reach it are right-censored at the budget and reported as not reached;
* imitation gate: an imitation variant meets "at least 20% fewer steps than PPO-only" only if
  at least 3 of its 5 seeds reach the threshold by 80% of the steps at which PPO-only seeds
  reach it (PPO-only seeds that never reach it count as reaching it at the budget, which makes
  the comparison favour PPO-only); DAgger steps are reported with their expert queries;
* full-task success: the step-seven written rule on 50 nominal scenarios per final seed at cap
  0.25 and 20 per seed at caps 0.15, 0.1 and 0.
"""

from __future__ import annotations

import json
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OUT = Path("reports/step8")
EVAL = Path("runs/step8/eval")
THRESHOLD = 0.25
STAGES4 = ("reach", "pickplace", "payload_stand", "payload_walk")
CAPS = (0.25, 0.15, 0.1, 0.0)
MAIN = {
    "ppo": "mb8_ppo",
    "ppo_track": "mb8_ppo_track",
    "bc": "mb8_bc",
    "bc_ppo": "mb8_bc_ppo",
    "dagger": "mb8_dagger",
}
ABLATIONS = {
    "ppo_track_human": "mb8_ppo_track_human",
    "bc_ppo_legs": "mb8_bc_ppo_legs",
    "bc_noprev": "mb8_bc_noprev",
}
ALL = {**MAIN, **ABLATIONS}
LABELS = {
    "expert": "scripted expert arms",
    "ready": "arms held at ready (no learning)",
    "random": "random arms",
    "ppo": "PPO",
    "ppo_track": "PPO + tracking (expert reference)",
    "bc": "BC",
    "bc_ppo": "BC then PPO",
    "dagger": "DAgger",
    "ppo_track_human": "PPO + tracking (human clips)",
    "bc_ppo_legs": "BC then PPO, fine-tuned legs, assist annealed",
    "bc_noprev": "BC without previous action",
}


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def wilson(k: int, n: int) -> list[float]:
    from statsmodels.stats.proportion import proportion_confint

    if n == 0:
        return [0.0, 0.0]
    lo, hi = proportion_confint(k, n, method="wilson")
    return [round(float(lo), 4), round(float(hi), 4)]


def seeds_of(prefix: str) -> list[int]:
    out = []
    for d in Path("runs").glob(f"{prefix}-s*"):
        m = re.match(rf"{prefix}-s(\d+)$", d.name)
        if m and (d / "run.json").exists():
            out.append(int(m.group(1)))
    return sorted(out)


def eval_rows(agent_key: str) -> list[dict]:
    return _jsonl(EVAL / f"{agent_key}.jsonl")


# --- evaluation tables -----------------------------------------------------------------


def full_block(rows: list[dict], cap: float) -> dict:
    r = [x for x in rows if x["stage"] == "full" and x["cap"] == cap and x["split"] == "nominal"]
    k, n = sum(x["success"] for x in r), len(r)
    return {
        "n": n,
        "success": k,
        "rate": round(k / n, 4) if n else None,
        "ci95": wilson(k, n),
        "failures": dict(Counter(x["failure"] for x in r if not x["success"])),
        "grasped": sum("grasp" in x["events"] for x in r),
        "lifted": sum("lift" in x["events"] for x in r),
        "placed": sum("place" in x["events"] for x in r),
        "fell": sum(x["fell"] for x in r),
        "dropped": sum(x["dropped"] for x in r),
        "assist_mean_frac": round(float(np.mean([x["assist_mean_frac"] for x in r])), 4)
        if r
        else None,
        "place_error_median_m": round(
            float(np.median([x["place_error_m"] for x in r if x["place_error_m"] is not None])), 4
        )
        if any(x["place_error_m"] is not None for x in r)
        else None,
    }


def stage_block(rows: list[dict], stage: str, seeds: list[int] | None = None) -> dict:
    r = [x for x in rows if x["stage"] == stage and x["split"] == "dev"]
    if seeds is not None:
        r = [x for x in r if x["seed"] in seeds]
    k, n = sum(x["success"] for x in r), len(r)
    return {
        "n": n,
        "success": k,
        "rate": round(k / n, 4) if n else None,
        "ci95": wilson(k, n),
        "failures": dict(Counter(x["failure"] for x in r if not x["success"])),
    }


def agent_summary(keys: list[str]) -> dict:
    """Pooled over the given agent keys (seeds of one variant), plus per-seed values."""
    rows_by = {k: eval_rows(k) for k in keys}
    rows = [x for v in rows_by.values() for x in v]
    out = {
        "agents": keys,
        "full": {str(c): full_block(rows, c) for c in CAPS},
        "stages": {s: stage_block(rows, s) for s in STAGES4},
        "per_seed": {
            k: {
                "full_0.25": full_block(v, 0.25)["rate"],
                **{s: stage_block(v, s)["rate"] for s in STAGES4},
            }
            for k, v in rows_by.items()
        },
    }
    return out


def variant_keys(prefix: str) -> list[str]:
    return [f"{prefix}-s{s}" for s in seeds_of(prefix)]


# --- training telemetry and sample efficiency ------------------------------------------


def ckpt_curve(prefix: str, seed: int, dev_seeds: list[int]) -> list[dict]:
    """Mean dev success over the four partial stages at each evaluated checkpoint + final."""
    pts = []
    for f in EVAL.glob(f"{prefix}-s{seed}__ckpt_*.jsonl"):
        steps = int(re.findall(r"ckpt_(\d+)", f.name)[0])
        rows = _jsonl(f)
        rates = [stage_block(rows, s, dev_seeds)["rate"] for s in STAGES4]
        if all(r is not None for r in rates):
            pts.append(
                {
                    "steps": steps,
                    "mean_stage_success": float(np.mean(rates)),
                    "stages": dict(zip(STAGES4, rates, strict=True)),
                }
            )
    final = eval_rows(f"{prefix}-s{seed}")
    meta = json.loads((Path("runs") / f"{prefix}-s{seed}" / "run.json").read_text())
    rates = [stage_block(final, s, dev_seeds)["rate"] for s in STAGES4]
    if all(r is not None for r in rates):
        pts = [p for p in pts if p["steps"] < meta.get("env_steps", 0)]
        pts.append(
            {
                "steps": int(meta.get("env_steps", 0)),
                "mean_stage_success": float(np.mean(rates)),
                "stages": dict(zip(STAGES4, rates, strict=True)),
            }
        )
    return sorted(pts, key=lambda p: p["steps"])


def steps_to_threshold(curve: list[dict]) -> int | None:
    for p in curve:
        if p["mean_stage_success"] >= THRESHOLD:
            return p["steps"]
    return None


def training_block(prefix: str) -> dict:
    out = {}
    for s in seeds_of(prefix):
        d = Path("runs") / f"{prefix}-s{s}"
        meta = json.loads((d / "run.json").read_text())
        tele = _jsonl(d / "telemetry.jsonl")
        eps = _jsonl(d / "episodes.jsonl")
        last = tele[-1] if tele else {}
        by_stage = defaultdict(list)
        for e in eps:
            by_stage[e["stage"]].append(e["success"])
        out[f"s{s}"] = {
            "env_steps": meta.get("env_steps"),
            "wall_s": round(meta.get("wall_s", 0.0), 1),
            "hardware": meta.get("hardware"),
            "sessions": meta.get("sessions", 1),
            "config_hash": meta.get("config_hash"),
            "code_hash": meta.get("code_hash"),
            "expert_queries": meta.get("expert_queries"),
            "dataset": meta.get("dataset"),
            "demo_samples": meta.get("demo_samples"),
            "promotions": meta.get("promotions", []),
            "episodes": {k: len(v) for k, v in by_stage.items()},
            "train_success_last20": {
                k: round(float(np.mean(v[-20:])), 3) for k, v in by_stage.items() if v
            },
            "train_success_any": {k: int(sum(v)) for k, v in by_stage.items()},
            "final_kl": last.get("approx_kl"),
            "final_explained_var": last.get("explained_var"),
            "final_std": last.get("std_mean"),
        }
    return out


# --- carried items ----------------------------------------------------------------------


def carried() -> dict:
    s7 = Path("reports/step7/episodes")
    out: dict = {}
    nom7 = [r for r in _jsonl(s7 / "nominal_sweep.jsonl") if r["assist_cap"] == 0.25]
    held7 = [r for r in _jsonl(s7 / "heldout.jsonl") if r["assist_cap"] == 0.25]
    runs = {
        "nominal_step7": nom7,
        "nominal_retreat_only": _jsonl(OUT / "episodes" / "carried_nominal_retreat_only.jsonl"),
        "nominal_fixed": _jsonl(OUT / "episodes" / "carried_nominal_fixed.jsonl"),
        "heldout_step7": held7,
        "heldout_fixed": _jsonl(OUT / "episodes" / "carried_heldout_fixed.jsonl"),
    }
    for k, r in runs.items():
        n, ks = len(r), sum(x["success"] for x in r)
        out[k] = {
            "n": n,
            "success": ks,
            "rate": round(ks / n, 4) if n else None,
            "ci95": wilson(ks, n),
            "failures": dict(Counter(x["failure"] for x in r if not x["success"])),
            "prohibited_contact_episodes": sum(x["robot_table_contact_steps"] > 0 for x in r),
        }
    rng = np.random.default_rng(0)
    pairs = {}
    for a, b in (
        ("nominal_retreat_only", "nominal_step7"),
        ("nominal_fixed", "nominal_step7"),
        ("nominal_fixed", "nominal_retreat_only"),
        ("heldout_fixed", "heldout_step7"),
    ):
        ra = {x["seed"]: x["success"] for x in runs[a]}
        rb = {x["seed"]: x["success"] for x in runs[b]}
        common = sorted(set(ra) & set(rb))
        if not common:
            continue
        diff = np.array([float(ra[s]) - float(rb[s]) for s in common])
        boot = diff[rng.integers(0, len(diff), (5000, len(diff)))].mean(1)
        pairs[f"{a}_minus_{b}"] = {
            "n": len(common),
            "diff": round(float(diff.mean()), 4),
            "ci95": [
                round(float(np.percentile(boot, 2.5)), 4),
                round(float(np.percentile(boot, 97.5)), 4),
            ],
        }
    out["paired"] = pairs
    # IK residual by phase on the fixed nominal run
    agg: dict[str, list[int]] = {}
    for r in runs["nominal_fixed"]:
        for ph, v in r.get("ik_fail_by_phase", {}).items():
            a = agg.setdefault(ph, [0, 0, 0])
            a[0] += v["steps"]
            a[1] += v["leg_over"]
            a[2] += v["arm_over"]
    tot = sum(v[0] for v in agg.values()) or 1
    out["ik_by_phase"] = {
        ph: {
            "steps": v[0],
            "leg_over_frac": round(v[1] / max(v[0], 1), 4),
            "arm_over_frac": round(v[2] / max(v[0], 1), 4),
            "share_of_all_over": round(
                (v[1] + v[2]) / max(sum(x[1] + x[2] for x in agg.values()), 1), 4
            ),
        }
        for ph, v in agg.items()
    }
    fixed = runs["nominal_fixed"]
    out["ik_over_frac_all"] = (
        round(float(np.mean([r["ik_fail_frac"] for r in fixed])), 4) if fixed else None
    )
    out["ik_steps_total"] = tot
    return out


def demo_cost() -> dict:
    rows = _jsonl(Path("runs/step8/pool_manifest.jsonl"))
    if not rows:
        return {}
    from .policies.carry_data import load_demos, train_seeds

    d = load_demos()
    return {
        "expert_runs": len(rows),
        "expert_success": sum(r["success"] for r in rows),
        "expert_wall_s": round(sum(r["expert_wall_s"] for r in rows), 1),
        "expert_steps": int(sum(r["steps"] for r in rows)),
        "train_scenarios_all_plans_ok": len(train_seeds()),
        "bc_label_steps": int(len(d["obs"])),
        "bc_label_episodes": int(len(set(d["episode"]))),
        "by_plan": {
            f"{m}_{h}": {
                "runs": sum(1 for r in rows if (r["mode"], r["hold"]) == (m, h)),
                "success": sum(r["success"] for r in rows if (r["mode"], r["hold"]) == (m, h)),
            }
            for m, h in sorted({(r["mode"], r["hold"]) for r in rows})
        },
    }


# --- aggregates with rliable --------------------------------------------------------------


def rliable_block(variants: dict[str, list[str]]) -> dict:
    """IQM and mean over (seed x task) scores with stratified bootstrap intervals; tasks are
    the four dev stages and the full nominal task at cap 0.25."""
    from rliable import library as rly
    from rliable import metrics

    scores = {}
    for v, keys in variants.items():
        mat = []
        for k in keys:
            rows = eval_rows(k)
            row = [stage_block(rows, s)["rate"] for s in STAGES4] + [full_block(rows, 0.25)["rate"]]
            if all(x is not None for x in row):
                mat.append(row)
        if len(mat) >= 2:
            scores[v] = np.array(mat, dtype=float)

    def agg(x):
        return np.array([metrics.aggregate_iqm(x), metrics.aggregate_mean(x)])

    est, ci = rly.get_interval_estimates(scores, agg, reps=2000)
    out = {
        v: {
            "runs": int(scores[v].shape[0]),
            "iqm": round(float(est[v][0]), 4),
            "iqm_ci95": [round(float(ci[v][0, 0]), 4), round(float(ci[v][1, 0]), 4)],
            "mean": round(float(est[v][1]), 4),
            "mean_ci95": [round(float(ci[v][0, 1]), 4), round(float(ci[v][1, 1]), 4)],
        }
        for v in scores
    }
    pairs = {}
    for a, b in (("dagger", "ppo"), ("dagger", "bc"), ("bc_ppo", "ppo"), ("ppo_track", "ppo")):
        if a in scores and b in scores:
            p, pci = rly.get_interval_estimates(
                {f"{a}_{b}": (scores[a], scores[b])}, metrics.probability_of_improvement, reps=2000
            )
            pairs[f"P({a} > {b})"] = {
                "estimate": round(float(p[f"{a}_{b}"]), 4),
                "ci95": [round(float(pci[f"{a}_{b}"][0]), 4), round(float(pci[f"{a}_{b}"][1]), 4)],
            }
    return {"aggregates": out, "probability_of_improvement": pairs, "_scores": scores}


# --- tracking database and TensorBoard cross-check --------------------------------------


def tracking_db(path: Path = OUT / "tracking.duckdb") -> dict:
    import duckdb
    import pandas as pd

    path.unlink(missing_ok=True)
    con = duckdb.connect(str(path))
    runs, updates, episodes = [], [], []
    for prefix in ALL.values():
        for s in seeds_of(prefix):
            d = Path("runs") / f"{prefix}-s{s}"
            meta = json.loads((d / "run.json").read_text())
            runs.append(
                {
                    "run_id": meta["run_id"],
                    "variant": prefix,
                    "seed": s,
                    "algo": meta["config"]["algo"],
                    "env_steps": meta.get("env_steps"),
                    "wall_s": meta.get("wall_s"),
                    "hardware": meta.get("hardware"),
                    "sessions": meta.get("sessions", 1),
                    "config_hash": meta["config_hash"],
                    "code_hash": meta["code_hash"],
                    "expert_queries": meta.get("expert_queries"),
                }
            )
            for r in _jsonl(d / "telemetry.jsonl"):
                updates.append(
                    {"run_id": meta["run_id"], **{k.replace("/", "__"): v for k, v in r.items()}}
                )
            for e in _jsonl(d / "episodes.jsonl"):
                episodes.append(
                    {
                        "run_id": meta["run_id"],
                        "env_steps": e["env_steps"],
                        "stage": e["stage"],
                        "success": e["success"],
                        "failure": e["failure"],
                        "steps": e["steps"],
                        "scenario_seed": e["scenario_seed"],
                        "fell": e["fell"],
                        "dropped": e["dropped"],
                        "assist_mean_frac": e["assist_mean_frac"],
                        **{f"term_{k}": v / max(e["steps"], 1) for k, v in e["terms"].items()},
                    }
                )
    evals = []
    for f in EVAL.glob("*.jsonl"):
        for r in _jsonl(f):
            evals.append(
                {
                    k: r[k]
                    for k in (
                        "agent",
                        "split",
                        "stage",
                        "cap",
                        "seed",
                        "success",
                        "failure",
                        "steps",
                        "fell",
                        "dropped",
                        "assist_mean_frac",
                    )
                }
            )
    tables = {"runs": runs, "updates": updates, "episodes": episodes, "evals": evals}
    for name, rows in tables.items():
        df = pd.DataFrame(rows)  # noqa: F841 - read by duckdb below
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM df")
    counts = {k: int(con.execute(f"SELECT count(*) FROM {k}").fetchone()[0]) for k in tables}
    con.close()
    return counts


def tb_crosscheck(run: str = "mb8_ppo-s0") -> dict:
    """Read one run's TensorBoard events back with tbparse and compare with its JSONL."""
    from tbparse import SummaryReader

    d = Path("runs") / run
    df = SummaryReader(str(d / "tb")).scalars
    tele = _jsonl(d / "telemetry.jsonl")
    diffs = []
    for tag in ("approx_kl", "explained_var", "reward_mean"):
        tb = df[df.tag == tag].sort_values("step")
        js = [(r["env_steps"], r[tag]) for r in tele]
        for (st, v), (_, row) in zip(js, tb.iterrows(), strict=False):
            if int(row.step) == st:
                diffs.append(abs(float(row.value) - float(v)))
    return {
        "run": run,
        "tags": int(df.tag.nunique()),
        "points": int(len(df)),
        "compared": len(diffs),
        "max_abs_diff": float(max(diffs)) if diffs else None,
    }


# --- charts --------------------------------------------------------------------------------


COLORS = {
    "ppo": "#4C72B0",
    "ppo_track": "#55A868",
    "bc": "#C44E52",
    "bc_ppo": "#8172B2",
    "dagger": "#CCB974",
    "ppo_track_human": "#64B5CD",
    "bc_ppo_legs": "#DD8452",
    "bc_noprev": "#937860",
    "expert": "#333333",
    "ready": "#AAAAAA",
    "random": "#DDDDDD",
}


def chart_carried(c: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    names = [
        "nominal_step7",
        "nominal_retreat_only",
        "nominal_fixed",
        "heldout_step7",
        "heldout_fixed",
    ]
    lab = [
        "nominal\nstep 7",
        "nominal\nretreat fix",
        "nominal\nboth fixes",
        "held-out\nstep 7",
        "held-out\nboth fixes",
    ]
    rates = [c[n]["rate"] for n in names]
    err = [
        [c[n]["rate"] - c[n]["ci95"][0] for n in names],
        [c[n]["ci95"][1] - c[n]["rate"] for n in names],
    ]
    ax[0].bar(
        lab, rates, yerr=err, color=["#999", "#55A868", "#4C72B0", "#999", "#4C72B0"], capsize=3
    )
    for i, n in enumerate(names):
        ax[0].text(i, rates[i] + 0.03, f"{c[n]['success']}/{c[n]['n']}", ha="center", fontsize=8)
    ax[0].set_ylim(0, 1.1)
    ax[0].set_ylabel("expert full-task success, cap 0.25")
    ax[0].set_title("Carried fixes on the scripted expert")
    ph = [
        p
        for p in (
            "approach",
            "reach",
            "grasp",
            "lift",
            "transport",
            "place",
            "release",
            "retreat",
            "stop",
        )
        if p in c["ik_by_phase"]
    ]
    leg = [c["ik_by_phase"][p]["leg_over_frac"] for p in ph]
    arm = [c["ik_by_phase"][p]["arm_over_frac"] for p in ph]
    x = np.arange(len(ph))
    ax[1].bar(x - 0.2, leg, 0.4, label="leg IK > 5 mm")
    ax[1].bar(x + 0.2, arm, 0.4, label="arm IK > 1 cm")
    ax[1].set_xticks(x, ph, rotation=30)
    ax[1].set_ylabel("fraction of control steps")
    ax[1].set_title("IK residual over tolerance by phase (nominal, fixed)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_monitor(path: Path) -> None:
    """Training monitoring dashboard: rolling stage success, KL and learning rate, explained
    variance, curriculum stage, for every variant (mean over seeds)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    ax = axes.ravel()
    for v, prefix in ALL.items():
        if v in ("bc", "bc_noprev"):
            continue
        tele = [
            _jsonl(Path("runs") / f"{prefix}-s{s}" / "telemetry.jsonl") for s in seeds_of(prefix)
        ]
        tele = [t for t in tele if t]
        if not tele:
            continue
        n = min(len(t) for t in tele)
        st = np.array([[r["env_steps"] for r in t[:n]] for t in tele]).mean(0)

        def series(key, tele=tele, n=n):
            return np.array(
                [[np.nan if r.get(key) is None else r[key] for r in t[:n]] for t in tele],
                dtype=float,
            )

        kw = {"color": COLORS[v], "label": LABELS[v], "lw": 1.3}
        for i, stg in enumerate(("reach", "payload_stand", "full")):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # stages a seed never reached
                y = np.nanmean(series(f"success/{stg}"), 0)
            ax[i].plot(st, y, **kw)
            ax[i].set_title(f"rolling training success: {stg}")
        if v != "dagger":
            ax[3].plot(st, np.nanmean(series("approx_kl"), 0), **kw)
            ax[4].plot(st, np.nanmean(series("explained_var"), 0), **kw)
        ax[5].plot(st, np.nanmean(series("stage_idx"), 0), **kw)
    ax[3].axhline(0.02, color="k", ls=":", lw=1)
    ax[3].set_title("approx KL per update (target 0.02)")
    ax[4].set_title("value explained variance")
    ax[5].set_title("curriculum stage index")
    from matplotlib.ticker import FuncFormatter

    for a in ax:
        a.set_xlabel("environment steps")
        a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.suptitle("HomeCarry learning monitor (mean over seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def chart_sample_efficiency(curves: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for v, per in curves.items():
        if not per:
            continue
        grid = sorted({round(p["steps"], -4) for c in per.values() for p in c})
        ys = []
        for c in per.values():
            xs = [p["steps"] for p in c]
            yv = [p["mean_stage_success"] for p in c]
            ys.append(np.interp(grid, xs, yv) if xs else np.full(len(grid), np.nan))
        ys = np.array(ys)
        m = np.nanmean(ys, 0)
        ax.plot(grid, m, "-o", color=COLORS[v], label=f"{LABELS[v]} ({len(per)} seeds)", ms=3)
        if len(ys) > 1:
            ax.fill_between(grid, np.nanmin(ys, 0), np.nanmax(ys, 0), color=COLORS[v], alpha=0.12)
    ax.axhline(THRESHOLD, color="k", ls=":", lw=1, label=f"threshold {THRESHOLD}")
    from matplotlib.ticker import FuncFormatter

    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    ax.set_xlabel("environment steps (DAgger: steps with an expert query each)")
    ax.set_ylabel("mean dev success, 4 partial stages")
    ax.set_title("Sample efficiency on dev scenarios (band = seed range)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_final(variants: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    names = [v for v in variants if variants[v]["stages"]["reach"]["n"]]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [3, 2]})
    w = 0.8 / len(names)
    for i, v in enumerate(names):
        y = [variants[v]["stages"][s]["rate"] or 0 for s in STAGES4]
        ax[0].bar(np.arange(4) + i * w, y, w, color=COLORS[v], label=LABELS[v])
    ax[0].set_xticks(
        np.arange(4) + 0.4 - w / 2, ["reach", "pick-place", "stand w/ payload", "walk w/ payload"]
    )
    ax[0].set_ylabel("dev success (pooled over seeds)")
    ax[0].set_title("Curriculum stages on dev scenarios, cap 0.25")
    ax[0].legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    names2 = [v for v in names if variants[v]["full"]["0.25"]["n"]]
    for i, v in enumerate(names2):
        y = [variants[v]["full"][str(c)]["rate"] or 0 for c in CAPS]
        ax[1].bar(np.arange(4) + i * (0.8 / len(names2)), y, 0.8 / len(names2), color=COLORS[v])
    ax[1].set_xticks(np.arange(4) + 0.4 - 0.4 / len(names2), [f"cap {c}" for c in CAPS])
    ax[1].set_ylabel("full-task success, nominal")
    ax[1].set_title("Whole task by pelvis-assist cap")
    for a in ax:
        a.set_ylim(0, 1.05)
        a.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_rliable(rl: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    ag = rl["aggregates"]
    names = sorted(ag, key=lambda v: ag[v]["iqm"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 0.45 * len(names) + 1.2), sharey=True)
    for j, key in enumerate(("iqm", "mean")):
        for i, v in enumerate(names):
            lo, hi = ag[v][f"{key}_ci95"]
            ax[j].plot([lo, hi], [i, i], color=COLORS.get(v, "k"), lw=6, alpha=0.5)
            ax[j].plot(ag[v][key], i, "|", color="k", ms=12)
        ax[j].set_title(f"{key.upper() if key == 'iqm' else 'mean'} over seeds x tasks (95% CI)")
        ax[j].set_xlim(-0.02, 1.0)
        ax[j].grid(alpha=0.3, axis="x")
    ax[0].set_yticks(range(len(names)), [LABELS[v] for v in names], fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --- main ------------------------------------------------------------------------------------


def build() -> dict:
    from .policies.carry_data import DEV_SEED  # noqa: F401 - documents the dev seed base

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "episodes").mkdir(exist_ok=True)
    for f in Path("runs/step8").glob("carried_*.jsonl"):
        (OUT / "episodes" / f.name).write_text(f.read_text())
    import shutil

    shutil.copytree(EVAL, OUT / "eval", dirs_exist_ok=True)
    c = carried()
    variants = {b: agent_summary([b]) for b in ("expert", "ready", "random")}
    for v, prefix in ALL.items():
        variants[v] = agent_summary(variant_keys(prefix))
    import sys

    sys.path.insert(0, "scripts")
    from step8_jobs import dev_stage_seeds

    dev10 = dev_stage_seeds(10)
    curves = {}
    for v in ("ppo", "ppo_track", "bc_ppo", "dagger", "ppo_track_human", "bc_ppo_legs"):
        curves[v] = {f"s{s}": ckpt_curve(ALL[v], s, dev10) for s in seeds_of(ALL[v])}
    stt = {v: {k: steps_to_threshold(cv) for k, cv in per.items()} for v, per in curves.items()}
    training = {v: training_block(p) for v, p in ALL.items()}
    rl = rliable_block(
        {v: variant_keys(p) for v, p in MAIN.items()}
        | {v: variant_keys(p) for v, p in ABLATIONS.items()}
    )
    scores = rl.pop("_scores")
    gate = imitation_gate(stt, training)
    full_best = max((v for v in ALL), key=lambda v: variants[v]["full"]["0.25"]["rate"] or 0)
    summary = {
        "validation_tier": "S1 nominal simulation (dev stages and nominal full task); "
        "S0 for the parser; S4/S5 not tested",
        "split": {
            "train_scenarios": "7,300,000-7,300,059 (expert recorded; 56 with all three plans "
            "successful are the training pool)",
            "dev_scenarios": "7,100,000-7,100,019 (stage starts recorded from the expert; "
            "evaluation of stages and checkpoints only)",
            "nominal_scenarios": "7,000,000-7,000,049 (full task, never trained or tuned on)",
        },
        "budget": {
            "env_steps_per_run": 200_000,
            "seeds_main": 5,
            "seeds_ablation": 3,
            "threshold": THRESHOLD,
        },
        "carried": c,
        "demo_cost": demo_cost(),
        "variants": variants,
        "labels": LABELS,
        "curves": curves,
        "steps_to_threshold": stt,
        "imitation_gate": gate,
        "rliable": rl,
        "rliable_scores_shape": {k: list(v.shape) for k, v in scores.items()},
        "training": training,
        "tracking_db": tracking_db(),
        "tensorboard_crosscheck": tb_crosscheck(),
        "best_full_task_variant": full_best,
    }
    parser = OUT / "parser_failclosed.json"
    if parser.exists():
        p = json.loads(parser.read_text())
        summary["parser_failclosed"] = {
            sp: {
                n: {
                    k: p[sp][n][k]
                    for k in (
                        "n",
                        "exact_count",
                        "unsafe_executions",
                        "not_execute_gold",
                        "missed_executions",
                        "execute_gold",
                    )
                }
                for n in ("rules", "rules_fc")
            }
            | {"mcnemar": p[sp]["mcnemar_fc_vs_rules"]}
            for sp in ("dev", "test", "test2")
        }
    hm = OUT / "hand_margin.json"
    if hm.exists():
        h = json.loads(hm.read_text())
        summary["hand_margin"] = {k: h[k] for k in ("chosen", "decision_set", "test", "test_clips")}
    summary["gates"] = gates(summary)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    chart_carried(c, Path("assets/mb8_carried.png"))
    chart_monitor(Path("assets/mb8_monitor.png"))
    chart_sample_efficiency(curves, Path("assets/mb8_sample_efficiency.png"))
    chart_final({k: variants[k] for k in ("expert", "ready", *ALL)}, Path("assets/mb8_final.png"))
    chart_rliable(rl, Path("assets/mb8_rliable.png"))
    m = json.loads(Path("metrics.json").read_text())
    m["motionbridge_step8"] = {k: summary[k] for k in summary if k not in ("curves", "training")}
    Path("metrics.json").write_text(json.dumps(m, indent=1, default=float))
    return summary


def imitation_gate(stt: dict, training: dict) -> dict:
    budget = 200_000
    ppo = [v if v is not None else budget for v in stt.get("ppo", {}).values()]
    ref = float(np.median(ppo)) if ppo else budget
    out = {
        "rule": "at least 3 of 5 seeds reach the threshold by 80% of PPO-only's median "
        "steps-to-threshold (censored PPO-only seeds count at the budget)",
        "ppo_only_steps": stt.get("ppo", {}),
        "ppo_only_reference_steps": ref,
    }
    for v in ("ppo_track", "bc_ppo", "dagger"):
        hits = [s for s in stt.get(v, {}).values() if s is not None and s <= 0.8 * ref]
        out[v] = {"steps": stt.get(v, {}), "seeds_meeting": len(hits), "met": len(hits) >= 3}
    q = [r.get("expert_queries") for r in training.get("dagger", {}).values()]
    out["dagger_expert_queries"] = q
    return out


def gates(s: dict) -> dict:
    v = s["variants"]
    best = s["best_full_task_variant"]
    b = v[best]["full"]["0.25"]
    gate = s["imitation_gate"]
    met_im = [k for k in ("ppo_track", "bc_ppo", "dagger") if gate[k]["met"]]
    return {
        "full_task_nominal_learned": {
            "target": 0.7,
            "measured": b["rate"],
            "variant": best,
            "episodes": b["n"],
            "status": "met" if (b["rate"] or 0) >= 0.7 else "missed",
            "note": "best learned variant at cap 0.25, all seeds pooled; the gate asks for 70% "
            "over 50 trials per final seed",
        },
        "imitation_fewer_steps": {
            "target": "at least 20% fewer RL steps than PPO-only to the same success",
            "status": "met" if met_im else "missed",
            "variants_meeting": met_im,
            "note": "threshold: mean dev success over the four partial stages >= "
            f"{THRESHOLD}; PPO-only reached it in "
            f"{sum(x is not None for x in gate['ppo_only_steps'].values())} of "
            f"{len(gate['ppo_only_steps'])} seeds, so its reference is censored at the 200k "
            "budget; DAgger's steps are environment steps with one expert query each, not RL "
            "steps, on top of 188,520 demonstration labels",
        },
        "unassisted_full_task": {
            "target": "learner replaces the pelvis assist",
            "measured": {k: v[k]["full"]["0.0"]["rate"] for k in v if v[k]["full"]["0.0"]["n"]},
            "status": "missed",
        },
        "unseen_dynamics": {"status": "step 9"},
    }


def main() -> int:
    s = build()
    print(json.dumps(s["gates"], indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

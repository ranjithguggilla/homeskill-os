"""MotionBridge step seven: summary, gates, charts and the ``motionbridge_step7`` metrics block.

Reads the per-episode rows in runs/step7/*.jsonl (carry_bench), the demo files, and the
planner reports in reports/step7/; copies the episode rows to reports/step7/episodes/ so the
published numbers can be recomputed without rerunning the simulator.

    python -m robot_learning.report_step7
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RUNS = Path("runs/step7")
REPORT = Path("reports/step7")
ASSETS = Path("assets")
FULL_TASK_GATE = 0.70
UNSEEN_GATE = 0.50
STAND_GATE = 0.90
WALK_GATE = 0.80


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 4), round(float(c + h), 4)]


def rows(name: str) -> list[dict]:
    p = RUNS / f"{name}.jsonl"
    if not p.exists():
        p = REPORT / "episodes" / f"{name}.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def _r(x: Any, nd: int = 4) -> Any:
    if isinstance(x, float):
        return round(x, nd) if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_r(v, nd) for v in x]
    return x


def summarise(rs: list[dict]) -> dict:
    k = sum(r["success"] for r in rs)
    n = len(rs)
    errs = [r["place_error_m"] for r in rs if r["success"]]
    times = [r["completion_s"] for r in rs if r["success"]]
    return {
        "n": n,
        "success": k,
        "rate": k / n if n else 0.0,
        "ci95": wilson(k, n),
        "failures": dict(Counter(r["failure"] for r in rs if not r["success"])),
        "place_error_median_m": float(np.median(errs)) if errs else None,
        "place_error_p95_m": float(np.percentile(errs, 95)) if errs else None,
        "completion_median_s": float(np.median(times)) if times else None,
        "assist_mean_frac": float(np.mean([r["assist_mean_frac"] for r in rs])) if rs else None,
        "assist_peak_frac_max": float(np.max([r["assist_peak_frac"] for r in rs])) if rs else None,
        "foot_slip_mean_m": float(np.mean([r["foot_slip_m"] for r in rs])) if rs else None,
        "ik_fail_frac_mean": float(np.mean([r["ik_fail_frac"] for r in rs])) if rs else None,
        "ctrl_clipped_frac_mean": float(np.mean([r["ctrl_clipped_frac"] for r in rs]))
        if rs
        else None,
        "arm_box_contact_episodes": int(sum(r["arm_box_contact_steps"] > 0 for r in rs)),
        "wall_seconds_mean": float(np.mean([r["wall_seconds"] for r in rs])) if rs else None,
    }


def by_cap(rs: list[dict]) -> dict:
    out = {}
    for c in sorted({r["assist_cap"] for r in rs}, reverse=True):
        out[str(c)] = summarise([r for r in rs if r["assist_cap"] == c])
    return out


def paired(rs_a: list[dict], rs_b: list[dict], n_boot: int = 2000) -> dict:
    a = {r["seed"]: float(r["success"]) for r in rs_a}
    b = {r["seed"]: float(r["success"]) for r in rs_b}
    seeds = sorted(set(a) & set(b))
    diff = np.array([a[s] - b[s] for s in seeds])
    rng = np.random.default_rng(0)
    boots = diff[rng.integers(0, len(diff), (n_boot, len(diff)))].mean(1)
    return {
        "n": len(seeds),
        "diff": float(diff.mean()),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
    }


def gates_block(g: list[dict]) -> dict:
    out = {}
    for kind, cap in (("stand", 0.0), ("walk", 0.0), ("walk", 0.25)):
        sel = [r for r in g if r["kind"] == kind and r["assist_cap"] == cap]
        if not sel:
            continue
        groups = sorted({r["group"] for r in sel})
        per = {
            str(gr): float(np.mean([r["passed"] for r in sel if r["group"] == gr])) for gr in groups
        }
        threshold = STAND_GATE if kind == "stand" else WALK_GATE
        entry = {
            "episodes": len(sel),
            "passed": int(sum(r["passed"] for r in sel)),
            "rate": float(np.mean([r["passed"] for r in sel])),
            "per_group": per,
            "groups_passing": int(sum(v >= threshold for v in per.values())),
            "groups": len(groups),
            "upright_mean_s": float(np.mean([r["upright_s"] for r in sel])),
            "assist_mean_frac": float(np.mean([r["assist_mean_frac"] for r in sel])),
        }
        if kind == "walk":
            rms = [
                r["rms_speed_error_mps"] for r in sel if r.get("rms_speed_error_mps") is not None
            ]
            entry["rms_speed_error_median_mps"] = float(np.median(rms)) if rms else None
            entry["commanded_mps"] = sel[0].get("commanded_mps")
        out[f"{kind}_cap{cap}"] = entry
    return out


def chart_assist(nom: dict, held: dict, chosen: float) -> None:
    caps = sorted((float(c) for c in nom), reverse=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.0))
    xs = np.arange(len(caps))
    rate = [nom[str(c)]["rate"] for c in caps]
    lo = [nom[str(c)]["rate"] - nom[str(c)]["ci95"][0] for c in caps]
    hi = [nom[str(c)]["ci95"][1] - nom[str(c)]["rate"] for c in caps]
    a1.errorbar(xs, rate, yerr=[lo, hi], marker="o", color="#2563eb", capsize=3, label="nominal")
    hx = [caps.index(float(c)) for c in held]
    if hx:
        hv = [held[c] for c in held]
        a1.errorbar(
            np.array(hx) + 0.08,
            [v["rate"] for v in hv],
            yerr=[[v["rate"] - v["ci95"][0] for v in hv], [v["ci95"][1] - v["rate"] for v in hv]],
            marker="s",
            color="#dc2626",
            capsize=3,
            linestyle="none",
            label="held-out band",
        )
    a1.axhline(FULL_TASK_GATE, color="#888", linestyle="--", linewidth=1)
    a1.axvline(caps.index(chosen), color="#16a34a", linestyle=":", linewidth=1)
    a1.set_xticks(xs, [f"{c:g}" for c in caps])
    a1.set_xlabel("pelvis assist cap (fraction of body weight); dotted: chosen on dev")
    a1.set_ylabel("full-task success (95% CI)")
    a1.set_ylim(-0.03, 1.05)
    a1.set_title("Scripted expert: success against outside help")
    a1.legend(frameon=False, fontsize=8, loc="center right")
    kinds = [
        "fall",
        "drop",
        "tilted",
        "placement_error",
        "prohibited_contact",
        "not_placed",
        "other",
    ]
    colors = ["#7f1d1d", "#dc2626", "#f59e0b", "#a16207", "#7c3aed", "#0891b2", "#9ca3af"]
    bottom = np.zeros(len(caps))
    for kind, col in zip(kinds, colors, strict=True):
        vals = []
        for c in caps:
            f = nom[str(c)]["failures"]
            v = (
                f.get(kind, 0)
                if kind != "other"
                else sum(x for k, x in f.items() if k not in kinds)
            )
            vals.append(v / nom[str(c)]["n"])
        a2.bar(range(len(caps)), vals, bottom=bottom, color=col, label=kind)
        bottom += np.array(vals)
    a2.set_xticks(range(len(caps)), [f"{c:g}" for c in caps])
    a2.set_xlabel("assist cap")
    a2.set_ylabel("share of episodes")
    a2.set_title("How the failures end (nominal)")
    a2.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(ASSETS / "mb7_assist.png", dpi=130)
    plt.close(fig)


def chart_ablations(abl: dict, base: dict) -> None:
    names = ["expert", *abl]
    rates = [base["rate"], *[abl[k]["rate"] for k in abl]]
    cis = [base["ci95"], *[abl[k]["ci95"] for k in abl]]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    colors = [
        "#2563eb" if n == "expert" else "#9ca3af" if n == "weld_debug" else "#f59e0b" for n in names
    ]
    ax.barh(range(len(names)), rates, color=colors)
    for i, (r, ci) in enumerate(zip(rates, cis, strict=True)):
        ax.plot(ci, [i, i], color="black", linewidth=1)
        ax.text(min(r + 0.02, 0.9), i, f"{r:.0%}", va="center", fontsize=8)
    ax.set_yticks(range(len(names)), [n.replace("_", " ") for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("full-task success, 50 nominal scenarios at the evaluation cap")
    ax.set_title("Ablations of the dev fixes (weld is the labelled debugging baseline)")
    fig.tight_layout()
    fig.savefig(ASSETS / "mb7_ablations.png", dpi=130)
    plt.close(fig)


def chart_planner(test: dict, e2e: dict | None) -> None:
    order = [p for p in ("rules", "json", "choice_raw", "choice", "hybrid") if p in test["parsers"]]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    m = test["parsers"]
    ex = [m[p]["exact_match"] for p in order]
    ci = [m[p]["exact_match_ci95"] for p in order]
    axes[0].bar(order, ex, color="#2563eb")
    for i, c in enumerate(ci):
        axes[0].plot([i, i], c, color="black", linewidth=1)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title(f"Exact match, {test['n']} test requests")
    axes[1].bar(order, [m[p]["unsafe_executions"] for p in order], color="#dc2626")
    axes[1].set_title(f"Unsafe executions (of {m[order[0]]['not_execute_gold']})")
    if e2e:
        names = [*order, "gold"]
        vals = [e2e["parsers"][p]["completion_rate"] for p in names if p in e2e["parsers"]]
        axes[2].bar([p for p in names if p in e2e["parsers"]], vals, color="#16a34a")
        axes[2].set_ylim(0, 1.05)
        axes[2].set_title("Completed in simulation (execute requests)")
    for a in axes:
        a.tick_params(axis="x", rotation=30, labelsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "mb7_planner.png", dpi=130)
    plt.close(fig)


def run_all() -> dict[str, Any]:
    from .data_engine.demos import manifest
    from .motion.carry_bench import choose_cap

    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "episodes").mkdir(exist_ok=True)
    for name in ("dev_sweep", "nominal_sweep", "heldout", "ablations", "gates", "demos"):
        src = RUNS / f"{name}.jsonl"
        if src.exists():
            shutil.copy(src, REPORT / "episodes" / f"{name}.jsonl")
    dev, nom, held = rows("dev_sweep"), rows("nominal_sweep"), rows("heldout")
    abl, gates, demos = rows("ablations"), rows("gates"), rows("demos")
    chosen = choose_cap(dev)
    nom_caps = by_cap(nom)
    base_rows = [r for r in nom if r["assist_cap"] == chosen]
    base = summarise(base_rows)
    abl_sum, abl_pair = {}, {}
    for v in sorted({r["variant"] for r in abl}):
        sel = [r for r in abl if r["variant"] == v]
        abl_sum[v] = summarise(sel)
        abl_pair[v] = paired(sel, base_rows)
    demo_paths = sorted((RUNS / "demos").glob("demo_*.h5"))
    man = manifest(demo_paths) if demo_paths else None
    if man:
        (REPORT / "demo_manifest.json").write_text(json.dumps(man, indent=1))
    planner = {}
    for split in ("dev", "test"):
        p = REPORT / f"planner_{split}.json"
        if p.exists():
            planner[split] = json.loads(p.read_text())
    e2e_p = REPORT / "planner_e2e_test.json"
    e2e = json.loads(e2e_p.read_text()) if e2e_p.exists() else None
    held_caps = by_cap(held)
    g = gates_block(gates)
    unassisted = nom_caps.get("0.0", {})
    gate_rows = {
        "full_task_nominal_unassisted": {
            "target": FULL_TASK_GATE,
            "measured": unassisted.get("rate"),
            "status": "missed" if (unassisted.get("rate") or 0) < FULL_TASK_GATE else "met",
            "note": "scripted expert, no assist; the gate is for the learned policy (steps 8-9)",
        },
        "full_task_nominal_assisted": {
            "target": FULL_TASK_GATE,
            "measured": base["rate"],
            "assist_cap": chosen,
            "status": "reference only (assisted)",
        },
        "unseen_dynamics_assisted": {
            "target": UNSEEN_GATE,
            "measured": held_caps.get(str(chosen), {}).get("rate"),
            "assist_cap": chosen,
            "status": "reference only (assisted)",
        },
    }
    for key, entry in g.items():
        thr = STAND_GATE if key.startswith("stand") else WALK_GATE
        gate_rows[f"homestride_{key}"] = {
            "target": thr,
            "measured": entry["rate"],
            "groups_passing": f"{entry['groups_passing']}/{entry['groups']}",
            "status": "reference only (assisted)"
            if key.endswith("0.25")
            else ("met" if entry["rate"] >= thr else "missed"),
        }
    block = _r(
        {
            "dev_sweep": by_cap(dev),
            "chosen_cap": chosen,
            "nominal": nom_caps,
            "heldout": held_caps,
            "ablations": abl_sum,
            "ablation_vs_expert": abl_pair,
            "locomotion_gates": g,
            "demos": {k: v for k, v in (man or {}).items() if k != "rows"}
            | {
                "recorded": len(demos),
                "success": int(sum(r["success"] for r in demos)),
            },
            "planner": {
                s: {
                    "n": planner[s]["n"],
                    "parsers": planner[s]["parsers"],
                    "mcnemar_vs_rules": planner[s].get("mcnemar_vs_rules"),
                }
                for s in planner
            },
            "planner_e2e": e2e,
            "gates": gate_rows,
        }
    )
    (REPORT / "summary.json").write_text(json.dumps(block, indent=1))
    ASSETS.mkdir(exist_ok=True)
    if nom_caps:
        chart_assist(nom_caps, held_caps, chosen)
    if abl_sum:
        chart_ablations(abl_sum, base)
    if "test" in planner:
        chart_planner(planner["test"], e2e)
    metrics_path = Path("metrics.json")
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics["motionbridge_step7"] = block
    metrics_path.write_text(json.dumps(metrics, indent=1))
    return block


def main(argv: list[str] | None = None) -> int:
    b = run_all()
    print(json.dumps(b["gates"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

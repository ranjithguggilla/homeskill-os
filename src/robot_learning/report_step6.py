"""MotionBridge step six: charts, gates and the ``motionbridge_step6`` block of metrics.json.

Reads reports/step6/*.json (ingest, resample, clean_bench_{dev,test}, tune, retarget_*,
augment, synthetic); computes nothing new apart from the gate verdicts.

    python -m robot_learning.report_step6
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPORT = Path("reports/step6")
ASSETS = Path("assets")
ARMS = ("scripted", "scripted_plus", "team_no_memory", "team")
ARM_LABEL = {
    "scripted": "scripted pipeline",
    "scripted_plus": "scripted, same repairs",
    "team_no_memory": "agent team, no memory",
    "team": "agent team",
}
WRIST_GATE_M = 0.05


def _round(x: Any, nd: int = 4) -> Any:
    if isinstance(x, float):
        if not np.isfinite(x):
            return None
        return float(f"{x:.{nd}g}") if abs(x) < 1e-3 and x != 0 else round(x, nd)
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v, nd) for v in x]
    return x


def _load(name: str) -> dict:
    return json.loads((REPORT / name).read_text())


def chart_cleaning(test: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    colours = {
        "good_accept": "#2e8540",
        "correct_reject": "#8cc084",
        "wrong_reject": "#e0a01f",
        "bad_accept": "#c0392b",
    }
    left = np.zeros(len(ARMS))
    for o, c in colours.items():
        vals = np.array([test["arms"][a]["outcomes"][o] for a in ARMS])
        ax.barh([ARM_LABEL[a] for a in ARMS], vals, left=left, color=c, label=o.replace("_", " "))
        left += vals
    ax.set_xlabel(f"{test['variants']} corrupted test variants (held-out performers)")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False)
    ax.set_title("final outcome per variant")
    ax.invert_yaxis()
    ax = axes[1]
    kinds = list(test["arms"]["team"]["per_kind"])
    x = np.arange(len(kinds))
    for i, a in enumerate(("scripted", "scripted_plus", "team")):
        pk = test["arms"][a]["per_kind"]
        ax.bar(
            x + (i - 1) * 0.27,
            [pk[k]["correct"] / pk[k]["n"] for k in kinds],
            0.27,
            label=ARM_LABEL[a],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([k.replace("_", " ") for k in kinds], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("variants ending correct")
    ax.set_ylim(0, 1.18)
    ax.legend(fontsize=8, loc="upper left", ncol=3, frameon=False)
    ax.set_title("by planted corruption (a variant can carry up to three)")
    fig.tight_layout()
    fig.savefig(ASSETS / "mb6_cleaning.png", dpi=130)
    plt.close(fig)


def chart_retarget(rt: dict) -> None:
    s = rt["summary"]
    methods = [
        m for m in ("naive", "ik", "ik_no_stance_lock", "ik_no_collision", "ik_smoothed") if m in s
    ]
    labels = {
        "naive": "naive mapping",
        "ik": "constrained IK",
        "ik_no_stance_lock": "IK, no stance lock",
        "ik_no_collision": "IK, no self-collision",
        "ik_smoothed": "IK + 6 Hz smoothing",
    }
    panels = [
        (
            "wrist error (cm), median and p95",
            [100 * s[m]["wrist_median_m"] for m in methods],
            [100 * s[m]["wrist_p95_m"] for m in methods],
        ),
        (
            "planted-foot drift (cm), median and p95",
            [100 * s[m]["foot_drift_median_m"] for m in methods],
            [100 * s[m]["foot_drift_p95_m"] for m in methods],
        ),
        (
            "clips rejected / frames rejected (%)",
            [100 * s[m]["rejection_rate"] for m in methods],
            [100 * s[m]["rejected_frame_fraction"] for m in methods],
        ),
        (
            "dynamically feasible frames (%)",
            [100 * s[m]["feasible_fraction"] for m in methods],
            None,
        ),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    x = np.arange(len(methods))
    for ax, (title, a, b) in zip(axes, panels, strict=True):
        if b is None:
            ax.bar(x, a, color="#1f5fa8")
        else:
            ax.bar(x - 0.2, a, 0.4, color="#1f5fa8")
            ax.bar(x + 0.2, b, 0.4, color="#9ab8de")
        ax.set_xticks(x)
        ax.set_xticklabels([labels[m] for m in methods], rotation=35, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9)
    axes[0].axhline(100 * WRIST_GATE_M, color="#c0392b", ls="--", lw=1)
    axes[1].axhline(100 * s["human_source"]["foot_drift_median_m"], color="#777", ls=":", lw=1)
    axes[1].text(
        0.02,
        0.95,
        "dotted: the scaled human source",
        transform=axes[1].transAxes,
        fontsize=7,
        va="top",
    )
    fig.suptitle(
        f"retargeting {s['ik']['clips']} held-out CMU clips onto the G1 (30 Hz)", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(ASSETS / "mb6_retarget.png", dpi=130)
    plt.close(fig)


def chart_resample(rs: dict) -> None:
    h = rs["cmu_holdout"]
    keys = list(h)
    labels = {
        "slerp+linear": "slerp + linear",
        "slerp+cubic": "slerp + cubic",
        "nlerp_naive+linear": "component lerp\n(no sign fix)",
        "euler+linear": "Euler lerp",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(keys))
    axes[0].bar(x - 0.2, [h[k]["mpjpe_mm"] for k in keys], 0.4, label="mean")
    axes[0].bar(x + 0.2, [h[k]["p99_mm"] for k in keys], 0.4, label="p99")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("keypoint error (mm)")
    axes[0].set_title(
        "CMU: keep 1 frame in 4, rebuild 120 Hz, score the dropped frames", fontsize=9
    )
    axes[0].legend(fontsize=8)
    syn = rs["synthetic"]["50hz"]
    axes[1].bar(x, [syn[k]["max_rot_err_deg"] for k in keys], color="#1f5fa8")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("worst joint rotation error (deg)")
    axes[1].set_title("scripted clips, 120 -> 50 Hz against the closed form", fontsize=9)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([labels.get(k, k) for k in keys], fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "mb6_resample.png", dpi=130)
    plt.close(fig)


def gates(rt: dict) -> dict:
    s = rt["summary"]
    ik, naive = s["ik"], s["naive"]
    paired = rt["paired"]["drift_ik_minus_naive_m"]
    return {
        "wrist_error": {
            "rule": "median wrist position error <= 5 cm on retargetable held-out clips, "
            "with p95 and rejection rate",
            "median_m": ik["wrist_median_m"],
            "p95_m": ik["wrist_p95_m"],
            "retargetable_clips": f"{ik['retargetable']}/{ik['clips']}",
            "clip_rejection_rate": ik["rejection_rate"],
            "frame_rejection_rate": ik["rejected_frame_fraction"],
            "status": "met" if ik["wrist_median_m"] <= WRIST_GATE_M else "missed",
            "naive_median_m": naive["wrist_median_m"],
        },
        "foot_drift": {
            "rule": "less planted-foot drift than naive joint mapping",
            "ik_median_m": ik["foot_drift_median_m"],
            "naive_median_m": naive["foot_drift_median_m"],
            "paired_clip_mean_diff_m": paired["mean"],
            "paired_ci95_m": paired["ci95"],
            "ik_lower_in_clips": f"{paired['ik_lower_in_clips']}/{paired['clips']}",
            "status": "met" if paired["ci95"][1] < 0 else "missed",
        },
        "not_yet_run": [
            "nominal full-task success >= 70% (steps 7-9)",
            "imitation >= 20% fewer RL steps than PPO-only (step 8)",
            ">= 50% success under unseen mass, friction and pose (step 9)",
            "runtime p99 under budget with stop transitions verified (step 10)",
        ],
    }


def run_all() -> dict[str, Any]:
    ASSETS.mkdir(exist_ok=True)
    ingest = _load("ingest.json")
    rs = _load("resample.json")
    dev = _load("clean_bench_dev.json")
    test = _load("clean_bench_test.json")
    rt = _load("retarget_test.json")
    first = (
        _load("retarget_test_first_run.json")
        if (REPORT / "retarget_test_first_run.json").exists()
        else None
    )
    tune = _load("tune.json")
    aug = _load("augment.json")
    syn = _load("synthetic.json")
    others = {
        s: _load(f"retarget_{s}.json")["summary"]
        for s in ("train", "dev")
        if (REPORT / f"retarget_{s}.json").exists()
    }
    chart_cleaning(test)
    chart_retarget(rt)
    chart_resample(rs)

    def arms(b):
        return {
            a: {k: v for k, v in b["arms"][a].items() if k not in ("detection",)}
            | {"detection": b["arms"][a]["detection"]}
            for a in b["arms"]
        }

    block = {
        "validation_tier": "S0 (scripted clips, planted corruptions) and S1 (recorded human "
        "motion, kinematic and inverse-dynamics checks in MuJoCo); S4/S5 not tested",
        "data": {
            "source": "CMU Graphics Lab Motion Capture Database, BVH conversion, 41 clips "
            "from 9 performers",
            "clips": ingest["clips"],
            "accepted": ingest["accepted"],
            "by_split": ingest["by_split"],
            "sign_flip_clips": ingest["sign_flip_clips"],
            "raw_checks_failed_clips": ingest["raw_findings_failed"],
        },
        "resampling": rs,
        "cleaning": {
            "dev": {
                "variants": dev["variants"],
                "expected": dev["expected"],
                "arms": arms(dev),
                "paired": dev.get("paired"),
            },
            "test": {
                "variants": test["variants"],
                "expected": test["expected"],
                "arms": arms(test),
                "paired": test.get("paired"),
            },
        },
        "tuning": {"rule": tune["rule"], "chosen": tune["chosen"], "summary": tune["summary"]},
        "retarget": {
            "test": rt["summary"],
            "paired": rt["paired"],
            **{s: v for s, v in others.items()},
        },
        "retarget_first_test_run": first["summary"] if first else None,
        "augment": aug,
        "synthetic": syn,
        "gates": gates(rt),
    }
    block = _round(block)
    (REPORT / "summary.json").write_text(json.dumps(block, indent=1))
    metrics = json.loads(Path("metrics.json").read_text())
    metrics["motionbridge_step6"] = block
    Path("metrics.json").write_text(json.dumps(metrics, indent=1))
    return block


def main(argv: list[str] | None = None) -> int:
    b = run_all()
    g = b["gates"]
    print(
        "wrist gate",
        g["wrist_error"]["status"],
        g["wrist_error"]["median_m"],
        "| drift gate",
        g["foot_drift"]["status"],
    )
    t = b["cleaning"]["test"]["arms"]
    print({a: f"{t[a]['correct']}/{t[a]['n']}" for a in t})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

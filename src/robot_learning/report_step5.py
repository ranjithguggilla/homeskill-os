"""MotionBridge step five: charts, the ``motionbridge_step5`` block of metrics.json and a corpus
manifest. Reads reports/step5/kinematics.json and retrieval_{dev,test}.json; computes nothing new.

    python -m robot_learning.report_step5
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPORT = Path("reports/step5")
ASSETS = Path("assets")
METHODS = ("grep", "bm25", "bm25_ident", "dense", "hybrid", "assistant")
LABELS = {
    "grep": "grep (word count)",
    "bm25": "BM25 (keyword baseline)",
    "bm25_ident": "BM25, identifier tokens",
    "dense": "potion dense",
    "hybrid": "hybrid RRF",
    "assistant": "assistant (hybrid + lexicon)",
}


def _round(x: Any, nd: int = 4) -> Any:
    if isinstance(x, float):
        return float(f"{x:.{nd}g}") if abs(x) < 1e-3 and x != 0 else round(x, nd)
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v, nd) for v in x]
    return x


def chart_round_trips(k: dict) -> None:
    rt = k["round_trips"]
    suites = [
        ("arm", "left arm\n6D"),
        ("leg", "left leg\n6D"),
        ("whole_body", "whole body\nfixed pelvis"),
        ("floating", "whole body\nfloating base"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    x = np.arange(len(suites))
    for off, r, color, lab in (
        (-0.2, 0, "#a0aec0", "one start (stand pose)"),
        (0.2, 20, "#2b6cb0", "with up to 20 chain-local restarts"),
    ):
        rates = [rt[f"{s}_r{r}"]["rate"] for s, _ in suites]
        lo = [rt[f"{s}_r{r}"]["rate"] - rt[f"{s}_r{r}"]["rate_ci95"][0] for s, _ in suites]
        hi = [rt[f"{s}_r{r}"]["rate_ci95"][1] - rt[f"{s}_r{r}"]["rate"] for s, _ in suites]
        ax.bar(x + off, rates, 0.38, yerr=[lo, hi], color=color, label=lab, capsize=3)
        for xi, rv in zip(x + off, rates, strict=True):
            ax.text(xi, rv + 0.03, f"{rv:.0%}", ha="center", fontsize=8)
    ax.set_xticks(x, [lab for _, lab in suites], fontsize=8)
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("round trips converged (1e-4 m, 1e-3 rad)")
    ax.set_title("Cold-start FK -> IK round trips, random in-limit poses", fontsize=9)
    ax.legend(fontsize=7, loc="upper center", ncol=2)
    ax = axes[1]
    tr = k["tracking"]
    keys = [
        ("fixed_base_warm_only", "fixed, warm start only"),
        ("fixed_base", "fixed, + 4 restarts on a miss"),
        ("floating_base_warm_only", "floating, warm start only"),
        ("floating_base", "floating, + 4 restarts on a miss"),
    ]
    vals = [tr[kk]["rate"] for kk, _ in keys]
    ax.barh(range(len(keys)), vals, color=["#a0aec0", "#2b6cb0", "#a0aec0", "#2b6cb0"])
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.1%}", va="center", fontsize=8)
    ax.set_yticks(range(len(keys)), [lab for _, lab in keys], fontsize=8)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("frames converged (10 smooth 2 s motions x 60 frames)")
    ax.set_title("Frame-by-frame tracking from the stand pose", fontsize=9)
    fig.suptitle("G1 inverse kinematics (S0, kinematics only)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ASSETS / "mb5_ik_round_trips.png", dpi=130)
    plt.close(fig)


def chart_singular(k: dict) -> None:
    s = k["singular"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axes[0]
    ax.plot(
        [r["elbow_rad"] for r in s["elbow_sweep"]],
        [r["sigma_min"] for r in s["elbow_sweep"]],
        color="#2b6cb0",
        label="arm, 3 x 7 position Jacobian",
    )
    ax.plot(
        [r["wrist_pitch_rad"] for r in s["wrist_sweep"]],
        [r["sigma_min"] for r in s["wrist_sweep"]],
        color="#d53f8c",
        label="wrist only, 3 x 3 rotation Jacobian",
    )
    ax.axvline(s["straight_elbow_rad"], color="#2b6cb0", ls=":", lw=1)
    ax.axvline(np.pi / 2, color="#d53f8c", ls=":", lw=1)
    ax.set_xlabel("elbow angle / wrist pitch (rad)")
    ax.set_ylabel("smallest singular value")
    ax.set_title("Approaching the two singular postures", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[1]
    colors = {"none": "#e53e3e", "fixed": "#a0aec0", "adaptive": "#2b6cb0"}
    for mode in ("none", "fixed", "adaptive"):
        rows = [r for r in s["wrist_cases"] if r["damping"] == mode]
        ax.loglog(
            [r["distance_to_singular_rad"] for r in rows],
            [r["max_raw_step"] for r in rows],
            "o-",
            color=colors[mode],
            label={
                "none": "pseudo-inverse",
                "fixed": "fixed damping",
                "adaptive": "adaptive damping",
            }[mode],
        )
    ax.set_xlabel("start distance from wrist singularity (rad)")
    ax.set_ylabel("largest requested step (rad)")
    ax.set_title("Step size asked for next to the wrist singularity", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[2]
    for mode in ("none", "fixed", "adaptive"):
        rows = [r for r in s["ray_cases"] if r["damping"] == mode]
        ax.plot(
            [r["reach_fraction"] for r in rows],
            [1000 * r["residual_m"] for r in rows],
            "o-",
            color=colors[mode],
            label=mode,
            alpha=0.8,
        )
    rows = [r for r in s["ray_cases"] if r["damping"] == "adaptive"]
    ax.plot(
        [r["reach_fraction"] for r in rows],
        [1000 * r["distance_beyond_reach_m"] for r in rows],
        "k--",
        lw=1,
        label="distance past full reach (lower bound)",
    )
    ax.set_xlabel("target distance / straight-arm length")
    ax.set_ylabel("final hand error (mm)")
    ax.set_title("Targets along the straight arm", fontsize=9)
    ax.legend(fontsize=7)
    fig.suptitle("Singular and unreachable targets, left arm (S0)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ASSETS / "mb5_singular.png", dpi=130)
    plt.close(fig)


def chart_retrieval(test: dict) -> None:
    summ = test["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    x = np.arange(len(METHODS))
    w = 0.26
    for i, (key, lab, color) in enumerate(
        (
            ("hit@5", "hit rate @5", "#90cdf4"),
            ("mrr@10", "MRR @10", "#2b6cb0"),
            ("answer_accuracy", "answer correct", "#38a169"),
        )
    ):
        vals = [summ[m]["all"][key] for m in METHODS]
        ax.bar(x + (i - 1) * w, vals, w, label=lab, color=color)
    ax.set_xticks(x, [LABELS[m] for m in METHODS], rotation=20, ha="right", fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_title(f"Test split, {test['questions']} questions, {test['chunks']} chunks", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[1]
    for key, color, lab in (
        ("phrasing=literal", "#a0aec0", "literal (names the identifier)"),
        ("phrasing=paraphrase", "#d53f8c", "paraphrased (everyday words)"),
    ):
        ax.plot(x, [summ[m][key]["mrr@10"] for m in METHODS], "o-", color=color, label=lab)
    ax.set_xticks(x, [LABELS[m] for m in METHODS], rotation=20, ha="right", fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("MRR @10")
    ax.set_title("Where the keyword baseline breaks", fontsize=9)
    ax.legend(fontsize=7)
    fig.suptitle("Retrieval over the G1 asset, MuJoCo docs and project notes", fontsize=10)
    fig.tight_layout()
    fig.savefig(ASSETS / "mb5_retrieval.png", dpi=130)
    plt.close(fig)


def corpus_manifest() -> dict:
    """Per-source chunk counts and one hash per chunk (id and text), in corpus order.

    The chunk text (MuJoCo docs) is not committed; rebuilding the corpus and hashing it the same
    way shows whether a local copy matches the one the numbers were measured on.
    """
    import hashlib

    hashes = []
    counts: dict[str, int] = {}
    with open(REPORT / "corpus.jsonl", encoding="utf-8") as fh:
        for line in fh:
            c = json.loads(line)
            counts[c["source"]] = counts.get(c["source"], 0) + 1
            key = (c["chunk_id"] + "\n" + c["text"]).encode()
            hashes.append(hashlib.sha256(key).hexdigest()[:16])
    (REPORT / "corpus_manifest.json").write_text(
        json.dumps({"by_source": counts, "chunk_hashes": hashes}, indent=0)
    )
    return counts


def run_all() -> dict[str, Any]:
    k = json.loads((REPORT / "kinematics.json").read_text())
    test = json.loads((REPORT / "retrieval_test.json").read_text())
    dev = json.loads((REPORT / "retrieval_dev.json").read_text())
    sheet = json.loads((REPORT / "g1_model_sheet.json").read_text())
    hands = json.loads((REPORT / "g1_hands_model_sheet.json").read_text())
    ASSETS.mkdir(exist_ok=True)
    chart_round_trips(k)
    chart_singular(k)
    chart_retrieval(test)
    counts = corpus_manifest()
    rt = {
        key: {
            f: v[f]
            for f in (
                "cases",
                "converged",
                "rate",
                "rate_ci95",
                "status_counts",
                "pos_err_converged_m",
                "rot_err_converged_rad",
                "attempts",
                "seconds",
                "max_limit_violation_rad",
            )
        }
        for key, v in k["round_trips"].items()
    }
    block = {
        "validation_tier": "S0",
        "asset": {
            "source": sheet["source"],
            "nq": sheet["nq"],
            "nv": sheet["nv"],
            "nu": sheet["nu"],
            "mass_kg": sheet["total_mass_kg"],
            "hands_mass_kg": hands["total_mass_kg"],
            "hands_nu": hands["nu"],
            "timestep_s": sheet["timestep_s"],
            "integrator": sheet["integrator"],
            "hands_keyframe_outside_range": hands["stand_keyframe"]["outside_joint_range_rad"],
        },
        "fk": {v: k["variants"][v]["fk"] for v in k["variants"]},
        "link_transforms": {v: k["variants"][v]["link_transforms"] for v in k["variants"]},
        "jacobian": {v: k["variants"][v]["jacobian"] for v in k["variants"]},
        "round_trips": rt,
        "tracking": k["tracking"],
        "singular": {
            "straight_elbow_rad": k["singular"]["straight_elbow_rad"],
            "straight_arm_length_m": k["singular"]["straight_arm_length_m"],
            "elbow_sigma_min_end": k["singular"]["elbow_sweep"][-1]["sigma_min"],
            "wrist_sigma_min_at_90deg": k["singular"]["wrist_sweep"][-1]["sigma_min"],
            "wrist_cases": k["singular"]["wrist_cases"],
            "ray_cases": k["singular"]["ray_cases"],
        },
        "unreachable": k["unreachable"],
        "retrieval": {
            split: {
                "questions": r["questions"],
                "chunks": r["chunks"],
                "embedder": r["embedder"],
                "corpus_sha256": r["corpus_sha256"],
                "questions_sha256": r["questions_sha256"],
                "summary": r["summary"],
            }
            for split, r in (("dev", dev), ("test", test))
        },
        "corpus_by_source": counts,
    }
    block = _round(block)
    (REPORT / "summary.json").write_text(json.dumps(block, indent=1))
    metrics = json.loads(Path("metrics.json").read_text())
    metrics["motionbridge_step5"] = block
    Path("metrics.json").write_text(json.dumps(metrics, indent=1))
    return block


def main(argv: list[str] | None = None) -> int:
    b = run_all()
    t = b["retrieval"]["test"]["summary"]
    print("assistant test mrr", t["assistant"]["all"]["mrr@10"], "bm25", t["bm25"]["all"]["mrr@10"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

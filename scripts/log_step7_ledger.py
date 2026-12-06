"""Append the MotionBridge step-seven rows to experiments/ledger.csv (idempotent)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from robot_learning.common.ledger import append_ledger, ledger_date, read_ledger
from robot_learning.common.provenance import code_commit, hardware_summary
from robot_learning.motion.asset import PINNED_SHA256
from robot_learning.planner.lm import MODEL_SHA256

LEDGER = Path("experiments/ledger.csv")
S = json.loads(Path("reports/step7/summary.json").read_text())
REQ = Path("src/robot_learning/planner/data")
REQ_HASH = hashlib.sha256(
    (REQ / "requests_dev.jsonl").read_bytes() + (REQ / "requests_test.jsonl").read_bytes()
).hexdigest()[:16]
SCENE_HASH = "g1_hands " + PINNED_SHA256["g1_with_hands.xml"][:16]
CAP = S["chosen_cap"]
PAIR = S["ablation_vs_expert"]


def rate(b: dict) -> str:
    return f"{b['success']}/{b['n']} ({b['rate']:.0%}, CI {b['ci95'][0]:.2f}-{b['ci95'][1]:.2f})"


def caps_note(block: dict) -> str:
    return "; ".join(f"cap {c}: {rate(v)}" for c, v in block.items())


ROWS = [
    {
        "experiment_id": "mb7-expert-dev-sweep",
        "hypothesis": "the scripted expert needs some pelvis assist; pick the smallest cap with "
        "at least 90% dev success",
        "baseline_id": "",
        "seed": "7100000-7100009",
        "data_hash": SCENE_HASH,
        "validation_tier": "S1",
        "metrics_path": "reports/step7/episodes/dev_sweep.jsonl",
        "outcome": f"chosen cap {CAP}",
        "notes": caps_note(S["dev_sweep"]),
    },
    {
        "experiment_id": "mb7-expert-nominal",
        "hypothesis": "assist sweep on 50 nominal scenarios with sensing noise",
        "baseline_id": "cap 0.0 (unassisted)",
        "seed": "7000000-7000049",
        "data_hash": SCENE_HASH,
        "validation_tier": "S1",
        "metrics_path": "reports/step7/summary.json",
        "outcome": "full-task gate (unassisted) "
        + S["gates"]["full_task_nominal_unassisted"]["status"],
        "notes": caps_note(S["nominal"]),
    },
    {
        "experiment_id": "mb7-expert-heldout",
        "hypothesis": "held-out band (heavier, more slippery, wider pose spread)",
        "baseline_id": "mb7-expert-nominal",
        "seed": "7200000-7200049",
        "data_hash": SCENE_HASH,
        "validation_tier": "S2",
        "metrics_path": "reports/step7/summary.json",
        "outcome": "reference (assisted)",
        "notes": caps_note(S["heldout"]),
    },
    *[
        {
            "experiment_id": f"mb7-ablation-{v}",
            "hypothesis": f"{v.replace('_', ' ')} at the evaluation cap, paired with the expert",
            "baseline_id": "mb7-expert-nominal",
            "seed": "7000000-7000049",
            "data_hash": SCENE_HASH,
            "validation_tier": "S1",
            "metrics_path": "reports/step7/episodes/ablations.jsonl",
            "outcome": "debugging baseline" if v == "weld_debug" else "evaluated",
            "notes": f"{rate(b)}; paired diff vs expert {PAIR[v]['diff']:+.2f} "
            f"[{PAIR[v]['ci95'][0]:+.2f}, {PAIR[v]['ci95'][1]:+.2f}]",
        }
        for v, b in S["ablations"].items()
    ],
    *[
        {
            "experiment_id": f"mb7-gate-{k.replace('_cap', '-cap')}",
            "hypothesis": f"G1 {k.split('_')[0]} gate reading with the scripted controller, "
            "sensing noise on",
            "baseline_id": "",
            "seed": "7400000-7400029 x 5 sensing groups",
            "data_hash": SCENE_HASH,
            "validation_tier": "S1",
            "metrics_path": "reports/step7/episodes/gates.jsonl",
            "outcome": S["gates"][f"homestride_{k}"]["status"],
            "notes": f"{v['passed']}/{v['episodes']} passed, {v['groups_passing']}/{v['groups']} "
            f"groups pass, upright {v['upright_mean_s']:.1f} s mean",
        }
        for k, v in S["locomotion_gates"].items()
    ],
    {
        "experiment_id": "mb7-demos",
        "hypothesis": "scripted expert demonstrations on train scenarios become labels",
        "baseline_id": "",
        "seed": "7300000+",
        "data_hash": SCENE_HASH,
        "validation_tier": "S1",
        "metrics_path": "reports/step7/demo_manifest.json",
        "artifact_path": "runs/step7/demos/",
        "outcome": "recorded",
        "notes": f"{S['demos'].get('valid_label_episodes')} of {S['demos'].get('episodes')} "
        f"episodes valid, {S['demos'].get('valid_label_steps')} labelled steps",
    },
    *[
        {
            "experiment_id": f"mb7-planner-{name}",
            "hypothesis": "request parser on the frozen test layouts (C, D)",
            "baseline_id": "" if name == "rules" else "mb7-planner-rules",
            "seed": "",
            "data_hash": f"requests {REQ_HASH}"
            + ("" if name == "rules" else f" model {MODEL_SHA256[:16]}"),
            "validation_tier": "S0",
            "metrics_path": "reports/step7/planner_test.json",
            "outcome": "evaluated",
            "notes": f"exact {m['exact_count']}/{m['n']}, unsafe executions "
            f"{m['unsafe_executions']}/{m['not_execute_gold']}, missed "
            f"{m['missed_executions']}/{m['execute_gold']}, p50 {m['latency_p50_s'] * 1000:.0f} ms",
        }
        for name, m in S["planner"]["test"]["parsers"].items()
    ],
    {
        "experiment_id": "mb7-planner-e2e",
        "hypothesis": "parsed and validated plans executed by the expert in simulation",
        "baseline_id": "gold plans",
        "seed": "7000000-7000079",
        "data_hash": f"requests {REQ_HASH}",
        "validation_tier": "S1",
        "metrics_path": "reports/step7/planner_e2e_test.json",
        "outcome": "evaluated",
        "notes": "; ".join(
            f"{k} {v['completed']}/{v['execute_requests']}"
            for k, v in (S.get("planner_e2e") or {}).get("parsers", {}).items()
        ),
    },
]


def main() -> int:
    have = {r["experiment_id"] for r in read_ledger(LEDGER)}
    hw = hardware_summary()
    for row in ROWS:
        if row["experiment_id"] in have:
            continue
        append_ledger(
            LEDGER,
            {
                "date": ledger_date(),
                "code_commit": code_commit(),
                "hardware": hw,
                "training_steps": 0,
                **row,
            },
        )
        print("logged", row["experiment_id"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Append the MotionBridge step-five rows to experiments/ledger.csv (idempotent)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from robot_learning.common.ledger import append_ledger, ledger_date, read_ledger
from robot_learning.common.provenance import code_commit, hardware_summary
from robot_learning.motion.asset import PINNED_SHA256

LEDGER = Path("experiments/ledger.csv")
S = json.loads(Path("reports/step5/summary.json").read_text())
ASSET_HASH = PINNED_SHA256["g1.xml"][:16]
CORPUS_HASH = S["retrieval"]["test"]["corpus_sha256"][:16]
QHASH = hashlib.sha256(
    Path("src/robot_learning/assistant/data/questions.json").read_bytes()
).hexdigest()[:16]
rt = S["round_trips"]
tr = S["tracking"]
ret = S["retrieval"]["test"]["summary"]

ROWS = [
    {
        "experiment_id": "mb5-fk-crosscheck",
        "hypothesis": "a NumPy tree walk, MuJoCo and Pinocchio give the same G1 link transforms",
        "seed": "0",
        "data_hash": ASSET_HASH,
        "validation_tier": "S0",
        "metrics_path": "reports/step5/kinematics.json",
        "outcome": "passed",
        "notes": "500 random poses per variant; worst position difference "
        f"{S['fk']['g1']['numpy_vs_mujoco_max_pos_m']:.1e} m (NumPy), "
        f"{S['fk']['g1']['pinocchio_vs_mujoco_max_pos_m']:.1e} m (Pinocchio)",
    },
    {
        "experiment_id": "mb5-jacobian",
        "hypothesis": "analytic site Jacobians match central finite differences",
        "seed": "1",
        "data_hash": ASSET_HASH,
        "validation_tier": "S0",
        "metrics_path": "reports/step5/kinematics.json",
        "outcome": "passed",
        "notes": "40 poses x 5 sites per variant; finite differences within "
        f"{S['jacobian']['g1']['finite_difference_vs_mujoco_max_translational']:.1e}",
    },
    {
        "experiment_id": "mb5-ik-roundtrips",
        "hypothesis": "damped least-squares IK recovers FK targets of random in-limit poses",
        "baseline_id": "arm_r0_none (plain pseudo-inverse)",
        "seed": "10",
        "data_hash": ASSET_HASH,
        "validation_tier": "S0",
        "metrics_path": "reports/step5/kinematics.json",
        "artifact_path": "reports/step5/ik_round_trip_rows.jsonl",
        "outcome": "evaluated",
        "notes": f"one start: arm {rt['arm_r0']['rate']:.0%}, whole body "
        f"{rt['whole_body_r0']['rate']:.0%}; 20 restarts: arm {rt['arm_r20']['rate']:.0%}, "
        f"whole body {rt['whole_body_r20']['rate']:.0%}, floating {rt['floating_r20']['rate']:.0%}",
    },
    {
        "experiment_id": "mb5-ik-tracking",
        "hypothesis": "warm-started IK tracks smooth whole-body motions frame by frame",
        "seed": "20-21",
        "data_hash": ASSET_HASH,
        "validation_tier": "S0",
        "metrics_path": "reports/step5/kinematics.json",
        "outcome": "evaluated",
        "notes": f"600 frames each; fixed base {tr['fixed_base']['rate']:.1%}, floating "
        f"{tr['floating_base']['rate']:.1%} with 4 restarts on a miss",
    },
    {
        "experiment_id": "mb5-singular-unreachable",
        "hypothesis": "adaptive damping keeps steps bounded at singular postures and the solver "
        "never reports success on unreachable targets",
        "baseline_id": "pseudo-inverse and fixed damping",
        "seed": "0,30",
        "data_hash": ASSET_HASH,
        "validation_tier": "S0",
        "metrics_path": "reports/step5/kinematics.json",
        "outcome": "passed",
        "notes": "unreachable confusion: "
        + json.dumps(S["unreachable"]["confusion"]).replace('"', "'"),
    },
    {
        "experiment_id": "mb5-retrieval-test",
        "hypothesis": "hybrid retrieval with a robot lexicon beats BM25 keyword search on hit "
        "rate and MRR over the asset, MuJoCo docs and project notes",
        "baseline_id": "bm25",
        "data_hash": f"corpus {CORPUS_HASH} questions {QHASH}",
        "validation_tier": "S0",
        "metrics_path": "reports/step5/retrieval_test.json",
        "outcome": "evaluated",
        "notes": f"68 test questions; MRR@10 assistant {ret['assistant']['all']['mrr@10']:.3f} "
        f"vs bm25 {ret['bm25']['all']['mrr@10']:.3f}; hit@5 "
        f"{ret['assistant']['all']['hit@5']:.3f} vs {ret['bm25']['all']['hit@5']:.3f}",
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

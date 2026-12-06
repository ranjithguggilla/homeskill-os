"""Append the MotionBridge step-six rows to experiments/ledger.csv (idempotent)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from robot_learning.common.ledger import append_ledger, ledger_date, read_ledger
from robot_learning.common.provenance import code_commit, hardware_summary
from robot_learning.motion.asset import PINNED_SHA256

LEDGER = Path("experiments/ledger.csv")
S = json.loads(Path("reports/step6/summary.json").read_text())
MANIFEST = Path("src/robot_learning/motion/data/cmu_manifest.json")
DATA_HASH = (
    "cmu "
    + hashlib.sha256(MANIFEST.read_bytes()).hexdigest()[:16]
    + " g1 "
    + PINNED_SHA256["g1.xml"][:16]
)
ct, cd = S["cleaning"]["test"], S["cleaning"]["dev"]
rt = S["retarget"]["test"]
first = S.get("retarget_first_test_run") or {}
g = S["gates"]
ik, nv = rt["ik"], rt["naive"]
RT_NOTE = (
    f"{ik['clips']} clips; IK wrist median {100 * ik['wrist_median_m']:.2f} cm, "
    f"p95 {100 * ik['wrist_p95_m']:.2f} cm, {ik['retargetable']} retargetable, "
    f"naive {nv['retargetable']}; drift median IK {100 * ik['foot_drift_median_m']:.2f} cm "
    f"vs naive {100 * nv['foot_drift_median_m']:.2f} cm; feasible frames IK "
    f"{ik['feasible_fraction']:.1%} vs naive {nv['feasible_fraction']:.1%}"
)
SYN = S["resampling"]["synthetic"]["50hz"]
FIRST_NOTE = ""
if first:
    fi = first["ik"]
    FIRST_NOTE = (
        f"6 Hz smoothing on: IK retargetable {fi['retargetable']}/{fi['clips']}, "
        f"wrist median {100 * fi['wrist_median_m']:.2f} cm, "
        f"drift median {100 * fi['foot_drift_median_m']:.2f} cm"
    )


def arms_note(b: dict) -> str:
    return ", ".join(f"{a} {b['arms'][a]['correct']}/{b['arms'][a]['n']}" for a in b["arms"])


ROWS = [
    {
        "experiment_id": "mb6-resample",
        "hypothesis": "slerp resampling matches closed-form rotations; component lerp "
        "without a sign fix and Euler lerp do not",
        "baseline_id": "nlerp_naive, euler",
        "seed": "11",
        "data_hash": DATA_HASH,
        "validation_tier": "S0",
        "metrics_path": "reports/step6/resample.json",
        "outcome": "passed",
        "notes": "120->50 Hz scripted clips, worst rotation error slerp "
        f"{SYN['slerp+linear']['max_rot_err_deg']:.2f} deg vs component lerp "
        f"{SYN['nlerp_naive+linear']['max_rot_err_deg']:.2f} deg vs Euler "
        f"{SYN['euler+linear']['max_rot_err_deg']:.1f} deg",
    },
    {
        "experiment_id": "mb6-clean-dev",
        "hypothesis": "an MCP agent team with verification and performer memory cleans "
        "planted corruptions better than scripted pipelines",
        "baseline_id": "scripted, scripted_plus",
        "seed": "7000000",
        "data_hash": DATA_HASH,
        "validation_tier": "S0",
        "metrics_path": "reports/step6/clean_bench_dev.json",
        "outcome": "evaluated",
        "notes": f"dev performers, {cd['variants']} variants, used while building the arms: "
        + arms_note(cd),
    },
    {
        "experiment_id": "mb6-clean-test",
        "hypothesis": "the frozen agent team beats both scripted pipelines on held-out performers",
        "baseline_id": "scripted, scripted_plus, team_no_memory",
        "seed": "7100000",
        "data_hash": DATA_HASH,
        "validation_tier": "S0",
        "metrics_path": "reports/step6/clean_bench_test.json",
        "artifact_path": "reports/step6/clean_bench_test_rows.csv",
        "outcome": "evaluated",
        "notes": f"{ct['variants']} variants: "
        + arms_note(ct)
        + "; the whole gap over scripted_plus is provenance (mislabelled performer), the "
        "memory ablation ties it",
    },
    {
        "experiment_id": "mb6-retarget-tune",
        "hypothesis": "a written rule on dev performers picks the IK collision weight and "
        "smoothing",
        "seed": "",
        "data_hash": DATA_HASH,
        "validation_tier": "S1",
        "metrics_path": "reports/step6/tune.json",
        "outcome": "evaluated",
        "notes": f"chosen {S['tuning']['chosen']} from 6 settings; smoothing undid the "
        "stance lock, heavier collision rows added penetrating frames",
    },
    {
        "experiment_id": "mb6-retarget-test-first",
        "hypothesis": "constrained IK beats naive joint mapping on held-out clips (first "
        "run, before the dev tuning)",
        "baseline_id": "naive",
        "seed": "",
        "data_hash": DATA_HASH,
        "validation_tier": "S1",
        "metrics_path": "reports/step6/retarget_test_first_run.json",
        "outcome": "superseded",
        "notes": FIRST_NOTE,
    },
    {
        "experiment_id": "mb6-retarget-test",
        "hypothesis": "constrained IK meets the wrist gate and drifts less than naive joint "
        "mapping on held-out performers",
        "baseline_id": "naive",
        "seed": "",
        "data_hash": DATA_HASH,
        "validation_tier": "S1",
        "metrics_path": "reports/step6/retarget_test.json",
        "outcome": f"wrist gate {g['wrist_error']['status']}, drift gate "
        f"{g['foot_drift']['status']}",
        "notes": RT_NOTE,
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

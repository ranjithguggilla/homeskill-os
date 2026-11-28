"""Ledger rows for the step-three evaluations and offline studies (training rows come from
train.py). Safe to run twice: existing experiment ids are skipped."""

from __future__ import annotations

import json
from pathlib import Path

from robot_learning.common.ledger import append_ledger, ledger_date, read_ledger
from robot_learning.common.paths import LEDGER
from robot_learning.common.provenance import code_commit, hardware_summary

STEP3_RUNS = [f"hs_unified_kl-s{s}" for s in range(3)] + [f"hs_dr_kl-s{s}" for s in range(3)]


def main() -> int:
    have = {r["experiment_id"] for r in read_ledger(LEDGER)}
    rows = []
    for rid in [*STEP3_RUNS, "hs-baseline-pd_hold"]:
        p = Path("runs") / rid / "dyn_eval.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        rows.append(
            {
                "experiment_id": f"dyn-{rid}",
                "hypothesis": "upright time and success under nominal, training-range and held-out "
                "dynamics (randomisation gate)",
                "baseline_id": "dyn-hs-baseline-pd_hold" if rid != "hs-baseline-pd_hold" else "",
                "seed": rid.rsplit("-s", 1)[-1] if rid.startswith("hs_") else 0,
                "validation_tier": "S2",
                "training_steps": 0,
                "wall_time": f"{s['eval_wall_time_s']:.1f}",
                "metrics_path": f"runs/{rid}/dyn_eval.json",
                "artifact_path": f"runs/{rid}/final" if rid.startswith("hs_") else "",
                "outcome": "evaluated",
                "notes": f"{s['episodes']} episodes, 14 conditions x 3 scenarios",
            }
        )
    sysid = Path("reports/step3/sysid.json")
    if sysid.exists():
        s = json.loads(sysid.read_text())
        rows.append(
            {
                "experiment_id": "sysid-synthetic",
                "hypothesis": "bounded least squares on gantry, drag and floor traces "
                "recovers hidden dynamics and cuts held-out trace error against the nominal model",
                "baseline_id": "nominal model; grid search only",
                "seed": "1-5",
                "validation_tier": "S0",
                "training_steps": 0,
                "wall_time": f"{s['wall_time_s']:.1f}",
                "metrics_path": "reports/step3/sysid.json",
                "artifact_path": "",
                "outcome": "evaluated",
                "notes": f"{len(s['cases'])} hidden parameter sets; first attempt with 2 s "
                "traces in reports/step3/sysid_2s_traces.json",
            }
        )
    sql = Path("reports/step3/sql_eval.json")
    if sql.exists():
        rows.append(
            {
                "experiment_id": "sql-assistant-eval",
                "hypothesis": "schema-grounded parsing beats literal column-name matching on "
                "execution accuracy with no unsafe query executed",
                "baseline_id": "keyword parser",
                "seed": 0,
                "validation_tier": "S0",
                "training_steps": 0,
                "wall_time": "",
                "metrics_path": "reports/step3/sql_eval.json",
                "artifact_path": "",
                "outcome": "evaluated",
                "notes": "labelled questions frozen before the test split was scored",
            }
        )
    for r in rows:
        if r["experiment_id"] in have:
            continue
        r.update(
            date=ledger_date(),
            code_commit=code_commit(),
            hardware=hardware_summary(),
            config_hash="",
            data_hash="",
        )
        append_ledger(LEDGER, r)
    print(
        json.dumps({"added": [r["experiment_id"] for r in rows if r["experiment_id"] not in have]})
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

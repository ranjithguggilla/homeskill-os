"""Ledger rows for the step-four evaluations, exports, throughput study and incident (training
rows come from train.py). Safe to run twice: existing experiment ids are skipped.

Hardware is written per row from where the work actually ran (the held-out evaluations of the
long runs, the exports, probes and incident ran on the 4-core aarch64 VM; the step-four
nominal-only reruns were evaluated on the 2-core x86_64 machine), not from the machine that
runs this script.
"""

from __future__ import annotations

import json
from pathlib import Path

from robot_learning.common.ledger import append_ledger, ledger_date, read_ledger
from robot_learning.common.paths import LEDGER
from robot_learning.common.provenance import code_commit

VM = "aarch64 4cpu 3.8GB Linux"
X86 = "x86_64 2cpu 7.8GB Linux"
SEEDS = range(5)


def rows() -> list[dict]:
    out = []
    s4 = Path("reports/step4/summary.json")
    summary = json.loads(s4.read_text()) if s4.exists() else {}
    for s in SEEDS:
        rid = f"hs_long_kl8-s{s}"
        ev = Path("runs") / rid / "hs_eval_heldout.json"
        if ev.exists():
            e = json.loads(ev.read_text())
            out.append(
                {
                    "experiment_id": f"heldout-{rid}",
                    "hypothesis": "final HomeStride policy on the nine held-out scenarios "
                    "(stand, walk and running gates)",
                    "baseline_id": f"hs_unified_kl-s{s}",
                    "seed": s,
                    "hardware": VM,
                    "validation_tier": "S1",
                    "wall_time": f"{e['eval_wall_time_s']:.1f}",
                    "metrics_path": f"runs/{rid}/hs_eval_heldout.json",
                    "artifact_path": f"runs/{rid}/final",
                    "outcome": "evaluated",
                    "notes": "30 episodes per scenario",
                }
            )
        b = Path("runs") / rid / "export" / "bundle.json"
        if b.exists():
            bundle = json.loads(b.read_text())
            out.append(
                {
                    "experiment_id": f"export-{rid}",
                    "hypothesis": "ONNX actor with frozen normalisation matches PyTorch to 1e-4",
                    "baseline_id": rid,
                    "seed": s,
                    "hardware": VM,
                    "validation_tier": "S1",
                    "data_hash": bundle["normalisation_sha256"][:16],
                    "metrics_path": f"reports/step4/exports/{rid}/bundle.json",
                    "artifact_path": f"runs/{rid}/export/policy.onnx",
                    "outcome": "passed" if bundle["parity"]["passed"] else "failed",
                    "notes": f"max abs diff {bundle['parity']['max_abs_diff']:.2e} on "
                    f"{bundle['parity']['observations']} observations; onnx sha256 "
                    f"{bundle['onnx_sha256'][:16]}",
                }
            )
    if Path("reports/step4/throughput.json").exists():
        out.append(
            {
                "experiment_id": "throughput-vm",
                "hypothesis": "8 vectorised environments give at least 1.5x PPO step throughput",
                "baseline_id": "sequential loop",
                "seed": "0-4",
                "hardware": VM,
                "validation_tier": "S1",
                "metrics_path": "reports/step4/throughput.json",
                "outcome": "evaluated",
                "notes": "hs_unified and hs_unified_kl configs, 6 modes x 2 measures x 5 repeats; "
                "no-JIT terrain rows tagged nojit",
            }
        )
    if summary.get("incident"):
        out.append(
            {
                "experiment_id": "incident-sensor-delay",
                "hypothesis": "a 15 ms observation delay breaks the final policy; isolate the "
                "sensor group and test compensation, a freshness guard and a delay fine-tune",
                "baseline_id": "all_0 (no delay)",
                "seed": "0-4",
                "hardware": VM,
                "validation_tier": "S3",
                "metrics_path": "reports/step4/summary.json",
                "artifact_path": "reports/step4/incident/all_rows.csv",
                "outcome": "evaluated",
                "notes": "ONNX policy through the software-in-the-loop runtime on mocked sim "
                "time; see reports/step4/INCIDENT_sensor_delay.md",
            }
        )
    for s in SEEDS:
        rid = f"hs_unified_kl-s{s}"
        if s >= 3 and (Path("runs") / rid / "hs_eval_heldout.json").exists():
            out.append(
                {
                    "experiment_id": f"heldout-{rid}",
                    "hypothesis": "extra nominal-only seeds on the held-out scenarios",
                    "baseline_id": "hs-baseline-pd_hold",
                    "seed": s,
                    "hardware": X86,
                    "validation_tier": "S1",
                    "metrics_path": f"runs/{rid}/hs_eval_heldout.json",
                    "artifact_path": f"runs/{rid}/final",
                    "outcome": "evaluated",
                    "notes": "30 episodes per scenario; dynamics suites in dyn_eval.json",
                }
            )
    return out


def main() -> int:
    have = {r["experiment_id"] for r in read_ledger(LEDGER)}
    added = []
    for r in rows():
        if r["experiment_id"] in have:
            continue
        r.setdefault("training_steps", 0)
        r.setdefault("config_hash", "")
        r.setdefault("data_hash", "")
        r.update(date=ledger_date(), code_commit=code_commit())
        append_ledger(LEDGER, r)
        added.append(r["experiment_id"])
    print(json.dumps({"added": added}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

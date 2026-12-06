"""Append the MotionBridge step-eight rows to experiments/ledger.csv (idempotent)."""

from __future__ import annotations

import json
from pathlib import Path

from robot_learning.common.ledger import append_ledger, ledger_date, read_ledger
from robot_learning.common.provenance import code_commit
from robot_learning.motion.asset import PINNED_SHA256

LEDGER = Path("experiments/ledger.csv")
S = json.loads(Path("reports/step8/summary.json").read_text())
SCENE = "g1_hands " + PINNED_SHA256["g1_with_hands.xml"][:16]
HYP = {
    "mb8_ppo": "PPO without demonstrations learns the arms over the frozen low level",
    "mb8_ppo_track": "a DeepMimic-style tracking reward towards the expert arm trajectory cuts "
    "the steps PPO needs",
    "mb8_bc": "behaviour cloning from 168 expert episodes is enough on its own",
    "mb8_bc_ppo": "BC initialisation then PPO beats PPO from scratch at the same budget",
    "mb8_dagger": "DAgger fixes BC's compounding error with expert labels on visited states",
    "mb8_ppo_track_human": "retargeted human reach-and-lift clips work as a tracking prior",
    "mb8_bc_ppo_legs": "letting PPO also adjust the legs, with the assist annealed to 0, lets a "
    "learner take over the balance",
    "mb8_bc_noprev": "BC fails because it copies its own previous action (copycat check)",
}
BASE = {
    "mb8_ppo": "",
    "mb8_ppo_track": "mb8_ppo",
    "mb8_bc": "",
    "mb8_bc_ppo": "mb8_ppo",
    "mb8_dagger": "mb8_bc",
    "mb8_ppo_track_human": "mb8_ppo_track",
    "mb8_bc_ppo_legs": "mb8_bc_ppo",
    "mb8_bc_noprev": "mb8_bc",
}
KEY = {
    "mb8_ppo": "ppo",
    "mb8_ppo_track": "ppo_track",
    "mb8_bc": "bc",
    "mb8_bc_ppo": "bc_ppo",
    "mb8_dagger": "dagger",
    "mb8_ppo_track_human": "ppo_track_human",
    "mb8_bc_ppo_legs": "bc_ppo_legs",
    "mb8_bc_noprev": "bc_noprev",
}


def rows() -> list[dict]:
    out = []
    c = S["carried"]
    for k, hyp in (
        ("nominal_retreat_only", "palms rise before retreating: no more pad-table brushes"),
        ("nominal_fixed", "retreat fix plus box contact priority (box friction governs the grip)"),
        ("heldout_fixed", "held-out band rerun once box friction reaches the grip"),
    ):
        b = c[k]
        out.append(
            {
                "experiment_id": f"mb8-expert-{k.replace('_', '-')}",
                "hypothesis": hyp,
                "baseline_id": "mb7-expert-nominal" if "nominal" in k else "mb7-expert-heldout",
                "seed": "7200000-7200049" if "heldout" in k else "7000000-7000049",
                "data_hash": SCENE,
                "validation_tier": "S2" if "heldout" in k else "S1",
                "metrics_path": f"reports/step8/episodes/carried_{k.split('_', 1)[0]}_"
                f"{k.split('_', 1)[1]}.jsonl",
                "outcome": "evaluated",
                "notes": f"{b['success']}/{b['n']} at cap 0.25, failures {b['failures']}",
            }
        )
    d = S["demo_cost"]
    out.append(
        {
            "experiment_id": "mb8-pool-and-demos",
            "hypothesis": "expert runs on 60 train scenarios x 3 plans give stage starts, "
            "tracking references and BC labels",
            "seed": "7300000-7300059",
            "data_hash": SCENE,
            "validation_tier": "S1",
            "training_steps": 0,
            "wall_time": d["expert_wall_s"],
            "metrics_path": "runs/step8/pool_manifest.jsonl",
            "artifact_path": "runs/step8/pool/",
            "outcome": "recorded",
            "notes": f"{d['expert_success']}/{d['expert_runs']} expert runs succeeded; "
            f"{d['bc_label_steps']} BC labels from {d['bc_label_episodes']} episodes",
        }
    )
    for prefix, k in KEY.items():
        for seed_key, t in _training(prefix).items():
            v = S["variants"][k]
            out.append(
                {
                    "experiment_id": f"{prefix}-{seed_key}",
                    "hypothesis": HYP[prefix],
                    "baseline_id": BASE[prefix],
                    "seed": seed_key[1:],
                    "hardware": t["hardware"],
                    "config_hash": t["config_hash"],
                    "data_hash": SCENE,
                    "validation_tier": "S1",
                    "training_steps": t["env_steps"],
                    "wall_time": t["wall_s"],
                    "metrics_path": "reports/step8/summary.json",
                    "artifact_path": f"runs/{prefix}-{seed_key}/final.pt",
                    "outcome": "evaluated",
                    "notes": f"variant pooled: full task {v['full']['0.25']['success']}/"
                    f"{v['full']['0.25']['n']} at cap 0.25; dev stages "
                    + ", ".join(
                        f"{s} {v['stages'][s]['success']}/{v['stages'][s]['n']}"
                        for s in v["stages"]
                    )
                    + (f"; expert queries {t['expert_queries']}" if t.get("expert_queries") else "")
                    + f"; sessions {t['sessions']}",
                }
            )
    p = S.get("parser_failclosed", {}).get("test2")
    if p:
        out.append(
            {
                "experiment_id": "mb8-parser-failclosed",
                "hypothesis": "a carry-verb allow-list makes the rule parser fail closed on "
                "unseen verbs (fresh layouts E and F)",
                "baseline_id": "mb7-planner-rules",
                "data_hash": "requests_test2.jsonl",
                "validation_tier": "S0",
                "metrics_path": "reports/step8/parser_failclosed.json",
                "outcome": "evaluated",
                "notes": f"unsafe executions {p['rules']['unsafe_executions']} -> "
                f"{p['rules_fc']['unsafe_executions']} of {p['rules']['not_execute_gold']}; "
                f"missed {p['rules']['missed_executions']} -> "
                f"{p['rules_fc']['missed_executions']} of {p['rules']['execute_gold']}",
            }
        )
    h = S.get("hand_margin")
    if h:
        out.append(
            {
                "experiment_id": "mb8-hand-margin",
                "hypothesis": "a larger hand-capsule clearance removes the two hand-thigh "
                "rejections (decided on train + dev)",
                "baseline_id": "mb6-retarget-test",
                "data_hash": "CMU train/dev/test performers",
                "validation_tier": "S0",
                "metrics_path": "reports/step8/hand_margin.json",
                "outcome": f"chosen {h['chosen']}",
                "notes": "; ".join(
                    f"{k}: {v['retargetable']}/{v['clips']} test clips"
                    for k, v in h["test"].items()
                ),
            }
        )
    return out


def _training(prefix: str) -> dict:
    from robot_learning.report_step8 import training_block

    return training_block(prefix)


def main() -> int:
    have = {r["experiment_id"] for r in read_ledger(LEDGER)}
    commit = code_commit()
    n = 0
    for r in rows():
        if r["experiment_id"] in have:
            continue
        r.setdefault("date", ledger_date())
        r.setdefault("code_commit", commit)
        append_ledger(LEDGER, r)
        n += 1
    print(f"appended {n} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

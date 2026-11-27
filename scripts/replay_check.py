"""Replay one nominal scenario with a saved checkpoint and a baseline on this machine.

Used to compare machines: the same checkpoint and seed should give the same episode wherever
the physics and network maths are bit-identical. Appends one record to the output JSON.

    python scripts/replay_check.py runs/ppo_cpu-s0/final 1000000 reports/replay_check.json
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

from robot_learning.common.provenance import library_versions
from robot_learning.evaluation.rollout import run_episode
from robot_learning.policies.baselines import PDStandPolicy
from robot_learning.policies.ppo import LoadedPPO


def main(checkpoint: str, seed: str, out: str) -> None:
    seed_i = int(seed)
    ppo = run_episode(LoadedPPO(checkpoint), seed_i)
    pd_ep = run_episode(PDStandPolicy(), seed_i)
    versions = library_versions()
    record = {
        "machine": platform.machine(),
        "mujoco": versions["mujoco"],
        "torch": versions["torch"],
        "checkpoint": checkpoint,
        "seed": seed_i,
        "ppo_steps": ppo["episode_length"],
        "ppo_return": round(ppo["episode_return"], 2),
        "pd_steps": pd_ep["episode_length"],
        "pd_return": round(pd_ep["episode_return"], 2),
    }
    path = Path(out)
    records = json.loads(path.read_text()) if path.exists() else []
    records.append(record)
    path.write_text(json.dumps(records, indent=2))
    print(record)


if __name__ == "__main__":
    main(*sys.argv[1:])

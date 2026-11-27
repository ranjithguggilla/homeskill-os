"""Grid-search the PD hold baseline on tuning seeds 0-4 (never the evaluation seeds)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from robot_learning.evaluation.rollout import run_suite
from robot_learning.policies.baselines import PDStandPolicy

KP = (50, 100, 200, 300, 600, 1000)
KD = (2, 5, 10, 20, 40)
SEEDS = list(range(5))


def main(out: str = "reports/pd_gain_grid.csv") -> None:
    rows = []
    for kp in KP:
        for kd in KD:
            eps = run_suite(PDStandPolicy(kp=kp, kd=kd), SEEDS)
            rows.append(
                {
                    "kp": kp,
                    "kd": kd,
                    "mean_steps_upright": float(np.mean([e["episode_length"] for e in eps])),
                }
            )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["kp", "kd", "mean_steps_upright"])
        writer.writeheader()
        writer.writerows(rows)
    best = max(rows, key=lambda r: r["mean_steps_upright"])
    print(f"best kp={best['kp']} kd={best['kd']} ({best['mean_steps_upright']:.1f} steps)")


if __name__ == "__main__":
    main(*sys.argv[1:])

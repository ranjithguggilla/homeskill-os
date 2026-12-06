"""Run the step-eight training queue with a fixed number of worker processes.

Order: BC for all seeds first (the BC-initialised variants need it), then the four main
variants interleaved by seed so three-seed development numbers exist early, then the two
three-seed ablations. Finished runs (``final.pt`` present) are skipped, so the queue can be
restarted after an interruption; an unfinished run restarts from scratch.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAIN = ("mb8_ppo", "mb8_ppo_track", "mb8_bc_ppo", "mb8_dagger")
ABLATIONS = ("mb8_ppo_track_human", "mb8_bc_ppo_legs")


def jobs(seeds_main: int = 5, seeds_abl: int = 3) -> list[tuple[str, int]]:
    out = [("mb8_bc", s) for s in range(seeds_main)]
    for s in range(seeds_main):
        out += [(v, s) for v in MAIN]
    for s in range(seeds_abl):
        out += [(v, s) for v in ABLATIONS]
    return out


def run_one(job: tuple[str, int]) -> tuple[str, int, int, float]:
    name, seed = job
    if (Path("runs") / f"{name}-s{seed}" / "final.pt").exists():
        return name, seed, 0, 0.0
    t0 = time.time()
    log = Path("runs/step8/logs")
    log.mkdir(parents=True, exist_ok=True)
    with (log / f"{name}-s{seed}.log").open("w") as f:
        rc = subprocess.call(
            [
                sys.executable,
                "-m",
                "robot_learning.policies.carry_rl",
                "--config",
                f"configs/cpu/{name}.yaml",
                "--seed",
                str(seed),
            ],
            stdout=f,
            stderr=subprocess.STDOUT,
            env={**__import__("os").environ, "OMP_NUM_THREADS": "1"},
        )
    return name, seed, rc, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    todo = jobs()
    bc = [j for j in todo if j[0] == "mb8_bc"]
    rest = [j for j in todo if j[0] != "mb8_bc"]
    with ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(run_one, bc):
            print(*r, flush=True)
        for r in ex.map(run_one, rest):
            print(*r, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run the step-four training queue with a fixed number of workers.

    python scripts/step4_queue.py --workers 2

Every job is one (config, seed) run trained in resumable 30-minute sessions, so a machine
restart costs at most one session per worker: run the same command again and finished runs are
skipped, started ones resume from runs/<id>/latest. Two workers on the two-core machine keep the
load the same for every run, which the wall-clock comparisons depend on.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

HYPOTHESES = {
    "hs_long_kl8": "4x the steps from 8 in-process envs lifts the KL-adaptive unified policy "
    "past the stand and walk gates (carried fix attempt from step three)",
    "hs_unified_kl8": "8 in-process envs reach the same return per sample as 1 env in less "
    "wall time (learning-curve study)",
    "hs_unified_kl": "extra seeds of the nominal-only KL-adaptive arm for the five-seed finals",
    "hs_dr_kl": "extra seeds of the randomised arm for the five-seed randomisation gate",
    "hs_unified": "extra seeds of the step-two unified policy for the five-seed unified vs "
    "separate comparison",
    "hs_skill_stand": "extra seeds of the separate stand policy for the five-seed comparison",
    "hs_skill_walk05": "extra seeds of the separate 0.5 m/s policy for the five-seed comparison",
    "hs_skill_walk10": "extra seeds of the separate 1.0 m/s policy for the five-seed comparison",
}

JOBS: list[tuple[str, int]] = (
    [("hs_long_kl8", s) for s in (0, 1)]
    + [("hs_unified_kl8", s) for s in (0, 1, 2)]
    + [("hs_unified_kl", s) for s in (3, 4)]
    + [("hs_long_kl8", s) for s in (2, 3, 4)]
    + [("hs_dr_kl", s) for s in (3, 4)]
    + [("hs_unified", s) for s in (3, 4)]
    + [(f"hs_skill_{k}", s) for s in (3, 4) for k in ("stand", "walk05", "walk10")]
)


def finished(run_id: str) -> bool:
    state = RUNS / run_id / "state.json"
    return state.exists() and json.loads(state.read_text()).get("finished", False)


def claim(run_id: str) -> bool:
    lock = RUNS / ".queue" / run_id
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock.mkdir()
    except FileExistsError:
        return False
    (lock / "pid").write_text(str(os.getpid()))
    return True


def run_job(name: str, seed: int, session_s: float) -> None:
    run_id = f"{name}-s{seed}"
    while not finished(run_id):
        cmd = [
            sys.executable,
            "-m",
            "robot_learning.train",
            "--config",
            f"configs/cpu/{name}.yaml",
            "--seed",
            str(seed),
            "--session-budget-s",
            str(session_s),
            "--hypothesis",
            HYPOTHESES[name],
            "--baseline-id",
            "hs-baseline-pd_hold;hs_unified_kl"
            if name != "hs_unified_kl"
            else "hs-baseline-pd_hold",
        ]
        log = ROOT / "logs" / f"{run_id}.log"
        log.parent.mkdir(exist_ok=True)
        with open(log, "a") as fh:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        if rc != 0:
            raise SystemExit(f"{run_id}: train exited with {rc}, see {log}")


def worker(session_s: float) -> None:
    for name, seed in JOBS:
        run_id = f"{name}-s{seed}"
        if finished(run_id) or not claim(run_id):
            continue
        run_job(name, seed, session_s)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--session-s", type=float, default=1800.0)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.worker:
        worker(args.session_s)
        return 0
    lock_dir = RUNS / ".queue"
    if lock_dir.exists():
        for d in lock_dir.iterdir():  # stale claims from an earlier, interrupted queue
            for f in d.iterdir():
                f.unlink()
            d.rmdir()
    procs = [
        subprocess.Popen(
            [sys.executable, __file__, "--worker", "--session-s", str(args.session_s)], cwd=ROOT
        )
        for _ in range(args.workers)
    ]
    return max(p.wait() for p in procs)


if __name__ == "__main__":
    raise SystemExit(main())

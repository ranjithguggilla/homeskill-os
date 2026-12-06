"""Evaluate a list of HomeCarry episodes within a wall-clock budget (for machines whose shell
calls are time-limited). Jobs come from a JSONL file of {agent, seed, split, cap, stage}; rows
already in ``runs/step8/eval/`` are skipped, so repeated calls continue where the last stopped.
No new job starts after ``--budget-s``; started ones finish.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from multiprocessing import Pool
from pathlib import Path

from robot_learning.evaluation import carry_eval as CE


def _done() -> set:
    out = set()
    for f in CE.EVAL_DIR.glob("*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            out.add((r["agent"], r["split"], r["stage"], r["cap"], r["seed"]))
    return out


def _run(job: dict) -> dict:
    band = "heldout" if job["split"] == "heldout" else "nominal"
    r = CE._job((job["agent"], job["seed"], band, job["split"], job["cap"], job["stage"]))
    r["hardware"] = f"{platform.machine()}"
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget-s", type=float, default=150)
    a = ap.parse_args()
    t0 = time.time()
    CE.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    done = _done()
    jobs = [json.loads(x) for x in a.jobs.read_text().splitlines()]
    todo = [
        j for j in jobs if (j["agent"], j["split"], j["stage"], j["cap"], j["seed"]) not in done
    ]
    n = 0
    with Pool(a.procs) as p:
        pending = []
        it = iter(todo)
        while True:
            while len(pending) < a.procs and time.time() - t0 < a.budget_s:
                j = next(it, None)
                if j is None:
                    break
                pending.append(p.apply_async(_run, (j,)))
            if not pending:
                break
            time.sleep(0.2)
            still = []
            for res in pending:
                if res.ready():
                    r = res.get()
                    with (CE.EVAL_DIR / f"{CE.agent_key(r['agent'])}.jsonl").open("a") as f:
                        f.write(json.dumps(r) + "\n")
                    n += 1
                else:
                    still.append(res)
            pending = still
    left = len(todo) - n
    print(json.dumps({"finished": n, "left": left, "seconds": round(time.time() - t0, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

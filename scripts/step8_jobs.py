"""Write evaluation job lists for step eight (consumed by ``scripts/eval_chunk.py``).

Stage evaluation: the four partial curriculum stages on dev scenarios (expert start states
recorded on dev seeds, never trained on), cap 0.25. Full task: nominal seeds, 50 per agent at
cap 0.25 and 20 per agent at each lower cap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

STAGE_LIST = ("reach", "pickplace", "payload_stand", "payload_walk")


def dev_stage_seeds(n: int = 20) -> list[int]:
    rows = [
        json.loads(x) for x in Path("runs/step8/pool_manifest_dev.jsonl").read_text().splitlines()
    ]
    ok: dict[int, int] = {}
    for r in rows:
        ok[r["seed"]] = ok.get(r["seed"], 0) + int(r["success"])
    return sorted(s for s, v in ok.items() if v == 3)[:n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("agents", nargs="+")
    ap.add_argument("--what", default="stages,full,caps")
    ap.add_argument("--n-dev", type=int, default=20)
    a = ap.parse_args()
    what = set(a.what.split(","))
    jobs = []
    for ag in a.agents:
        if "stages" in what:
            for st in STAGE_LIST:
                for s in dev_stage_seeds(a.n_dev):
                    jobs.append({"agent": ag, "seed": s, "split": "dev", "cap": 0.25, "stage": st})
        if "full" in what:
            for i in range(50):
                jobs.append(
                    {
                        "agent": ag,
                        "seed": 7_000_000 + i,
                        "split": "nominal",
                        "cap": 0.25,
                        "stage": "full",
                    }
                )
        if "caps" in what:
            for cap in (0.15, 0.1, 0.0):
                for i in range(20):
                    jobs.append(
                        {
                            "agent": ag,
                            "seed": 7_000_000 + i,
                            "split": "nominal",
                            "cap": cap,
                            "stage": "full",
                        }
                    )
    a.out.write_text("".join(json.dumps(j) + "\n" for j in jobs))
    print(len(jobs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Replicate a sweep finding on more training seeds before acting on it.

    python -m robot_learning.agents.replicate --variants full no_slip --seeds 1 2

Both sweeps used one training seed per reward variant, and the same config trained twice (grid
vs agent, different session boundaries) scored 0.008 and 0.073 on the development suite at the
same 61,440 steps. So the grid's pick is checked here: each variant is trained on extra seeds
through the same MCP lab tools at the grid's budget and scored on the held-out stand and
walk_0.5 episodes.

Adoption rule, written before these runs: the later steps switch to the variant only if its mean
held-out score over seeds 0-2 beats the full reward by more than two pooled standard errors
(seed-level). Otherwise the full reward stays.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
from fastmcp import Client

from robot_learning.agents.lab_server import build_server
from robot_learning.agents.sweep import CANDIDATES, PLANS, ToolLog


async def replicate(
    variants, seeds, out: Path, sweep_dir: str = "runs/sweeps", parallel: int = 2
) -> dict:
    log = ToolLog(out.with_suffix(".tools.jsonl"))
    server = build_server(sweep_dir=sweep_dir)
    total = PLANS["grid"]["total"]
    jobs = [(v, s) for v in variants for s in seeds]
    results: dict = {}
    async with Client(server) as client:
        for i in range(0, len(jobs), parallel):
            batch = jobs[i : i + parallel]
            await asyncio.gather(
                *(
                    log.call(
                        client,
                        "train",
                        {
                            "name": f"rep-{v}-s{s}",
                            "total_timesteps": total,
                            "weights": CANDIDATES[v],
                            "seed": s,
                            "session_budget_s": 3600,
                        },
                    )
                    for v, s in batch
                )
            )
        for v, s in jobs:
            ev = await log.call(
                client,
                "evaluate",
                {"run_id": f"rep-{v}-s{s}", "suite": "heldout", "checkpoint": "final"},
            )
            results.setdefault(v, {})[s] = ev
    return results


def summarize(variants, seeds, sweep_root: Path = Path("runs/sweeps")) -> dict:
    from robot_learning.report_step2 import heldout_dev_score

    out: dict = {"seeds": [0, *seeds], "steps": PLANS["grid"]["total"], "variants": {}}
    for v in variants:
        scores = [heldout_dev_score(sweep_root / f"grid-{v}")[0]]
        scores += [heldout_dev_score(sweep_root / f"rep-{v}-s{s}")[0] for s in seeds]
        arr = np.array(scores)
        out["variants"][v] = {
            "per_seed": scores,
            "mean": float(arr.mean()),
            "se": float(arr.std(ddof=1) / np.sqrt(len(arr))),
        }
    if "full" in out["variants"]:
        base = out["variants"]["full"]
        for v, r in out["variants"].items():
            if v == "full":
                continue
            pooled = float(np.hypot(r["se"], base["se"]))
            r["diff_vs_full"] = r["mean"] - base["mean"]
            r["pooled_se"] = pooled
            r["adopt"] = bool(r["diff_vs_full"] > 2 * pooled)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_learning.agents.replicate")
    ap.add_argument("--variants", nargs="+", default=["full", "no_slip"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--out", default="experiments/sweeps/replicate.json")
    ap.add_argument("--parallel", type=int, default=2)
    args = ap.parse_args(argv)
    out = Path(args.out)
    asyncio.run(replicate(args.variants, args.seeds, out, parallel=args.parallel))
    summary = summarize(args.variants, args.seeds)
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

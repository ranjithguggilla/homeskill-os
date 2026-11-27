"""Reward-ablation sweeps over the MCP lab: a planning agent and a fixed-grid baseline.

    python -m robot_learning.agents.sweep --kind agent --session-budget-s 150 --parallel 2
    python -m robot_learning.agents.sweep --kind grid  --session-budget-s 150 --parallel 2

Both sweeps test the same eight reward variants (the full reward and seven drop-one ablations)
on the same short task, with the same total step budget, and both act only through the lab's
MCP tools. Their state lives in a JSON file, so a sweep can be stopped at any point and resumed
by running the same command again (the training VM ends every shell call within three minutes).

The grid gives every variant 61,440 steps and picks the best development score.

The agent spends the same 491,520 steps in three rounds (successive halving): every variant to
20,480 steps, the best four to 61,440, the best two to 143,360. After each round it evaluates on
the development suite and inspects training telemetry, then decides:

1. reject a variant whose telemetry went non-finite or whose evaluation trips a reward-hacking
   flag (unless every variant would be rejected, in which case it keeps them and says so);
2. rank the rest by development score;
3. when the last kept and first dropped variants are within one standard error of each other,
   keep the one whose episode length is rising faster.

Every decision is written down with the numbers behind it. The agent is a deterministic planner;
no language model is involved, so it needs no network and gives the same choices on a rerun.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastmcp import Client

from robot_learning.agents.lab_server import build_server

CANDIDATES: dict[str, dict[str, float]] = {
    "full": {},
    "no_upright": {"upright": 0.0},
    "no_smooth": {"smooth": 0.0},
    "no_effort": {"effort": 0.0},
    "no_slip": {"slip": 0.0},
    "no_collision": {"collision": 0.0},
    "no_limits": {"limits": 0.0},
    "no_air_time": {"air_time": 0.0},
}


@dataclass(frozen=True)
class Round:
    target: int
    keep: int | None  # how many variants survive into the next round; None = pick one at the end


PLANS: dict[str, dict[str, Any]] = {
    "grid": {"total": 61_440, "rounds": (Round(61_440, None),)},
    "agent": {
        "total": 143_360,
        "rounds": (Round(20_480, 4), Round(61_440, 2), Round(143_360, None)),
    },
}


def planned_steps(kind: str, n_candidates: int = len(CANDIDATES)) -> int:
    """Environment steps a sweep spends if it runs to the end."""
    total, alive, prev = 0, n_candidates, 0
    for rnd in PLANS[kind]["rounds"]:
        total += alive * (rnd.target - prev)
        prev = rnd.target
        alive = rnd.keep or 1
    return total


class ToolLog:
    """Every MCP call with its arguments, outcome and latency (JSON lines)."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    async def call(self, client: Client, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        result = await client.call_tool(tool, args, raise_on_error=False)
        latency = time.perf_counter() - t0
        ok = not result.is_error
        record = {"tool": tool, "args": args, "ok": ok, "latency_s": round(latency, 3)}
        if not ok:
            record["error"] = result.content[0].text if result.content else "unknown"
        with open(self.path, "a") as fh:
            fh.write(json.dumps(record) + "\n")
        if not ok:
            raise ToolFailed(record["error"])
        return result.data if result.data is not None else result.structured_content


class ToolFailed(RuntimeError):
    pass


def new_state(kind: str, seed: int) -> dict[str, Any]:
    return {
        "kind": kind,
        "seed": seed,
        "round": 0,
        "done": False,
        "candidates": {
            name: {
                "run": f"{kind}-{name}",
                "weights": w,
                "alive": True,
                "timesteps": 0,
                "evals": {},
                "inspect": {},
                "rejected": None,
            }
            for name, w in CANDIDATES.items()
        },
        "decisions": [],
        "choice": None,
        "confirm": None,
    }


def decide(state: dict[str, Any], rnd: Round, use_inspection: bool) -> dict[str, Any]:
    """Apply the round's selection rule to the evaluated variants and record why."""
    key = str(state["round"])
    alive = {n: c for n, c in state["candidates"].items() if c["alive"]}
    notes: list[str] = []
    eligible = dict(alive)
    if use_inspection:
        rejected = {}
        for n, c in alive.items():
            ev, ins = c["evals"][key], c["inspect"][key]
            if ins.get("nonfinite"):
                rejected[n] = "non-finite training telemetry"
            elif ev["hacking_flags"]:
                flags = ", ".join(f"{f['flag']}={f['value']:.2f}" for f in ev["hacking_flags"])
                rejected[n] = f"reward-hacking flag ({flags})"
        if rejected and len(rejected) < len(alive):
            for n, why in rejected.items():
                eligible.pop(n)
                state["candidates"][n]["alive"] = False
                state["candidates"][n]["rejected"] = why
                notes.append(f"rejected {n}: {why}")
        elif rejected:
            notes.append("every variant tripped a check; none rejected, ranking all of them")
    ranked = sorted(eligible, key=lambda n: eligible[n]["evals"][key]["dev_score"], reverse=True)
    keep = rnd.keep or 1
    kept = ranked[:keep]
    if use_inspection and len(ranked) > keep:
        last, first_out = ranked[keep - 1], ranked[keep]
        a, b = eligible[last]["evals"][key], eligible[first_out]["evals"][key]
        se = max(a["dev_score_se"], b["dev_score_se"])
        if a["dev_score"] - b["dev_score"] <= se:
            sa = eligible[last]["inspect"][key].get("ep_len_slope_per_iter") or 0.0
            sb = eligible[first_out]["inspect"][key].get("ep_len_slope_per_iter") or 0.0
            if sb > sa:
                kept[-1] = first_out
                notes.append(
                    f"tie within one SE ({a['dev_score']:.3f} vs {b['dev_score']:.3f}, "
                    f"SE {se:.3f}): kept {first_out} over {last}, episode length rising "
                    f"{sb:.2f} vs {sa:.2f} steps per iteration"
                )
            else:
                notes.append(
                    f"tie within one SE between {last} and {first_out}; kept {last}, its "
                    f"episode length rises faster ({sa:.2f} vs {sb:.2f})"
                )
    for n in eligible:
        if n not in kept:
            state["candidates"][n]["alive"] = False
    decision = {
        "round": state["round"],
        "target_steps": rnd.target,
        "ranking": [(n, round(eligible[n]["evals"][key]["dev_score"], 4)) for n in ranked],
        "kept": kept,
        "notes": notes,
    }
    state["decisions"].append(decision)
    return decision


async def run_session(
    kind: str,
    state_path: Path,
    session_budget_s: float,
    parallel: int = 2,
    workdir: str | Path = ".",
    sweep_dir: str = "runs/sweeps",
    seed: int = 0,
) -> dict[str, Any]:
    """Advance the sweep as far as the session budget allows, then save and return the state."""
    t_end = time.perf_counter() + session_budget_s
    state = json.loads(state_path.read_text()) if state_path.exists() else new_state(kind, seed)
    if state["kind"] != kind:
        raise ValueError(f"{state_path} belongs to a {state['kind']} sweep")
    plan = PLANS[kind]
    log = ToolLog(state_path.with_suffix(".tools.jsonl"))
    server = build_server(workdir=workdir, sweep_dir=sweep_dir)
    use_inspection = kind == "agent"

    def save():
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2))

    async with Client(server) as client:
        if (
            state["round"] == 0
            and not state["decisions"]
            and not any(c["timesteps"] for c in state["candidates"].values())
        ):
            terms = await log.call(client, "list_reward_terms", {})
            state["terms"] = terms["terms"]
            save()
        while not state["done"]:
            left = t_end - time.perf_counter()
            if left < 25:
                break
            rnd = plan["rounds"][state["round"]]
            key = str(state["round"])
            alive = {n: c for n, c in state["candidates"].items() if c["alive"]}
            to_train = [n for n, c in alive.items() if c["timesteps"] < rnd.target]
            to_eval = [n for n, c in alive.items() if key not in c["evals"]]
            if to_train:
                batch = to_train[:parallel]
                budget_s = max(20.0, left - 20)

                async def grow(n, target=rnd.target, budget=budget_s):
                    c = state["candidates"][n]
                    out = await log.call(
                        client,
                        "train",
                        {
                            "name": c["run"],
                            "total_timesteps": plan["total"],
                            "weights": c["weights"],
                            "stop_at": target,
                            "seed": seed,
                            "session_budget_s": budget,
                        },
                    )
                    c["timesteps"] = out["timesteps"]

                await asyncio.gather(*(grow(n) for n in batch))
            elif to_eval:
                batch = to_eval[: max(parallel, 2)]

                async def score(n, key=key):
                    c = state["candidates"][n]
                    c["evals"][key] = await log.call(
                        client, "evaluate", {"run_id": c["run"], "suite": "dev"}
                    )
                    if use_inspection:
                        c["inspect"][key] = await log.call(client, "inspect", {"run_id": c["run"]})

                await asyncio.gather(*(score(n) for n in batch))
            elif state["choice"] is None or rnd.keep is not None:
                decide(state, rnd, use_inspection)
                if rnd.keep is None:
                    state["choice"] = state["decisions"][-1]["kept"][0]
                else:
                    state["round"] += 1
            else:
                chosen = state["candidates"][state["choice"]]
                state["confirm"] = await log.call(
                    client, "evaluate", {"run_id": chosen["run"], "suite": "heldout"}
                )
                state["done"] = True
            save()
    save()
    return state


def tool_stats(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    by_tool: dict[str, list[dict]] = {}
    for r in rows:
        by_tool.setdefault(r["tool"], []).append(r)
    return {
        "calls": len(rows),
        "ok": sum(r["ok"] for r in rows),
        "success_rate": (sum(r["ok"] for r in rows) / len(rows)) if rows else None,
        "by_tool": {
            t: {
                "calls": len(v),
                "ok": sum(r["ok"] for r in v),
                "mean_latency_s": sum(r["latency_s"] for r in v) / len(v),
            }
            for t, v in sorted(by_tool.items())
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m robot_learning.agents.sweep",
        description="Resumable reward-ablation sweep over the MCP lab.",
    )
    ap.add_argument("--kind", choices=sorted(PLANS), required=True)
    ap.add_argument("--state", help="state file (default experiments/sweeps/<kind>_state.json)")
    ap.add_argument("--session-budget-s", type=float, default=150.0)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--sweep-dir", default="runs/sweeps")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    state_path = Path(args.state or f"experiments/sweeps/{args.kind}_state.json")
    state = asyncio.run(
        run_session(
            args.kind,
            state_path,
            args.session_budget_s,
            args.parallel,
            sweep_dir=args.sweep_dir,
            seed=args.seed,
        )
    )
    progress = {n: c["timesteps"] for n, c in state["candidates"].items()}
    print(
        json.dumps(
            {
                "kind": args.kind,
                "round": state["round"],
                "done": state["done"],
                "choice": state["choice"],
                "steps": progress,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

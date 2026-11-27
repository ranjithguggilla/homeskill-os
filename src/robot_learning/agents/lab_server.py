"""HomeStride lab as an MCP server: train, evaluate and inspect runs through tools.

    python -m robot_learning.agents.lab_server            # stdio server for any MCP client

The sweep agent and the fixed-grid baseline both talk to it through the same tools, in-process
via ``fastmcp.Client(server)``, so the two sweeps differ only in their decisions.

Guardrails live in the tools, not in the callers: reward weights must be known terms in
[0, 10], step budgets are capped, run names are slugs inside the sweep folder, and nothing here
can start a hardware backend.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

import duckdb
import yaml
from fastmcp import FastMCP

from robot_learning.envs.command import DEFAULT_WEIGHTS

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
MAX_STEPS = 1_000_000
MAX_WEIGHT = 10.0
BASE_CONFIG = Path("configs/cpu/hs_sweep_base.yaml")


class LabError(ValueError):
    """A request the lab refuses; returned to the client as a tool error."""


def _check_name(name: str) -> str:
    if not NAME_RE.match(name):
        raise LabError(f"run name {name!r} must match {NAME_RE.pattern}")
    return name


def _check_weights(weights: dict[str, float] | None) -> dict[str, float]:
    weights = dict(weights or {})
    unknown = set(weights) - set(DEFAULT_WEIGHTS)
    if unknown:
        raise LabError(f"unknown reward terms {sorted(unknown)}; known: {sorted(DEFAULT_WEIGHTS)}")
    for k, v in weights.items():
        if not (0.0 <= float(v) <= MAX_WEIGHT):
            raise LabError(f"weight {k}={v} outside [0, {MAX_WEIGHT}]")
    return {k: float(v) for k, v in weights.items()}


def _rel(path: Path, base: Path) -> str:
    """Path relative to the lab's working folder, so ledgers and logs carry no machine paths."""
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


async def _run(cmd: list[str], cwd: Path, timeout_s: float) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd, cwd=str(cwd), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, "", f"timed out after {timeout_s:.0f}s"
    return proc.returncode, out.decode(), err.decode()


def build_server(
    workdir: str | Path = ".",
    sweep_dir: str | Path = "runs/sweeps",
    python: str = sys.executable,
    base_config: str | Path = BASE_CONFIG,
) -> FastMCP:
    workdir = Path(workdir).resolve()
    sweep_dir = (workdir / sweep_dir).resolve()
    base_config = (workdir / base_config).resolve()
    (sweep_dir / "configs").mkdir(parents=True, exist_ok=True)
    mcp = FastMCP("homestride-lab")

    @mcp.tool
    def list_reward_terms() -> dict[str, Any]:
        """Reward terms of HomeStride-v0 with their default weights (all non-negative scales)."""
        return {"terms": dict(DEFAULT_WEIGHTS), "max_weight": MAX_WEIGHT}

    @mcp.tool
    async def train(
        name: str,
        total_timesteps: int,
        weights: dict[str, float] | None = None,
        stop_at: int | None = None,
        seed: int = 0,
        session_budget_s: float = 150.0,
    ) -> dict[str, Any]:
        """Train or resume a PPO run on the sweep task with some reward weights changed.

        A run is identified by ``name``; calling again resumes it. ``stop_at`` pauses it at a
        step count below ``total_timesteps`` (grown later). Returns the run's progress.
        """
        _check_name(name)
        weights = _check_weights(weights)
        if not (0 < total_timesteps <= MAX_STEPS):
            raise LabError(f"total_timesteps must be in (0, {MAX_STEPS}]")
        if stop_at is not None and not (0 < stop_at <= total_timesteps):
            raise LabError("stop_at must be in (0, total_timesteps]")
        cfg = yaml.safe_load(base_config.read_text())
        cfg["name"] = name
        cfg["total_timesteps"] = int(total_timesteps)
        cfg.setdefault("env_kwargs", {})["weights"] = weights
        cfg_path = sweep_dir / "configs" / f"{name}.yaml"
        if cfg_path.exists() and yaml.safe_load(cfg_path.read_text()) != cfg:
            raise LabError(f"{name} already exists with a different config; pick a new name")
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=True))
        cmd = [
            python,
            "-m",
            "robot_learning.train",
            "--config",
            _rel(cfg_path, workdir),
            "--seed",
            str(seed),
            "--run-id",
            name,
            "--runs-root",
            _rel(sweep_dir, workdir),
            "--ledger",
            _rel(sweep_dir / "ledger.csv", workdir),
            "--session-budget-s",
            str(session_budget_s),
            "--hypothesis",
            f"reward sweep: weights {json.dumps(weights, sort_keys=True)}",
            "--baseline-id",
            "hs-baseline-random;hs-baseline-zero;hs-baseline-pd_hold",
        ]
        if stop_at is not None:
            cmd += ["--stop-at", str(stop_at)]
        code, _, err = await _run(cmd, workdir, session_budget_s + 120)
        if code != 0:
            raise LabError(f"training failed ({code}): {err.strip()[-400:]}")
        state = json.loads((sweep_dir / name / "state.json").read_text())
        target = stop_at or total_timesteps
        return {
            "run_id": name,
            "timesteps": state["timesteps"],
            "target": target,
            "reached_target": state["timesteps"] >= target,
            "finished": state["finished"],
            "wall_time_s": round(state["wall_time_s"], 1),
            "sessions": state["sessions"],
        }

    @mcp.tool
    async def evaluate(run_id: str, suite: str = "dev", checkpoint: str = "latest") -> dict:
        """Run the fixed scenarios of ``suite`` (dev or heldout) on a run's checkpoint."""
        _check_name(run_id)
        if suite not in ("dev", "heldout"):
            raise LabError("suite must be dev or heldout")
        if checkpoint not in ("latest", "final"):
            raise LabError("checkpoint must be latest or final")
        if not (sweep_dir / run_id / checkpoint / "model.zip").exists():
            raise LabError(f"{run_id} has no {checkpoint} checkpoint yet")
        cmd = [
            python,
            "-m",
            "robot_learning.evaluate",
            "--run",
            run_id,
            "--suite",
            suite,
            "--checkpoint",
            checkpoint,
            "--runs-root",
            _rel(sweep_dir, workdir),
        ]
        code, _, err = await _run(cmd, workdir, 900)
        if code != 0:
            raise LabError(f"evaluation failed ({code}): {err.strip()[-400:]}")
        sub = "" if checkpoint == "final" else f"eval_{checkpoint}/"
        summary = json.loads((sweep_dir / run_id / f"{sub}hs_eval_{suite}.json").read_text())
        state = json.loads((sweep_dir / run_id / "state.json").read_text())
        return {
            "run_id": run_id,
            "suite": suite,
            "timesteps": state["timesteps"],
            "dev_score": summary["dev_score"],
            "dev_score_se": summary["dev_score_se"],
            "scenarios": {
                k: {kk: v[kk] for kk in ("episodes", "successes", "mean_seconds", "rms_speed_err")}
                for k, v in summary["scenarios"].items()
            },
            "hacking_flags": summary["hacking_flags"],
            "term_shares": summary["term_shares"],
        }

    @mcp.tool
    def inspect(run_id: str, last_iterations: int = 5) -> dict[str, Any]:
        """Training health and reward-term telemetry of a run (read-only).

        Returns the mean approx KL, clip fraction and explained variance over the last few PPO
        updates, the episode-length trend (steps per iteration, least squares), the latest
        per-episode reward terms and any non-finite values seen.
        """
        _check_name(run_id)
        db = sweep_dir / run_id / "telemetry.duckdb"
        if not db.exists():
            raise LabError(f"{run_id} has no telemetry yet")
        con = duckdb.connect(str(db), read_only=True)
        try:
            tm = con.execute(
                "SELECT timesteps, ep_len_mean, approx_kl, clip_fraction, explained_variance "
                "FROM train_metrics WHERE run_id = ? ORDER BY timesteps",
                [run_id],
            ).fetchall()
            last_ts = con.execute(
                "SELECT max(timesteps) FROM train_terms WHERE run_id = ?", [run_id]
            ).fetchone()[0]
            terms = dict(
                con.execute(
                    "SELECT term, mean_per_episode FROM train_terms "
                    "WHERE run_id = ? AND timesteps = ?",
                    [run_id, last_ts],
                ).fetchall()
            )
        finally:
            con.close()
        tail = tm[-last_iterations:]

        def mean(i):
            vals = [r[i] for r in tail if r[i] is not None]
            return sum(vals) / len(vals) if vals else None

        lens = [(r[0], r[1]) for r in tm if r[1] is not None]
        slope = None
        if len(lens) >= 3:
            n = len(lens)
            mx = sum(x for x, _ in lens) / n
            my = sum(y for _, y in lens) / n
            sxx = sum((x - mx) ** 2 for x, _ in lens)
            slope = sum((x - mx) * (y - my) for x, y in lens) / sxx * 2048 if sxx else 0.0
        nonfinite = any(
            v is not None and v != v
            for r in tm
            for v in r[1:]  # NaN check
        )
        return {
            "run_id": run_id,
            "iterations": len(tm),
            "timesteps": tm[-1][0] if tm else 0,
            "ep_len_last": tm[-1][1] if tm else None,
            "ep_len_slope_per_iter": slope,
            "approx_kl": mean(2),
            "clip_fraction": mean(3),
            "explained_variance": mean(4),
            "terms_per_episode": terms,
            "nonfinite": nonfinite,
        }

    @mcp.tool
    def list_runs() -> list[dict[str, Any]]:
        """Runs in the sweep folder with their progress."""
        out = []
        for state in sorted(sweep_dir.glob("*/state.json")):
            s = json.loads(state.read_text())
            out.append(
                {
                    "run_id": state.parent.name,
                    "timesteps": s["timesteps"],
                    "finished": s["finished"],
                }
            )
        return out

    return mcp


def main() -> int:  # pragma: no cover - stdio entry point
    build_server().run()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

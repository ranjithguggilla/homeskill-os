"""Rollout and PPO throughput: sequential vs vectorised environments.

    python -m robot_learning.throughput --config configs/cpu/hs_unified_kl.yaml \
        --modes sequential,dummy1,dummy4,dummy8,subproc4,subproc8 --repeats 5

Two measurements per mode, rendering off, after a warm-up that is not timed:

* ``collect``: environment steps per second while a freshly initialised policy picks every
  action (stochastic, as in training). ``sequential`` is a plain Gymnasium loop with one policy
  call per step; ``dummyN`` steps N environments in this process with one batched policy call
  per step; ``subprocN`` runs each of the N environments in its own process.
* ``ppo``: environment steps per second of whole PPO iterations (rollout plus the 10-epoch
  update) with ``n_steps = 2048 / N``, so every mode updates on the same 2,048 samples.

The curriculum is pinned to one stage (``--stage``, default the last and most expensive one:
rough ground and pushes) so every mode steps the same kind of episode. Each repeat appends one
JSON line to ``--out``; ``summarise`` turns the lines into medians and spreads. Results from
different machines are kept apart by the ``host`` field and never pooled.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from robot_learning.common.config import TrainConfig, load_config

MODES = ("sequential", "dummy1", "dummy4", "dummy8", "subproc4", "subproc8")


def parse_mode(mode: str) -> tuple[str, int]:
    """``"dummy8"`` -> ``("dummy", 8)``; ``"sequential"`` -> ``("sequential", 1)``."""
    if mode == "sequential":
        return "sequential", 1
    for kind in ("dummy", "subproc"):
        if mode.startswith(kind) and mode[len(kind) :].isdigit():
            n = int(mode[len(kind) :])
            if n < 1:
                break
            return kind, n
    raise ValueError(f"unknown mode {mode!r}; expected sequential, dummyN or subprocN")


def _pin_stage(env, stage: int) -> None:
    cur = getattr(env, "curriculum", None)
    if cur is not None:
        cur.state.stage = stage
        cur.budget = 10**12  # never promote while benchmarking


def _make_env(cfg: TrainConfig, stage: int):
    import gymnasium as gym

    from robot_learning.policies.ppo import env_kwargs_for

    env = gym.make(cfg.env_id, **env_kwargs_for(cfg)).unwrapped
    _pin_stage(env, stage)
    return env


def _vec_env(cfg: TrainConfig, kind: str, n: int, stage: int, seed: int):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    def factory(i: int):
        def make():
            from stable_baselines3.common.monitor import Monitor

            env = Monitor(_make_env(cfg, stage))
            env.reset(seed=seed + i)
            return env

        return make

    cls = SubprocVecEnv if kind == "subproc" else DummyVecEnv
    venv = cls([factory(i) for i in range(n)])
    venv.seed(seed)
    return venv


def _policy(cfg: TrainConfig, venv):
    from robot_learning.policies.ppo import build_model

    return build_model(cfg, venv)


def collect_sps(
    cfg: TrainConfig, mode: str, warmup: int, measure: int, stage: int, seed: int
) -> float:
    """Environment steps per second of policy-driven stepping (no learning)."""
    import torch

    kind, n = parse_mode(mode)
    if kind == "sequential":
        env = _make_env(cfg, stage)
        from stable_baselines3.common.vec_env import DummyVecEnv

        model = _policy(cfg, DummyVecEnv([lambda: _make_env(cfg, stage)]))
        obs, _ = env.reset(seed=seed)

        def run(steps: int) -> None:
            nonlocal obs
            for _ in range(steps):
                with torch.no_grad():
                    action, _ = model.predict(obs, deterministic=False)
                obs, _, term, trunc, _ = env.step(action)
                if term or trunc:
                    obs, _ = env.reset()

        run(warmup)
        t0 = time.perf_counter()
        run(measure)
        dt = time.perf_counter() - t0
        env.close()
        return measure / dt
    venv = _vec_env(cfg, kind, n, stage, seed)
    model = _policy(cfg, venv)
    obs = venv.reset()

    def vrun(steps: int) -> int:
        nonlocal obs
        done = 0
        while done < steps:
            with torch.no_grad():
                action, _ = model.predict(obs, deterministic=False)
            obs, _, _, _ = venv.step(action)
            done += n
        return done

    vrun(warmup)
    t0 = time.perf_counter()
    done = vrun(measure)
    dt = time.perf_counter() - t0
    venv.close()
    return done / dt


def ppo_sps(cfg: TrainConfig, mode: str, iterations: int, stage: int, seed: int) -> float:
    """Environment steps per second of whole PPO iterations (rollout plus update)."""
    from stable_baselines3.common.vec_env import VecNormalize

    kind, n = parse_mode(mode)
    if kind == "sequential":
        kind = "dummy"  # SB3 always wraps; one env in-process is the sequential case
    venv = VecNormalize(_vec_env(cfg, kind, n, stage, seed), gamma=cfg.ppo.gamma, clip_obs=10.0)
    cfg.ppo.n_steps = max(1, 2048 // n)
    model = _policy(cfg, venv)
    per_iter = cfg.ppo.n_steps * n
    model.learn(per_iter)  # warm-up iteration, not timed
    t0 = time.perf_counter()
    model.learn(per_iter * iterations, reset_num_timesteps=False)
    dt = time.perf_counter() - t0
    venv.close()
    return per_iter * iterations / dt


def host_label() -> str:
    import os

    return f"{platform.machine()}-{os.cpu_count()}cpu-py{platform.python_version()}"


def run(
    config: str,
    modes: list[str],
    repeats: int,
    out: Path,
    warmup: int = 2048,
    measure: int = 8192,
    ppo_iterations: int = 3,
    stage: int = 4,
    seed: int = 0,
    what: tuple[str, ...] = ("collect", "ppo"),
    tag: str = "",
) -> list[dict[str, Any]]:
    import torch

    torch.set_num_threads(1)
    rows = []
    out.parent.mkdir(parents=True, exist_ok=True)
    for r in range(repeats):
        for mode in modes:
            for kind in what:
                cfg = load_config(config)
                if kind == "collect":
                    sps = collect_sps(cfg, mode, warmup, measure, stage, seed + r)
                else:
                    sps = ppo_sps(cfg, mode, ppo_iterations, stage, seed + r)
                row = {
                    "config": cfg.name + (f"+{tag}" if tag else ""),
                    "mode": mode,
                    "measure": kind,
                    "repeat": r,
                    "stage": stage,
                    "sps": round(float(sps), 2),
                    "host": host_label(),
                }
                rows.append(row)
                with open(out, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
    return rows


def summarise(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """Median, quartiles, min/max and repeat count per (host, config, measure, mode).

    Speedups are medians relative to the ``sequential`` mode of the same host, config and
    measure; a group without a sequential row gets no speedup.
    """
    groups: dict[tuple[str, str, str, str], list[float]] = {}
    for row in lines:
        key = (row["host"], row["config"], row["measure"], row["mode"])
        groups.setdefault(key, []).append(float(row["sps"]))
    out: dict[str, Any] = {}
    for (host, config, measure, mode), vals in sorted(groups.items()):
        q1, med, q3 = np.percentile(vals, [25, 50, 75]).tolist() if len(vals) > 1 else [vals[0]] * 3
        out.setdefault(host, {}).setdefault(config, {}).setdefault(measure, {})[mode] = {
            "median_sps": round(med, 1),
            "q1": round(q1, 1),
            "q3": round(q3, 1),
            "min": round(min(vals), 1),
            "max": round(max(vals), 1),
            "cv": round(statistics.pstdev(vals) / statistics.mean(vals), 4) if vals else None,
            "repeats": len(vals),
        }
    for host in out.values():
        for config in host.values():
            for measure in config.values():
                base = measure.get("sequential", {}).get("median_sps")
                for stats in measure.values():
                    stats["speedup_vs_sequential"] = (
                        round(stats["median_sps"] / base, 3) if base else None
                    )
    return out


def read_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_learning.throughput", description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="measure and append JSON lines")
    r.add_argument("--config", required=True)
    r.add_argument("--modes", default=",".join(MODES))
    r.add_argument("--repeats", type=int, default=5)
    r.add_argument("--warmup", type=int, default=2048)
    r.add_argument("--measure", type=int, default=8192)
    r.add_argument("--ppo-iterations", type=int, default=3)
    r.add_argument("--stage", type=int, default=4)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--what", default="collect,ppo")
    r.add_argument("--out", default="reports/step4/throughput_lines.jsonl")
    r.add_argument("--tag", default="", help="label kept apart in the summary, e.g. nojit")
    s = sub.add_parser("summarise", help="medians and spreads from the JSON lines")
    s.add_argument("--lines", default="reports/step4/throughput_lines.jsonl")
    s.add_argument("--out", default="reports/step4/throughput.json")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        modes = [m for m in args.modes.split(",") if m]
        for m in modes:
            parse_mode(m)
        run(
            args.config,
            modes,
            args.repeats,
            Path(args.out),
            args.warmup,
            args.measure,
            args.ppo_iterations,
            args.stage,
            args.seed,
            tuple(args.what.split(",")),
            args.tag,
        )
        return 0
    if args.cmd == "summarise":
        summary = summarise(read_lines(Path(args.lines)))
        Path(args.out).write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

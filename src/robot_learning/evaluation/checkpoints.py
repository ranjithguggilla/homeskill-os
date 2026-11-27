"""Diagnostics recomputed from saved checkpoints.

Per checkpoint: the policy's mean action standard deviation, the KL divergence from the previous
checkpoint on a fixed batch of states, and a short deterministic evaluation on the diagnostic
suite (never the nominal suite). This works even when per-update telemetry is missing, which is
why it exists: the first long runs lost their optimiser statistics to a logging bug.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from robot_learning.envs.humanoid import make_env
from robot_learning.evaluation.rollout import run_suite
from robot_learning.evaluation.scenarios import suite_seeds


def list_checkpoints(run_dir: str | Path) -> list[tuple[int, Path]]:
    run_dir = Path(run_dir)
    out = []
    for path in (run_dir / "checkpoints").glob("step_*"):
        match = re.match(r"step_(\d+)$", path.name)
        if match and (path / "model.zip").exists():
            out.append((int(match.group(1)), path))
    return sorted(out)


def collect_states(policy, seeds: list[int], max_states: int = 2000) -> np.ndarray:
    """Raw (unnormalised) observations visited by ``policy`` on ``seeds``."""
    states: list[np.ndarray] = []
    for seed in seeds:
        env = make_env(seed)
        obs, _ = env.reset(seed=seed)
        policy.reset(env, seed)
        for _ in range(env.spec.max_episode_steps):
            states.append(obs)
            obs, _, term, trunc, _ = env.step(policy(obs, env))
            if term or trunc or len(states) >= max_states:
                break
        env.close()
        if len(states) >= max_states:
            break
    return np.asarray(states)


def gaussian_params(loaded, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    obs = torch.as_tensor(loaded.normalize(states), dtype=torch.float32)
    with torch.no_grad():
        dist = loaded.model.policy.get_distribution(obs).distribution
    return dist.mean.numpy(), dist.stddev.numpy()


def diag_gaussian_kl(mu_p, sd_p, mu_q, sd_q) -> np.ndarray:
    """KL(p || q) per state for diagonal Gaussians, summed over action dimensions."""
    var_p, var_q = sd_p**2, sd_q**2
    kl = np.log(sd_q / sd_p) + (var_p + (mu_p - mu_q) ** 2) / (2 * var_q) - 0.5
    return kl.sum(axis=-1)


def checkpoint_diagnostics(run_dir: str | Path, suite: str = "diagnostic") -> pd.DataFrame:
    from robot_learning.policies.ppo import LoadedPPO

    run_dir = Path(run_dir)
    ckpts = list_checkpoints(run_dir)
    if not ckpts:
        return pd.DataFrame()
    seeds = suite_seeds(suite)
    reference = LoadedPPO(ckpts[-1][1])
    states = collect_states(reference, seeds)
    rows, prev = [], None
    for step, path in ckpts:
        loaded = LoadedPPO(path)
        mu, sd = gaussian_params(loaded, states)
        kl = float(diag_gaussian_kl(mu, sd, *prev).mean()) if prev is not None else None
        episodes = run_suite(loaded, seeds)
        rows.append(
            {
                "run_id": run_dir.name,
                "step": step,
                "action_std_mean": float(sd.mean()),
                "kl_from_previous": kl,
                "diag_return_mean": float(np.mean([e["episode_return"] for e in episodes])),
                "diag_seconds_upright": float(
                    np.mean([e["episode_length"] for e in episodes]) * 0.015
                ),
                "diag_episodes": len(episodes),
                "states": len(states),
            }
        )
        prev = (mu, sd)
    return pd.DataFrame(rows)

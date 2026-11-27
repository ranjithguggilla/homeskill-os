"""Run a policy on a list of scenario seeds and record per-episode metrics."""

from __future__ import annotations

from typing import Any

import numpy as np

from robot_learning.envs.humanoid import make_env, torso_height


def run_episode(policy, seed: int, max_steps: int | None = None) -> dict[str, Any]:
    env = make_env(seed)
    obs, _ = env.reset(seed=seed)
    policy.reset(env, seed)
    x0 = float(env.unwrapped.data.qpos[0])
    total, ctrl, steps = 0.0, 0.0, 0
    xvel: list[float] = []
    min_z = torso_height(env)
    terminated = truncated = nonfinite = False
    limit = max_steps or env.spec.max_episode_steps
    while steps < limit:
        action = policy(obs, env)
        if not np.all(np.isfinite(action)):
            nonfinite = True
            break
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        total += float(reward)
        ctrl += float(-info.get("reward_ctrl", 0.0))
        xvel.append(float(info.get("x_velocity", 0.0)))
        min_z = min(min_z, torso_height(env))
        if not np.all(np.isfinite(obs)):
            nonfinite = True
            break
        if terminated or truncated:
            break
    x1 = float(env.unwrapped.data.qpos[0])
    env.close()
    return {
        "scenario_seed": int(seed),
        "episode_return": total,
        "episode_length": int(steps),
        "fell": bool(terminated),
        "truncated": bool(truncated or (steps >= limit and not terminated)),
        "mean_x_velocity": float(np.mean(xvel)) if xvel else 0.0,
        "x_distance": x1 - x0,
        "ctrl_cost": ctrl,
        "min_torso_height": float(min_z),
        "nonfinite": nonfinite,
    }


def run_suite(policy, seeds: list[int], max_steps: int | None = None) -> list[dict[str, Any]]:
    return [run_episode(policy, s, max_steps) for s in seeds]

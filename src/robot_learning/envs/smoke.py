"""Smoke runner for Humanoid-v5.

Checks, in order: schema (shapes, dtype, bounds, documented layout), seeded determinism of
reset and step, finite values over a random rollout, actuator-to-joint mapping (a pulse on one
action index must move its own joint most), and termination (a limp body must fall below the
healthy height and terminate). Optionally writes a short video.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from robot_learning.envs.humanoid import (
    ACTION_DIM,
    HEALTHY_Z_RANGE,
    OBS_DIM,
    actuator_map,
    describe_spaces,
    is_finite,
    make_env,
    torso_height,
)


@dataclass
class SmokeReport:
    seed: int
    checks: dict[str, bool] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(self.checks.values())

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["passed"] = self.passed
        return out


def _rollout(seed: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
    env = make_env(seed)
    obs, _ = env.reset(seed=seed)
    observations, rewards = [obs], []
    for _ in range(steps):
        obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        observations.append(obs)
        rewards.append(reward)
        if terminated or truncated:
            break
    env.close()
    return np.asarray(observations), np.asarray(rewards)


def _qpos_after(env, seed: int, action: np.ndarray, steps: int) -> np.ndarray:
    env.reset(seed=seed)
    for _ in range(steps):
        env.step(action)
    return env.unwrapped.data.qpos.copy()


def check_action_mapping(seed: int = 0, pulse: float = 0.4, steps: int = 2) -> dict[str, Any]:
    """Pulse one action index at a time and confirm its mapped joint moves the most.

    The comparison is against a zero-action rollout from the same seed, so motion caused by
    gravity and contact (which is the same in both) cancels out.
    """
    env = make_env(seed)
    mapping = actuator_map(env)
    q_zero = _qpos_after(env, seed, np.zeros(ACTION_DIM, dtype=np.float32), steps)
    mismatches = []
    for i, act in enumerate(mapping):
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        action[i] = pulse
        dq = np.abs(_qpos_after(env, seed, action, steps) - q_zero)
        joint_q = [a.qpos_index for a in mapping]
        moved = joint_q[int(np.argmax(dq[joint_q]))]
        if moved != act.qpos_index:
            mismatches.append({"action_index": i, "expected": act.joint, "moved_qpos": moved})
    env.close()
    return {"n_actuators": len(mapping), "mismatches": mismatches}


def check_termination(seed: int = 0, max_steps: int = 400) -> dict[str, Any]:
    """With zero torque the body collapses; it must terminate once the torso leaves the range."""
    env = make_env(seed)
    env.reset(seed=seed)
    zero = np.zeros(ACTION_DIM, dtype=np.float32)
    for t in range(1, max_steps + 1):
        _, _, terminated, truncated, _ = env.step(zero)
        if terminated or truncated:
            z = torso_height(env)
            env.close()
            return {"terminated": bool(terminated), "step": t, "torso_z": z}
    z = torso_height(env)
    env.close()
    return {"terminated": False, "step": max_steps, "torso_z": z}


def write_video(
    path: str | Path,
    seed: int,
    steps: int = 200,
    policy=None,
    width: int = 320,
    height: int = 240,
    fps: int | None = None,
) -> int:
    """Render a short clip (random actions unless a policy callable is given)."""
    import imageio.v2 as imageio

    env = make_env(seed, render_mode="rgb_array", width=width, height=height)
    obs, _ = env.reset(seed=seed)
    fps = fps or int(round(1.0 / env.unwrapped.dt))
    if policy is not None and hasattr(policy, "reset"):
        policy.reset(env, seed)
    frames = [env.render()]
    for _ in range(steps):
        action = policy(obs, env) if policy is not None else env.action_space.sample()
        obs, _, terminated, truncated, _ = env.step(action)
        frames.append(env.render())
        if terminated or truncated:
            break
    env.close()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(path), frames, fps=fps, macro_block_size=1)
    return len(frames)


def run_smoke(seed: int = 0, steps: int = 200, video_path: str | Path | None = None) -> SmokeReport:
    report = SmokeReport(seed=seed)
    env = make_env(seed)
    schema = describe_spaces(env)
    obs, _ = env.reset(seed=seed)
    env.close()

    report.checks["obs_shape"] = schema["observation_shape"] == [OBS_DIM] and obs.shape == (
        OBS_DIM,
    )
    report.checks["action_shape"] = schema["action_shape"] == [ACTION_DIM]
    report.checks["obs_dtype_float64"] = obs.dtype == np.float64
    report.checks["layout_sums_to_obs"] = (
        sum(item["size"] for item in schema["observation_layout"]) == OBS_DIM
    )
    report.checks["action_bounds"] = bool(
        np.isclose(schema["action_low"], -0.4) and np.isclose(schema["action_high"], 0.4)
    )

    obs_a, rew_a = _rollout(seed, steps)
    obs_b, rew_b = _rollout(seed, steps)
    report.checks["seeded_determinism"] = (
        obs_a.shape == obs_b.shape and np.array_equal(obs_a, obs_b) and np.array_equal(rew_a, rew_b)
    )
    report.checks["finite_values"] = is_finite(obs_a) and is_finite(rew_a)
    obs_c, _ = _rollout(seed + 1, 5)
    report.checks["different_seed_differs"] = not np.array_equal(obs_a[0], obs_c[0])

    mapping = check_action_mapping(seed)
    report.checks["action_mapping"] = not mapping["mismatches"]
    term = check_termination(seed)
    report.checks["termination_on_fall"] = (
        term["terminated"] and term["torso_z"] < HEALTHY_Z_RANGE[0]
    )

    report.details = {
        "schema": schema,
        "rollout_steps": int(len(rew_a)),
        "obs_abs_max": float(np.abs(obs_a).max()),
        "reward_range": [float(rew_a.min()), float(rew_a.max())],
        "action_mapping": mapping,
        "termination": term,
    }
    if video_path is not None:
        try:
            from robot_learning.policies.baselines import PDStandPolicy

            report.details["video_frames"] = write_video(video_path, seed, policy=PDStandPolicy())
            report.details["video_policy"] = "pd_stand"
            report.details["video_path"] = str(video_path)
        except Exception as exc:  # rendering needs an OpenGL backend; record and move on
            report.details["video_error"] = f"{type(exc).__name__}: {exc}"
    return report

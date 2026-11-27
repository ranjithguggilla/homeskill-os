"""Gymnasium Humanoid-v5: construction, documented observation layout and action mapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

ENV_ID = "Humanoid-v5"

# Default Humanoid-v5 observation (exclude_current_positions_from_observation=True and the
# default include_* flags). Sizes follow the MuJoCo model: 24 qpos (2 x/y removed), 23 qvel,
# 13 bodies (world excluded) x 10 inertia, x 6 velocity, 17 actuated dofs, x 6 external forces.
OBS_LAYOUT: tuple[tuple[str, int, str], ...] = (
    ("qpos", 22, "torso z, torso quaternion (w,x,y,z), 17 joint angles [m, -, rad]"),
    ("qvel", 23, "torso linear (3) and angular (3) velocity, 17 joint velocities [m/s, rad/s]"),
    ("cinert", 130, "per-body inertia and mass in the centre-of-mass frame (13 bodies x 10)"),
    ("cvel", 78, "per-body com-based spatial velocity (13 bodies x 6)"),
    ("qfrc_actuator", 17, "actuator generalized forces on the 17 actuated dofs [N m]"),
    ("cfrc_ext", 78, "per-body external contact wrench (13 bodies x 6)"),
)
OBS_DIM = sum(size for _, size, _ in OBS_LAYOUT)
ACTION_DIM = 17
ACTION_LOW, ACTION_HIGH = -0.4, 0.4
HEALTHY_Z_RANGE = (1.0, 2.0)
CONTROL_DT = 0.015  # frame_skip 5 x timestep 0.003
MAX_EPISODE_STEPS = 1000


@dataclass(frozen=True)
class ActuatorMap:
    actuator: str
    joint: str
    qpos_index: int
    dof_index: int
    gear: float
    joint_range: tuple[float, float]


def make_env(seed: int | None = None, render_mode: str | None = None, **kwargs: Any) -> gym.Env:
    env = gym.make(ENV_ID, render_mode=render_mode, **kwargs)
    if seed is not None:
        env.action_space.seed(seed)
    return env


def obs_slices() -> dict[str, slice]:
    out, start = {}, 0
    for name, size, _ in OBS_LAYOUT:
        out[name] = slice(start, start + size)
        start += size
    return out


def actuator_map(env: gym.Env) -> list[ActuatorMap]:
    """Which joint each action index drives. The order is not the joint order in qpos."""
    model = env.unwrapped.model
    rows = []
    for i in range(model.nu):
        jid = int(model.actuator_trnid[i, 0])
        rows.append(
            ActuatorMap(
                actuator=model.actuator(i).name,
                joint=model.joint(jid).name,
                qpos_index=int(model.jnt_qposadr[jid]),
                dof_index=int(model.jnt_dofadr[jid]),
                gear=float(model.actuator_gear[i, 0]),
                joint_range=(float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])),
            )
        )
    return rows


def describe_spaces(env: gym.Env) -> dict[str, Any]:
    """Machine-readable schema of the environment, checked by the smoke runner and tests."""
    unwrapped = env.unwrapped
    return {
        "env_id": ENV_ID,
        "observation_shape": list(env.observation_space.shape),
        "observation_dtype": str(env.observation_space.dtype),
        "observation_layout": [
            {
                "name": n,
                "size": s,
                "slice": [obs_slices()[n].start, obs_slices()[n].stop],
                "meaning": m,
            }
            for n, s, m in OBS_LAYOUT
        ],
        "action_shape": list(env.action_space.shape),
        "action_low": float(env.action_space.low.min()),
        "action_high": float(env.action_space.high.max()),
        "actuators": [a.__dict__ for a in actuator_map(env)],
        "timestep": float(unwrapped.model.opt.timestep),
        "frame_skip": int(unwrapped.frame_skip),
        "control_dt": float(unwrapped.dt),
        "max_episode_steps": int(env.spec.max_episode_steps),
        "healthy_z_range": list(HEALTHY_Z_RANGE),
        "reward_terms": ["reward_survive", "reward_forward", "reward_ctrl", "reward_contact"],
    }


def torso_height(env: gym.Env) -> float:
    return float(env.unwrapped.data.qpos[2])


def is_finite(x: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(x)))

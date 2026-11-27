"""No-learning baselines: random actions, zero torque and a joint-space PD hold.

The PD controller reads joint angles and velocities straight from the simulator state, so it is
a privileged classical reference rather than something deployable as is. It answers a simple
question: how long does a stiff "hold the initial pose" controller keep this body upright?
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robot_learning.envs.humanoid import ACTION_DIM, ACTION_HIGH, ACTION_LOW, actuator_map


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self, env, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray, env=None) -> np.ndarray:
        return self.rng.uniform(ACTION_LOW, ACTION_HIGH, ACTION_DIM).astype(np.float32)


class ZeroPolicy:
    name = "zero"

    def reset(self, env, seed: int) -> None:
        pass

    def __call__(self, obs: np.ndarray, env=None) -> np.ndarray:
        return np.zeros(ACTION_DIM, dtype=np.float32)


@dataclass
class PDStandPolicy:
    """tau = kp (q_ref - q) - kd qdot, converted to action units through each actuator's gear."""

    # Picked from a 6 x 5 grid on tuning seeds 0-4 (reports/pd_gain_grid.csv). With low
    # damping every stiffness keeps the body up for 1.33-1.35 s because the actuators saturate;
    # heavy damping is worse. The cheapest low-damping setting is the default.
    kp: float = 50.0
    kd: float = 2.0
    name: str = "pd_stand"

    def reset(self, env, seed: int) -> None:
        mapping = actuator_map(env)
        self.qidx = np.array([a.qpos_index for a in mapping])
        self.didx = np.array([a.dof_index for a in mapping])
        self.gear = np.array([a.gear for a in mapping])
        self.q_ref = env.unwrapped.data.qpos[self.qidx].copy()

    def __call__(self, obs: np.ndarray, env=None) -> np.ndarray:
        data = env.unwrapped.data
        tau = self.kp * (self.q_ref - data.qpos[self.qidx]) - self.kd * data.qvel[self.didx]
        return np.clip(tau / self.gear, ACTION_LOW, ACTION_HIGH).astype(np.float32)


BASELINES = {"random": RandomPolicy, "zero": ZeroPolicy, "pd_stand": PDStandPolicy}

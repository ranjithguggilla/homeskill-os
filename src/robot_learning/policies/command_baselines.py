"""HomeStride baselines and the per-skill switcher.

All act in the HomeStride action units ([-1, 1], scaled to the Humanoid-v5 ctrlrange by the env).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from robot_learning.envs.command import ACTION_SCALE


class RandomCommandPolicy:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self, env, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray, env=None) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, 17).astype(np.float32)


class ZeroCommandPolicy:
    name = "zero"

    def reset(self, env, seed: int) -> None:
        pass

    def __call__(self, obs: np.ndarray, env=None) -> np.ndarray:
        return np.zeros(17, dtype=np.float32)


@dataclass
class PDHoldCommandPolicy:
    """Privileged classical reference: joint PD hold of the reset pose, reading simulator state.

    Same law and gains as the step-one PD baseline (kp 50, kd 2), ignores the command. It sets
    the floor a learned policy has to beat on standing and pushes.
    """

    kp: float = 50.0
    kd: float = 2.0
    name: str = "pd_hold"

    def reset(self, env, seed: int) -> None:
        self.env = env
        self.gear = env.model.actuator_gear[:, 0].copy()
        self.q_ref = env.data.qpos[env.qidx].copy()

    def __call__(self, obs: np.ndarray, env=None) -> np.ndarray:
        d = self.env.data
        tau = self.kp * (self.q_ref - d.qpos[self.env.qidx]) - self.kd * d.qvel[self.env.didx]
        return np.clip(tau / self.gear / ACTION_SCALE, -1.0, 1.0).astype(np.float32)


@dataclass
class SkillSwitcher:
    """Separate per-skill policies behind one interface.

    Picks the specialist whose trained command is closest to the current forward command
    (0 -> stand, 0.5 -> walk_0.5, 1.0 and above -> walk_1.0) and switches at once when the
    command changes. The specialists never saw yaw commands, pushes or rough ground.
    """

    policies: dict[float, object] = field(default_factory=dict)
    name: str = "separate"

    def reset(self, env, seed: int) -> None:
        self.env = env
        for p in self.policies.values():
            p.reset(env, seed)

    def __call__(self, obs: np.ndarray, env=None) -> np.ndarray:
        vx = float(obs[0])
        key = min(self.policies, key=lambda k: abs(k - vx))
        return self.policies[key](obs, env)


COMMAND_BASELINES = {
    "random": RandomCommandPolicy,
    "zero": ZeroCommandPolicy,
    "pd_hold": PDHoldCommandPolicy,
}

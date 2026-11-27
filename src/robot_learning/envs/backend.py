"""Robot backends and the stop conditions every backend runs through.

``SimBackend`` wraps a Gymnasium environment. ``HardwareBackend`` exists so community testers
have one place to plug in a real robot, and it refuses to start unless it is explicitly enabled
*and* a completed safety checklist file is present. Nothing in this repository sends commands to
real hardware during its own runs.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np


class StopReason(str, Enum):
    STALE_TELEMETRY = "stale_telemetry"
    INVALID_OBSERVATION = "invalid_observation"
    MISSED_DEADLINE = "missed_deadline"
    LIMIT_VIOLATION = "limit_violation"
    LOST_COMMUNICATION = "lost_communication"
    INVALID_ACTION = "invalid_action"


@dataclass
class SafetyLimits:
    action_low: float = -0.4
    action_high: float = 0.4
    max_telemetry_age_s: float = 0.05
    control_period_s: float = 0.015
    deadline_slack: float = 1.5  # a step later than period * slack counts as missed
    max_missed_deadlines: int = 3
    comm_timeout_s: float = 0.25
    min_torso_height: float = 0.6


@dataclass
class SafetyMonitor:
    """Latching stop logic. Once stopped it stays stopped until ``reset``."""

    limits: SafetyLimits = field(default_factory=SafetyLimits)
    stopped: bool = False
    reason: StopReason | None = None
    missed_deadlines: int = 0

    def reset(self) -> None:
        self.stopped, self.reason, self.missed_deadlines = False, None, 0

    def _trip(self, reason: StopReason) -> StopReason:
        if not self.stopped:
            self.stopped, self.reason = True, reason
        return self.reason

    def check(
        self,
        *,
        now: float,
        obs: np.ndarray,
        obs_stamp: float,
        action: np.ndarray,
        step_started: float,
        last_heard: float,
        torso_z: float | None = None,
    ) -> StopReason | None:
        """Return the stop reason (and latch it) or None when it is safe to apply ``action``."""
        if self.stopped:
            return self.reason
        lim = self.limits
        if now - last_heard > lim.comm_timeout_s:
            return self._trip(StopReason.LOST_COMMUNICATION)
        if now - obs_stamp > lim.max_telemetry_age_s:
            return self._trip(StopReason.STALE_TELEMETRY)
        if obs.size == 0 or not np.all(np.isfinite(obs)):
            return self._trip(StopReason.INVALID_OBSERVATION)
        if not np.all(np.isfinite(action)):
            return self._trip(StopReason.INVALID_ACTION)
        if np.any(action < lim.action_low - 1e-9) or np.any(action > lim.action_high + 1e-9):
            return self._trip(StopReason.LIMIT_VIOLATION)
        if torso_z is not None and (not math.isfinite(torso_z) or torso_z < lim.min_torso_height):
            return self._trip(StopReason.LIMIT_VIOLATION)
        if now - step_started > lim.control_period_s * lim.deadline_slack:
            self.missed_deadlines += 1
            if self.missed_deadlines >= lim.max_missed_deadlines:
                return self._trip(StopReason.MISSED_DEADLINE)
        else:
            self.missed_deadlines = 0
        return None


class RobotBackend(ABC):
    """What a policy runtime needs from a robot, simulated or real."""

    name: str = "abstract"

    @abstractmethod
    def reset(self, seed: int | None = None) -> np.ndarray: ...

    @abstractmethod
    def apply(self, action: np.ndarray) -> tuple[np.ndarray, dict]: ...

    @abstractmethod
    def safe_stop(self) -> None: ...


class SimBackend(RobotBackend):
    """Gymnasium environment behind the backend interface (validation tier S1)."""

    name = "sim"

    def __init__(self, env, monitor: SafetyMonitor | None = None):
        self.env = env
        self.monitor = monitor or SafetyMonitor()
        self.stopped_with: StopReason | None = None

    def reset(self, seed: int | None = None) -> np.ndarray:
        self.monitor.reset()
        self.stopped_with = None
        obs, _ = self.env.reset(seed=seed)
        return obs

    def apply(
        self,
        action: np.ndarray,
        *,
        obs: np.ndarray | None = None,
        now: float = 0.0,
        obs_stamp: float = 0.0,
        step_started: float = 0.0,
        last_heard: float = 0.0,
    ) -> tuple[np.ndarray, dict]:
        """Simulated time is passed in explicitly so tests can inject faults deterministically."""
        current = obs if obs is not None else np.zeros(1)
        z = float(self.env.unwrapped.data.qpos[2])
        reason = self.monitor.check(
            now=now,
            obs=current,
            obs_stamp=obs_stamp,
            action=action,
            step_started=step_started,
            last_heard=last_heard,
            torso_z=z,
        )
        if reason is not None:
            self.safe_stop()
            self.stopped_with = reason
            return current, {"stopped": True, "reason": reason.value}
        new_obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info, reward=reward, terminated=terminated, truncated=truncated, stopped=False)
        return new_obs, info

    def safe_stop(self) -> None:
        """In simulation a stop means no further commands; the episode is abandoned."""


class HardwareBackendDisabled(RuntimeError):
    pass


class HardwareBackend(RobotBackend):
    """Placeholder for community hardware testing. Disabled unless explicitly enabled.

    Enabling needs ``enable=True`` and a checklist file whose every line starting with ``[ ]``
    has been ticked to ``[x]``. See HARDWARE_TESTING.md. The transport itself is supplied by the
    tester; this class only enforces the gate and the stop conditions.
    """

    name = "hardware"

    def __init__(
        self,
        enable: bool = False,
        checklist: str | Path | None = None,
        transport=None,
        monitor: SafetyMonitor | None = None,
    ):
        if not enable:
            raise HardwareBackendDisabled("hardware backend is disabled by default")
        if checklist is None or not Path(checklist).exists():
            raise HardwareBackendDisabled("a completed safety checklist file is required")
        text = Path(checklist).read_text()
        ticked = text.count("[x]") + text.count("[X]")
        if "[ ]" in text or ticked == 0:
            raise HardwareBackendDisabled("safety checklist has unticked items")
        if transport is None:
            raise HardwareBackendDisabled("no transport supplied for the robot")
        self.transport = transport
        self.monitor = monitor or SafetyMonitor()

    def reset(self, seed: int | None = None) -> np.ndarray:  # pragma: no cover - needs hardware
        self.monitor.reset()
        return self.transport.read_observation()

    def apply(self, action: np.ndarray) -> tuple[np.ndarray, dict]:  # pragma: no cover
        raise NotImplementedError("hardware stepping is implemented by the tester's transport")

    def safe_stop(self) -> None:  # pragma: no cover
        self.transport.damp()

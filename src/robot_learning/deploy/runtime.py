"""Software-in-the-loop control loop for an exported policy (validation tier S3 on mocked timing).

The loop runs the ONNX policy against the simulator the way a robot runtime would: sensor
packets carry a measurement time, an observation pipeline assembles the 64-value input from the
newest packet of every sensor group, the safety monitor checks freshness, deadlines and limits
before each command, and every inference is timed.

Fault injection: ``delays`` holds whole control steps of delay per sensor group (the IMU group is
projected gravity plus gyro; ``base_lin_vel`` is the velocity estimate; ``joints`` is position
plus velocity; ``contacts`` the foot switches). Command and previous action are produced inside
the runtime and are never delayed.

The compensation option is the fix written for the sensor-delay incident. Joint positions that
arrive ``k`` steps late are moved forward by ``k * dt`` times their (equally late) measured
velocity, and a late gravity direction is rotated forward with the late gyro reading (in the
torso frame gravity moves as dg/dt = -w x g). Velocities, the velocity estimate and the foot
switches are passed through as they are.

Simulated time is used for freshness (``step * dt``), so results do not depend on how fast the
machine is; inference latency is real wall time and is reported separately.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from robot_learning.envs.backend import SafetyLimits, SafetyMonitor, StopReason
from robot_learning.envs.command import ACTION_SCALE, CONTROL_DT, OBS_LAYOUT, CommandHumanoidEnv

SENSOR_GROUPS: dict[str, tuple[str, ...]] = {
    "imu": ("projected_gravity", "base_ang_vel"),
    "base_lin_vel": ("base_lin_vel",),
    "joints": ("joint_pos", "joint_vel"),
    "contacts": ("foot_contact",),
}
JOINT_VEL_SCALE = 0.1  # joint_vel enters the observation scaled by 0.1 (envs/command.py)


def obs_slices() -> dict[str, slice]:
    out, i = {}, 0
    for name, n in OBS_LAYOUT:
        out[name] = slice(i, i + n)
        i += n
    return out


def rotate_gravity(g: np.ndarray, w: np.ndarray, h: float) -> np.ndarray:
    """Advance a body-frame gravity direction by ``h`` seconds at constant body rate ``w``.

    Exact rotation (Rodrigues) of g by -w*h, renormalised to the input's length.
    """
    g = np.asarray(g, dtype=float)
    theta_vec = -np.asarray(w, dtype=float) * h
    theta = float(np.linalg.norm(theta_vec))
    if theta < 1e-12:
        return g.copy()
    k = theta_vec / theta
    rotated = (
        g * np.cos(theta) + np.cross(k, g) * np.sin(theta) + k * np.dot(k, g) * (1 - np.cos(theta))
    )
    return rotated


@dataclass
class ObservationPipeline:
    """Holds the last packets per sensor group and assembles the (possibly stale) observation."""

    delays: dict[str, int] = field(default_factory=dict)
    compensate: bool = False
    dt: float = CONTROL_DT

    def __post_init__(self) -> None:
        bad = set(self.delays) - set(SENSOR_GROUPS)
        if bad:
            raise ValueError(f"unknown sensor groups {sorted(bad)}")
        if any(int(k) < 0 for k in self.delays.values()):
            raise ValueError("delays are whole control steps and cannot be negative")
        self.slices = obs_slices()
        depth = max([0, *self.delays.values()]) + 1
        self.history: deque[tuple[float, np.ndarray]] = deque(maxlen=depth)

    def reset(self) -> None:
        self.history.clear()

    def push(self, stamp: float, measured: np.ndarray) -> tuple[np.ndarray, float]:
        """Add the newest measurement; return the policy input and its oldest sensor stamp."""
        self.history.append((stamp, np.asarray(measured, dtype=float).copy()))
        out = self.history[-1][1].copy()
        oldest = stamp
        for group, k in self.delays.items():
            k = int(k)
            if k == 0:
                continue
            idx = max(0, len(self.history) - 1 - k)
            old_stamp, old = self.history[idx]
            lag_steps = len(self.history) - 1 - idx
            oldest = min(oldest, old_stamp)
            for name in SENSOR_GROUPS[group]:
                sl = self.slices[name]
                out[sl] = old[sl]
            if self.compensate and lag_steps:
                h = lag_steps * self.dt
                if group == "joints":
                    pos, vel = self.slices["joint_pos"], self.slices["joint_vel"]
                    out[pos] = old[pos] + h * old[vel] / JOINT_VEL_SCALE
                elif group == "imu":
                    g, w = self.slices["projected_gravity"], self.slices["base_ang_vel"]
                    out[g] = rotate_gravity(old[g], old[w], h)
        return out, oldest


@dataclass
class LoopResult:
    scenario: str
    seed: int
    steps: int
    seconds: float
    fell: bool
    stop_reason: str | None
    success: bool
    latencies_ms: list[float]
    z_abs_mean: dict[str, float]
    clipped_frac: float
    episode: dict[str, Any]

    def row(self) -> dict[str, Any]:
        lat = np.asarray(self.latencies_ms) if self.latencies_ms else np.zeros(1)
        return {
            "scenario": self.scenario,
            "scenario_seed": self.seed,
            "steps": self.steps,
            "seconds": self.seconds,
            "fell": self.fell,
            "stop_reason": self.stop_reason,
            "success": self.success,
            "lat_p50_ms": float(np.percentile(lat, 50)),
            "lat_p99_ms": float(np.percentile(lat, 99)),
            "lat_max_ms": float(lat.max()),
            "clipped_frac": self.clipped_frac,
            **{f"z_{k}": v for k, v in self.z_abs_mean.items()},
        }


class DriftTracker:
    """Mean |z| per observation block against the frozen training normalisation."""

    def __init__(self, mean: np.ndarray, var: np.ndarray, eps: float, clip: float):
        self.mean, self.std = np.asarray(mean), np.sqrt(np.asarray(var) + eps)
        self.clip = clip
        self.slices = obs_slices()
        self.sum_abs = np.zeros_like(self.mean)
        self.clipped = 0
        self.n = 0

    def update(self, obs: np.ndarray) -> None:
        z = (np.asarray(obs) - self.mean) / self.std
        self.sum_abs += np.abs(z)
        self.clipped += int(np.sum(np.abs(z) > self.clip))
        self.n += 1

    def summary(self) -> tuple[dict[str, float], float]:
        if not self.n:
            return {}, 0.0
        avg = self.sum_abs / self.n
        blocks = {name: float(avg[sl].mean()) for name, sl in self.slices.items()}
        return blocks, self.clipped / (self.n * len(self.mean))


def run_episode(
    policy,
    env: CommandHumanoidEnv,
    scenario: str,
    seed: int,
    pipeline: ObservationPipeline | None = None,
    limits: SafetyLimits | None = None,
    drift: DriftTracker | None = None,
    sketch=None,
) -> LoopResult:
    """One held-out scenario episode through the runtime path.

    The env's own sensor model stays nominal; delays come from ``pipeline``. The safety monitor
    sees sim time, the oldest sensor stamp in the input and the scaled motor command. Success
    uses the same rule as the held-out evaluator, computed on the env's episode record.
    """
    from robot_learning.evaluation.command_eval import build_scenario, success

    pipeline = pipeline or ObservationPipeline()
    monitor = SafetyMonitor(limits or SafetyLimits())
    env.scenario = build_scenario(scenario, seed)
    measured, _ = env.reset(seed=seed)
    pipeline.reset()
    policy.reset(env, seed)
    cmd = env.command
    steps, fell, reason = 0, False, None
    latencies: list[float] = []
    vx, cmd_v, err_mask_rows = [], [], []
    while True:
        now = steps * CONTROL_DT
        obs, stamp = pipeline.push(now, measured)
        # command and previous action come from the runtime itself, never late
        sl = pipeline.slices
        obs[sl["command"]] = measured[sl["command"]]
        obs[sl["prev_action"]] = measured[sl["prev_action"]]
        if drift is not None:
            drift.update(obs)
        t0 = time.perf_counter()
        action = np.asarray(policy(obs, env), dtype=float)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)
        if sketch is not None:
            sketch.add(lat_ms)
        stop = monitor.check(
            now=now,
            obs=obs,
            obs_stamp=stamp,
            action=np.clip(action, -1, 1) * ACTION_SCALE,
            step_started=now,  # sim time: inference counts as instantaneous
            last_heard=now,
            torso_z=None,
        )
        if stop is not None:
            reason = stop.value
            break
        cmd = env.command
        measured, _, term, trunc, info = env.step(action)
        steps += 1
        vx.append(info["v_forward"])
        cmd_v.append(cmd[0])
        err_mask_rows.append(steps)
        if term:
            fell = True
        if term or trunc:
            break
    sc = env.active
    episode = {
        "scenario": scenario,
        "steps": steps,
        "fell": fell,
        "nonfinite": False,
        **_speed_stats(np.array(vx), np.array(cmd_v), sc),
    }
    ok = reason is None and success(episode, sc.max_steps)
    blocks, clipped = drift.summary() if drift is not None else ({}, 0.0)
    return LoopResult(
        scenario,
        int(seed),
        steps,
        steps * CONTROL_DT,
        fell,
        reason,
        bool(ok),
        latencies,
        blocks,
        clipped,
        episode,
    )


def _speed_stats(vx: np.ndarray, cmd_v: np.ndarray, sc) -> dict[str, float]:
    """RMS forward-speed error with the held-out evaluator's one-second mask per segment."""
    n = len(vx)
    starts = [s.start_step for s in sc.segments]
    mask = np.zeros(n, dtype=bool)
    seg_rms = []
    for i, st in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else sc.max_steps
        lo, hi = st + int(round(1.0 / CONTROL_DT)), min(end, n)
        if hi > lo:
            mask[lo:hi] = True
            seg_rms.append(float(np.sqrt(np.mean((vx[lo:hi] - cmd_v[lo:hi]) ** 2))))
    err = vx - cmd_v if n else np.zeros(0)
    rms = float(np.sqrt(np.mean(err[mask] ** 2))) if mask.any() else float("nan")
    tail = int(round(2.0 / CONTROL_DT))
    return {
        "rms_speed_err": rms,
        "max_segment_rms": float(np.nanmax(seg_rms)) if seg_rms else float("nan"),
        "end_speed": float(np.abs(vx[-tail:]).max()) if n else float("nan"),
        "rms_yaw_err": float("nan"),
        "aerial_per_s": 0.0,
    }


STOP_REASONS = tuple(r.value for r in StopReason)

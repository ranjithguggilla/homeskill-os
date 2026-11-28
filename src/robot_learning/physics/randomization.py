"""Reality-gap model for HomeStride: dynamics and sensing parameters, sampled per episode.

Every parameter has a training range and a held-out band that sits outside it on both sides, so
"held-out" means values the randomised policy never saw, not just new seeds. The nominal value
(1.0 for scales, 0 for offsets) is inside every training range.

Dynamics
    mass_scale        all body masses scaled together; each body's inertia tensor is scaled by
                      the same factor (uniform density change keeps mass and inertia consistent)
    mass_jitter       independent per-body scale spread on top of mass_scale (half width)
    payload_kg        extra mass rigidly attached at the torso centre of mass, modelled as a
                      solid 0.1 m sphere so the torso inertia grows with it
    friction_scale    sliding friction of the foot-floor contact. MuJoCo uses the larger of the
                      two geoms' coefficients, so every geom is scaled together; scaling only
                      the floor (the first version) had no effect below 1.0, which the system
                      identification sensitivity check caught before any randomised run
                      finished
    damping_scale     joint damping of every actuated dof
    strength_scale    actuator gear (torque per unit command)
    motor_tau_s       first-order actuator response time constant; 0 is the instant response
                      of the stock model

Sensing (applied to the deployable observation only, never to the reward)
    imu_noise         std of white noise on projected gravity and gyro, in their own units
    joint_noise       std of white noise on joint angle [rad] (velocity gets 10x, pre-scaling)
    gyro_bias         per-episode constant gyro offset drawn in [-b, b] per axis [rad/s]
    obs_delay_steps   whole control steps between measurement and policy input (15 ms each)

Sampled parameters and the sampling seed are returned so every episode can be reproduced and
analysed later.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

import mujoco
import numpy as np

PARAMS = (
    "mass_scale",
    "mass_jitter",
    "payload_kg",
    "friction_scale",
    "damping_scale",
    "strength_scale",
    "motor_tau_s",
    "imu_noise",
    "joint_noise",
    "gyro_bias",
    "obs_delay_steps",
)
NOMINAL: dict[str, float] = {
    "mass_scale": 1.0,
    "mass_jitter": 0.0,
    "payload_kg": 0.0,
    "friction_scale": 1.0,
    "damping_scale": 1.0,
    "strength_scale": 1.0,
    "motor_tau_s": 0.0,
    "imu_noise": 0.0,
    "joint_noise": 0.0,
    "gyro_bias": 0.0,
    "obs_delay_steps": 0.0,
}

# (low, high) for training. Integer parameters are rounded after sampling.
TRAIN_RANGES: dict[str, tuple[float, float]] = {
    "mass_scale": (0.9, 1.1),
    "mass_jitter": (0.0, 0.05),
    "payload_kg": (0.0, 3.0),
    "friction_scale": (0.6, 1.4),
    "damping_scale": (0.7, 1.3),
    "strength_scale": (0.9, 1.1),
    "motor_tau_s": (0.0, 0.02),
    "imu_noise": (0.0, 0.03),
    "joint_noise": (0.0, 0.01),
    "gyro_bias": (0.0, 0.03),
    "obs_delay_steps": (0.0, 1.0),
}
# Held-out bands: (outer low, outer high). Values are drawn from [outer_low, train_low) or
# (train_high, outer_high], whichever side a coin flip picks; one-sided parameters (those whose
# training range starts at the nominal 0) only have the upper band.
HELDOUT_BANDS: dict[str, tuple[float, float]] = {
    "mass_scale": (0.8, 1.2),
    "mass_jitter": (0.0, 0.08),
    "payload_kg": (0.0, 5.0),
    "friction_scale": (0.35, 1.8),
    "damping_scale": (0.5, 1.6),
    "strength_scale": (0.8, 1.2),
    "motor_tau_s": (0.0, 0.04),
    "imu_noise": (0.0, 0.06),
    "joint_noise": (0.0, 0.02),
    "gyro_bias": (0.0, 0.06),
    "obs_delay_steps": (0.0, 2.0),
}
INTEGER = {"obs_delay_steps"}
ONE_SIDED = {k for k, (lo, _) in TRAIN_RANGES.items() if lo == NOMINAL[k]}


@dataclass
class Dynamics:
    """One sampled set of parameters plus the seed that produced it."""

    values: dict[str, float] = field(default_factory=lambda: dict(NOMINAL))
    seed: int | None = None
    source: str = "nominal"  # nominal, train, heldout, or fixed (set by hand)

    def __post_init__(self) -> None:
        unknown = set(self.values) - set(PARAMS)
        if unknown:
            raise ValueError(f"unknown dynamics parameters {sorted(unknown)}")
        self.values = {**NOMINAL, **self.values}

    def __getitem__(self, key: str) -> float:
        return self.values[key]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def is_nominal(self) -> bool:
        return all(self.values[k] == NOMINAL[k] for k in PARAMS)


def sample(
    rng: np.random.Generator,
    which: str = "train",
    only: tuple[str, ...] | None = None,
    seed: int | None = None,
) -> Dynamics:
    """Draw every parameter (or only ``only``, the rest nominal) from the train range or the
    held-out band."""
    if which not in ("train", "heldout"):
        raise ValueError("which must be 'train' or 'heldout'")
    keys = only or PARAMS
    vals = dict(NOMINAL)
    for k in keys:
        lo, hi = TRAIN_RANGES[k]
        if which == "train":
            v = rng.uniform(lo, hi)
        else:
            olo, ohi = HELDOUT_BANDS[k]
            upper = k in ONE_SIDED or rng.random() < 0.5
            v = rng.uniform(hi, ohi) if upper else rng.uniform(olo, lo)
            if k in INTEGER:
                v = max(v, hi + 0.5)  # the rounded value must leave the training range
        vals[k] = float(round(v)) if k in INTEGER else float(v)
    return Dynamics(vals, seed, which)


def in_train_range(d: Dynamics) -> dict[str, bool]:
    out = {}
    for k in PARAMS:
        lo, hi = TRAIN_RANGES[k]
        out[k] = lo - 1e-12 <= d[k] <= hi + 1e-12
    return out


# --------------------------------------------------------------------------------------------
# Applying dynamics to a MuJoCo model
# --------------------------------------------------------------------------------------------


@dataclass
class NominalModel:
    """Copies of every model field this module touches, taken once from the clean model."""

    body_mass: np.ndarray
    body_inertia: np.ndarray
    geom_friction: np.ndarray
    dof_damping: np.ndarray
    actuator_gear: np.ndarray

    @classmethod
    def capture(cls, model: mujoco.MjModel) -> NominalModel:
        return cls(
            model.body_mass.copy(),
            model.body_inertia.copy(),
            model.geom_friction.copy(),
            model.dof_damping.copy(),
            model.actuator_gear.copy(),
        )

    def restore(self, model: mujoco.MjModel) -> None:
        model.body_mass[:] = self.body_mass
        model.body_inertia[:] = self.body_inertia
        model.geom_friction[:] = self.geom_friction
        model.dof_damping[:] = self.dof_damping
        model.actuator_gear[:] = self.actuator_gear


def apply(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    nominal: NominalModel,
    d: Dynamics,
    *,
    torso: int,
    floor: int,
    dofs: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Write ``d`` into ``model`` (starting from the nominal copy) and return derived numbers.

    Per-body jitter is drawn from ``rng`` so it is reproducible from the episode seed.
    """
    nominal.restore(model)
    nb = model.nbody
    scale = np.full(nb, d["mass_scale"])
    if d["mass_jitter"] > 0:
        scale *= rng.uniform(1 - d["mass_jitter"], 1 + d["mass_jitter"], nb)
    scale[0] = 1.0  # world body
    model.body_mass[:] = nominal.body_mass * scale
    model.body_inertia[:] = nominal.body_inertia * scale[:, None]
    if d["payload_kg"] > 0:
        p = d["payload_kg"]
        model.body_mass[torso] += p
        model.body_inertia[torso] += 0.4 * p * 0.1**2  # solid sphere, radius 0.1 m, at the COM
    model.geom_friction[:, 0] = nominal.geom_friction[:, 0] * d["friction_scale"]
    model.dof_damping[dofs] = nominal.dof_damping[dofs] * d["damping_scale"]
    model.actuator_gear[:, 0] = nominal.actuator_gear[:, 0] * d["strength_scale"]
    mujoco.mj_setConst(model, data)
    return {
        "total_mass": float(model.body_mass.sum()),
        "nominal_mass": float(nominal.body_mass.sum()),
    }


def inertia_consistent(model: mujoco.MjModel) -> bool:
    """Every body with mass has positive principal moments satisfying the triangle inequality."""
    for b in range(1, model.nbody):
        if model.body_mass[b] <= 0:
            continue
        a, bb, c = sorted(model.body_inertia[b])
        if a <= 0 or a + bb < c * (1 - 1e-9):
            return False
    return True


# --------------------------------------------------------------------------------------------
# Actuator response and sensing
# --------------------------------------------------------------------------------------------


class ActuatorLag:
    """First-order response: u += (dt / (tau + dt)) * (command - u). tau = 0 passes through."""

    def __init__(self, tau_s: float, dt: float, n: int):
        self.alpha = 1.0 if tau_s <= 0 else dt / (tau_s + dt)
        self.u = np.zeros(n)

    def __call__(self, command: np.ndarray) -> np.ndarray:
        self.u = self.u + self.alpha * (np.asarray(command, dtype=float) - self.u)
        return self.u.copy()


class SensorModel:
    """Noise, gyro bias and whole-step delay on the deployable observation.

    ``slices`` maps observation block names to slices (from the env's layout). The command,
    previous action and contact flags are passed through untouched: the command is the
    operator's input, the previous action is the robot's own memory, contacts are binary.
    """

    def __init__(
        self,
        d: Dynamics,
        slices: dict[str, slice],
        rng: np.random.Generator,
    ):
        self.d, self.slices, self.rng = d, slices, rng
        self.bias = rng.uniform(-d["gyro_bias"], d["gyro_bias"], 3) if d["gyro_bias"] > 0 else 0.0
        self.delay = int(d["obs_delay_steps"])
        self.buf: deque[np.ndarray] = deque(maxlen=self.delay + 1)

    @property
    def active(self) -> bool:
        return not all(
            self.d[k] == 0 for k in ("imu_noise", "joint_noise", "gyro_bias", "obs_delay_steps")
        )

    def corrupt(self, obs: np.ndarray) -> np.ndarray:
        o = obs.copy()
        s = self.slices
        imu = self.d["imu_noise"]
        if imu > 0:
            o[s["projected_gravity"]] += self.rng.normal(0, imu, 3)
            o[s["base_ang_vel"]] += self.rng.normal(0, imu, 3)
        o[s["base_ang_vel"]] += self.bias
        jn = self.d["joint_noise"]
        if jn > 0:
            n = o[s["joint_pos"]].shape[0]
            o[s["joint_pos"]] += self.rng.normal(0, jn, n)
            o[s["joint_vel"]] += self.rng.normal(0, jn, n)  # 10x in rad/s, times the 0.1 scale
        return o

    def __call__(self, obs: np.ndarray, *, reset: bool = False) -> np.ndarray:
        """Corrupt the newest measurement and return the one ``delay`` steps old.

        The pass-through blocks (command, previous action) are always the current ones, since
        they are not measured.
        """
        measured = self.corrupt(obs)
        if reset:
            self.buf.clear()
            for _ in range(self.delay + 1):
                self.buf.append(measured)
        else:
            self.buf.append(measured)
        out = self.buf[0].copy()
        for key in ("command", "prev_action"):
            out[self.slices[key]] = obs[self.slices[key]]
        return out

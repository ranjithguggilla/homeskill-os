"""HomeStride command-conditioned humanoid: deployable observations, logged reward terms.

The physics is the Gymnasium Humanoid-v5 body (same joints, actuators, timestep and frame skip),
with two changes to the model file: the floor is a height field, so uneven terrain can be switched
on without swapping models mid-run, and the torso carries no extra sensors. Everything else
(observation, reward, commands, curriculum, pushes) is defined here.

Observation (64 values, all things a real robot can measure or estimate):

    command            2   target forward speed [m/s] and yaw rate [rad/s]
    projected_gravity  3   gravity direction in the torso frame (IMU)
    base_ang_vel       3   torso angular velocity in the torso frame (gyro)
    base_lin_vel       3   torso linear velocity in the torso frame. Simulator value for now,
                           labelled an estimate; the estimator replaces it in the sensing step.
    joint_pos         17   joint angles minus the reset pose, in action order [rad]
    joint_vel         17   joint velocities in action order, scaled by 0.1 [rad/s]
    prev_action       17   last action in normalised units [-1, 1]
    foot_contact       2   right and left foot touching the floor (0 or 1)

No torso height, no world position and no simulator-only contact forces go into the policy.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from gymnasium.envs.mujoco.humanoid_v5 import HumanoidEnv

from robot_learning.physics import randomization as rz

ENV_ID = "HomeStride-v0"
CONTROL_DT = 0.015
ACTION_SCALE = 0.4  # Humanoid-v5 ctrlrange is [-0.4, 0.4]; the policy acts in [-1, 1]
OBS_LAYOUT: tuple[tuple[str, int], ...] = (
    ("command", 2),
    ("projected_gravity", 3),
    ("base_ang_vel", 3),
    ("base_lin_vel", 3),
    ("joint_pos", 17),
    ("joint_vel", 17),
    ("prev_action", 17),
    ("foot_contact", 2),
)
OBS_DIM = sum(n for _, n in OBS_LAYOUT)
FEET = ("right_foot", "left_foot")
TERRAIN_SIZE = 30.0  # half extent of the height field [m]
TERRAIN_CELLS = 240

# Default reward weights. Positive terms are rewards, the rest are penalties; the sign is applied
# in ``reward_terms`` so every weight here is a non-negative scale that a sweep can zero out.
DEFAULT_WEIGHTS: dict[str, float] = {
    "alive": 1.0,
    "lin_track": 1.5,
    "yaw_track": 0.5,
    "upright": 1.0,
    "smooth": 0.02,
    "effort": 0.02,
    "slip": 0.2,
    "collision": 0.5,
    "limits": 1.0,
    "air_time": 1.0,
}
TRACK_SIGMA2 = 0.25  # exp(-err^2 / sigma^2) tracking kernel
AIR_TIME_TARGET = 0.3  # seconds of swing that earn a positive touchdown reward
MOVING = 0.1  # commands slower than this count as "stand"


@dataclass
class CommandSegment:
    start_step: int
    vx: float
    yaw_rate: float


@dataclass
class Push:
    step: int
    force: tuple[float, float]  # world x, y [N]
    duration_steps: int = 7  # about 0.1 s


@dataclass
class Scenario:
    """A fully specified episode: command schedule, pushes, terrain and length."""

    segments: list[CommandSegment]
    max_steps: int = 1000
    pushes: list[Push] = field(default_factory=list)
    terrain_amplitude: float = 0.0
    stage: str = ""

    def command_at(self, step: int) -> tuple[float, float]:
        current = self.segments[0]
        for seg in self.segments:
            if step >= seg.start_step:
                current = seg
        return current.vx, current.yaw_rate


def _model_xml() -> Path:
    """Humanoid-v5 model file with the floor plane swapped for a height field."""
    src = Path(gym.__file__).parent / "envs/mujoco/assets/humanoid.xml"
    text = src.read_text()
    plane = next(line for line in text.splitlines() if 'name="floor"' in line and "<geom" in line)
    hfield_geom = (
        '        <geom condim="3" friction="1 .1 .1" material="MatPlane" name="floor" '
        'pos="0 0 0" rgba="0.8 0.9 0.8 1" type="hfield" hfield="terrain"/>'
    )
    text = text.replace(plane, hfield_geom)
    asset = (
        f'        <hfield name="terrain" nrow="{TERRAIN_CELLS}" ncol="{TERRAIN_CELLS}" '
        f'size="{TERRAIN_SIZE} {TERRAIN_SIZE} 0.1 0.5"/>\n    </asset>'
    )
    text = text.replace("    </asset>", asset, 1)
    uid = os.getuid() if hasattr(os, "getuid") else 0
    out_dir = Path(tempfile.gettempdir()) / f"homestride-{uid}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "humanoid_hfield.xml"
    if not out.exists() or out.read_text() != text:
        out.write_text(text)
    return out


def terrain_heights(seed: int, amplitude: float, cells: int = TERRAIN_CELLS) -> np.ndarray:
    """Smooth random bumps in [0, 1] (scaled by the field's 0.1 m max height) around the start.

    Uses OpenSimplex noise at a 1.5 m feature size. The 2 m around the start position stays flat
    so every episode begins on level ground.
    """
    from opensimplex import OpenSimplex

    if amplitude <= 0:
        return np.zeros((cells, cells))
    noise = OpenSimplex(seed=int(seed) % (2**31))
    coords = np.linspace(-TERRAIN_SIZE, TERRAIN_SIZE, cells)
    grid = noise.noise2array(coords / 1.5, coords / 1.5)  # shape (y, x), values in [-1, 1]
    heights = (grid + 1.0) / 2.0 * (amplitude / 0.1)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    flat = np.clip((np.hypot(xx, yy) - 1.0) / 1.0, 0.0, 1.0)
    return np.clip(heights * flat, 0.0, 1.0)


# --------------------------------------------------------------------------------------------
# Command sampling and the curriculum
# --------------------------------------------------------------------------------------------

STAGES: tuple[dict[str, Any], ...] = (
    {"name": "stand", "vx": [0.0], "yaw": [0.0], "changes": False, "terrain": 0.0, "push": 0.0},
    {
        "name": "slow_walk",
        "vx": [0.0, 0.5],
        "yaw": [0.0],
        "changes": False,
        "terrain": 0.0,
        "push": 0.0,
    },
    {
        "name": "command_changes",
        "vx": [0.0, 0.5],
        "yaw": [-0.5, 0.0, 0.5],
        "changes": True,
        "terrain": 0.0,
        "push": 0.0,
    },
    {
        "name": "faster",
        "vx": [0.0, 0.5, 1.0, 1.5],
        "yaw": [-0.5, 0.0, 0.5],
        "changes": True,
        "terrain": 0.0,
        "push": 0.0,
    },
    {
        "name": "rough_and_push",
        "vx": [0.0, 0.5, 1.0, 1.5],
        "yaw": [-0.5, 0.0, 0.5],
        "changes": True,
        "terrain": 0.03,
        "push": 120.0,
    },
)
STAGE_NAMES = tuple(s["name"] for s in STAGES)

SKILLS: dict[str, dict[str, Any]] = {
    # separate per-skill policies: one fixed command each, no curriculum
    "stand": {"vx": [0.0], "yaw": [0.0], "changes": False, "terrain": 0.0, "push": 0.0},
    "walk_0.5": {"vx": [0.5], "yaw": [0.0], "changes": False, "terrain": 0.0, "push": 0.0},
    "walk_1.0": {"vx": [1.0], "yaw": [0.0], "changes": False, "terrain": 0.0, "push": 0.0},
    # the short task used by the reward and update-size sweeps
    "mixed_slow": {"vx": [0.0, 0.5], "yaw": [0.0], "changes": False, "terrain": 0.0, "push": 0.0},
}


def sample_scenario(rng: np.random.Generator, spec: dict[str, Any], max_steps: int) -> Scenario:
    def pick(key):
        return float(rng.choice(spec[key]))

    segments = [CommandSegment(0, pick("vx"), pick("yaw"))]
    if spec["changes"]:
        step = 0
        while True:
            step += int(rng.integers(130, 270))  # 2 to 4 s between command changes
            if step >= max_steps:
                break
            segments.append(CommandSegment(step, pick("vx"), pick("yaw")))
    pushes = []
    if spec["push"] > 0 and rng.random() < 0.5:
        angle = rng.uniform(0, 2 * np.pi)
        mag = rng.uniform(0.3, 1.0) * spec["push"]
        lo = min(150, max_steps // 3)
        at = int(rng.integers(lo, max(lo + 1, max_steps - 100)))
        pushes.append(Push(at, (mag * np.cos(angle), mag * np.sin(angle))))
    terrain = spec["terrain"] * float(rng.random() < 0.5)
    return Scenario(segments, max_steps, pushes, terrain, spec.get("name", ""))


@dataclass
class CurriculumState:
    stage: int = 0
    stage_steps: int = 0
    total_steps: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)  # promotions with reasons
    recent: list[dict[str, float]] = field(default_factory=list)  # last episodes in stage


class Curriculum:
    """Stand, slow walk, command changes, faster commands, rough ground with pushes.

    Promotion is earned when the last ``window`` episodes of the current stage survive at least
    ``survive_frac`` of their length on average and track speed with RMS error under
    ``rms_ok``. If a stage uses up its share of the step budget without earning promotion, it is
    promoted anyway and the history says "forced", so reports can tell the two apart. Half of the
    episodes keep sampling from earlier stages so earlier skills are rehearsed.
    """

    def __init__(
        self,
        total_timesteps: int,
        window: int = 20,
        survive_frac: float = 0.6,
        rms_ok: float = 0.35,
        rehearse: float = 0.5,
    ):
        self.budget = max(1, total_timesteps // len(STAGES))
        self.window, self.survive_frac, self.rms_ok = window, survive_frac, rms_ok
        self.rehearse = rehearse
        self.state = CurriculumState()

    @property
    def stage_name(self) -> str:
        return STAGE_NAMES[self.state.stage]

    def spec(self, rng: np.random.Generator) -> dict[str, Any]:
        s = self.state.stage
        if s > 0 and rng.random() < self.rehearse:
            return STAGES[int(rng.integers(0, s))]
        return STAGES[s]

    def record(self, episode: dict[str, float], stage_of_episode: str) -> None:
        st = self.state
        st.stage_steps += int(episode["length"])
        st.total_steps += int(episode["length"])
        if stage_of_episode == self.stage_name:
            st.recent = (st.recent + [episode])[-self.window :]
        if st.stage >= len(STAGES) - 1:
            return
        earned = len(st.recent) >= self.window and (
            np.mean([e["survive_frac"] for e in st.recent]) >= self.survive_frac
            and np.mean([e["rms_speed_err"] for e in st.recent]) <= self.rms_ok
        )
        forced = st.stage_steps >= self.budget
        if earned or forced:
            st.history.append(
                {
                    "from": self.stage_name,
                    "to": STAGE_NAMES[st.stage + 1],
                    "at_total_steps": st.total_steps,
                    "reason": "earned" if earned else "forced",
                }
            )
            st.stage += 1
            st.stage_steps = 0
            st.recent = []

    def to_dict(self) -> dict[str, Any]:
        return dict(self.state.__dict__)

    def load(self, d: dict[str, Any]) -> None:
        self.state = CurriculumState(**d)


# --------------------------------------------------------------------------------------------
# The environment
# --------------------------------------------------------------------------------------------


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of a (w, x, y, z) quaternion. Normalises first: Humanoid-v5's reset
    noise is added to qpos directly, so the torso quaternion starts slightly off unit length."""
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


class CommandHumanoidEnv(gym.Env):
    """Command-conditioned humanoid on the Humanoid-v5 body.

    ``mode`` picks how commands are drawn during training: ``unified`` (the curriculum),
    one of ``SKILLS`` (a fixed task), or ``scenario`` (the caller sets ``self.scenario`` before
    each reset, which is how evaluation runs fixed held-out episodes).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": int(round(1 / CONTROL_DT))}

    def __init__(
        self,
        mode: str = "unified",
        weights: dict[str, float] | None = None,
        max_steps: int = 1000,
        total_timesteps: int = 1_000_000,
        render_mode: str | None = None,
        reset_noise_scale: float = 1e-2,
        randomize: str | None = None,
        randomize_only: list[str] | None = None,
    ):
        if mode not in ("unified", "scenario", *SKILLS):
            raise ValueError(f"unknown mode {mode!r}")
        unknown = set(weights or {}) - set(DEFAULT_WEIGHTS)
        if unknown:
            raise ValueError(f"unknown reward terms {sorted(unknown)}")
        if randomize not in (None, "train", "heldout"):
            raise ValueError("randomize must be None, 'train' or 'heldout'")
        bad = set(randomize_only or []) - set(rz.PARAMS)
        if bad:
            raise ValueError(f"unknown dynamics parameters {sorted(bad)}")
        self.randomize = randomize
        self.randomize_only = tuple(randomize_only) if randomize_only else None
        # Evaluation sets ``env.dynamics`` before reset to pin one parameter set per episode;
        # when it is None and ``randomize`` is set, every reset draws a fresh set.
        self.dynamics: rz.Dynamics | None = None
        self.mode = mode
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.inner = HumanoidEnv(
            xml_file=str(_model_xml()),
            terminate_when_unhealthy=True,
            healthy_z_range=(1.0, 2.0),
            reset_noise_scale=reset_noise_scale,
            render_mode=render_mode,
        )
        self.model, self.data = self.inner.model, self.inner.data
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float64)
        self.action_space = spaces.Box(-1.0, 1.0, (self.model.nu,), np.float32)
        self.curriculum = Curriculum(total_timesteps) if mode == "unified" else None
        self.scenario: Scenario | None = None
        self._setup_indices()
        self._rng = np.random.default_rng()
        self.nominal_model = rz.NominalModel.capture(self.model)
        offsets = np.cumsum([0] + [n for _, n in OBS_LAYOUT])
        self.obs_slices = {
            name: slice(int(offsets[i]), int(offsets[i + 1]))
            for i, (name, _) in enumerate(OBS_LAYOUT)
        }
        self.active_dynamics = rz.Dynamics()
        self.sensor: rz.SensorModel | None = None
        self.lag: rz.ActuatorLag | None = None

    # ---- model bookkeeping ---------------------------------------------------------------
    def _setup_indices(self) -> None:
        m = self.model
        jids = m.actuator_trnid[:, 0]
        self.qidx = m.jnt_qposadr[jids].astype(int)
        self.didx = m.jnt_dofadr[jids].astype(int)
        self.joint_range = m.jnt_range[jids].copy()
        self.torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.foot_geoms = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f) for f in FEET]
        self.foot_bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f) for f in FEET]
        self.hfield = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_HFIELD, "terrain")

    def joint_names(self) -> list[str]:
        return [self.model.joint(int(j)).name for j in self.model.actuator_trnid[:, 0]]

    # ---- curriculum persistence (used by the trainer through env_method) -------------------
    def get_curriculum_state(self) -> dict[str, Any] | None:
        return self.curriculum.to_dict() if self.curriculum else None

    def set_curriculum_state(self, state: dict[str, Any] | None) -> None:
        if self.curriculum and state:
            self.curriculum.load(state)

    # ---- sensing ---------------------------------------------------------------------------
    def _contacts(self) -> tuple[np.ndarray, int]:
        feet = np.zeros(2)
        other = 0
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if self.floor not in (g1, g2):
                continue
            g = g2 if g1 == self.floor else g1
            if g == self.foot_geoms[0]:
                feet[0] = 1.0
            elif g == self.foot_geoms[1]:
                feet[1] = 1.0
            else:
                other += 1
        return feet, other

    def _frames(self) -> dict[str, Any]:
        d = self.data
        rot = quat_to_mat(d.qpos[3:7])
        lin_w = d.qvel[0:3].copy()
        ang_b = d.qvel[3:6].copy()  # free-joint angular velocity is in the body frame
        ang_w = rot @ ang_b
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        v_heading = np.array([c * lin_w[0] + s * lin_w[1], -s * lin_w[0] + c * lin_w[1]])
        return {
            "rot": rot,
            "lin_b": rot.T @ lin_w,
            "ang_b": ang_b,
            "gravity_b": rot.T @ np.array([0.0, 0.0, -1.0]),
            "v_heading": v_heading,
            "yaw_rate": float(ang_w[2]),
        }

    def _obs(self, f: dict[str, Any], feet: np.ndarray, reset: bool = False) -> np.ndarray:
        raw = self._true_obs(f, feet)
        if self.sensor is not None and self.sensor.active:
            return self.sensor(raw, reset=reset)
        return raw

    def _true_obs(self, f: dict[str, Any], feet: np.ndarray) -> np.ndarray:
        d = self.data
        return np.concatenate(
            [
                np.array(self.command, dtype=float),
                f["gravity_b"],
                f["ang_b"],
                f["lin_b"],
                d.qpos[self.qidx] - self.q_default,
                0.1 * d.qvel[self.didx],
                self.prev_action,
                feet,
            ]
        )

    # ---- reward ------------------------------------------------------------------------------
    def reward_terms(
        self, f: dict[str, Any], feet: np.ndarray, other_contacts: int, action: np.ndarray
    ) -> dict[str, float]:
        vx_cmd, yaw_cmd = self.command
        moving = abs(vx_cmd) > MOVING or abs(yaw_cmd) > MOVING
        err_v2 = (f["v_heading"][0] - vx_cmd) ** 2 + f["v_heading"][1] ** 2
        err_w2 = (f["yaw_rate"] - yaw_cmd) ** 2
        foot_pos = self.data.xpos[self.foot_bodies][:, :2].copy()
        foot_vel = (foot_pos - self.prev_foot_pos) / CONTROL_DT
        self.prev_foot_pos = foot_pos
        slip = float(np.sum(feet * np.sum(foot_vel**2, axis=1)))
        q = self.data.qpos[self.qidx]
        lo, hi = self.joint_range[:, 0], self.joint_range[:, 1]
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        limit_excess = float(np.sum(np.clip(np.abs(q - mid) - 0.95 * half, 0.0, None)))
        touchdown = (feet > 0.5) & (self.prev_feet < 0.5)
        air = float(np.sum((self.air_time - AIR_TIME_TARGET) * touchdown)) if moving else 0.0
        self.air_time = np.where(feet > 0.5, 0.0, self.air_time + CONTROL_DT)
        self.prev_feet = feet.copy()
        raw = {
            "alive": 1.0,
            "lin_track": float(np.exp(-err_v2 / TRACK_SIGMA2)),
            "yaw_track": float(np.exp(-err_w2 / TRACK_SIGMA2)),
            "upright": float(-f["gravity_b"][2]),
            "smooth": -float(np.sum((action - self.prev_action) ** 2)),
            "effort": -float(np.sum(action**2)),
            "slip": -slip,
            "collision": -float(other_contacts),
            "limits": -limit_excess,
            "air_time": air,
        }
        return {k: self.weights[k] * v for k, v in raw.items()}

    # ---- gym API -----------------------------------------------------------------------------
    def _next_scenario(self) -> Scenario:
        if self.mode == "scenario":
            if self.scenario is None:
                raise RuntimeError("scenario mode: set env.scenario before reset")
            return self.scenario
        if self.mode == "unified":
            spec = self.curriculum.spec(self._rng)
            return sample_scenario(self._rng, spec, self.max_steps)
        return sample_scenario(self._rng, {**SKILLS[self.mode], "name": self.mode}, self.max_steps)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        inner_seed = int(self._rng.integers(0, 2**31 - 1))
        self.active = self._next_scenario()
        heights = terrain_heights(inner_seed, self.active.terrain_amplitude)
        self.model.hfield_data[:] = heights.ravel()
        self._apply_dynamics(inner_seed)
        self.inner.reset(seed=inner_seed)
        self.q_default = self.inner.init_qpos[self.qidx].copy()
        self.t = 0
        self.command = self.active.command_at(0)
        self.prev_action = np.zeros(self.model.nu)
        self.prev_foot_pos = self.data.xpos[self.foot_bodies][:, :2].copy()
        self.prev_feet = np.ones(2)
        self.air_time = np.zeros(2)
        self.ep_terms = dict.fromkeys(DEFAULT_WEIGHTS, 0.0)
        self.ep_sq_err, self.ep_err_n = 0.0, 0
        feet, _ = self._contacts()
        obs = self._obs(self._frames(), feet, reset=True)
        return obs, {"stage": self.active.stage, "dynamics": self.active_dynamics.values}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.data.xfrc_applied[self.torso, :] = 0.0
        for p in self.active.pushes:
            if p.step <= self.t < p.step + p.duration_steps:
                self.data.xfrc_applied[self.torso, 0:2] = p.force
        applied = self.lag(action) if self.lag is not None else action
        _, _, terminated, _, _ = self.inner.step(applied * ACTION_SCALE)
        self.t += 1
        f = self._frames()
        feet, other = self._contacts()
        terms = self.reward_terms(f, feet, other, action)
        reward = float(sum(terms.values()))
        for k, v in terms.items():
            self.ep_terms[k] += v
        # speed error counted after the first second of each command segment
        seg_start = max(s.start_step for s in self.active.segments if s.start_step <= self.t - 1)
        if self.t - seg_start > 67:
            self.ep_sq_err += (f["v_heading"][0] - self.command[0]) ** 2
            self.ep_err_n += 1
        self.prev_action = action
        self.command = self.active.command_at(self.t)
        truncated = self.t >= self.active.max_steps and not terminated
        obs = self._obs(f, feet)
        info = {
            "terms": terms,
            "v_forward": float(f["v_heading"][0]),
            "v_lateral": float(f["v_heading"][1]),
            "yaw_rate": f["yaw_rate"],
            "feet": feet,
            "other_contacts": other,
            "command": self.command,
            "torso_z": float(self.data.qpos[2]),
        }
        if terminated or truncated:
            rms = float(np.sqrt(self.ep_sq_err / self.ep_err_n)) if self.ep_err_n else 1.0
            episode = {
                "length": self.t,
                "survive_frac": self.t / self.active.max_steps,
                "rms_speed_err": rms,
                "terminated": bool(terminated),
            }
            info["episode_terms"] = dict(self.ep_terms)
            info["episode_summary"] = episode | {"stage": self.active.stage}
            info["episode_dynamics"] = self.active_dynamics.to_dict()
            if self.curriculum is not None:
                self.curriculum.record(episode, self.active.stage)
                info["curriculum_stage"] = self.curriculum.stage_name
        return obs, reward, bool(terminated), bool(truncated), info

    def _apply_dynamics(self, seed: int) -> None:
        """Pick this episode's dynamics, write them into the model and set up sensing.

        Order of precedence: a pinned ``self.dynamics`` (evaluation), then a fresh draw when
        ``randomize`` is set (training), then nominal. Per-body mass jitter and sensor noise use
        a generator derived from the episode seed, so an episode replays exactly.
        """
        rng = np.random.default_rng([int(seed), 7])
        if self.dynamics is not None:
            d = self.dynamics
        elif self.randomize:
            d = rz.sample(rng, self.randomize, self.randomize_only, seed=int(seed))
        else:
            d = rz.Dynamics()
        self.active_dynamics = d
        rz.apply(
            self.model,
            self.data,
            self.nominal_model,
            d,
            torso=self.torso,
            floor=self.floor,
            dofs=self.didx,
            rng=rng,
        )
        self.lag = (
            None
            if d["motor_tau_s"] <= 0
            else rz.ActuatorLag(d["motor_tau_s"], CONTROL_DT, self.model.nu)
        )
        self.sensor = rz.SensorModel(d, self.obs_slices, rng)

    def render(self):
        return self.inner.render()

    def close(self):
        self.inner.close()


def action_joint_check(env: CommandHumanoidEnv) -> list[dict[str, Any]]:
    """Every action index must drive exactly its mapped joint, with the documented gear.

    Sets one normalised action to 1 at a time and reads ``qfrc_actuator``: the only non-zero
    generalised force must sit on the mapped joint's dof and equal gear x 0.4.
    """
    if env.mode == "scenario" and env.scenario is None:
        env.scenario = Scenario([CommandSegment(0, 0.0, 0.0)], 10)
    env.reset(seed=0)
    m, d = env.model, env.data
    rows = []
    for i in range(m.nu):
        d.ctrl[:] = 0.0
        d.ctrl[i] = ACTION_SCALE
        mujoco.mj_forward(m, d)
        frc = d.qfrc_actuator.copy()
        hit = int(np.argmax(np.abs(frc)))
        expected = int(env.didx[i])
        others = np.delete(np.abs(frc), expected)
        rows.append(
            {
                "action": i,
                "actuator": m.actuator(i).name,
                "joint": env.joint_names()[i],
                "expected_dof": expected,
                "max_force_dof": hit,
                "force": float(frc[expected]),
                "expected_force": float(m.actuator_gear[i, 0] * ACTION_SCALE),
                "leak": float(others.max()) if others.size else 0.0,
                "ok": hit == expected and float(others.max()) < 1e-9,
            }
        )
    d.ctrl[:] = 0.0
    return rows


gym.register(id=ENV_ID, entry_point="robot_learning.envs.command:CommandHumanoidEnv")

"""Scripted pick-carry-place expert for HomeCarry: phase plan, footstep gait, IK, assist.

The expert is privileged on purpose: it reads the box pose, the hand contact forces and the
pelvis pose from the simulator (through a noisy sensing model, see ``Sensing``) and adds a
gravity-compensation offset computed from the simulator's model. Its job is to give baseline
success and demonstration labels, not to be deployed.

How it moves:

* a phase plan (approach, reach, grasp, lift, transport, place, release, retreat, stop) with
  numeric targets is compiled from a ``TaskSpec`` (destination table, placement on that table,
  walking speed, where to finish); ``planner.spec`` produces those from language requests and
  validates them before they reach this module;
* footsteps: each straight pelvis segment is split into equal sub-moves of at most 12 cm, each
  sub-move is a lead-foot step then a trail-foot step; feet never cross; heading stays 0;
* the pelvis follows the feet midpoint, shifting towards the stance foot over the double
  support before each swing and holding there through the swing;
* legs: IK with the base fixed at the *planned* pelvis pose (open-loop gait) plus torso-tilt
  feedback on the ankles; arms: IK with the base at the *sensed* pelvis pose, palms oriented
  with the box yaw, low-pass filtered, so the hands close the loop on the box;
* grasp: palms close on the box sides until a force loop holds 35 N per hand; a level-hold
  loop turns both palms about the grip axis against the box's measured pitch; at placement the
  box's slip inside the grip is removed so the box, not the hands, lands on the target;
* control: joint position targets plus a gravity-compensation offset, clipped to ctrl ranges,
  ramped across the physics substeps (see ``CarryScene.step``);
* assist: a capped spring-damper wrench on the pelvis towards the planned pose. The cap is a
  fraction of body weight; 0 means fully unassisted. Every episode logs the assist it used.

Fixes found on dev seeds while building this (each one is described where it lives): bent-knee
seed for the leg IK, palm pad geometry, gravity-only compensation, assist at physics rate,
grip-force loop, target ramp and arm filter, level hold, box-in-hand correction at placement,
carry height above the taller table, and the weight-shift timing.

No object is ever moved by anything but contact forces (or, in the labelled debugging
baseline, a weld constraint between box and wrist).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from ..envs.carry import (
    ARM_JOINTS,
    CONTROL_DT,
    LEG_JOINTS,
    PAD_SURFACE_FROM_SITE,
    TABLE_HALF_XY,
    CarryScene,
    Scenario,
)
from .ik import IKConfig, IKTarget, solve_ik

PHASES = (
    "approach",
    "reach",
    "grasp",
    "lift",
    "transport",
    "place",
    "release",
    "retreat",
    "stop",
)
PHASE_ID = {p: i for i, p in enumerate(PHASES)}

DESTINATIONS = ("left", "right")
PLACEMENTS = ("front", "centre")
SPEEDS = ("normal", "slow")
FINISHES = ("stay", "return")
FOOT_SITE_Z = 0.0331  # height of the foot site above the sole at the keyframe, m


@dataclass(frozen=True)
class TaskSpec:
    """What to do, in grounded terms. Built by a parser, checked by ``planner.spec.validate``."""

    destination: str = "left"
    placement: str = "front"
    speed: str = "normal"
    finish: str = "stay"

    def __post_init__(self):
        for v, ok in (
            (self.destination, DESTINATIONS),
            (self.placement, PLACEMENTS),
            (self.speed, SPEEDS),
            (self.finish, FINISHES),
        ):
            if v not in ok:
                raise ValueError(f"{v!r} not in {ok}")


@dataclass
class ExpertConfig:
    stand_height: float = 0.75  # planned pelvis height while working, m
    reach_x: float = 0.27  # pelvis-to-box-centre distance along x at the grasp stance, m
    squeeze: float = 0.004  # initial palm target inside the box surface, m
    grip_force: float = 35.0  # regulated normal force per hand, N (contact force, privileged)
    grip_ki: float = 2e-3  # m per N s; integral gain of the grip-force loop
    grip_range: tuple[float, float] = (-0.01, 0.03)  # bounds on the squeeze depth, m
    level_ki: float = 2.0  # 1/s; palms rotate about the grip axis against the box pitch
    level_limit: float = 0.6  # rad
    pregrasp_clear: float = 0.06  # palm clearance outside the box before closing, m
    lift: float = 0.10  # m above the taller of the two tables
    backoff: float = 0.30  # step back from the table before walking sideways, m
    max_step: float = 0.12  # m per foot step
    swing_height: float = 0.05  # m
    sway: float = 0.0  # weight shift towards the stance foot, m (0.03 jolted the box on dev)
    tilt_gain: float = 0.5  # ankle correction per radian of torso tilt
    cp_gain: float = 0.0  # capture-point ankle feedback, rad per m; tried on dev, off (see notes)
    place_front_x: float = 0.12  # target box centre behind the table's front edge, m
    place_centre_x: float = 0.20
    table_clearance: float = 0.12  # minimum pelvis-to-table-edge distance at placement, m
    speed: dict = field(
        default_factory=lambda: {"normal": (0.45, 0.15), "slow": (0.65, 0.25)}
    )  # (single support, double support) seconds
    assist_gains: dict = field(
        default_factory=lambda: {
            "kp": 3000.0,
            "kd": 300.0,
            "kr": 600.0,
            "dr": 60.0,
            "torque_ref": 100.0,
        }
    )
    place_correction: bool = True  # remove the box's in-grip slip at placement
    ik_iters: int = 40
    arm_filter: float = 0.3  # first-order low-pass on the arm IK output, weight of the new value
    # step-eight fixes (both off reproduces step seven): after release the palms rise straight
    # up before they come back to the ready pose, which is held above the table top (the lower
    # pads brushed the destination table on the way back in 7 of the 9 nominal failures), and
    # the level hold ramps out over ``level_rampout_s`` instead of snapping to zero at release
    retreat_lift: bool = True
    retreat_rise: float = 0.12  # m above the placed box centre
    level_rampout_s: float = 0.5


@dataclass(frozen=True)
class Sensing:
    """Noise on what the controller reads, sampled per episode (bias) and per step (noise).

    The defaults are the evaluation setting; ``Sensing.off()`` gives exact simulator state.
    """

    imu_tilt_std: float = 0.01  # rad per step
    imu_bias_std: float = 0.01  # rad, per episode
    base_pos_std: float = 0.005  # m per step (pelvis position estimate)
    box_pos_std: float = 0.004  # m per step (box position from vision)
    force_std: float = 1.5  # N per step (hand contact force)

    @staticmethod
    def off() -> Sensing:
        return Sensing(0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass
class Phase:
    name: str
    t0: float
    t1: float


@dataclass
class Plan:
    """Time-indexed targets: pelvis xy, footsteps, hand waypoints (world, pelvis or carry)."""

    spec: TaskSpec | None
    phases: list[Phase]
    pelvis_knots: list[tuple[float, np.ndarray]]  # (t, xy) piecewise smooth
    steps: list[tuple[float, float, str, np.ndarray, np.ndarray]]  # t0, t1, foot, from, to
    hand_keys: list[tuple[float, str, np.ndarray]]  # (t, frame, (2,3) left/right palm points)
    grasp_yaw: float
    place_target: np.ndarray
    duration: float
    double_support: float = 0.15
    dest_table: str = ""  # table the box must end on; the spec's destination when empty
    mode: str = "carry"

    def phase_span(self, name: str) -> tuple[float, float]:
        for p in self.phases:
            if p.name == name:
                return p.t0, p.t1
        raise KeyError(name)

    def phase_at(self, t: float) -> str:
        for p in self.phases:
            if p.t0 <= t < p.t1:
                return p.name
        return self.phases[-1].name

    def summary(self) -> list[dict]:
        return [
            {"phase": p.name, "start_s": round(p.t0, 2), "end_s": round(p.t1, 2)}
            for p in self.phases
        ]


def _smooth(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def foot_rest(y_sign: float) -> np.ndarray:
    return np.array([0.0, 0.1185 * y_sign])


class Gait:
    """Footstep and pelvis-knot builder shared by the task plan and the locomotion gates."""

    def __init__(self, cfg: ExpertConfig, speed: str):
        self.cfg = cfg
        self.ts, self.td = cfg.speed[speed]
        self.knots: list[tuple[float, np.ndarray]] = [(0.0, np.zeros(2))]
        self.steps: list = []
        self.feet = {"left": foot_rest(1.0), "right": foot_rest(-1.0)}

    def walk(self, p0: np.ndarray, p1: np.ndarray, t: float) -> float:
        d = p1 - p0
        dist = float(np.linalg.norm(d))
        if dist < 1e-6:
            return t
        n = int(np.ceil(dist / self.cfg.max_step))
        lead = "right" if d[1] < -1e-6 else "left"
        trail = "right" if lead == "left" else "left"
        for k in range(n):
            sub = p0 + d * (k + 1) / n
            for foot in (lead, trail):
                target = sub + foot_rest(1.0 if foot == "left" else -1.0)
                t0 = t + self.td
                self.steps.append((t0, t0 + self.ts, foot, self.feet[foot].copy(), target.copy()))
                self.feet[foot] = target
                t = t0 + self.ts
            self.knots.append((t, sub.copy()))
        return t

    def hold(self, dur: float, t: float) -> float:
        self.knots.append((t + dur, self.knots[-1][1].copy()))
        return t + dur


READY = np.array([[0.22, 0.24, -0.02], [0.22, -0.24, -0.02]])  # pelvis frame, z rel. table


def plan_task(
    sc: Scenario,
    spec: TaskSpec,
    cfg: ExpertConfig | None = None,
    *,
    mode: str = "carry",
    hold_after_lift: float = 0.6,
) -> Plan:
    """Compile a task description into a time-indexed plan for this scenario.

    ``mode="carry"`` is the full task. ``mode="pickplace"`` is the stationary curriculum task
    added in step eight: the same approach, reach, grasp and lift, then a hold of
    ``hold_after_lift`` seconds in place of the walk (the "transport" phase), and the box goes
    back down on the source table where it started, so the robot never steps with the load.
    """
    cfg = cfg or ExpertConfig()
    if mode not in ("carry", "pickplace"):
        raise ValueError(mode)
    g = Gait(cfg, spec.speed)
    bx, by = sc.box_xy
    yaw = sc.box_yaw
    hb = sc.box_half
    box_z = sc.source_height + hb[2]

    start = np.zeros(2)
    grasp_xy = np.array([bx - cfg.reach_x, by])
    dest_y = sc.dest_offsets[spec.destination]
    edge = sc.source_x - TABLE_HALF_XY[0]
    px = edge + (cfg.place_front_x if spec.placement == "front" else cfg.place_centre_x)
    place_target = np.array([px, dest_y])
    dest_h = sc.dest_heights[spec.destination]
    if mode == "pickplace":
        place_target = np.array([bx, by])
        dest_h = sc.source_height
    # keep the pelvis clear of the table edge; the arms reach further for a centre placement
    # (with the grasp reach the pelvis capsule touched the table on every dev centre placement)
    place_xy = np.array([min(px - cfg.reach_x, edge - cfg.table_clearance), dest_y])
    back = np.array([grasp_xy[0] - cfg.backoff, grasp_xy[1]])
    back2 = np.array([place_xy[0] - cfg.backoff, dest_y])

    phases: list[Phase] = []
    hand_keys: list = []
    side = np.array([-np.sin(yaw), np.cos(yaw), 0.0])  # box +y axis in world

    def palms(centre: np.ndarray, half_w: float) -> np.ndarray:
        return np.stack([centre + side * half_w, centre - side * half_w])

    centre = np.array([bx, by, box_z])
    w_open = hb[1] + PAD_SURFACE_FROM_SITE + cfg.pregrasp_clear
    w_grip = hb[1] + PAD_SURFACE_FROM_SITE - cfg.squeeze
    ready = READY + [0, 0, box_z - cfg.stand_height]

    t = 0.0
    hand_keys.append((0.0, "pelvis", ready))
    t = g.hold(0.6, t)  # settle into the crouch
    t = g.walk(start, grasp_xy, t)
    t = g.hold(0.4, t)
    phases.append(Phase("approach", 0.0, t))
    hand_keys.append((t, "pelvis", ready))
    t0, t = t, g.hold(1.2, t)
    hand_keys.append((t, "world", palms(centre, w_open)))
    phases.append(Phase("reach", t0, t))
    t0, t = t, g.hold(0.8, t)
    hand_keys.append((t - 0.3, "world", palms(centre, w_grip)))
    hand_keys.append((t, "world", palms(centre, w_grip)))
    phases.append(Phase("grasp", t0, t))
    # carry high enough to clear the taller of the two tables (a lower carry hit the
    # destination table edge on dev when it stood higher than the source)
    lift = max(cfg.lift, dest_h - sc.source_height + cfg.lift)
    t0, t = t, g.hold(1.0, t)
    lifted = palms(centre + [0, 0, lift], w_grip)
    hand_keys.append((t, "world", lifted))
    phases.append(Phase("lift", t0, t))
    t0 = t
    carry = lifted - np.array([*grasp_xy, cfg.stand_height])
    hand_keys.append((t, "carry", carry))
    if mode == "pickplace":
        place_xy = grasp_xy.copy()
        back2 = grasp_xy.copy()
        t = g.hold(hold_after_lift, t)
    else:
        t = g.walk(grasp_xy, back, t)
        t = g.walk(back, back2, t)
        t = g.walk(back2, place_xy, t)
        t = g.hold(0.4, t)
    hand_keys.append((t, "carry", carry))
    phases.append(Phase("transport", t0, t))
    t0 = t
    dest_z = dest_h + hb[2] + 0.004
    place_c = np.array([place_target[0], place_target[1], dest_z])
    hand_keys.append((t + 0.8, "world", palms(place_c + [0, 0, 0.05], w_grip)))
    t = g.hold(1.8, t)
    hand_keys.append((t, "world", palms(place_c, w_grip)))
    phases.append(Phase("place", t0, t))
    t0, t = t, g.hold(0.8, t)
    hand_keys.append((t, "world", palms(place_c + [0, 0, 0.01], w_open + 0.02)))
    phases.append(Phase("release", t0, t))
    t0, t = t, g.hold(0.8, t)
    if cfg.retreat_lift:
        rise = [0, 0, cfg.retreat_rise]
        hand_keys.append((t - 0.4, "world", palms(place_c + rise, w_open + 0.04)))
        hand_keys.append(
            (t, "pelvis", READY + [0, 0, dest_z + cfg.retreat_rise - cfg.stand_height])
        )
    else:
        hand_keys.append((t, "pelvis", READY + [0, 0, dest_z - cfg.stand_height]))
    if mode == "carry":
        t = g.walk(place_xy, back2, t)
        if spec.finish == "return":
            t = g.walk(back2, start, t)
    phases.append(Phase("retreat", t0, t))
    t0, t = t, g.hold(1.5, t)
    phases.append(Phase("stop", t0, t))
    dest_table = "source" if mode == "pickplace" else spec.destination
    return Plan(
        spec, phases, g.knots, g.steps, hand_keys, yaw, place_target, t, g.td, dest_table, mode
    )


def plan_locomotion(
    kind: str, cfg: ExpertConfig | None = None, duration: float = 10.0, table_z: float = 0.71
) -> Plan:
    """Stand still, or walk straight ahead, for ``duration`` seconds with the arms at ready."""
    cfg = cfg or ExpertConfig()
    g = Gait(cfg, "normal")
    t = g.hold(0.6, 0.0)
    if kind == "walk":
        period = 2 * (g.ts + g.td)
        n_pairs = int((duration - 0.6) // period)
        t = g.walk(np.zeros(2), np.array([n_pairs * cfg.max_step, 0.0]), t)
    t = g.hold(max(duration - t, 0.0), t)
    keys = [(0.0, "pelvis", READY + [0, 0, table_z - cfg.stand_height])]
    return Plan(None, [Phase(kind, 0.0, t)], g.knots, g.steps, keys, 0.0, np.zeros(2), t, g.td)


def commanded_speed(cfg: ExpertConfig, speed: str = "normal") -> float:
    ts, td = cfg.speed[speed]
    return cfg.max_step / (ts + td)


def pelvis_target(plan: Plan, t: float, cfg: ExpertConfig) -> np.ndarray:
    """Planned pelvis xy at time t: feet midpoint plus a weight shift towards the stance foot.

    The shift ramps in over the double support before a swing, holds through the swing and
    ramps out after it, so the weight is over the stance foot before the other foot lifts (a
    first version peaked mid-swing and was zero at lift-off, which is backwards).
    """
    k = plan.pelvis_knots
    xy = k[-1][1].copy()
    for (ta, a), (tb, b) in zip(k, k[1:], strict=False):
        if ta <= t < tb:
            xy = a + (b - a) * _smooth((t - ta) / max(tb - ta, 1e-9))
            break
    shift = 0.0
    td = plan.double_support
    for t0, t1, foot, _, _ in plan.steps:
        stance = -1.0 if foot == "left" else 1.0  # the stance foot is the other one
        if t0 - td <= t < t0:
            w = _smooth((t - (t0 - td)) / td)
        elif t0 <= t < t1:
            w = 1.0
        elif t1 <= t < t1 + td:
            w = 1.0 - _smooth((t - t1) / td)
        else:
            continue
        shift += stance * cfg.sway * w
    return xy + np.array([0.0, shift])


def feet_targets(plan: Plan, t: float, cfg: ExpertConfig) -> dict[str, np.ndarray]:
    pos = {f: np.array([*foot_rest(1.0 if f == "left" else -1.0), 0.0]) for f in ("left", "right")}
    for t0, t1, foot, a, b in plan.steps:
        if t >= t1:
            pos[foot] = np.array([*b, 0.0])
        elif t >= t0:
            u = (t - t0) / (t1 - t0)
            xy = a + (b - a) * _smooth(u)
            pos[foot] = np.array([*xy, cfg.swing_height * np.sin(np.pi * u)])
    return pos


def hand_targets(plan: Plan, t: float, pelvis_xy: np.ndarray, cfg: ExpertConfig) -> np.ndarray:
    """(2,3) world palm-site targets: interpolate between keys, each resolved in world now."""

    def resolve(frame: str, v: np.ndarray) -> np.ndarray:
        if frame == "world":
            return v
        return v + np.array([pelvis_xy[0], pelvis_xy[1], cfg.stand_height])

    keys = plan.hand_keys
    if t <= keys[0][0] or len(keys) == 1:
        return resolve(keys[0][1], keys[0][2])
    for (ta, fa, a), (tb, fb, b) in zip(keys, keys[1:], strict=False):
        if ta <= t < tb:
            u = _smooth((t - ta) / max(tb - ta, 1e-9))
            return resolve(fa, a) * (1 - u) + resolve(fb, b) * u
    return resolve(keys[-1][1], keys[-1][2])


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class BodyController:
    """Legs, arms, tilt feedback, gravity compensation and clipping for one scene."""

    def __init__(
        self,
        scene: CarryScene,
        plan: Plan,
        cfg: ExpertConfig,
        sensing: Sensing,
        rng: np.random.Generator,
    ):
        self.scene, self.plan, self.cfg, self.sensing, self.rng = scene, plan, cfg, sensing, rng
        m, d = scene.model, scene.data
        self.ik_data = mujoco.MjData(m)
        self.legs = LEG_JOINTS["left"] + LEG_JOINTS["right"]
        self.arms = ARM_JOINTS["left"] + ARM_JOINTS["right"]
        self.ikc = IKConfig(max_iters=cfg.ik_iters, tol_pos=5e-4, tol_rot=5e-3)
        self.key_ctrl = d.ctrl.copy()
        self.bias = rng.normal(0, sensing.imu_bias_std, 2)
        # initial crouch; the leg solve starts from bent knees because straight knees are a
        # singular configuration (the first solve from the keyframe stalled 3.9 cm short)
        q = d.qpos.copy()
        q[2] = cfg.stand_height
        for f in ("left", "right"):
            q[scene.qadr[f"{f}_hip_pitch_joint"]] = -0.2
            q[scene.qadr[f"{f}_knee_joint"]] = 0.4
            q[scene.qadr[f"{f}_ankle_pitch_joint"]] = -0.2
        res = solve_ik(
            m,
            self._feet(feet_targets(plan, 0.0, cfg)),
            q,
            joints=self.legs,
            fixed_base=True,
            cfg=IKConfig(max_iters=300),
            data=self.ik_data,
        )
        d.qpos[: scene.box_qadr] = res.q[: scene.box_qadr]
        mujoco.mj_forward(m, d)
        self.q_leg = res.q.copy()
        self.q_arm = res.q.copy()
        self.arm_cmd: np.ndarray | None = None
        self.act_idx = {n: scene.act[n] for n in self.legs + self.arms}
        self.body_act = np.array(sorted(self.act_idx.values()))
        self.lo = m.actuator_ctrlrange[:, 0]
        self.hi = m.actuator_ctrlrange[:, 1]
        self.cp_offset = d.subtree_com[scene.pelvis][:2] - d.qpos[0:2]

    @staticmethod
    def _feet(ft: dict) -> list[IKTarget]:
        return [IKTarget(f"{f}_foot", ft[f] + [0, 0, FOOT_SITE_Z], np.eye(3)) for f in ft]

    def sensed_base(self) -> np.ndarray:
        """Pelvis qpos (7) as the controller sees it: position noise and IMU tilt noise."""
        d = self.scene.data
        q = d.qpos[:7].copy()
        s = self.sensing
        if s.base_pos_std:
            q[:3] += self.rng.normal(0, s.base_pos_std, 3)
        if s.imu_tilt_std or s.imu_bias_std:
            err = self.bias + self.rng.normal(0, s.imu_tilt_std, 2)
            dq = np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, np.array([1.0, 0, 0]), err[0])
            q2 = np.zeros(4)
            mujoco.mju_mulQuat(q2, q[3:7], dq)
            mujoco.mju_axisAngle2Quat(dq, np.array([0, 1.0, 0]), err[1])
            mujoco.mju_mulQuat(q[3:7], q2, dq)
        return q

    def command(
        self, t: float, pxy: np.ndarray, hands: np.ndarray, hand_rot: np.ndarray
    ) -> tuple[np.ndarray, bool, bool]:
        """Return (ctrl, ik_ok, clipped) for this control step."""
        scene, cfg, m, d = self.scene, self.cfg, self.scene.model, self.scene.data
        qa = scene.qadr
        self.q_leg[0:3] = [pxy[0], pxy[1], cfg.stand_height]
        self.q_leg[3:7] = [1, 0, 0, 0]
        r = solve_ik(
            m,
            self._feet(feet_targets(self.plan, t, cfg)),
            self.q_leg,
            joints=self.legs,
            fixed_base=True,
            cfg=self.ikc,
            data=self.ik_data,
        )
        self.q_leg = r.q
        base = self.sensed_base()
        self.q_arm[:7] = base
        for j in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"):
            self.q_arm[qa[j]] = d.qpos[qa[j]]
        r2 = solve_ik(
            m,
            [IKTarget("left_hand", hands[0], hand_rot), IKTarget("right_hand", hands[1], hand_rot)],
            self.q_arm,
            joints=self.arms,
            fixed_base=True,
            cfg=self.ikc,
            data=self.ik_data,
        )
        self.q_arm = r2.q
        if self.arm_cmd is None:
            self.arm_cmd = self.q_arm.copy()
        else:
            self.arm_cmd = self.arm_cmd + cfg.arm_filter * (self.q_arm - self.arm_cmd)
        self.last_ik = (max(r.pos_errors.values()), max(r2.pos_errors.values()))
        ik_ok = self.last_ik[0] <= 0.005 and self.last_ik[1] <= 0.01
        target = self.key_ctrl.copy()
        for n in self.legs:
            target[self.act_idx[n]] = self.q_leg[qa[n]]
        for n in self.arms:
            target[self.act_idx[n]] = self.arm_cmd[qa[n]]
        rmat = np.zeros(9)
        mujoco.mju_quat2Mat(rmat, base[3:7])
        rmat = rmat.reshape(3, 3)
        pitch_err = np.arctan2(rmat[0, 2], rmat[2, 2])
        roll_err = np.arctan2(-rmat[1, 2], rmat[2, 2])
        for f in ("left", "right"):
            target[scene.act[f"{f}_ankle_pitch_joint"]] -= cfg.tilt_gain * pitch_err
            target[scene.act[f"{f}_ankle_roll_joint"]] -= cfg.tilt_gain * roll_err
        if cfg.cp_gain:
            com = d.subtree_com[scene.pelvis]
            omega = np.sqrt(9.81 / max(com[2], 0.3))
            err = com[:2] + d.qvel[0:2] / omega - (pxy + self.cp_offset)
            for f in ("left", "right"):
                target[scene.act[f"{f}_ankle_pitch_joint"]] += cfg.cp_gain * err[0]
                target[scene.act[f"{f}_ankle_roll_joint"]] -= cfg.cp_gain * err[1]
        ctrl = target + scene.gravity_comp()
        b = self.body_act
        clipped = bool(np.any((ctrl[b] < self.lo[b]) | (ctrl[b] > self.hi[b])))
        return np.clip(ctrl, self.lo, self.hi), ik_ok, clipped


@dataclass
class EpisodeResult:
    seed: int
    band: str
    spec: dict
    assist_cap: float
    grasp: str  # "contact" or "weld (debug)"
    variant: str
    success: bool
    failure: str
    phase_reached: str
    events: dict
    completion_s: float | None
    place_error_m: float | None
    box_tilt_deg: float
    fell: bool
    dropped: bool
    robot_table_contact_steps: int
    arm_box_contact_steps: int
    assist_mean_frac: float
    assist_peak_frac: float
    foot_slip_m: float
    effort: float
    ctrl_clipped_frac: float
    ik_fail_frac: float
    sim_seconds: float
    wall_seconds: float
    # step eight: control steps whose leg (> 5 mm) or arm (> 1 cm) IK residual is over
    # tolerance, per phase, plus the control steps spent in each phase
    ik_fail_by_phase: dict = field(default_factory=dict)
    plan_mode: str = "carry"
    box_priority: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


class Recorder:
    """Per-control-step demonstration labels (sensed and true state plus commanded targets)."""

    FIELDS = (
        "time",
        "phase",
        "qpos",
        "qvel",
        "box_pose",
        "ctrl",
        "hand_force",
        "assist",
        "hand_targets",
    )

    def __init__(self):
        self.rows: dict[str, list] = {k: [] for k in self.FIELDS}

    def add(self, **kw):
        for k, v in kw.items():
            self.rows[k].append(np.asarray(v, dtype=np.float32))

    def arrays(self) -> dict[str, np.ndarray]:
        return {k: np.stack(v) for k, v in self.rows.items() if v}


FAILURE_ORDER = (
    "fall",
    "drop",
    "no_grasp",
    "no_lift",
    "not_placed",
    "placement_error",
    "tilted",
    "not_released",
    "prohibited_contact",
    "not_stopped",
)
PLACE_TOLERANCE_M = 0.08
TILT_LIMIT_DEG = 15.0


def run_episode(
    sc: Scenario,
    spec: TaskSpec | None = None,
    *,
    assist_cap: float = 0.25,
    weld: bool = False,
    cfg: ExpertConfig | None = None,
    sensing: Sensing | None = None,
    sensing_seed: int | None = None,
    ramp: bool = True,
    variant: str = "expert",
    record: Recorder | None = None,
    time_limit_pad: float = 3.0,
    on_step=None,
    plan: Plan | None = None,
    box_priority: bool = True,
) -> EpisodeResult:
    """One full pick-carry-place attempt; success follows the written rule in ``FAILURE_ORDER``.

    Success: box resting on the requested table within 8 cm of the target point, tilted at most
    15 degrees, both hands off it, the box never on the floor, the robot never fallen, no robot
    geom (palm pads included) ever touching a table, and the robot stopped at the end.
    """
    spec = spec or TaskSpec()
    cfg = cfg or ExpertConfig()
    sensing = sensing if sensing is not None else Sensing()
    rng = np.random.default_rng(sc.seed if sensing_seed is None else sensing_seed)
    wall0 = time.perf_counter()
    scene = CarryScene(sc, weld=weld, ramp=ramp, box_priority=box_priority)
    plan = plan or plan_task(sc, spec, cfg)
    dest = plan.dest_table or spec.destination
    ik_phase: dict[str, list[int]] = {}
    m, d = scene.model, scene.data
    scene.reset()
    ctl = BodyController(scene, plan, cfg, sensing, rng)
    rz = _rot_z(plan.grasp_yaw)
    weight = scene.total_mass * 9.81
    events: dict[str, float] = {}
    n_steps = int(np.ceil((plan.duration + time_limit_pad) / CONTROL_DT))
    robot_table = arm_box = clipped = ik_fail = 0
    assist_sum = assist_peak = slip = effort = 0.0
    fell = dropped = welded = False
    prev_feet = {f: d.site_xpos[m.site(f"{f}_foot").id].copy() for f in ("left", "right")}
    squeeze = {"left": cfg.squeeze, "right": cfg.squeeze}
    grip_phases = ("grasp", "lift", "transport", "place")
    force = {"left": 0.0, "right": 0.0}
    side_axis = rz[:, 1]
    level = 0.0
    site_l, site_r = m.site("left_hand").id, m.site("right_hand").id
    t, phase, k = 0.0, "approach", 0
    for k in range(n_steps):  # noqa: B007 - k is used after the loop
        t = k * CONTROL_DT
        phase = plan.phase_at(t)
        pxy = pelvis_target(plan, t, cfg)
        hands = hand_targets(plan, t, pxy, cfg)
        if "lift" in events and phase in grip_phases:
            # level hold: integrate the box pitch about the grip axis into a palm rotation
            rb = rz.T @ d.xmat[scene.box].reshape(3, 3)
            pitch = float(np.arcsin(np.clip(-rb[2, 0], -1, 1)))
            pitch += float(rng.normal(0, sensing.imu_tilt_std))
            level = float(
                np.clip(
                    level - cfg.level_ki * pitch * CONTROL_DT, -cfg.level_limit, cfg.level_limit
                )
            )
        elif phase not in grip_phases:
            if cfg.retreat_lift and cfg.level_rampout_s > 0:
                dl = cfg.level_limit * CONTROL_DT / cfg.level_rampout_s
                level = float(np.sign(level) * max(abs(level) - dl, 0.0))
            else:
                level = 0.0
        if cfg.place_correction and phase == "place" and "lift" in events:
            # place the box, not the hands: remove the box's slip inside the grip (x, y)
            mid = 0.5 * (d.site_xpos[site_l] + d.site_xpos[site_r])
            box_seen = scene.box_pose()[0] + rng.normal(0, sensing.box_pos_std, 3)
            hands[:, :2] -= (box_seen - mid)[:2]
        cl, sl = np.cos(level), np.sin(level)
        hand_rot = rz @ np.array([[cl, 0, sl], [0, 1, 0], [-sl, 0, cl]])
        if phase in grip_phases:
            # grip-force loop: each palm moves along the box side axis until its normal force
            # sits at the target; it starts at first touch and keeps running after
            for i, hs in enumerate(("left", "right")):
                if "grasp" in events or force[hs] > 0.5:
                    squeeze[hs] += cfg.grip_ki * (cfg.grip_force - force[hs]) * CONTROL_DT
                    squeeze[hs] = float(np.clip(squeeze[hs], *cfg.grip_range))
                sgn = -1.0 if hs == "left" else 1.0
                hands[i] = hands[i] + sgn * side_axis * (squeeze[hs] - cfg.squeeze)
        ctrl, ik_ok, was_clipped = ctl.command(t, pxy, hands, hand_rot)
        ik_fail += int(not ik_ok)
        row = ik_phase.setdefault(phase, [0, 0, 0])
        row[0] += 1
        row[1] += int(ctl.last_ik[0] > 0.005)
        row[2] += int(ctl.last_ik[1] > 0.01)
        clipped += int(was_clipped)
        if weld and phase == "lift" and not welded and "grasp" in events:
            scene.set_weld(True)
            welded = True
        if weld and phase == "release" and welded:
            scene.set_weld(False)
            welded = False
        ppos = np.array([pxy[0], pxy[1], cfg.stand_height])
        wrench = scene.step(ctrl, (ppos, 0.0, assist_cap, cfg.assist_gains))
        fn = float(np.linalg.norm(wrench[:3])) / weight
        assist_sum += fn
        assist_peak = max(assist_peak, fn)
        effort += float(
            np.mean((d.actuator_force / np.maximum(m.actuator_forcerange[:, 1], 1)) ** 2)
        )

        info = scene.contacts()
        force = {
            s: max(0.0, v + float(rng.normal(0, sensing.force_std))) if v > 0 else 0.0
            for s, v in info.pad_force.items()
        }
        robot_table += int(bool(info.robot_table))
        arm_box += int(info.arm_box)
        ft = feet_targets(plan, t, cfg)
        for f in ("left", "right"):
            p = d.site_xpos[m.site(f"{f}_foot").id].copy()
            if ft[f][2] < 1e-6 and p[2] < 0.045:
                slip += float(np.linalg.norm((p - prev_feet[f])[:2]))
            prev_feet[f] = p
        bpos, _ = scene.box_pose()
        if min(info.pad_force.values()) > 1.0 and "grasp" not in events and phase in grip_phases:
            events["grasp"] = t
        lifted = bpos[2] > sc.source_height + sc.box_half[2] + 0.03
        if "grasp" in events and "lift" not in events and info.box_table is None and lifted:
            events["lift"] = t
        moved = np.linalg.norm(bpos[:2] - np.array(sc.box_xy)) > 0.3
        if "lift" in events and "transport" not in events and moved:
            events["transport"] = t
        if info.box_table == dest and "place" not in events and "lift" in events:
            events["place"] = t
        hands_off = max(info.pad_force.values()) < 0.1 and not welded
        if "place" in events and "release" not in events and hands_off:
            events["release"] = t
        if info.box_floor:
            dropped = True
        low = bpos[2] < min(sc.dest_heights.values()) - 0.05
        if "lift" in events and "place" not in events and info.box_table is None and low:
            dropped = True
        if record is not None:
            record.add(
                time=[t],
                phase=[PHASE_ID[phase]],
                qpos=d.qpos[: scene.box_qadr],
                qvel=d.qvel[: scene.box_vadr],
                box_pose=d.qpos[scene.box_qadr : scene.box_qadr + 7],
                ctrl=ctrl,
                hand_force=[force["left"], force["right"]],
                assist=wrench,
                hand_targets=hands.ravel(),
            )
        if on_step is not None:
            on_step(scene, t, phase)
        if d.qpos[2] < 0.5 or scene.torso_tilt() > 0.8:
            fell = True
            break
        if dropped:
            break
        still = float(np.linalg.norm(d.qvel[0:2])) < 0.05
        if t > plan.duration and "release" in events and still:
            events.setdefault("stop", t)
            break

    bpos, _ = scene.box_pose()
    info = scene.contacts()
    err = float(np.linalg.norm(bpos[:2] - plan.place_target))
    tilt = float(np.degrees(scene.box_tilt()))
    on_dest = info.box_table == dest
    checks = {
        "fall": fell,
        "drop": dropped,
        "no_grasp": "grasp" not in events,
        "no_lift": "lift" not in events,
        "not_placed": not on_dest,
        "placement_error": err > PLACE_TOLERANCE_M,
        "tilted": tilt > TILT_LIMIT_DEG,
        "not_released": max(info.pad_force.values()) > 0.1 or "release" not in events,
        "prohibited_contact": robot_table > 0,
        "not_stopped": "stop" not in events,
    }
    failure = next((f for f in FAILURE_ORDER if checks[f]), "")
    n_done = k + 1
    return EpisodeResult(
        seed=sc.seed,
        band=sc.band,
        spec=asdict(spec),
        assist_cap=assist_cap,
        grasp="weld (debug)" if weld else "contact",
        variant=variant,
        success=failure == "",
        failure=failure,
        phase_reached=phase,
        events={k2: round(v, 3) for k2, v in events.items()},
        completion_s=round(events["stop"], 3) if failure == "" else None,
        place_error_m=err if on_dest else None,
        box_tilt_deg=tilt,
        fell=fell,
        dropped=dropped,
        robot_table_contact_steps=robot_table,
        arm_box_contact_steps=arm_box,
        assist_mean_frac=assist_sum / n_done,
        assist_peak_frac=assist_peak,
        foot_slip_m=slip,
        effort=effort / n_done,
        ctrl_clipped_frac=clipped / n_done,
        ik_fail_frac=ik_fail / n_done,
        sim_seconds=n_done * CONTROL_DT,
        wall_seconds=time.perf_counter() - wall0,
        ik_fail_by_phase={
            k2: {"steps": v[0], "leg_over": v[1], "arm_over": v[2]} for k2, v in ik_phase.items()
        },
        plan_mode=plan.mode,
        box_priority=box_priority,
    )


def run_locomotion(
    sc: Scenario,
    kind: str,
    *,
    assist_cap: float = 0.0,
    duration: float = 10.0,
    cfg: ExpertConfig | None = None,
    sensing: Sensing | None = None,
    sensing_seed: int = 0,
) -> dict:
    """Stand or walk gate episode on the G1 in the carry scene with the box left alone.

    Stand passes if the robot stays up for ``duration`` s. Walk reports the RMS error between
    the commanded forward speed and the pelvis forward speed over 1 s windows after the settle,
    and passes if it stays up and that RMS error is at most 0.25 m/s (the HomeStride rule).
    """
    cfg = cfg or ExpertConfig()
    sensing = sensing if sensing is not None else Sensing()
    rng = np.random.default_rng(sensing_seed)
    scene = CarryScene(sc)
    scene.reset()
    plan = plan_locomotion(kind, cfg, duration, sc.source_height)
    ctl = BodyController(scene, plan, cfg, sensing, rng)
    d = scene.data
    weight = scene.total_mass * 9.81
    xs: list[float] = []
    assist_sum = 0.0
    n = int(round(duration / CONTROL_DT))
    fell_at = None
    k = 0
    for k in range(n):  # noqa: B007
        t = k * CONTROL_DT
        pxy = pelvis_target(plan, t, cfg)
        hands = hand_targets(plan, t, pxy, cfg)
        ctrl, _, _ = ctl.command(t, pxy, hands, np.eye(3))
        w = scene.step(
            ctrl, (np.array([*pxy, cfg.stand_height]), 0.0, assist_cap, cfg.assist_gains)
        )
        assist_sum += float(np.linalg.norm(w[:3])) / weight
        xs.append(float(d.qpos[0]))
        if d.qpos[2] < 0.5 or scene.torso_tilt() > 0.8:
            fell_at = t
            break
    out = {
        "seed": sc.seed,
        "sensing_seed": sensing_seed,
        "kind": kind,
        "assist_cap": assist_cap,
        "fell_at_s": fell_at,
        "upright_s": fell_at if fell_at is not None else duration,
        "assist_mean_frac": assist_sum / (k + 1),
    }
    if kind == "stand":
        out["passed"] = fell_at is None
    else:
        v_cmd = commanded_speed(cfg)
        per_s = int(round(1.0 / CONTROL_DT))
        x = np.array(xs)
        vs = [(x[i + per_s] - x[i]) for i in range(int(0.6 / CONTROL_DT), len(x) - per_s, per_s)]
        rms = float(np.sqrt(np.mean((np.array(vs) - v_cmd) ** 2))) if vs else None
        out["commanded_mps"] = v_cmd
        out["rms_speed_error_mps"] = rms
        out["passed"] = fell_at is None and rms is not None and rms <= 0.25
    return out

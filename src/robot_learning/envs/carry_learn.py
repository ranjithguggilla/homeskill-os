"""HomeCarry for learning: a frozen low level, a learned upper body and a five-stage curriculum.

Split of the controller (decided before any training, written here so every variant shares it):

* frozen low level (scripted, from step seven): the phase plan, the open-loop footstep gait and
  leg IK (cached per plan, it does not depend on the state), torso-tilt feedback on the ankles,
  gravity compensation, the first-order arm filter, ramped targets and the capped pelvis assist;
* learned: the 14 arm joint targets every 20 ms. The policy sees only what the expert's sensing
  model gives it (noisy base, box pose and hand forces) plus the task plan (phase, phase
  progress, the plan's palm waypoints and the placement target). No simulator truth.
* optionally (``leg_residual > 0``) the policy also adds a bounded residual to the 12 leg joint
  targets: the "fine-tuned low level" arm of the comparison, which is the only way a learned
  policy can take over the balance the pelvis assist gives the expert.

Actions are normalised to [-1, 1]: 0 is the ready posture, +-1 is half the joint range either
side of it, clipped to the joint limits. That scaling uses the asset's limits only, so the
variants trained without demonstrations get no hint from the expert.

Stages (each one a time window on a plan; resets inside a window restore a state recorded from
the expert on the same scenario, reference-state initialisation as in DeepMimic):

=============  ==========  ===============================  ===================================
stage          plan        window                           success at the end of the window
=============  ==========  ===============================  ===================================
reach          pickplace   reach start to grasp end         both palms on the box, box not moved
pickplace      pickplace   reach start to plan end          written rule, box back on the source
payload_stand  pickplace*  transport (a 4 s hold)           box held up, level, nobody fell
payload_walk   carry       transport (the walk)             box held up and level at place stance
full           carry       whole plan from the start        written rule (step seven)
=============  ==========  ===============================  ===================================

(*) the pick-place plan with a 4 s hold after the lift.

Reward terms, each logged per step and per episode: reach, grasp, lift, place, release,
balance, locomotion, tracking (only in the tracking variants), energy, contact, limits, and
terminal success / drop / fall. Success is never read from the reward: it is the written rule.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from ..motion.carry_expert import (
    PHASE_ID,
    PHASES,
    PLACE_TOLERANCE_M,
    TILT_LIMIT_DEG,
    BodyController,
    ExpertConfig,
    Plan,
    Sensing,
    TaskSpec,
    _rot_z,
    feet_targets,
    hand_targets,
    pelvis_target,
    plan_task,
)
from ..motion.ik import IKConfig, IKTarget, solve_ik
from .carry import ARM_JOINTS, CONTROL_DT, LEG_JOINTS, CarryScene, Scenario, sample_scenario

ARMS = ARM_JOINTS["left"] + ARM_JOINTS["right"]
LEGS = LEG_JOINTS["left"] + LEG_JOINTS["right"]
GRIP_PHASES = ("grasp", "lift", "transport", "place")
TIME_PAD = 3.0  # s after the plan for the full and pick-place stages, as in step seven


@dataclass(frozen=True)
class StageDef:
    name: str
    mode: str
    hold: float
    start: str | None  # phase whose start opens the window; None = t 0
    end: str | None  # phase whose end closes the window; None = plan end plus the pad


STAGES = {
    "reach": StageDef("reach", "pickplace", 0.6, "reach", "grasp"),
    "pickplace": StageDef("pickplace", "pickplace", 0.6, "reach", None),
    "payload_stand": StageDef("payload_stand", "pickplace", 4.0, "transport", "transport"),
    "payload_walk": StageDef("payload_walk", "carry", 0.6, "transport", "transport"),
    "full": StageDef("full", "carry", 0.6, None, None),
    # whole pick-place plans from t 0: used to record the reset pool and demonstrations
    "pickplace_from_start": StageDef("pickplace_from_start", "pickplace", 0.6, None, None),
    "payload_from_start": StageDef("payload_from_start", "pickplace", 4.0, None, None),
}
FROM_START = {
    ("carry", 0.6): "full",
    ("pickplace", 0.6): "pickplace_from_start",
    ("pickplace", 4.0): "payload_from_start",
}
CURRICULUM = ("reach", "pickplace", "payload_stand", "payload_walk", "full")
PLAN_KEYS = {("pickplace", 0.6), ("pickplace", 4.0), ("carry", 0.6)}

REWARD_WEIGHTS = {
    "reach": 1.0,
    "grasp": 1.0,
    "lift": 1.0,
    "place": 1.0,
    "release": 1.0,
    "balance": 0.5,
    "locomotion": 0.5,
    "tracking": 0.5,
    "energy": 0.1,
    "contact": 0.5,
    "limits": 0.1,
    "terminal": 1.0,
}
TERMINAL = {"success": 10.0, "drop": -5.0, "fall": -5.0}


def spec_for(seed: int) -> TaskSpec:
    """Same task assignment as step seven's benches (destination and placement from the seed)."""
    return TaskSpec(
        destination=("left", "right")[seed % 2], placement=("front", "centre")[(seed // 2) % 2]
    )


def make_plan(sc: Scenario, mode: str, hold: float, cfg: ExpertConfig | None = None) -> Plan:
    return plan_task(sc, spec_for(sc.seed), cfg, mode=mode, hold_after_lift=hold)


# --- frozen low level ---------------------------------------------------------------------


def leg_schedule(scene: CarryScene, plan: Plan, cfg: ExpertConfig) -> tuple[np.ndarray, np.ndarray]:
    """Open-loop leg joint targets for every control step of the plan (plus the pad).

    The step-seven controller solves the leg IK every step with the base fixed at the planned
    pelvis pose, warm-started from the previous step. Nothing in it reads the state, so the
    whole sequence is solved once and cached. Returns (targets (N, 12), the initial full qpos
    after the bent-knee crouch solve).
    """
    ctl = BodyController(scene, plan, cfg, Sensing.off(), np.random.default_rng(0))
    q0 = scene.data.qpos.copy()
    n = int(np.ceil((plan.duration + TIME_PAD) / CONTROL_DT)) + 1
    out = np.zeros((n, len(LEGS)))
    qa = scene.qadr
    q_leg = ctl.q_leg.copy()
    for k in range(n):
        t = k * CONTROL_DT
        pxy = pelvis_target(plan, t, cfg)
        q_leg[0:3] = [pxy[0], pxy[1], cfg.stand_height]
        q_leg[3:7] = [1, 0, 0, 0]
        r = solve_ik(
            scene.model,
            BodyController._feet(feet_targets(plan, t, cfg)),
            q_leg,
            joints=LEGS,
            fixed_base=True,
            cfg=ctl.ikc,
            data=ctl.ik_data,
        )
        q_leg = r.q
        out[k] = [q_leg[qa[j]] for j in LEGS]
    return out, q0


class ExpertArms:
    """The step-seven expert's arm logic, callable on any state: grip-force loop, level hold,
    placement correction, palm waypoints and arm IK. Used for demonstrations, for DAgger labels
    on learner-visited states and as the scripted-arm baseline. Privileged (reads the box
    orientation and contact forces through the sensing model, like the expert)."""

    def __init__(self, scene: CarryScene, plan: Plan, cfg: ExpertConfig, sensing: Sensing):
        self.scene, self.plan, self.cfg, self.sensing = scene, plan, cfg, sensing
        self.rz = _rot_z(plan.grasp_yaw)
        self.ikc = IKConfig(max_iters=cfg.ik_iters, tol_pos=5e-4, tol_rot=5e-3)
        self.ik_data = mujoco.MjData(scene.model)
        self.reset_state()

    def reset_state(self, q_arm: np.ndarray | None = None) -> None:
        self.squeeze = {"left": self.cfg.squeeze, "right": self.cfg.squeeze}
        self.level = 0.0
        self.q_arm = None if q_arm is None else q_arm.copy()
        self.arm_err = 0.0

    def state(self) -> dict:
        return {
            "squeeze": dict(self.squeeze),
            "level": self.level,
            "q_arm": None if self.q_arm is None else self.q_arm.copy(),
        }

    def load(self, st: dict) -> None:
        self.squeeze = dict(st["squeeze"])
        self.level = st["level"]
        self.q_arm = None if st["q_arm"] is None else st["q_arm"].copy()

    def targets(
        self,
        t: float,
        phase: str,
        hands: np.ndarray,
        base: np.ndarray,
        force: dict,
        events: dict,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Arm joint targets (14, pre-filter) the expert would command at this state."""
        cfg, scene, d, m = self.cfg, self.scene, self.scene.data, self.scene.model
        hands = hands.copy()
        if "lift" in events and phase in GRIP_PHASES:
            rb = self.rz.T @ d.xmat[scene.box].reshape(3, 3)
            pitch = float(np.arcsin(np.clip(-rb[2, 0], -1, 1)))
            pitch += float(rng.normal(0, self.sensing.imu_tilt_std))
            self.level = float(
                np.clip(
                    self.level - cfg.level_ki * pitch * CONTROL_DT,
                    -cfg.level_limit,
                    cfg.level_limit,
                )
            )
        elif phase not in GRIP_PHASES:
            if cfg.retreat_lift and cfg.level_rampout_s > 0:
                dl = cfg.level_limit * CONTROL_DT / cfg.level_rampout_s
                self.level = float(np.sign(self.level) * max(abs(self.level) - dl, 0.0))
            else:
                self.level = 0.0
        if cfg.place_correction and phase == "place" and "lift" in events:
            sl, sr = m.site("left_hand").id, m.site("right_hand").id
            mid = 0.5 * (d.site_xpos[sl] + d.site_xpos[sr])
            box_seen = scene.box_pose()[0] + rng.normal(0, self.sensing.box_pos_std, 3)
            hands[:, :2] -= (box_seen - mid)[:2]
        cl, sn = np.cos(self.level), np.sin(self.level)
        hand_rot = self.rz @ np.array([[cl, 0, sn], [0, 1, 0], [-sn, 0, cl]])
        if phase in GRIP_PHASES:
            side_axis = self.rz[:, 1]
            for i, hs in enumerate(("left", "right")):
                if "grasp" in events or force[hs] > 0.5:
                    self.squeeze[hs] += cfg.grip_ki * (cfg.grip_force - force[hs]) * CONTROL_DT
                    self.squeeze[hs] = float(np.clip(self.squeeze[hs], *cfg.grip_range))
                sgn = -1.0 if hs == "left" else 1.0
                hands[i] = hands[i] + sgn * side_axis * (self.squeeze[hs] - cfg.squeeze)
        q = d.qpos.copy() if self.q_arm is None else self.q_arm.copy()
        q[:7] = base
        for j in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"):
            q[scene.qadr[j]] = d.qpos[scene.qadr[j]]
        r = solve_ik(
            m,
            [IKTarget("left_hand", hands[0], hand_rot), IKTarget("right_hand", hands[1], hand_rot)],
            q,
            joints=ARMS,
            fixed_base=True,
            cfg=self.ikc,
            data=self.ik_data,
        )
        self.q_arm = r.q
        self.arm_err = max(r.pos_errors.values())
        return np.array([r.q[scene.qadr[j]] for j in ARMS])


# --- task bookkeeping (the written rules) ------------------------------------------------


@dataclass
class TaskMonitor:
    """Events and the written success checks, shared by every stage (same rule as step seven)."""

    sc: Scenario
    plan: Plan
    events: dict = field(default_factory=dict)
    dropped: bool = False
    fell: bool = False
    robot_table_steps: int = 0
    arm_box_steps: int = 0

    @property
    def dest(self) -> str:
        return self.plan.dest_table or self.plan.spec.destination

    def update(self, scene: CarryScene, info, t: float, phase: str) -> None:
        sc, ev = self.sc, self.events
        bpos, _ = scene.box_pose()
        self.robot_table_steps += int(bool(info.robot_table))
        self.arm_box_steps += int(info.arm_box)
        if min(info.pad_force.values()) > 1.0 and "grasp" not in ev and phase in GRIP_PHASES:
            ev["grasp"] = t
        lifted = bpos[2] > sc.source_height + sc.box_half[2] + 0.03
        if "grasp" in ev and "lift" not in ev and info.box_table is None and lifted:
            ev["lift"] = t
        if info.box_table == self.dest and "place" not in ev and "lift" in ev:
            ev["place"] = t
        hands_off = max(info.pad_force.values()) < 0.1
        if "place" in ev and "release" not in ev and hands_off:
            ev["release"] = t
        if info.box_floor:
            self.dropped = True
        low = bpos[2] < min(sc.dest_heights.values()) - 0.05
        if "lift" in ev and "place" not in ev and info.box_table is None and low:
            self.dropped = True
        d = scene.data
        if d.qpos[2] < 0.5 or scene.torso_tilt() > 0.8:
            self.fell = True

    def full_checks(self, scene: CarryScene, info) -> dict:
        bpos, _ = scene.box_pose()
        err = float(np.linalg.norm(bpos[:2] - self.plan.place_target))
        tilt = float(np.degrees(scene.box_tilt()))
        return {
            "fall": self.fell,
            "drop": self.dropped,
            "no_grasp": "grasp" not in self.events,
            "no_lift": "lift" not in self.events,
            "not_placed": info.box_table != self.dest,
            "placement_error": err > PLACE_TOLERANCE_M,
            "tilted": tilt > TILT_LIMIT_DEG,
            "not_released": max(info.pad_force.values()) > 0.1 or "release" not in self.events,
            "prohibited_contact": self.robot_table_steps > 0,
            "not_stopped": "stop" not in self.events,
        }

    def held_checks(self, scene: CarryScene, info) -> dict:
        bpos, _ = scene.box_pose()
        tilt = float(np.degrees(scene.box_tilt()))
        sc = self.sc
        return {
            "fall": self.fell,
            "drop": self.dropped,
            "no_grasp": min(info.pad_force.values()) <= 1.0,
            "no_lift": bpos[2] <= sc.source_height + sc.box_half[2] + 0.03
            or info.box_table is not None,
            "tilted": tilt > TILT_LIMIT_DEG,
            "prohibited_contact": self.robot_table_steps > 0,
        }


FAILURE_ORDER = (
    "fall",
    "drop",
    "no_grasp",
    "box_moved",
    "no_lift",
    "not_placed",
    "placement_error",
    "tilted",
    "not_released",
    "prohibited_contact",
    "not_at_place",
    "not_stopped",
)


def first_failure(checks: dict) -> str:
    return next((f for f in FAILURE_ORDER if checks.get(f)), "")


# --- reset pool -------------------------------------------------------------------------


POOL_DIR = Path("runs/step8/pool")


def pool_path(seed: int, mode: str, hold: float) -> Path:
    return POOL_DIR / f"{seed}_{mode}_{hold:.1f}.pkl"


def load_pool_entry(seed: int, mode: str, hold: float) -> dict | None:
    p = pool_path(seed, mode, hold)
    if not p.exists():
        return None
    with p.open("rb") as f:
        return pickle.load(f)


# --- the environment ---------------------------------------------------------------------


OBS_DIM = 9 + 1 + 6 + 6 + 3 + 2 + 1 + 3 + 2 + 14 + 14 + 2 + 2 + 14


class CarryLearnEnv(gym.Env):
    """Gymnasium env over the frozen low level; see the module docstring for the split."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        stage: str = "full",
        band: str = "nominal",
        seeds: list[int] | None = None,
        assist_cap: float = 0.25,
        tracking: str | None = None,  # None, "expert" or "human"
        human_refs: list[np.ndarray] | None = None,
        leg_residual: float = 0.0,  # rad per unit action on each leg target; 0 = frozen legs
        sensing: Sensing | None = None,
        cfg: ExpertConfig | None = None,
        expert_arms: bool = False,  # also compute the expert's targets every step (labels)
        rng_seed: int = 0,
    ):
        super().__init__()
        self.stage = stage
        self.band = band
        self.seeds = list(seeds) if seeds is not None else None
        self.assist_cap = assist_cap
        self.tracking = tracking
        self.human_refs = human_refs or []
        self.leg_residual = leg_residual
        self.sensing = sensing if sensing is not None else Sensing()
        self.cfg = cfg or ExpertConfig()
        self.want_expert = expert_arms
        self.np_random_local = np.random.default_rng(rng_seed)
        self.n_act = len(ARMS) + (len(LEGS) if leg_residual > 0 else 0)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.n_act,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self._cache: dict = {}
        self.scene: CarryScene | None = None

    # -- setup ---------------------------------------------------------------------------
    def _scene_for(self, seed: int, mode: str, hold: float):
        key = (seed, mode, hold)
        if key in self._cache:
            return self._cache[key]
        sc = sample_scenario(seed, self.band)
        scene = CarryScene(sc)
        scene.reset()
        plan = make_plan(sc, mode, hold, self.cfg)
        entry = load_pool_entry(seed, mode, hold)
        if entry is not None and entry.get("legs") is not None:
            legs, q0 = entry["legs"], entry["q0"]
        else:
            legs, q0 = leg_schedule(scene, plan, self.cfg)
        val = (scene, plan, legs, q0, entry)
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[key] = val
        return val

    def _arm_scale(self, scene: CarryScene):
        m = scene.model
        lo = np.array([m.jnt_range[m.joint(j).id][0] for j in ARMS])
        hi = np.array([m.jnt_range[m.joint(j).id][1] for j in ARMS])
        return lo, hi

    # -- gym API -------------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        options = options or {}
        rng = self.np_random_local if seed is None else np.random.default_rng(seed)
        self.rng = rng
        stage = options.get("stage", self.stage)
        sd = STAGES[stage]
        sc_seed = options.get("scenario_seed")
        if sc_seed is None:
            sc_seed = int(rng.choice(self.seeds)) if self.seeds else int(rng.integers(1 << 30))
        self.stage_now = stage
        scene, plan, legs, q0, entry = self._scene_for(sc_seed, sd.mode, sd.hold)
        self.scene, self.plan, self.legs, self.pool = scene, plan, legs, entry
        self.sc = scene.scenario
        m, d = scene.model, scene.data
        scene.reset()
        scene.contact_log.clear()
        self.lo_arm, self.hi_arm = self._arm_scale(scene)
        self.q_ready = self._ready_arm(scene, q0)
        half = 0.5 * (self.hi_arm - self.lo_arm)
        self.arm_scale = np.minimum(half, 1.5)
        self.ctrl_lo = m.actuator_ctrlrange[:, 0]
        self.ctrl_hi = m.actuator_ctrlrange[:, 1]
        self.key_ctrl = d.ctrl.copy()
        self.act_arm = np.array([scene.act[j] for j in ARMS])
        self.act_leg = np.array([scene.act[j] for j in LEGS])
        self.arm_q_adr = np.array([scene.qadr[j] for j in ARMS])
        self.arm_v_adr = np.array([scene.dadr[j] for j in ARMS])
        self.bias = rng.normal(0, self.sensing.imu_bias_std, 2)
        self.monitor = TaskMonitor(self.sc, plan)
        self.expert = ExpertArms(scene, plan, self.cfg, self.sensing)
        self.force = {"left": 0.0, "right": 0.0}
        self.prev_action = np.zeros(self.n_act)
        self.weight = scene.total_mass * 9.81
        # window
        t_start = plan.phase_span(sd.start)[0] if sd.start else 0.0
        t_end = plan.phase_span(sd.end)[1] if sd.end else plan.duration + TIME_PAD
        self.k = int(round(t_start / CONTROL_DT))
        self.k_end = int(round(t_end / CONTROL_DT))
        self.k_start = self.k
        if self.k > 0:
            if entry is None or self.k not in entry["snapshots"]:
                raise RuntimeError(f"no recorded state for seed {sc_seed} {sd.mode} at {t_start}")
            snap = entry["snapshots"][self.k]
            d.qpos[:] = snap["qpos"]
            d.qvel[:] = snap["qvel"]
            scene._last_ctrl = None if snap["ctrl"] is None else snap["ctrl"].copy()
            mujoco.mj_forward(m, d)
            self.arm_cmd = snap["arm_cmd"].copy()
            self.expert.load(snap["expert"])
            self.monitor.events = dict(snap["events"])
            self.force = dict(snap["force"])
            # the previous action is the expert's last arm target, normalised
            self.prev_action[: len(ARMS)] = np.clip(
                (snap["q_arm_target"] - self.q_ready) / self.arm_scale, -1, 1
            )
        else:
            d.qpos[:] = q0
            d.qvel[:] = 0
            mujoco.mj_forward(m, d)
            self.arm_cmd = None
        self.ref = self._reference(entry) if self.tracking else None
        self.terms_sum = dict.fromkeys(REWARD_WEIGHTS, 0.0)
        self.assist_sum = 0.0
        self.effort_sum = 0.0
        self.steps = 0
        self.last_info = scene.contacts()
        self.expert_target = None
        self.pelvis_err_sum = 0.0
        self._prepare_step()
        return self._obs(), {"stage": stage, "scenario_seed": sc_seed}

    def _ready_arm(self, scene: CarryScene, q0: np.ndarray) -> np.ndarray:
        """Arm joints of the ready posture (the plan's first palm key) by IK from the crouch."""
        key = ("ready", scene.scenario.seed, self.plan.mode)
        if key in self._cache:
            return self._cache[key]
        q = q0.copy()
        pxy = pelvis_target(self.plan, 0.0, self.cfg)
        hands = hand_targets(self.plan, 0.0, pxy, self.cfg)
        r = solve_ik(
            scene.model,
            [
                IKTarget("left_hand", hands[0], np.eye(3)),
                IKTarget("right_hand", hands[1], np.eye(3)),
            ],
            q,
            joints=ARMS,
            fixed_base=True,
            cfg=IKConfig(max_iters=200),
        )
        out = np.array([r.q[scene.qadr[j]] for j in ARMS])
        self._cache[key] = out
        return out

    def _reference(self, entry: dict | None) -> np.ndarray | None:
        if self.tracking == "expert":
            return None if entry is None else entry.get("q_arm_ref")
        if self.tracking == "human" and self.human_refs:
            from ..policies.references import warp_human_reference

            clip = self.human_refs[int(self.rng.integers(len(self.human_refs)))]
            return warp_human_reference(clip, self.plan, self.q_ready, self.k_end + 1)
        return None

    # -- per step ------------------------------------------------------------------------
    def _sensed_base(self) -> np.ndarray:
        d, s = self.scene.data, self.sensing
        q = d.qpos[:7].copy()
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

    def _prepare_step(self) -> None:
        """Plan quantities and sensed state at the current control step (used by obs and step)."""
        t = self.k * CONTROL_DT
        self.t = t
        self.phase = self.plan.phase_at(t)
        self.pxy = pelvis_target(self.plan, t, self.cfg)
        self.hands_plan = hand_targets(self.plan, t, self.pxy, self.cfg)
        self.base = self._sensed_base()
        self.box_seen = self.scene.box_pose()[0] + self.rng.normal(0, self.sensing.box_pos_std, 3)
        if self.want_expert:
            self.expert_target = self.expert.targets(
                t, self.phase, self.hands_plan, self.base, self.force, self.monitor.events, self.rng
            )

    def _obs(self) -> np.ndarray:
        scene, d, m = self.scene, self.scene.data, self.scene.model
        base = self.base
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, base[3:7])
        r = r.reshape(3, 3)
        yaw = np.arctan2(r[1, 0], r[0, 0])
        ry = _rot_z(yaw)
        p = base[:3]
        sl, sr = m.site("left_hand").id, m.site("right_hand").id
        palms = np.stack([d.site_xpos[sl], d.site_xpos[sr]])
        phase_oh = np.zeros(len(PHASES))
        phase_oh[PHASE_ID[self.phase]] = 1.0
        t0, t1 = self.plan.phase_span(self.phase)
        prog = np.clip((self.t - t0) / max(t1 - t0, 1e-6), 0, 1)
        to_target = ((self.hands_plan - palms) @ ry).ravel()
        rz = _rot_z(self.plan.grasp_yaw)
        palm_box = ((palms - self.box_seen) @ rz).ravel()
        box_rel = (self.box_seen - p) @ ry
        rb = rz.T @ d.xmat[scene.box].reshape(3, 3)
        box_tilt = [float(np.clip(-rb[2, 0], -1, 1)), float(np.clip(rb[2, 1], -1, 1))]
        box_h = [self.box_seen[2] - self.sc.source_height - self.sc.box_half[2]]
        dest_h = (
            self.sc.source_height
            if self.plan.mode == "pickplace"
            else self.sc.dest_heights[self.plan.spec.destination]
        )
        tgt = np.array([*self.plan.place_target, dest_h]) - p
        tgt[:2] = tgt[:2] @ ry[:2, :2]
        forces = [self.force["left"] / 50.0, self.force["right"] / 50.0]
        q = d.qpos[self.arm_q_adr]
        qn = (q - self.q_ready) / self.arm_scale
        qv = d.qvel[self.arm_v_adr] * 0.1
        tilt = [np.arctan2(r[0, 2], r[2, 2]), np.arctan2(-r[1, 2], r[2, 2])]
        vel = (d.qvel[0:2] @ ry[:2, :2]).tolist()
        o = np.concatenate(
            [
                phase_oh,
                [prog],
                to_target,
                palm_box,
                box_rel,
                box_tilt,
                box_h,
                tgt,
                forces,
                qn,
                qv,
                tilt,
                vel,
                self.prev_action[: len(ARMS)],
            ]
        )
        return np.clip(o, -10, 10).astype(np.float32)

    def arm_targets_from_action(self, a: np.ndarray) -> np.ndarray:
        q = self.q_ready + self.arm_scale * np.clip(a[: len(ARMS)], -1, 1)
        return np.clip(q, self.lo_arm, self.hi_arm)

    def action_from_arm_targets(self, q: np.ndarray) -> np.ndarray:
        return np.clip((q - self.q_ready) / self.arm_scale, -1, 1)

    def step(self, action: np.ndarray, *, arm_targets: np.ndarray | None = None):
        """``arm_targets`` (14 joint angles) overrides the action: used to run the expert."""
        scene, m, d, cfg = self.scene, self.scene.model, self.scene.data, self.cfg
        a = np.asarray(action, dtype=float)
        q_arm = arm_targets if arm_targets is not None else self.arm_targets_from_action(a)
        if arm_targets is not None:
            a = np.zeros(self.n_act)
            a[: len(ARMS)] = self.action_from_arm_targets(arm_targets)
        clip_frac = float(np.mean((q_arm <= self.lo_arm + 1e-6) | (q_arm >= self.hi_arm - 1e-6)))
        if self.arm_cmd is None:
            self.arm_cmd = q_arm.copy()
        else:
            self.arm_cmd = self.arm_cmd + cfg.arm_filter * (q_arm - self.arm_cmd)
        target = self.key_ctrl.copy()
        k_leg = min(self.k, len(self.legs) - 1)
        leg = self.legs[k_leg].copy()
        if self.leg_residual > 0:
            leg = leg + self.leg_residual * np.clip(a[len(ARMS) :], -1, 1)
        target[self.act_leg] = leg
        target[self.act_arm] = self.arm_cmd
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, self.base[3:7])
        r = r.reshape(3, 3)
        pitch_err = np.arctan2(r[0, 2], r[2, 2])
        roll_err = np.arctan2(-r[1, 2], r[2, 2])
        for f in ("left", "right"):
            target[scene.act[f"{f}_ankle_pitch_joint"]] -= cfg.tilt_gain * pitch_err
            target[scene.act[f"{f}_ankle_roll_joint"]] -= cfg.tilt_gain * roll_err
        ctrl = np.clip(target + scene.gravity_comp(), self.ctrl_lo, self.ctrl_hi)
        ppos = np.array([self.pxy[0], self.pxy[1], cfg.stand_height])
        wrench = scene.step(ctrl, (ppos, 0.0, self.assist_cap, cfg.assist_gains))
        assist = float(np.linalg.norm(wrench[:3])) / self.weight
        effort = float(
            np.mean((d.actuator_force / np.maximum(m.actuator_forcerange[:, 1], 1)) ** 2)
        )
        info = scene.contacts()
        self.last_info = info
        self.force = {
            s: max(0.0, v + float(self.rng.normal(0, self.sensing.force_std))) if v > 0 else 0.0
            for s, v in info.pad_force.items()
        }
        mon = self.monitor
        mon.update(scene, info, self.t, self.phase)
        still = float(np.linalg.norm(d.qvel[0:2])) < 0.05
        if self.t > self.plan.duration and "release" in mon.events and still:
            mon.events.setdefault("stop", self.t)
        self.assist_sum += assist
        self.effort_sum += effort
        terms = self._reward_terms(q_arm, assist, effort, clip_frac, info)
        self.prev_action = a.copy()
        self.k += 1
        self.steps += 1
        done_window = self.k >= self.k_end or (
            STAGES[self.stage_now].end is None and "stop" in mon.events
        )
        terminated = mon.fell or mon.dropped
        success = False
        failure = ""
        if terminated or done_window:
            checks = self.stage_checks(info)
            failure = first_failure(checks)
            success = failure == ""
            terms["terminal"] = (
                TERMINAL["success"]
                if success
                else TERMINAL["fall"]
                if mon.fell
                else TERMINAL["drop"]
                if mon.dropped
                else 0.0
            )
        for k2, v in terms.items():
            self.terms_sum[k2] += v
        reward = float(sum(REWARD_WEIGHTS[k2] * v for k2, v in terms.items()))
        out_info = {"terms": terms}
        if terminated or done_window:
            out_info["episode_summary"] = self.summary(success, failure)
        else:
            self._prepare_step()
        obs = self._obs() if not (terminated or done_window) else self._obs_final()
        return obs, reward, bool(terminated), bool(done_window and not terminated), out_info

    def _obs_final(self) -> np.ndarray:
        self.t = min(self.k, self.k_end) * CONTROL_DT
        self.phase = self.plan.phase_at(self.t)
        self.pxy = pelvis_target(self.plan, self.t, self.cfg)
        self.hands_plan = hand_targets(self.plan, self.t, self.pxy, self.cfg)
        return self._obs()

    def _reward_terms(self, q_arm, assist, effort, clip_frac, info) -> dict:
        scene, d, m, sc = self.scene, self.scene.data, self.scene.model, self.sc
        phase = self.phase
        ev = self.monitor.events
        terms = dict.fromkeys(REWARD_WEIGHTS, 0.0)
        palms = np.stack(
            [d.site_xpos[m.site("left_hand").id], d.site_xpos[m.site("right_hand").id]]
        )
        bpos, _ = scene.box_pose()
        if phase in ("reach", "grasp"):
            dist = float(np.mean(np.linalg.norm(palms - self.hands_plan, axis=1)))
            terms["reach"] = float(np.exp(-10.0 * dist))
        if phase in GRIP_PHASES:
            f = min(info.pad_force.values())
            terms["grasp"] = 1.0 if 10.0 <= f <= 80.0 else (f / 10.0 if f < 10.0 else 0.5)
        if phase in ("lift", "transport") and "grasp" in ev:
            h = bpos[2] - (sc.source_height + sc.box_half[2])
            terms["lift"] = float(np.clip(h / 0.1, 0.0, 1.0)) if info.box_table is None else 0.0
        if phase in ("place", "release", "retreat", "stop") and "lift" in ev:
            err = float(np.linalg.norm(bpos[:2] - self.plan.place_target))
            terms["place"] = float(np.exp(-10.0 * err))
        if phase in ("release", "retreat", "stop") and "place" in ev:
            terms["release"] = 1.0 if max(info.pad_force.values()) < 0.1 else 0.0
        terms["balance"] = -(scene.torso_tilt() ** 2) - assist
        perr = float(np.linalg.norm(d.qpos[0:2] - self.pxy))
        self.pelvis_err_sum += perr
        terms["locomotion"] = -perr
        if self.ref is not None:
            kref = min(self.k, len(self.ref) - 1)
            diff = d.qpos[self.arm_q_adr] - self.ref[kref]
            terms["tracking"] = float(np.exp(-0.5 * float(diff @ diff)))
        terms["energy"] = -effort
        terms["contact"] = -(float(bool(info.robot_table)) + 0.5 * float(info.arm_box))
        terms["limits"] = -clip_frac
        return terms

    def stage_checks(self, info) -> dict:
        mon, scene, sc = self.monitor, self.scene, self.sc
        st = self.stage_now
        if st in ("full", "pickplace", "pickplace_from_start", "payload_from_start"):
            return mon.full_checks(scene, info)
        if st == "reach":
            bpos, _ = scene.box_pose()
            moved = float(np.linalg.norm(bpos[:2] - np.array(sc.box_xy))) > 0.03
            return {
                "fall": mon.fell,
                "drop": mon.dropped,
                "no_grasp": min(info.pad_force.values()) <= 1.0,
                "box_moved": moved,
                "prohibited_contact": mon.robot_table_steps > 0,
            }
        checks = mon.held_checks(scene, info)
        if st == "payload_walk":
            place_xy = pelvis_target(self.plan, self.plan.phase_span("transport")[1], self.cfg)
            checks["not_at_place"] = float(np.linalg.norm(scene.data.qpos[0:2] - place_xy)) > 0.15
        return checks

    def summary(self, success: bool, failure: str) -> dict:
        n = max(self.steps, 1)
        return {
            "stage": self.stage_now,
            "scenario_seed": int(self.sc.seed),
            "success": bool(success),
            "failure": failure,
            "steps": self.steps,
            "fell": self.monitor.fell,
            "dropped": self.monitor.dropped,
            "events": {k: round(v, 3) for k, v in self.monitor.events.items()},
            "assist_mean_frac": self.assist_sum / n,
            "effort": self.effort_sum / n,
            "robot_table_steps": self.monitor.robot_table_steps,
            "arm_box_steps": self.monitor.arm_box_steps,
            "pelvis_err_mean_m": self.pelvis_err_sum / n,
            "terms": {k: v for k, v in self.terms_sum.items()},
            "box_tilt_deg": float(np.degrees(self.scene.box_tilt())),
        }


# --- building the reset pool and demonstrations ----------------------------------------


def run_expert(
    env: CarryLearnEnv, scenario_seed: int, stage: str, *, record: bool = False, rng_seed: int = 0
) -> dict:
    """Drive the env with the expert's arm targets from the stage start; optional recording."""
    env.want_expert = True
    obs, _ = env.reset(seed=rng_seed, options={"stage": stage, "scenario_seed": scenario_seed})
    rows: dict[str, list] = {"obs": [], "action": [], "phase": [], "t": []}
    snaps: dict[int, dict] = {}
    q_arm_ref = []
    keep = {int(round(p.t0 / CONTROL_DT)) for p in env.plan.phases}
    done = False
    summary: dict = {}
    while not done:
        k = env.k
        snap = {
            "qpos": env.scene.data.qpos.copy(),
            "qvel": env.scene.data.qvel.copy(),
            "ctrl": None if env.scene._last_ctrl is None else env.scene._last_ctrl.copy(),
            "arm_cmd": None if env.arm_cmd is None else env.arm_cmd.copy(),
            "expert": env.expert.state(),
            "events": dict(env.monitor.events),
            "force": dict(env.force),
            "q_arm_target": env.expert_target.copy(),
        }
        if k in keep:
            snaps[k] = snap
        q_arm_ref.append(env.scene.data.qpos[env.arm_q_adr].copy())
        target = env.expert_target
        if record:
            rows["obs"].append(obs)
            rows["action"].append(env.action_from_arm_targets(target).astype(np.float32))
            rows["phase"].append(PHASE_ID[env.phase])
            rows["t"].append(env.t)
        obs, _, term, trunc, info = env.step(np.zeros(env.n_act), arm_targets=target)
        done = term or trunc
        if done:
            summary = info["episode_summary"]
    env.want_expert = False
    out = {"summary": summary, "snapshots": snaps, "q_arm_ref": np.array(q_arm_ref)}
    if record:
        out["demo"] = {k: np.asarray(v) for k, v in rows.items()}
    return out

"""HomeCarry: a box on a waist-height table, carried by the G1 to a second table.

The scene is built with ``mujoco.MjSpec`` from the committed mesh-free G1-with-hands model, so
it needs no network and no meshes:

* collision primitives on the robot: the step-six capsules for torso, pelvis, arms and legs
  (used to detect prohibited contact with furniture) and one flat pad on each palm, which is the
  only part of the robot meant to touch the box;
* a free box with its own mass and friction (``condim`` 4, so torsional friction resists the
  box spinning between the two palms);
* one source table and two candidate destination tables (left and right of the source), all
  with their own height and friction.

Grasping is modelled contact: the box stays up only because the palm pads squeeze it and
friction carries the load. A welded grasp (an equality constraint between the box and the left
wrist) exists as a debugging baseline and is labelled as such everywhere it is reported.

Frames: world z up, robot starts at the origin facing +x. Lengths in metres, masses in kg,
forces in newtons, times in seconds. The control period is 20 ms (10 physics steps of 2 ms).

The hands model keyframe puts both ``thumb_1`` joints 0.0028 rad past their limits (found in
step five). The scene clamps that keyframe, qpos and ctrl, into the joint and control ranges.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache

import mujoco
import numpy as np

from ..motion.asset import DATA_DIR, load_model
from ..motion.retarget import CAPSULES

MODEL_FILE = DATA_DIR / "g1_with_hands_kinematic.xml"
PHYSICS_DT = 0.002
CONTROL_DT = 0.02
SUBSTEPS = int(round(CONTROL_DT / PHYSICS_DT))

# collision bit masks: robot geoms (2) only touch world/object geoms (1)
ROBOT_CONTYPE, ROBOT_CONAFF = 2, 1
WORLD_CONTYPE, WORLD_CONAFF = 1, 2
OBJECT_CONTYPE, OBJECT_CONAFF = 1, 3

# palm pads in the wrist_yaw_link frame: fingers point along +x, the palm normal is -y (left)
# and +y (right), measured from the finger-curl direction of the index finger. Each palm gets a
# 2 x 2 grid of small, slightly soft spheres (a compliant palm), whose surfaces sit 4 mm proud
# of the asset's thumb collision box (it reaches 0.0493 m along the normal at the keyframe
# thumb pose). The softness lets all four touch despite the 1-3 degree wrist tilt the arm's
# compliance leaves, so the grip is a patch, not a line or a point. Three earlier pad shapes
# failed on dev and are kept in the step-seven notes: a thin box behind the thumb (two thumb
# point contacts), a flat box proud of the thumb (contact on its rear edge, 5 cm behind the box
# centre of mass, box crept out in pitch) and a vertical capsule (one point carried all the
# load, and two opposing points act as a hinge).
PAD_RADIUS = 0.010
PAD_POINTS = ((0.060, -0.025), (0.060, 0.025), (0.110, -0.025), (0.110, 0.025))  # (x, z)
PAD_CENTRE_Y = 0.043  # sphere centres along the palm normal from the link origin
PAD_SURFACE_FROM_SITE = 0.049  # palm site (0.004 m off the link origin) to the pad surface
PAD_SOLREF = (0.02, 1.0)
PAD_SOLIMP = (0.3, 0.9, 0.006, 0.5, 2.0)

TABLE_HALF_XY = (0.25, 0.30)
TABLE_THICK = 0.04
ARM_JOINTS = {
    side: [
        f"{side}_shoulder_pitch_joint",
        f"{side}_shoulder_roll_joint",
        f"{side}_shoulder_yaw_joint",
        f"{side}_elbow_joint",
        f"{side}_wrist_roll_joint",
        f"{side}_wrist_pitch_joint",
        f"{side}_wrist_yaw_joint",
    ]
    for side in ("left", "right")
}
LEG_JOINTS = {
    side: [
        f"{side}_hip_pitch_joint",
        f"{side}_hip_roll_joint",
        f"{side}_hip_yaw_joint",
        f"{side}_knee_joint",
        f"{side}_ankle_pitch_joint",
        f"{side}_ankle_roll_joint",
    ]
    for side in ("left", "right")
}
WAIST_JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
FINGER_JOINTS = {
    side: [
        f"{side}_hand_{f}_joint"
        for f in ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
    ]
    for side in ("left", "right")
}


@dataclass(frozen=True)
class Band:
    """Sampling ranges for one scenario family (train/dev/nominal or held-out)."""

    box_mass: tuple[float, float] = (0.5, 1.5)
    box_friction: tuple[float, float] = (0.7, 1.0)
    table_friction: tuple[float, float] = (0.5, 0.8)
    table_height: tuple[float, float] = (0.68, 0.74)
    box_x_jitter: tuple[float, float] = (-0.03, 0.03)
    box_y_jitter: tuple[float, float] = (-0.04, 0.04)
    box_yaw: tuple[float, float] = (-0.15, 0.15)
    target_offset: tuple[float, float] = (0.95, 1.25)  # |y| of the destination tables


NOMINAL = Band()
# unseen dynamics and placement: heavier and more slippery boxes, wider pose spread
HELDOUT = Band(
    box_mass=(1.5, 2.5),
    box_friction=(0.45, 0.65),
    table_friction=(0.35, 0.5),
    table_height=(0.64, 0.68),
    box_x_jitter=(-0.06, 0.06),
    box_y_jitter=(-0.08, 0.08),
    box_yaw=(-0.35, 0.35),
    target_offset=(1.25, 1.45),
)
BANDS = {"nominal": NOMINAL, "heldout": HELDOUT}

# scenario seeds: dev for tuning, nominal and held-out for evaluation only
SEED_BASE = {"dev": 7_100_000, "nominal": 7_000_000, "heldout": 7_200_000}


@dataclass
class Scenario:
    seed: int
    band: str
    box_mass: float
    box_friction: float
    table_friction: float
    source_height: float
    dest_heights: dict[str, float]
    box_xy: tuple[float, float]
    box_yaw: float
    dest_offsets: dict[str, float]  # signed y of each destination table centre
    box_half: tuple[float, float, float] = (0.09, 0.11, 0.08)
    source_x: float = 0.75  # table centre x; the robot starts at the origin
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def sample_scenario(seed: int, band: str = "nominal") -> Scenario:
    b = BANDS["heldout" if band == "heldout" else "nominal"]
    rng = np.random.default_rng(seed)

    def u(r):
        return float(rng.uniform(*r))

    src_h = u(b.table_height)
    off = u(b.target_offset)
    return Scenario(
        seed=seed,
        band=band,
        box_mass=u(b.box_mass),
        box_friction=u(b.box_friction),
        table_friction=u(b.table_friction),
        source_height=src_h,
        dest_heights={"left": u(b.table_height), "right": u(b.table_height)},
        box_xy=(0.75 - TABLE_HALF_XY[0] + 0.14 + u(b.box_x_jitter), u(b.box_y_jitter)),
        box_yaw=u(b.box_yaw),
        dest_offsets={"left": off, "right": -off},
    )


def scenario_seeds(split: str, n: int) -> list[int]:
    return [SEED_BASE[split] + i for i in range(n)]


@lru_cache(maxsize=1)
def _base_body_pos() -> dict[str, np.ndarray]:
    m = load_model("g1_hands")
    return {m.body(i).name: np.array(m.body_pos[i]) for i in range(m.nbody)}


def clamp_keyframe(spec: mujoco.MjSpec, model: mujoco.MjModel) -> dict:
    """Clamp the keyframe qpos and ctrl into the joint and control ranges; returns the changes."""
    key = spec.keys[0]
    qpos = np.array(key.qpos, dtype=float)
    ctrl = np.array(key.ctrl, dtype=float)
    changes = {}
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or not model.jnt_limited[j]:
            continue
        a = model.jnt_qposadr[j]
        lo, hi = model.jnt_range[j]
        v = float(np.clip(qpos[a], lo, hi))
        if v != qpos[a]:
            changes[model.joint(j).name] = {"from": float(qpos[a]), "to": v}
            qpos[a] = v
    for a in range(model.nu):
        lo, hi = model.actuator_ctrlrange[a]
        ctrl[a] = float(np.clip(ctrl[a], lo, hi))
    key.qpos = qpos
    key.ctrl = ctrl
    return changes


def build_spec(
    sc: Scenario, *, weld: bool = False, box_priority: bool = True
) -> tuple[mujoco.MjSpec, dict]:
    """Compile-ready scene spec. ``box_priority`` gives the box geom contact priority 1, so its
    own friction governs every box contact (pads and tables). Without it MuJoCo takes the larger
    coefficient of the pair, the pads (1.0) win, and the box-friction band never reached the
    grip (found in step seven; step-seven numbers were produced with ``box_priority=False``).
    """
    spec = mujoco.MjSpec.from_file(str(MODEL_FILE))
    spec.modelname = "homecarry_g1"
    spec.option.timestep = PHYSICS_DT
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.noslip_iterations = 10
    spec.option.impratio = 10.0
    base = spec.compile()
    clamped = clamp_keyframe(spec, base)

    for g in spec.geoms:  # existing robot geoms (foot spheres)
        g.contype, g.conaffinity = ROBOT_CONTYPE, ROBOT_CONAFF
    pos = _base_body_pos()
    for name, body, a, b, r in CAPSULES:
        if name.endswith("_hand") or name.endswith("_foot"):
            continue
        end = pos[b[1]] if isinstance(b, tuple) and b and b[0] == "body" else np.array(b)
        g = spec.body(body).add_geom()
        g.name = f"cap_{name}"
        g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        g.fromto = [*a, *end]
        g.size = [r, 0, 0]
        g.contype, g.conaffinity = ROBOT_CONTYPE, ROBOT_CONAFF
        g.density = 0
        g.rgba = [0.55, 0.6, 0.7, 0.35]
    for side, sgn in (("left", -1.0), ("right", 1.0)):
        for i, (px, pz) in enumerate(PAD_POINTS):
            g = spec.body(f"{side}_wrist_yaw_link").add_geom()
            g.name = f"{side}_palm_pad{i}"
            g.type = mujoco.mjtGeom.mjGEOM_SPHERE
            g.size = [PAD_RADIUS, 0, 0]
            g.pos = [px, sgn * PAD_CENTRE_Y, pz]
            g.contype, g.conaffinity = ROBOT_CONTYPE, ROBOT_CONAFF
            g.condim = 4
            g.friction = [1.0, 0.02, 0.0001]
            g.solref = list(PAD_SOLREF)
            g.solimp = list(PAD_SOLIMP)
            g.density = 0
            g.rgba = [0.9, 0.5, 0.2, 1]

    world = spec.worldbody
    floor = world.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [6, 6, 0.1]
    floor.contype, floor.conaffinity = WORLD_CONTYPE, WORLD_CONAFF | 1
    floor.friction = [0.9, 0.005, 0.0001]
    floor.rgba = [0.82, 0.8, 0.76, 1]
    light = world.add_light()
    light.pos = [0, 0, 4]
    light.dir = [0, 0, -1]

    tables = {"source": (sc.source_x, 0.0, sc.source_height)}
    for side in ("left", "right"):
        tables[side] = (sc.source_x, sc.dest_offsets[side], sc.dest_heights[side])
    for name, (x, y, h) in tables.items():
        tb = world.add_body()
        tb.name = f"table_{name}"
        tb.pos = [x, y, 0]
        top = tb.add_geom()
        top.name = f"table_{name}_top"
        top.type = mujoco.mjtGeom.mjGEOM_BOX
        top.size = [TABLE_HALF_XY[0], TABLE_HALF_XY[1], TABLE_THICK / 2]
        top.pos = [0, 0, h - TABLE_THICK / 2]
        top.contype, top.conaffinity = WORLD_CONTYPE, WORLD_CONAFF
        top.friction = [sc.table_friction, 0.005, 0.0001]
        top.rgba = [0.6, 0.45, 0.3, 1]
        for i, (lx, ly) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
            leg = tb.add_geom()
            leg.name = f"table_{name}_leg{i}"
            leg.type = mujoco.mjtGeom.mjGEOM_BOX
            leg.size = [0.02, 0.02, (h - TABLE_THICK) / 2]
            leg.pos = [
                lx * (TABLE_HALF_XY[0] - 0.03),
                ly * (TABLE_HALF_XY[1] - 0.03),
                (h - TABLE_THICK) / 2,
            ]
            leg.contype, leg.conaffinity = WORLD_CONTYPE, WORLD_CONAFF
            leg.rgba = [0.5, 0.38, 0.25, 1]

    box = world.add_body()
    box.name = "box"
    hz = sc.box_half[2]
    box.pos = [sc.box_xy[0], sc.box_xy[1], sc.source_height + hz + 0.001]
    box.quat = [np.cos(sc.box_yaw / 2), 0, 0, np.sin(sc.box_yaw / 2)]
    fj = box.add_freejoint()
    fj.name = "box_free"
    bg = box.add_geom()
    bg.name = "box_geom"
    bg.type = mujoco.mjtGeom.mjGEOM_BOX
    bg.size = list(sc.box_half)
    bg.mass = sc.box_mass
    bg.contype, bg.conaffinity = OBJECT_CONTYPE, OBJECT_CONAFF
    bg.condim = 4
    bg.friction = [sc.box_friction, 0.02, 0.0001]
    if box_priority:
        bg.priority = 1
    bg.rgba = [0.3, 0.55, 0.85, 1]
    site = box.add_site()
    site.name = "box_centre"

    # pelvis assist: an external wrench computed in the env (not a constraint), logged per step
    if weld:
        eq = spec.add_equality()
        eq.name = "debug_weld"
        eq.type = mujoco.mjtEq.mjEQ_WELD
        eq.name1 = "box"
        eq.name2 = "left_wrist_yaw_link"
        eq.objtype = mujoco.mjtObj.mjOBJ_BODY
        eq.active = False
    return spec, clamped


@dataclass
class StepInfo:
    pad_force: dict[str, float]
    box_table: str | None
    box_floor: bool
    robot_table: list[str]
    arm_box: bool


class CarryScene:
    """Compiled scene plus contact bookkeeping. Physics only; the expert lives elsewhere."""

    def __init__(
        self, sc: Scenario, *, weld: bool = False, ramp: bool = True, box_priority: bool = True
    ):
        self.scenario = sc
        self.box_priority = box_priority
        self.spec, self.clamped = build_spec(sc, weld=weld, box_priority=box_priority)
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        self._grav_data = mujoco.MjData(self.model)
        self._last_ctrl: np.ndarray | None = None
        self.ramp = ramp
        m = self.model
        self.weld = weld
        self.contact_log: set[tuple[str, str]] = set()  # (robot geom, table geom) ever touched
        self.weld_id = m.equality("debug_weld").id if weld else -1
        self.pelvis = m.body("pelvis").id
        self.box = m.body("box").id
        self.box_geom = m.geom("box_geom").id
        self.box_qadr = m.jnt_qposadr[m.joint("box_free").id]
        self.box_vadr = m.jnt_dofadr[m.joint("box_free").id]
        self.pads = {
            s: [m.geom(f"{s}_palm_pad{i}").id for i in range(len(PAD_POINTS))]
            for s in ("left", "right")
        }
        # every geom on a hand link (the added pad and the asset's thumb collision box)
        self.hand_geoms = {}
        for side in ("left", "right"):
            wrist = m.body(f"{side}_wrist_yaw_link").id
            for g in range(m.ngeom):
                b = int(m.geom_bodyid[g])
                while b not in (0, wrist):
                    b = int(m.body_parentid[b])
                if b == wrist:
                    self.hand_geoms[g] = side
        self.floor = m.geom("floor").id
        self.table_geoms = {}
        for g in range(m.ngeom):
            n = m.geom(g).name
            if n.startswith("table_"):
                self.table_geoms[g] = n.split("_")[1]
        self.robot_geoms = {
            g for g in range(m.ngeom) if m.geom_bodyid[g] not in (0, self.box)
        } - set(self.table_geoms)
        self.arm_caps = {
            m.geom(f"cap_{s}_{p}").id for s in ("left", "right") for p in ("upper_arm", "forearm")
        }
        self.total_mass = float(m.body_subtreemass[self.pelvis])
        self.act = {m.actuator(a).name: a for a in range(m.nu)}
        self.qadr = {
            m.joint(j).name: int(m.jnt_qposadr[j]) for j in range(m.njnt) if m.jnt_type[j] == 3
        }
        self.dadr = {
            m.joint(j).name: int(m.jnt_dofadr[j]) for j in range(m.njnt) if m.jnt_type[j] == 3
        }
        self.kp = np.array([m.actuator_gainprm[a, 0] for a in range(m.nu)])
        self.act_dof = np.array([m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in range(m.nu)])

    def reset(self, qpos_robot: np.ndarray | None = None) -> None:
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, 0) if m.nkey else mujoco.mj_resetData(m, d)
        sc = self.scenario
        # the keyframe has no entries for the box joint added later: place the box explicitly
        a = self.box_qadr
        d.qpos[a : a + 3] = [sc.box_xy[0], sc.box_xy[1], sc.source_height + sc.box_half[2] + 0.001]
        d.qpos[a + 3 : a + 7] = [np.cos(sc.box_yaw / 2), 0, 0, np.sin(sc.box_yaw / 2)]
        if qpos_robot is not None:
            d.qpos[: len(qpos_robot)] = qpos_robot
        d.qvel[:] = 0
        self._last_ctrl = None
        mujoco.mj_forward(m, d)

    # --- state helpers -------------------------------------------------------------------
    def box_pose(self) -> tuple[np.ndarray, np.ndarray]:
        a = self.box_qadr
        return self.data.qpos[a : a + 3].copy(), self.data.qpos[a + 3 : a + 7].copy()

    def box_tilt(self) -> float:
        """Angle between the box z axis and world z, radians."""
        r = self.data.xmat[self.box].reshape(3, 3)
        return float(np.arccos(np.clip(r[2, 2], -1, 1)))

    def pelvis_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.qpos[0:3].copy(), self.data.qpos[3:7].copy()

    def torso_tilt(self) -> float:
        r = self.data.xmat[self.model.body("torso_link").id].reshape(3, 3)
        return float(np.arccos(np.clip(r[2, 2], -1, 1)))

    def contacts(self) -> StepInfo:
        m, d = self.model, self.data
        pad_force = {"left": 0.0, "right": 0.0}
        box_table = None
        box_floor = False
        robot_table: set[str] = set()
        arm_box = False
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            pair = {g1, g2}
            if self.box_geom in pair:
                other = g2 if g1 == self.box_geom else g1
                if other in self.hand_geoms:
                    mujoco.mj_contactForce(m, d, i, f6)
                    pad_force[self.hand_geoms[other]] += abs(float(f6[0]))
                if other in self.table_geoms:
                    box_table = self.table_geoms[other]
                if other == self.floor:
                    box_floor = True
                if other in self.arm_caps:
                    arm_box = True
            for g, o in ((g1, g2), (g2, g1)):
                if g in self.robot_geoms and o in self.table_geoms:
                    robot_table.add(self.table_geoms[o])
                    self.contact_log.add(
                        (m.geom(g).name or m.body(m.geom_bodyid[g]).name, m.geom(o).name)
                    )
        return StepInfo(pad_force, box_table, box_floor, sorted(robot_table), arm_box)

    def gravity_comp(self) -> np.ndarray:
        """Per-actuator gravity torque over kp: a position-target offset. Privileged.

        Gravity only (inverse dynamics at the current pose with zero velocity and acceleration).
        The full bias force also holds Coriolis terms; fed back through the 50 Hz hold they made
        the waist and pelvis yaw flip sign every control step on the first dev runs.
        """
        g = self._grav_data
        g.qpos[:] = self.data.qpos
        g.qvel[:] = 0
        g.qacc[:] = 0
        mujoco.mj_kinematics(self.model, g)
        mujoco.mj_comPos(self.model, g)
        out = np.zeros(self.model.nv)
        mujoco.mj_rne(self.model, g, 0, out)
        return out[self.act_dof] / self.kp

    def apply_assist(
        self, target_pos: np.ndarray, target_yaw: float, cap: float, gains: dict
    ) -> np.ndarray:
        """Capped spring-damper wrench on the pelvis towards the planned pose; returns it.

        ``cap`` is the force limit as a fraction of the robot's weight; the torque limit is
        ``cap * gains["torque_ref"]`` N m. ``cap = 0`` means no assist at all.
        """
        d = self.data
        wrench = np.zeros(6)
        if cap > 0:
            p, q = d.qpos[0:3], d.qpos[3:7]
            v, w = d.qvel[0:3], d.qvel[3:6]
            f = gains["kp"] * (target_pos - p) - gains["kd"] * v
            r = np.zeros(9)
            mujoco.mju_quat2Mat(r, q)
            r = r.reshape(3, 3)
            rt = np.array(
                [
                    [np.cos(target_yaw), -np.sin(target_yaw), 0],
                    [np.sin(target_yaw), np.cos(target_yaw), 0],
                    [0, 0, 1],
                ]
            )
            e = rt @ r.T
            rot_err = 0.5 * np.array([e[2, 1] - e[1, 2], e[0, 2] - e[2, 0], e[1, 0] - e[0, 1]])
            # angular velocity of the free joint is in the body frame
            tau = gains["kr"] * rot_err - gains["dr"] * (r @ w)
            fmax = cap * self.total_mass * 9.81
            tmax = cap * gains["torque_ref"]
            nf, nt = np.linalg.norm(f), np.linalg.norm(tau)
            if nf > fmax:
                f *= fmax / nf
            if nt > tmax:
                tau *= tmax / nt
            wrench = np.concatenate([f, tau])
        d.xfrc_applied[self.pelvis] = wrench
        return wrench

    def set_weld(self, on: bool) -> None:
        """Debugging baseline only: weld the box to the left wrist at their current pose.

        MuJoCo's weld ``relpose`` is body2's pose in body1's frame (body1 = box, body2 =
        wrist): position R_box^T (p_wrist - p_box) and quaternion q_box^-1 q_wrist. The first
        version had the position sign flipped and the box jumped 18 cm when the weld engaged.
        """
        if not self.weld:
            return
        m, d = self.model, self.data
        if on:
            b2 = m.body("left_wrist_yaw_link").id
            r1 = d.xmat[self.box].reshape(3, 3)
            rel_pos = r1.T @ (d.xpos[b2] - d.xpos[self.box])
            q1_inv = np.zeros(4)
            mujoco.mju_negQuat(q1_inv, d.xquat[self.box])
            q_rel = np.zeros(4)
            mujoco.mju_mulQuat(q_rel, q1_inv, d.xquat[b2])
            m.eq_data[self.weld_id, 0:3] = 0
            m.eq_data[self.weld_id, 3:6] = rel_pos
            m.eq_data[self.weld_id, 6:10] = q_rel
            m.eq_data[self.weld_id, 10] = 1.0
        d.eq_active[self.weld_id] = int(on)

    def step(self, ctrl: np.ndarray, assist: tuple | None = None) -> np.ndarray:
        """One control period. ``assist`` = (target_pos, target_yaw, cap, gains) is recomputed
        at every physics step (a spring-damper on the light pelvis body held for a whole 20 ms
        period was unstable on the first dev runs). Position targets ramp linearly from the last
        command to the new one across the substeps: with a plain 20 ms hold the wrists buzzed at
        the 50 Hz control rate (0.5-0.65 rad/s RMS) and the jolts walked the box out of the grip.
        Returns the mean assist wrench."""
        start = self._last_ctrl if self._last_ctrl is not None and self.ramp else np.asarray(ctrl)
        self._last_ctrl = np.array(ctrl, dtype=float)
        total = np.zeros(6)
        for k in range(SUBSTEPS):
            self.data.ctrl[:] = start + (self._last_ctrl - start) * (k + 1) / SUBSTEPS
            if assist is not None:
                total += self.apply_assist(*assist)
            mujoco.mj_step(self.model, self.data)
        return total / SUBSTEPS

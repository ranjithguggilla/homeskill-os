"""Human-to-G1 retargeting: naive joint mapping against constrained inverse kinematics.

Both methods read a cleaned clip (metres, Z up, X forward, resampled to the control-friendly
30 Hz) and produce a G1 configuration per frame (free base plus 29 joints).

Scaling. The G1 is smaller than most of the performers, so targets are scaled per chain: legs
and the root path by the leg-length ratio, the trunk by the pelvis-to-shoulder ratio and arms by
the shoulder-to-wrist ratio. The whole body is then shifted so the human's planted ankle height
lands on the robot's (0.036 m). Targets are therefore "where this body part would be on a person
of the robot's proportions", and both methods are scored against the same targets.

Naive joint mapping copies orientations: each robot link is turned to match the orientation of
the matching human segment (bone directions aligned once at rest), and each joint group (waist,
hip, knee, ankle, shoulder, elbow, wrist) takes the angles that reproduce the link's relative
rotation, clipped to the limits. The root follows the scaled pelvis. This is what copying joint
angles amounts to on a body with different proportions and rest pose.

Constrained IK solves, per frame and warm-started from the previous one, a weighted damped
least-squares problem over the free base and all 29 joints:

    root pose          scaled pelvis position (w 1.0) and orientation (w 0.3 m/rad)
    wrists             scaled wrist positions (w 1.5); elbows and knees as weak guides (w 0.3)
    head               scaled head position (w 0.5)
    feet               scaled ankle positions (w 2.0), sole flat with the human foot's heading
                       (w 0.3); during a detected stance the target is locked where the stance
                       began (stance-foot consistency, w 3.0), so a planted foot cannot drift
    smoothness         pull towards the previous frame's solution (w 0.05)
    self-collision     capsule pairs closer than their radii plus 1 cm get a row pushing the
                       closest points apart (w 5.0), re-evaluated every iteration
    joint limits       clipping after each step, and pinned joints dropped from the next step

An optional pass low-passes the joint trajectory (zero-phase Butterworth, 6 Hz) and re-clips
it. The dev performers decided against it (``prepare tune``: the smoothing pass undid the stance
lock, raising median planted-foot drift from 0.06 cm to 1.2 cm, and a heavier collision weight
added penetrating frames instead of removing them), so the shipped setting is collision weight
5 without the pass; the smoothed variant stays as an ablation.

Geometric fit (target errors, foot drift, penetration) and dynamic feasibility (inverse
dynamics torques against actuator limits, support force and zero-moment point inside the
support polygon) are measured separately in ``motion.feasibility``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.signal import butter, filtfilt

from . import quat as Q
from .asset import load_model
from .human import forward, keypoint_index
from .kinematics import FREE, HINGE
from .schema import Episode

FOOT_REST_Z = 0.036  # ankle-roll origin height of the G1 standing at qpos0, m
SMOOTH_HZ = 6.0
STANCE_SPEED = 0.30  # m/s, horizontal ankle speed below which a low foot counts as planted
STANCE_HEIGHT = 0.05  # m above the foot's own low height
STANCE_MIN_FRAMES = 4
WRIST_REJECT_M = 0.10
PENETRATION_REJECT_M = 0.01
CLIP_REJECT_FRACTION = 0.10

# robot points (body origins, or a site) used as targets
ROBOT_POINTS = {
    "pelvis": ("body", "pelvis"),
    "left_hip": ("body", "left_hip_roll_link"),
    "right_hip": ("body", "right_hip_roll_link"),
    "left_knee": ("body", "left_knee_link"),
    "right_knee": ("body", "right_knee_link"),
    "left_ankle": ("body", "left_ankle_roll_link"),
    "right_ankle": ("body", "right_ankle_roll_link"),
    "left_shoulder": ("body", "left_shoulder_roll_link"),
    "right_shoulder": ("body", "right_shoulder_roll_link"),
    "left_elbow": ("body", "left_elbow_link"),
    "right_elbow": ("body", "right_elbow_link"),
    "left_wrist": ("body", "left_wrist_roll_link"),
    "right_wrist": ("body", "right_wrist_roll_link"),
    "head": ("site", "head"),
}

# joint groups for the naive mapping: (joints, child body, human segment (from, to), rest bone
# direction of the robot link in its own frame is measured from the model)
GROUPS = [
    (["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"], "torso_link", ("spine", "neck")),
    *[
        (
            [f"{s}_hip_pitch_joint", f"{s}_hip_roll_joint", f"{s}_hip_yaw_joint"],
            f"{s}_hip_yaw_link",
            (f"{s}_hip", f"{s}_knee"),
        )
        for s in ("left", "right")
    ],
    *[
        ([f"{s}_knee_joint"], f"{s}_knee_link", (f"{s}_knee", f"{s}_ankle"))
        for s in ("left", "right")
    ],
    *[
        (
            [f"{s}_ankle_pitch_joint", f"{s}_ankle_roll_joint"],
            f"{s}_ankle_roll_link",
            (f"{s}_ankle", f"{s}_toe"),
        )
        for s in ("left", "right")
    ],
    *[
        (
            [f"{s}_shoulder_pitch_joint", f"{s}_shoulder_roll_joint", f"{s}_shoulder_yaw_joint"],
            f"{s}_shoulder_yaw_link",
            (f"{s}_shoulder", f"{s}_elbow"),
        )
        for s in ("left", "right")
    ],
    *[
        ([f"{s}_elbow_joint"], f"{s}_elbow_link", (f"{s}_elbow", f"{s}_wrist"))
        for s in ("left", "right")
    ],
    *[
        (
            [f"{s}_wrist_roll_joint", f"{s}_wrist_pitch_joint", f"{s}_wrist_yaw_joint"],
            f"{s}_wrist_yaw_link",
            (f"{s}_wrist", f"{s}_hand"),
        )
        for s in ("left", "right")
    ],
]

# capsules: (name, body, start in body frame, end in body frame or ("body", name), radius m)
CAPSULES = [
    ("torso", "torso_link", (0.0, 0.0, 0.05), (0.0, 0.0, 0.30), 0.08),
    ("pelvis", "pelvis", (0.0, 0.06, -0.06), (0.0, -0.06, -0.06), 0.07),
    *[
        cap
        for s, y in (("left", 1), ("right", -1))
        for cap in (
            (
                f"{s}_upper_arm",
                f"{s}_shoulder_yaw_link",
                (0.0, 0.0, 0.0),
                ("body", f"{s}_elbow_link"),
                0.04,
            ),
            (
                f"{s}_forearm",
                f"{s}_elbow_link",
                (0.0, 0.0, 0.0),
                ("body", f"{s}_wrist_roll_link"),
                0.035,
            ),
            (f"{s}_hand", f"{s}_wrist_yaw_link", (0.0, 0.0, 0.0), (0.11, 0.0, 0.0), 0.04),
            (f"{s}_thigh", f"{s}_hip_yaw_link", (0.0, 0.0, 0.0), ("body", f"{s}_knee_link"), 0.06),
            (
                f"{s}_shin",
                f"{s}_knee_link",
                (0.0, 0.0, -0.03),
                ("body", f"{s}_ankle_roll_link"),
                0.05,
            ),
            (f"{s}_foot", f"{s}_ankle_roll_link", (-0.04, 0.0, -0.02), (0.12, 0.0, -0.02), 0.03),
        )
        if y
    ],
]
COLLISION_PAIRS = [
    *[
        (f"{s}_{a}", b)
        for s in ("left", "right")
        for a in ("hand", "forearm")
        for b in ("torso", "pelvis")
    ],
    *[
        (f"{s}_{a}", f"{t}_thigh")
        for s in ("left", "right")
        for t in ("left", "right")
        for a in ("hand", "forearm")
    ],
    *[
        (f"left_{a}", f"right_{b}")
        for a in ("hand", "forearm", "upper_arm")
        for b in ("hand", "forearm", "upper_arm")
    ],
    ("left_thigh", "right_thigh"),
    ("left_shin", "right_shin"),
    ("left_foot", "right_foot"),
    ("left_foot", "right_shin"),
    ("right_foot", "left_shin"),
]

WEIGHTS = {
    "root_pos": 1.0,
    "root_rot": 0.3,
    "wrist": 1.5,
    "guide": 0.3,
    "head": 0.5,
    "foot": 2.0,
    "foot_rot": 0.3,
    "stance": 3.0,
    "smooth": 0.05,
    "collision": 5.0,
}


@dataclass
class Robot:
    model: mujoco.MjModel
    data: mujoco.MjData
    point_ids: dict[str, tuple[str, int]]
    hinge_qadr: np.ndarray
    hinge_dof: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    capsules: list[tuple]
    lengths: dict[str, float]

    def fk(self, q: np.ndarray) -> None:
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def point(self, name: str) -> np.ndarray:
        kind, i = self.point_ids[name]
        return (self.data.xpos[i] if kind == "body" else self.data.site_xpos[i]).copy()

    def point_body(self, name: str) -> int:
        kind, i = self.point_ids[name]
        return i if kind == "body" else int(self.model.site_bodyid[i])

    def clip(self, q: np.ndarray) -> np.ndarray:
        q = q.copy()
        q[self.hinge_qadr] = np.clip(q[self.hinge_qadr], self.lo, self.hi)
        return q


def make_robot(variant: str = "g1") -> Robot:
    m = load_model(variant)
    d = mujoco.MjData(m)
    ids = {}
    for k, (kind, name) in ROBOT_POINTS.items():
        ids[k] = (kind, m.body(name).id if kind == "body" else m.site(name).id)
    qadr, dof, lo, hi = [], [], [], []
    for j in range(m.njnt):
        if int(m.jnt_type[j]) == HINGE:
            qadr.append(m.jnt_qposadr[j])
            dof.append(m.jnt_dofadr[j])
            lo.append(m.jnt_range[j][0])
            hi.append(m.jnt_range[j][1])
    caps = []
    for name, body, a, b, r in CAPSULES:
        bid = m.body(body).id
        if isinstance(b, tuple) and b[0] == "body":
            b = tuple(m.body_pos[m.body(b[1]).id])  # child origin in this body's frame
        caps.append((name, bid, np.array(a, dtype=float), np.array(b, dtype=float), r))
    robot = Robot(m, d, ids, np.array(qadr), np.array(dof), np.array(lo), np.array(hi), caps, {})
    robot.fk(m.qpos0)
    p = {k: robot.point(k) for k in ids}
    robot.lengths = {
        "leg": float(
            np.linalg.norm(p["left_hip"] - p["left_knee"])
            + np.linalg.norm(p["left_knee"] - p["left_ankle"])
        ),
        "arm": float(
            np.linalg.norm(p["left_shoulder"] - p["left_elbow"])
            + np.linalg.norm(p["left_elbow"] - p["left_wrist"])
        ),
        "trunk": float(
            np.linalg.norm(0.5 * (p["left_shoulder"] + p["right_shoulder"]) - p["pelvis"])
        ),
    }
    return robot


# ---------------------------------------------------------------------------------------------
# targets


@dataclass
class Targets:
    time: np.ndarray
    pos: dict[str, np.ndarray]  # (N, 3) per robot point
    root_rot: np.ndarray  # (N, 3, 3)
    foot_rot: dict[str, np.ndarray]  # (N, 3, 3)
    stance: dict[str, np.ndarray]  # (N,) bool
    scales: dict[str, float]
    human: dict[str, np.ndarray]  # human keypoints (unscaled, m)


def _frame_from(lateral: np.ndarray, up: np.ndarray) -> np.ndarray:
    y = lateral / np.linalg.norm(lateral, axis=-1, keepdims=True)
    z = up - np.sum(up * y, axis=-1, keepdims=True) * y
    z = z / np.linalg.norm(z, axis=-1, keepdims=True)
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=-1)


def human_lengths(kp: dict[str, np.ndarray]) -> dict[str, float]:
    def seg(a, b):
        return float(np.median(np.linalg.norm(kp[a] - kp[b], axis=1)))

    return {
        "leg": 0.5
        * sum(
            seg(f"{s}_hip", f"{s}_knee") + seg(f"{s}_knee", f"{s}_ankle") for s in ("left", "right")
        ),
        "arm": 0.5
        * sum(
            seg(f"{s}_shoulder", f"{s}_elbow") + seg(f"{s}_elbow", f"{s}_wrist")
            for s in ("left", "right")
        ),
        "trunk": float(
            np.median(
                np.linalg.norm(
                    0.5 * (kp["left_shoulder"] + kp["right_shoulder"]) - kp["pelvis"], axis=1
                )
            )
        ),
    }


def detect_stance(ankle: np.ndarray, time_s: np.ndarray) -> np.ndarray:
    """Planted-foot frames: low (near the foot's own 10th-percentile height) and slow."""
    z = ankle[:, 2]
    low = z < np.percentile(z, 10) + STANCE_HEIGHT
    v = np.zeros(len(z))
    v[1:] = np.linalg.norm(np.diff(ankle[:, :2], axis=0), axis=1) / np.diff(time_s)
    v[0] = v[1] if len(v) > 1 else 0.0
    st = low & (v < STANCE_SPEED)
    out = np.zeros_like(st)
    start = None
    for i, s in enumerate([*st, False]):
        if s and start is None:
            start = i
        elif not s and start is not None:
            if i - start >= STANCE_MIN_FRAMES:
                out[start:i] = True
            start = None
    return out


def make_targets(ep: Episode, robot: Robot) -> Targets:
    if ep.coordinate_system["length_unit"] != "m" or ep.coordinate_system["up"] != "z":
        raise ValueError("retargeting needs a cleaned clip in metres, Z up")
    gpos, _ = forward(ep)
    idx = keypoint_index(ep)
    kp = {k: gpos[:, i] for k, i in idx.items()}
    hl = human_lengths(kp)
    s = {k: robot.lengths[k] / hl[k] for k in ("leg", "arm", "trunk")}
    pelvis = kp["pelvis"]
    root = pelvis * s["leg"]
    # shift so the planted ankle height matches the robot's
    ankle_low = 0.5 * (
        np.percentile(kp["left_ankle"][:, 2], 10) + np.percentile(kp["right_ankle"][:, 2], 10)
    )
    dz = FOOT_REST_Z - s["leg"] * ankle_low
    root[:, 2] += dz
    pos = {"pelvis": root}
    for side in ("left", "right"):
        for j in ("hip", "knee", "ankle"):
            pos[f"{side}_{j}"] = root + s["leg"] * (kp[f"{side}_{j}"] - pelvis)
        shoulder = root + s["trunk"] * (kp[f"{side}_shoulder"] - pelvis)
        pos[f"{side}_shoulder"] = shoulder
        for j in ("elbow", "wrist"):
            pos[f"{side}_{j}"] = shoulder + s["arm"] * (kp[f"{side}_{j}"] - kp[f"{side}_shoulder"])
    pos["head"] = root + s["trunk"] * (kp["head"] - pelvis)
    root_rot = _frame_from(kp["left_hip"] - kp["right_hip"], kp["spine"] - pelvis)
    foot_rot, stance = {}, {}
    for side in ("left", "right"):
        fwd = kp[f"{side}_toe"] - kp[f"{side}_ankle"]
        heading = np.arctan2(fwd[:, 1], fwd[:, 0])
        c, si = np.cos(heading), np.sin(heading)
        r = np.zeros((len(heading), 3, 3))
        r[:, 0, 0], r[:, 0, 1], r[:, 1, 0], r[:, 1, 1], r[:, 2, 2] = c, -si, si, c, 1.0
        foot_rot[side] = r
        stance[side] = detect_stance(pos[f"{side}_ankle"], ep.time)
    return Targets(ep.time, pos, root_rot, foot_rot, stance, s, kp)


# ---------------------------------------------------------------------------------------------
# naive joint mapping


def _rest_link_dirs(robot: Robot) -> dict[str, np.ndarray]:
    """Bone direction of each group's child link in its own frame, from the rest pose."""
    m, d = robot.model, robot.data
    robot.fk(m.qpos0)
    out = {}
    nxt = {
        "torso_link": ("site", "head"),
        **{f"{s}_hip_yaw_link": ("body", f"{s}_knee_link") for s in ("left", "right")},
        **{f"{s}_knee_link": ("body", f"{s}_ankle_roll_link") for s in ("left", "right")},
        **{f"{s}_shoulder_yaw_link": ("body", f"{s}_elbow_link") for s in ("left", "right")},
        **{f"{s}_elbow_link": ("body", f"{s}_wrist_roll_link") for s in ("left", "right")},
    }
    for _, body, _ in GROUPS:
        b = m.body(body).id
        if body in nxt:
            kind, name = nxt[body]
            end = d.site_xpos[m.site(name).id] if kind == "site" else d.xpos[m.body(name).id]
            v = d.xmat[b].reshape(3, 3).T @ (end - d.xpos[b])
        else:
            v = np.array([1.0, 0.0, 0.0])  # feet and hands point forward along their x axis
        out[body] = v / np.linalg.norm(v)
    return out


def _shortest_arc(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotation matrix taking unit vector u to unit vector v."""
    c = float(np.dot(u, v))
    w = np.cross(u, v)
    if c < -1 + 1e-9:
        axis = np.cross(u, [1.0, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def naive_map(ep: Episode, robot: Robot, targets: Targets | None = None) -> np.ndarray:
    """Joint-space copy: (N, nq) configurations from segment orientations, clipped to limits."""
    m = robot.model
    tg = targets or make_targets(ep, robot)
    gpos, grot = forward(ep)
    idx = keypoint_index(ep)
    link_dir = _rest_link_dirs(robot)
    # human segment frame per group: the rotation of the 'from' joint's parent chain end, i.e.
    # the global rotation that moves the bone; we use the bone direction plus the pelvis frame
    jid = {m.joint(j).name: j for j in range(m.njnt)}
    out = np.zeros((ep.n_frames, m.nq))
    rest_rot = {b: np.eye(3) for b in range(m.nbody)}
    for b in range(1, m.nbody):
        rest_rot[b] = Q.to_mat(m.body_quat[b][None])[0]
    for f in range(ep.n_frames):
        q = m.qpos0.copy()
        q[0:3] = tg.pos["pelvis"][f]
        q[3:7] = Q.from_mat(tg.root_rot[f][None])[0]
        robot.fk(q)
        for joints, body, (a, b) in GROUPS:
            # target world orientation of the child link: turn the link so its rest bone
            # direction points along the human bone, keeping the human segment's twist
            bone = gpos[f, idx[b]] - gpos[f, idx[a]]
            bone = bone / max(np.linalg.norm(bone), 1e-9)
            seg_rot = Q.to_mat(grot[f, idx[a]][None])[0]
            # human segment frame at rest maps its rest bone direction; align robot's to it
            rest_bone = seg_rot.T @ bone
            r_target = seg_rot @ _shortest_arc(link_dir[body], rest_bone)
            parent = m.body_parentid[m.jnt_bodyid[jid[joints[0]]]]
            r_parent = robot.data.xmat[parent].reshape(3, 3)
            r_rel = r_parent.T @ r_target
            angles = _solve_group(m, [jid[j] for j in joints], r_rel, rest_rot)
            for jn, a_ in zip(joints, angles, strict=True):
                q[m.jnt_qposadr[jid[jn]]] = a_
            q = robot.clip(q)
            robot.fk(q)
        out[f] = q
    return out


def _chain_rot(m, jids, angles, rest_rot) -> np.ndarray:
    r = np.eye(3)
    for j, a in zip(jids, angles, strict=True):
        b = m.jnt_bodyid[j]
        ax = m.jnt_axis[j]
        k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        rj = np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)
        r = r @ rest_rot[b] @ rj
    return r


def _rotvec(r: np.ndarray) -> np.ndarray:
    return Q.log(Q.from_mat(r[None]))[0]


def _solve_group(m, jids, r_rel, rest_rot, iters: int = 12) -> np.ndarray:
    """Angles of a 1-3 joint chain whose product rotation best matches r_rel (Gauss-Newton)."""
    a = np.zeros(len(jids))
    for _ in range(iters):
        e = _rotvec(_chain_rot(m, jids, a, rest_rot).T @ r_rel)
        if np.linalg.norm(e) < 1e-6:
            break
        jac = np.zeros((3, len(jids)))
        for k in range(len(jids)):
            da = a.copy()
            da[k] += 1e-5
            jac[:, k] = -(_rotvec(_chain_rot(m, jids, da, rest_rot).T @ r_rel) - e) / 1e-5
        step = np.linalg.lstsq(jac, e, rcond=None)[0]
        a = a + np.clip(step, -0.5, 0.5)
    return a


# ---------------------------------------------------------------------------------------------
# constrained IK


def _segment_closest(p1, q1, p2, q2):
    """Closest points between segments p1-q1 and p2-q2 (Ericson, Real-Time Collision Detection)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a <= 1e-12 and e <= 1e-12:
        return p1, p2
    if a <= 1e-12:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e <= 1e-12:
            t, s = 0.0, np.clip(-c / a, 0, 1)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, np.clip(-c / a, 0, 1)
            elif t > 1:
                t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return p1 + d1 * s, p2 + d2 * t


def capsule_world(robot: Robot) -> dict[str, tuple[np.ndarray, np.ndarray, float, int]]:
    d = robot.data
    out = {}
    for name, bid, a, b, r in robot.capsules:
        rot = d.xmat[bid].reshape(3, 3)
        out[name] = (d.xpos[bid] + rot @ a, d.xpos[bid] + rot @ b, r, bid)
    return out


def penetrations(
    robot: Robot, margin: float = 0.0
) -> list[tuple[str, str, float, np.ndarray, np.ndarray, int, int]]:
    """Capsule pairs closer than r1 + r2 + margin: (a, b, signed gap, point a, point b, bodies)."""
    caps = capsule_world(robot)
    out = []
    for a, b in COLLISION_PAIRS:
        pa, qa, ra, ba = caps[a]
        pb, qb, rb, bb = caps[b]
        ca, cb = _segment_closest(pa, qa, pb, qb)
        gap = float(np.linalg.norm(ca - cb) - ra - rb)
        if gap < margin:
            out.append((a, b, gap, ca, cb, ba, bb))
    return out


@dataclass
class IKFrame:
    q: np.ndarray
    iterations: int
    errors: dict[str, float]
    penetration: float


@dataclass
class RetargetResult:
    q: np.ndarray  # (N, nq) after smoothing
    q_raw: np.ndarray  # (N, nq) before smoothing
    seconds: float
    iterations: list[int] = field(default_factory=list)


def _point_jac(robot: Robot, name: str) -> np.ndarray:
    m, d = robot.model, robot.data
    jp = np.zeros((3, m.nv))
    kind, i = robot.point_ids[name]
    if kind == "body":
        mujoco.mj_jacBody(m, d, jp, None, i)
    else:
        mujoco.mj_jacSite(m, d, jp, None, i)
    return jp


def _body_jac(robot: Robot, body: int, point: np.ndarray) -> np.ndarray:
    jp = np.zeros((3, robot.model.nv))
    mujoco.mj_jac(robot.model, robot.data, jp, None, point, body)
    return jp


def _rot_jac(robot: Robot, body: int) -> np.ndarray:
    jr = np.zeros((3, robot.model.nv))
    mujoco.mj_jacBody(robot.model, robot.data, None, jr, body)
    return jr


def solve_frame(
    robot: Robot,
    tg: Targets,
    f: int,
    q0: np.ndarray,
    q_prev: np.ndarray | None,
    locks: dict[str, np.ndarray | None],
    *,
    max_iters: int = 30,
    collisions: bool = True,
    stance_lock: bool = True,
    weights: dict[str, float] | None = None,
    hand_margin: float = 0.01,
) -> IKFrame:
    """``hand_margin`` (step eight) is the clearance kept between a hand capsule and any other
    capsule; every other pair keeps 1 cm. The two step-six test rejections were a hand passing
    through a thigh in a walk."""
    w = WEIGHTS | (weights or {})
    m = robot.model
    q = q0.copy()
    pelvis_body = m.body("pelvis").id
    it = 0
    for it in range(1, max_iters + 1):  # noqa: B007
        robot.fk(q)
        rows, errs = [], []

        def add(jac, err, weight, rows=rows, errs=errs):
            rows.append(weight * jac)
            errs.append(weight * err)

        add(_point_jac(robot, "pelvis"), tg.pos["pelvis"][f] - robot.point("pelvis"), w["root_pos"])
        r_cur = robot.data.xmat[pelvis_body].reshape(3, 3)
        add(_rot_jac(robot, pelvis_body), _rotvec(tg.root_rot[f] @ r_cur.T), w["root_rot"])
        for side in ("left", "right"):
            add(
                _point_jac(robot, f"{side}_wrist"),
                tg.pos[f"{side}_wrist"][f] - robot.point(f"{side}_wrist"),
                w["wrist"],
            )
            for g in ("elbow", "knee"):
                add(
                    _point_jac(robot, f"{side}_{g}"),
                    tg.pos[f"{side}_{g}"][f] - robot.point(f"{side}_{g}"),
                    w["guide"],
                )
            ankle = f"{side}_ankle"
            locked = locks.get(side) if stance_lock else None
            if locked is not None:
                add(_point_jac(robot, ankle), locked - robot.point(ankle), w["stance"])
            else:
                add(_point_jac(robot, ankle), tg.pos[ankle][f] - robot.point(ankle), w["foot"])
            fb = robot.point_body(ankle)
            rf = robot.data.xmat[fb].reshape(3, 3)
            add(_rot_jac(robot, fb), _rotvec(tg.foot_rot[side][f] @ rf.T), w["foot_rot"])
        add(_point_jac(robot, "head"), tg.pos["head"][f] - robot.point("head"), w["head"])
        if q_prev is not None:
            dq = np.zeros(m.nv)
            mujoco.mj_differentiatePos(m, dq, 1.0, q, q_prev)
            rows.append(w["smooth"] * np.eye(m.nv))
            errs.append(w["smooth"] * dq)
        if collisions:
            for a, b, gap, ca, cb, ba, bb in penetrations(robot, margin=max(0.01, hand_margin)):
                mg = hand_margin if ("hand" in a or "hand" in b) else 0.01
                if gap >= mg:
                    continue
                n = ca - cb
                n = n / max(np.linalg.norm(n), 1e-9)
                jrow = n @ (_body_jac(robot, ba, ca) - _body_jac(robot, bb, cb))
                rows.append(w["collision"] * jrow[None])
                errs.append(np.array([w["collision"] * (mg - gap)]))
        jac = np.vstack(rows)
        e = np.concatenate(errs)
        h = jac.T @ jac + 1e-4 * np.eye(m.nv)
        dv = np.linalg.solve(h, jac.T @ e)
        scale = max(1.0, np.abs(dv).max() / 0.3)
        dv = dv / scale
        mujoco.mj_integratePos(m, q, dv, 1.0)
        q[3:7] /= np.linalg.norm(q[3:7])
        q = robot.clip(q)
        if np.linalg.norm(dv) < 1e-4:
            break
    robot.fk(q)
    errors = {
        k: float(np.linalg.norm(robot.point(k) - tg.pos[k][f]))
        for k in tg.pos
        if k in robot.point_ids
    }
    pen = penetrations(robot)
    return IKFrame(q, it, errors, max([-p[2] for p in pen], default=0.0))


def ik_retarget(
    ep: Episode,
    robot: Robot,
    targets: Targets | None = None,
    *,
    collisions: bool = True,
    stance_lock: bool = True,
    smooth: bool = False,
    max_iters: int = 30,
    weights: dict[str, float] | None = None,
    hand_margin: float = 0.01,
) -> RetargetResult:
    t0 = time.perf_counter()
    tg = targets or make_targets(ep, robot)
    m = robot.model
    n = len(tg.time)
    q = m.qpos0.copy()
    q[0:3] = tg.pos["pelvis"][0]
    q[3:7] = Q.from_mat(tg.root_rot[0][None])[0]
    out = np.zeros((n, m.nq))
    iters = []
    locks: dict[str, np.ndarray | None] = {"left": None, "right": None}
    q_prev = None
    for f in range(n):
        for side in ("left", "right"):
            if tg.stance[side][f]:
                if locks[side] is None:
                    # lock where the robot foot would land: the scaled target at stance onset,
                    # on the floor height of the robot's standing foot
                    p = tg.pos[f"{side}_ankle"][f].copy()
                    p[2] = FOOT_REST_Z
                    locks[side] = p
            else:
                locks[side] = None
        res = solve_frame(
            robot,
            tg,
            f,
            q,
            q_prev,
            locks,
            max_iters=max_iters if f else 100,
            collisions=collisions,
            stance_lock=stance_lock,
            weights=weights,
            hand_margin=hand_margin,
        )
        q = res.q
        q_prev = q.copy()
        out[f] = q
        iters.append(res.iterations)
    q_s = smooth_trajectory(robot, out, 1.0 / np.median(np.diff(tg.time))) if smooth else out.copy()
    return RetargetResult(q_s, out, time.perf_counter() - t0, iters)


def smooth_trajectory(
    robot: Robot, q: np.ndarray, fs: float, cutoff: float = SMOOTH_HZ
) -> np.ndarray:
    if len(q) < 16 or cutoff >= 0.5 * fs:
        return q.copy()
    b, a = butter(4, cutoff / (0.5 * fs))
    out = q.copy()
    out[:, 0:3] = filtfilt(b, a, q[:, 0:3], axis=0)
    out[:, 3:7] = Q.normalize(filtfilt(b, a, Q.hemisphere_align(q[:, 3:7]), axis=0))
    out[:, robot.hinge_qadr] = filtfilt(b, a, q[:, robot.hinge_qadr], axis=0)
    for i in range(len(out)):
        out[i] = robot.clip(out[i])
    return out


def is_free_base(m: mujoco.MjModel) -> bool:
    return int(m.jnt_type[0]) == FREE

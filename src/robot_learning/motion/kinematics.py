"""Forward kinematics and Jacobians for MuJoCo trees, written out in NumPy.

MuJoCo already computes both (``mj_kinematics``, ``mj_jacSite``) and the IK solver uses those
for speed. This module is the independent reference: it walks the kinematic tree from the
compiled model's raw arrays, so every link transform can be checked against MuJoCo, against
Pinocchio's MJCF parser and against finite differences.

Conventions (MuJoCo's): quaternions are (w, x, y, z); a free joint's qpos is position then
quaternion; its six velocity dofs are linear velocity in the world frame followed by angular
velocity in the body's own frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

# plain ints: numpy int32 values from the model do not test equal to the enum inside `in`
FREE, BALL, SLIDE, HINGE = (
    int(mujoco.mjtJoint.mjJNT_FREE),
    int(mujoco.mjtJoint.mjJNT_BALL),
    int(mujoco.mjtJoint.mjJNT_SLIDE),
    int(mujoco.mjtJoint.mjJNT_HINGE),
)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def axis_angle_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' formula for a unit axis."""
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def rotation_error(r_target: np.ndarray, r_current: np.ndarray) -> np.ndarray:
    """World-frame rotation vector taking r_current to r_target (log map of R_t R_c^T)."""
    r = r_target @ r_current.T
    cos = np.clip((np.trace(r) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(cos)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if angle < 1e-9:
        return 0.5 * v
    if np.pi - angle < 1e-6:
        # near 180 degrees: take the axis from the symmetric part
        b = (r + np.eye(3)) / 2
        axis = np.sqrt(np.clip(np.diag(b), 0, None))
        i = int(np.argmax(axis))
        axis = b[:, i] / np.sqrt(b[i, i])
        return axis * angle
    return v * angle / (2 * np.sin(angle))


@dataclass
class Pose:
    pos: np.ndarray  # (3,)
    rot: np.ndarray  # (3, 3)


class TreeKinematics:
    """NumPy forward kinematics over a compiled MjModel (hinge, slide, ball and free joints)."""

    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.parent = model.body_parentid.copy()
        self.body_pos = model.body_pos.copy()
        self.body_rot = np.stack([quat_to_mat(q) for q in model.body_quat])
        self.jnt_adr = model.body_jntadr.copy()
        self.jnt_num = model.body_jntnum.copy()

    def forward(self, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World positions (nbody, 3) and rotation matrices (nbody, 3, 3) of every body."""
        m = self.m
        xpos = np.zeros((m.nbody, 3))
        xrot = np.zeros((m.nbody, 3, 3))
        xrot[0] = np.eye(3)
        for b in range(1, m.nbody):
            p = self.parent[b]
            pos = xpos[p] + xrot[p] @ self.body_pos[b]
            rot = xrot[p] @ self.body_rot[b]
            for j in range(self.jnt_adr[b], self.jnt_adr[b] + self.jnt_num[b]):
                adr = m.jnt_qposadr[j]
                t = int(m.jnt_type[j])
                if t == FREE:
                    pos = qpos[adr : adr + 3].copy()
                    rot = quat_to_mat(qpos[adr + 3 : adr + 7])
                    continue
                anchor_local = m.jnt_pos[j]
                anchor = rot @ anchor_local + pos
                if t == HINGE:
                    rot = rot @ axis_angle_mat(m.jnt_axis[j], qpos[adr] - m.qpos0[adr])
                    pos = anchor - rot @ anchor_local
                elif t == SLIDE:
                    pos = pos + rot @ m.jnt_axis[j] * (qpos[adr] - m.qpos0[adr])
                elif t == BALL:
                    rot = rot @ quat_to_mat(qpos[adr : adr + 4])
                    pos = anchor - rot @ anchor_local
            xpos[b] = pos
            xrot[b] = rot
        return xpos, xrot

    def site_pose(self, qpos: np.ndarray, site: int) -> Pose:
        xpos, xrot = self.forward(qpos)
        b = self.m.site_bodyid[site]
        rot = xrot[b] @ quat_to_mat(self.m.site_quat[site])
        return Pose(xpos[b] + xrot[b] @ self.m.site_pos[site], rot)

    def site_jacobian(self, qpos: np.ndarray, site: int) -> tuple[np.ndarray, np.ndarray]:
        """Geometric Jacobian (3 x nv translational, 3 x nv rotational) of a site, world frame."""
        m = self.m
        xpos, xrot = self.forward(qpos)
        b0 = m.site_bodyid[site]
        point = xpos[b0] + xrot[b0] @ m.site_pos[site]
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        b = b0
        while b > 0:
            for j in range(self.jnt_adr[b], self.jnt_adr[b] + self.jnt_num[b]):
                dof = m.jnt_dofadr[j]
                t = int(m.jnt_type[j])
                if t == FREE:
                    jp[:, dof : dof + 3] = np.eye(3)
                    for k in range(3):
                        axis = xrot[b][:, k]
                        jr[:, dof + 3 + k] = axis
                        jp[:, dof + 3 + k] = np.cross(axis, point - xpos[b])
                elif t == HINGE:
                    axis = xrot[b] @ m.jnt_axis[j]
                    anchor = xrot[b] @ m.jnt_pos[j] + xpos[b]
                    jr[:, dof] = axis
                    jp[:, dof] = np.cross(axis, point - anchor)
                elif t == SLIDE:
                    jp[:, dof] = xrot[b] @ m.jnt_axis[j]
                elif t == BALL:
                    anchor = xrot[b] @ m.jnt_pos[j] + xpos[b]
                    for k in range(3):
                        axis = xrot[b][:, k]
                        jr[:, dof + k] = axis
                        jp[:, dof + k] = np.cross(axis, point - anchor)
            b = self.parent[b]
        return jp, jr


def mujoco_site_pose(
    model: mujoco.MjModel, data: mujoco.MjData, qpos: np.ndarray, site: int
) -> Pose:
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    return Pose(data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy())


def mujoco_site_jacobian(
    model: mujoco.MjModel, data: mujoco.MjData, qpos: np.ndarray, site: int
) -> tuple[np.ndarray, np.ndarray]:
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    jp = np.zeros((3, model.nv))
    jr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jp, jr, site)
    return jp, jr


def finite_difference_jacobian(
    model: mujoco.MjModel, qpos: np.ndarray, site: int, eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Central differences in velocity space (mj_integratePos handles the free joint)."""
    data = mujoco.MjData(model)
    jp = np.zeros((3, model.nv))
    jr = np.zeros((3, model.nv))
    for k in range(model.nv):
        poses = []
        for sign in (1.0, -1.0):
            q = qpos.copy()
            dv = np.zeros(model.nv)
            dv[k] = sign * eps
            mujoco.mj_integratePos(model, q, dv, 1.0)
            poses.append(mujoco_site_pose(model, data, q, site))
        jp[:, k] = (poses[0].pos - poses[1].pos) / (2 * eps)
        jr[:, k] = rotation_error(poses[0].rot, poses[1].rot) / (2 * eps)
    return jp, jr


def mujoco_to_pinocchio_q(qpos: np.ndarray) -> np.ndarray:
    """Pinocchio's free flyer stores the quaternion as (x, y, z, w); MuJoCo uses (w, x, y, z)."""
    q = qpos.copy()
    q[3:7] = qpos[[4, 5, 6, 3]]
    return q


def random_configuration(
    model: mujoco.MjModel,
    rng: np.random.Generator,
    margin: float = 0.0,
    free_base: bool = True,
    joints: list[str] | None = None,
    base: np.ndarray | None = None,
) -> np.ndarray:
    """Uniform joint angles inside the limits (shrunk by ``margin`` rad) and a random base pose.

    With ``joints`` only those joints are sampled and the rest stay at ``base`` (default qpos0).
    """
    q = (model.qpos0 if base is None else base).copy()
    for j in range(model.njnt):
        if joints is not None and model.joint(j).name not in joints:
            continue
        adr = model.jnt_qposadr[j]
        t = int(model.jnt_type[j])
        if t == FREE:
            if free_base:
                q[adr : adr + 3] = rng.uniform(-1, 1, 3) + np.array([0, 0, 0.8])
                v = rng.normal(size=4)
                q[adr + 3 : adr + 7] = v / np.linalg.norm(v)
        elif t in (HINGE, SLIDE) and model.jnt_limited[j]:
            lo, hi = model.jnt_range[j]
            q[adr] = rng.uniform(lo + margin, hi - margin)
    return q

"""Scoring a retargeted G1 trajectory: geometric fit and dynamic feasibility, kept apart.

Geometric fit (does the robot put its body where the scaled human put theirs?):

    wrist / ankle / head / elbow errors   distance to the scaled targets, per frame
    planted-foot drift                    for every human stance phase (planted, slow foot),
                                          how far the robot's ankle slides horizontally from
                                          where it was at the start of the phase (max per phase)
                                          and the mean slide speed inside stance
    penetration                           deepest capsule overlap among the self-collision pairs
    limit violation                       any joint outside its range (should be zero)

A frame is rejected when a wrist misses by more than 10 cm or a capsule pair overlaps by more
than 1 cm; a clip is rejected (not retargetable) when more than 10 % of its frames are.

Dynamic feasibility (could a G1 with these masses produce this motion, ignoring control?):

    torques      inverse dynamics (``mj_inverse``) joint torques against each actuator's force
                 range; joint velocities and accelerations come from finite differences of the
                 smoothed 30 Hz trajectory
    support      the base wrench that inverse dynamics asks for must come from the feet: the
                 vertical force must push (not pull) and the zero-moment point must lie inside
                 the convex hull of the soles of the feet that are down (within 2 cm of the
                 standing ankle height); soles are 0.18 m x 0.07 m rectangles around the ankle,
                 an approximation of the G1 foot
    feasible     torques within limits and support satisfied

Geometric success does not imply dynamic feasibility (a perfect pose sequence can still ask for
a zero-moment point outside the feet), which is why the two are reported separately.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial import Delaunay

from .retarget import (
    CLIP_REJECT_FRACTION,
    FOOT_REST_Z,
    PENETRATION_REJECT_M,
    WRIST_REJECT_M,
    Robot,
    Targets,
    penetrations,
)

SOLE_X = (-0.05, 0.13)
SOLE_Y = (-0.035, 0.035)
CONTACT_DZ = 0.02


def phases(mask: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate([*mask, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    return out


def geometric(robot: Robot, q: np.ndarray, tg: Targets) -> dict:
    n = len(q)
    names = [
        "left_wrist",
        "right_wrist",
        "left_ankle",
        "right_ankle",
        "head",
        "left_elbow",
        "right_elbow",
    ]
    err = {k: np.zeros(n) for k in names}
    ankle = {s: np.zeros((n, 3)) for s in ("left", "right")}
    pen = np.zeros(n)
    viol = 0.0
    for f in range(n):
        robot.fk(q[f])
        for k in names:
            err[k][f] = np.linalg.norm(robot.point(k) - tg.pos[k][f])
        for s in ankle:
            ankle[s][f] = robot.point(f"{s}_ankle")
        p = penetrations(robot)
        pen[f] = max([-x[2] for x in p], default=0.0)
        hq = q[f, robot.hinge_qadr]
        viol = max(viol, float(np.max(np.maximum(robot.lo - hq, hq - robot.hi))))
    wrist = np.concatenate([err["left_wrist"], err["right_wrist"]])
    drift, slide = [], []
    dt = np.diff(tg.time)
    for s in ("left", "right"):
        for a, b in phases(tg.stance[s]):
            xy = ankle[s][a:b, :2]
            drift.append(float(np.max(np.linalg.norm(xy - xy[0], axis=1))))
            if b - a > 1:
                slide.extend(np.linalg.norm(np.diff(xy, axis=0), axis=1) / dt[a : b - 1])
    # the same measure on the scaled human ankles: how much the source itself slides
    human_drift = []
    for s in ("left", "right"):
        for a, b in phases(tg.stance[s]):
            xy = tg.pos[f"{s}_ankle"][a:b, :2]
            human_drift.append(float(np.max(np.linalg.norm(xy - xy[0], axis=1))))
    rejected = (np.maximum(err["left_wrist"], err["right_wrist"]) > WRIST_REJECT_M) | (
        pen > PENETRATION_REJECT_M
    )
    return {
        "frames": n,
        "wrist_err_m": wrist,
        "errors_median_m": {k: float(np.median(v)) for k, v in err.items()},
        "errors_p95_m": {k: float(np.percentile(v, 95)) for k, v in err.items()},
        "stance_phases": len(drift),
        "foot_drift_m": np.array(drift),
        "human_drift_m": np.array(human_drift),
        "stance_slide_speed_m_s": float(np.mean(slide)) if slide else 0.0,
        "penetration_max_m": float(pen.max()),
        "penetration_frames": int((pen > PENETRATION_REJECT_M).sum()),
        "limit_violation_rad": max(viol, 0.0),
        "rejected_frames": int(rejected.sum()),
        "retargetable": bool(rejected.mean() <= CLIP_REJECT_FRACTION),
    }


def _sole_points(robot: Robot, side: str) -> np.ndarray:
    d = robot.data
    b = robot.point_body(f"{side}_ankle")
    rot = d.xmat[b].reshape(3, 3)
    pts = []
    for x in SOLE_X:
        for y in SOLE_Y:
            p = d.xpos[b] + rot @ np.array([x, y, 0.0])
            pts.append(p[:2])
    return np.array(pts)


def dynamic(robot: Robot, q: np.ndarray, fs: float) -> dict:
    m, d = robot.model, robot.data
    n = len(q)
    dt = 1.0 / fs
    qvel = np.zeros((n, m.nv))
    for f in range(1, n - 1):
        mujoco.mj_differentiatePos(m, qvel[f], 2 * dt, q[f - 1], q[f + 1])
    if n > 1:
        mujoco.mj_differentiatePos(m, qvel[0], dt, q[0], q[1])
        mujoco.mj_differentiatePos(m, qvel[-1], dt, q[-2], q[-1])
    qacc = np.gradient(qvel, dt, axis=0)
    # actuator -> dof map and force limits
    act_dof = np.array([m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in range(m.nu)])
    lim = np.abs(m.actuator_forcerange[:, 1])
    torque_ok = np.zeros(n, dtype=bool)
    support_ok = np.zeros(n, dtype=bool)
    no_contact = np.zeros(n, dtype=bool)
    ratio = np.zeros(n)
    zmp_margin = np.full(n, np.nan)
    pelvis = m.body("pelvis").id
    for f in range(n):
        d.qpos[:] = q[f]
        d.qvel[:] = qvel[f]
        d.qacc[:] = qacc[f]
        mujoco.mj_inverse(m, d)
        tau = d.qfrc_inverse[act_dof]
        r = np.abs(tau) / lim
        ratio[f] = r.max()
        torque_ok[f] = bool((r <= 1.0).all())
        force = d.qfrc_inverse[0:3].copy()
        torque = d.xmat[pelvis].reshape(3, 3) @ d.qfrc_inverse[3:6]
        origin = d.xpos[pelvis]
        feet = [
            s for s in ("left", "right") if robot.point(f"{s}_ankle")[2] < FOOT_REST_Z + CONTACT_DZ
        ]
        if not feet:
            no_contact[f] = True
            continue
        if force[2] <= 0:
            continue
        rx = (torque[1] + origin[2] * force[0]) / force[2]
        ry = (origin[2] * force[1] - torque[0]) / force[2]
        zmp = np.array([origin[0] - rx, origin[1] - ry])
        pts = np.vstack([_sole_points(robot, s) for s in feet])
        hull = Delaunay(pts)
        inside = hull.find_simplex(zmp) >= 0
        support_ok[f] = bool(inside)
        # distance to the nearest sole corner centroid gives a rough margin sign
        zmp_margin[f] = float(np.min(np.linalg.norm(pts - zmp, axis=1)))
    feasible = torque_ok & support_ok
    joint_speed = np.abs(qvel[:, 6:])
    return {
        "frames": n,
        "torque_ok_fraction": float(torque_ok.mean()),
        "support_ok_fraction": float(support_ok.mean()),
        "no_contact_fraction": float(no_contact.mean()),
        "feasible_fraction": float(feasible.mean()),
        "torque_ratio_p95": float(np.percentile(ratio, 95)),
        "torque_ratio_max": float(ratio.max()),
        "joint_speed_p99_rad_s": float(np.percentile(joint_speed, 99)),
        "joint_speed_max_rad_s": float(joint_speed.max()),
    }

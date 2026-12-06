"""Step six: retargeting targets, naive mapping, constrained IK, self-collision and feasibility."""

from __future__ import annotations

import numpy as np
import pytest

from robot_learning.motion import feasibility as F
from robot_learning.motion import retarget as R
from robot_learning.motion import synthetic
from robot_learning.motion.resample import resample


@pytest.fixture(scope="module")
def robot():
    return R.make_robot()


def _clip(motion, seconds=1.5, performer=0):
    ep = synthetic.make_episode(
        motion, synthetic.PERFORMERS[performer], duration_s=seconds, fps=60.0
    )
    return resample(ep, 30.0)


def test_robot_lengths_and_scales(robot):
    assert 0.55 < robot.lengths["leg"] < 0.7
    assert 0.25 < robot.lengths["arm"] < 0.32
    tg = R.make_targets(_clip("stand"), robot)
    hl = R.human_lengths(tg.human)
    for k in ("leg", "arm", "trunk"):
        assert tg.scales[k] * hl[k] == pytest.approx(robot.lengths[k])
    # planted ankles land on the robot's standing ankle height
    assert np.percentile(tg.pos["left_ankle"][:, 2], 10) == pytest.approx(R.FOOT_REST_Z, abs=0.01)


def test_targets_need_metres(robot):
    ep = _clip("stand")
    ep.coordinate_system = dict(ep.coordinate_system) | {"length_unit": "cm"}
    with pytest.raises(ValueError, match="metres"):
        R.make_targets(ep, robot)


def test_stance_detection(robot):
    # the scripted walk glides both feet forward with the root: never planted
    tg = R.make_targets(_clip("walk", seconds=3.0), robot)
    for side in ("left", "right"):
        assert tg.stance[side].mean() < 0.5
    still = R.make_targets(_clip("stand"), robot)
    assert still.stance["left"].all()


def test_ik_tracks_targets_within_limits(robot):
    ep = _clip("reach")
    tg = R.make_targets(ep, robot)
    res = R.ik_retarget(ep, robot, tg)
    g = F.geometric(robot, res.q, tg)
    assert np.median(g["wrist_err_m"]) < 0.02
    assert g["limit_violation_rad"] <= 1e-9
    assert g["penetration_max_m"] < 0.01
    assert g["retargetable"]


def test_naive_mapping_respects_limits_and_moves(robot):
    ep = _clip("wave", seconds=1.0)
    tg = R.make_targets(ep, robot)
    q = R.naive_map(ep, robot, tg)
    g = F.geometric(robot, q, tg)
    assert g["limit_violation_rad"] <= 1e-9
    assert np.ptp(q[:, robot.hinge_qadr], axis=0).max() > 0.1


def test_stance_lock_holds_planted_feet(robot):
    ep = _clip("squat_pick", seconds=3.0)
    tg = R.make_targets(ep, robot)
    assert tg.stance["left"].mean() > 0.5
    locked = F.geometric(robot, R.ik_retarget(ep, robot, tg, smooth=False).q, tg)
    free = F.geometric(robot, R.ik_retarget(ep, robot, tg, smooth=False, stance_lock=False).q, tg)
    assert locked["foot_drift_m"].mean() < free["foot_drift_m"].mean()
    assert locked["foot_drift_m"].max() < 0.01


def test_segment_distance_matches_fcl():
    fcl = pytest.importorskip("fcl")
    rng = np.random.default_rng(0)
    for _ in range(30):
        p1, q1, p2, q2 = rng.normal(size=(4, 3))
        a, b = R._segment_closest(p1, q1, p2, q2)
        mine = np.linalg.norm(a - b)

        def capsule(p, q):
            axis = q - p
            length = np.linalg.norm(axis)
            z = np.array([0.0, 0.0, 1.0])
            rot = R._shortest_arc(z, axis / length)
            return fcl.CollisionObject(fcl.Capsule(1e-6, length), fcl.Transform(rot, (p + q) / 2))

        req, res = fcl.DistanceRequest(), fcl.DistanceResult()
        d = fcl.distance(capsule(p1, q1), capsule(p2, q2), req, res)
        if d > 1e-4:  # fcl reports 0 or a negative depth for overlapping capsules
            assert mine == pytest.approx(d + 2e-6, abs=1e-4)


def test_collision_rows_push_hands_out_of_the_torso(robot):
    q = robot.model.qpos0.copy()
    names = [robot.model.joint(j).name for j in range(robot.model.njnt)]
    # swing the left arm across the chest
    for n, v in (
        ("left_shoulder_roll_joint", -1.2),
        ("left_shoulder_pitch_joint", -0.6),
        ("left_elbow_joint", 1.6),
    ):
        q[robot.model.jnt_qposadr[names.index(n)]] = v
    robot.fk(q)
    assert R.penetrations(robot)
    tg = R.make_targets(_clip("stand", seconds=0.3), robot)
    # targets at the current robot points except the wrist, which sits inside the torso
    robot.fk(q)
    for k in tg.pos:
        tg.pos[k][:] = robot.point(k)
    on = R.solve_frame(robot, tg, 0, q, None, {}, collisions=True, max_iters=60)
    off = R.solve_frame(robot, tg, 0, q, None, {}, collisions=False, max_iters=60)
    assert on.penetration < off.penetration


def test_standing_pose_is_dynamically_feasible(robot):
    q = np.tile(robot.model.qpos0, (20, 1))
    d = F.dynamic(robot, q, 30.0)
    assert d["torque_ok_fraction"] == 1.0
    assert d["support_ok_fraction"] == 1.0
    # lifted 10 cm, the robot has no feet on the floor
    q[:, 2] += 0.1
    assert F.dynamic(robot, q, 30.0)["no_contact_fraction"] == 1.0


def test_phases():
    assert F.phases(np.array([0, 1, 1, 0, 1], dtype=bool)) == [(1, 3), (4, 5)]

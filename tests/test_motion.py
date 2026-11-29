"""G1 kinematics: asset variants, FK cross-checks, Jacobians, IK statuses and limits."""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

from robot_learning.motion import checks as C
from robot_learning.motion import ik as IK
from robot_learning.motion import kinematics as K
from robot_learning.motion.asset import (
    ASSET_DIR,
    PINNED_SHA256,
    TASK_FRAMES,
    joint_table,
    load_model,
    model_sheet,
    sheet_markdown,
    verify,
)

ARM = C.ARM


@pytest.fixture(scope="module")
def g1():
    return load_model("g1")


def test_kinematic_variant_matches_documented_layout(g1):
    assert (g1.nq, g1.nv, g1.nu) == (36, 35, 29)
    assert g1.opt.timestep == pytest.approx(0.002)
    for name in TASK_FRAMES:
        assert g1.site(name).id >= 0
    hands = load_model("g1_hands")
    assert (hands.nq, hands.nu) == (50, 43)
    # every hinge has an actuator in the same order
    names = [j.name for j in joint_table(g1)]
    assert names == [g1.actuator(a).name for a in range(g1.nu)]


def test_kinematic_variant_keeps_mass(g1):
    assert g1.body_subtreemass[1] == pytest.approx(33.341142, abs=1e-5)
    assert load_model("g1_hands").body_subtreemass[1] == pytest.approx(34.394235, abs=1e-5)


@pytest.mark.skipif(not (ASSET_DIR / "g1.xml").exists(), reason="full asset not fetched")
def test_full_asset_hashes_and_fk_match_variant(g1):
    verify()
    full = load_model("g1", full=True)
    rng = np.random.default_rng(3)
    d1, d2 = mujoco.MjData(g1), mujoco.MjData(full)
    for _ in range(20):
        q = K.random_configuration(g1, rng)
        d1.qpos[:] = q
        d2.qpos[:] = q
        mujoco.mj_kinematics(g1, d1)
        mujoco.mj_kinematics(full, d2)
        assert np.abs(d1.xpos - d2.xpos).max() < 1e-12


def test_pinned_hashes_are_sha256():
    assert all(len(v) == 64 for v in PINNED_SHA256.values())


def test_numpy_fk_matches_mujoco_on_random_poses(g1):
    tk = K.TreeKinematics(g1)
    d = mujoco.MjData(g1)
    rng = np.random.default_rng(0)
    for _ in range(25):
        q = K.random_configuration(g1, rng)
        xp, xr = tk.forward(q)
        d.qpos[:] = q
        mujoco.mj_kinematics(g1, d)
        assert np.abs(xp - d.xpos).max() < 1e-12
        assert np.abs(xr.reshape(-1, 9) - d.xmat).max() < 1e-12


def test_quaternion_convention_matches_pytransform3d():
    from pytransform3d.rotations import matrix_from_quaternion

    rng = np.random.default_rng(1)
    for _ in range(10):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        assert np.allclose(K.quat_to_mat(q), matrix_from_quaternion(q), atol=1e-12)


def test_pinocchio_agrees_after_quaternion_reorder(g1):
    pin = pytest.importorskip("pinocchio")
    from robot_learning.motion.asset import DATA_DIR

    pm = pin.buildModelFromMJCF(str(DATA_DIR / "g1_kinematic.xml"))
    pdata = pm.createData()
    d = mujoco.MjData(g1)
    q = K.random_configuration(g1, np.random.default_rng(5))
    d.qpos[:] = q
    mujoco.mj_kinematics(g1, d)
    pin.forwardKinematics(pm, pdata, K.mujoco_to_pinocchio_q(q))
    pin.updateFramePlacements(pm, pdata)
    fid = pm.getFrameId("left_hand")
    assert np.allclose(pdata.oMf[fid].translation, d.site("left_hand").xpos, atol=1e-12)
    # without the reorder the pose is wrong, which is the pitfall this guards against
    pin.forwardKinematics(pm, pdata, q)
    pin.updateFramePlacements(pm, pdata)
    assert not np.allclose(pdata.oMf[fid].translation, d.site("left_hand").xpos, atol=1e-3)


def test_link_transforms_at_stand_are_mirror_symmetric():
    lt = C.link_transforms("g1")
    assert lt["left_right_foot_mirror_error_m"] < 1e-9
    assert lt["left_right_hand_mirror_error_m"] < 1e-4
    assert lt["pelvis_height_m"] == pytest.approx(0.79)


def test_jacobians_numpy_mujoco_and_finite_differences_agree(g1):
    out = C.jacobian_checks("g1", 2, 7)
    assert out["numpy_vs_mujoco_max"] < 1e-12
    assert out["finite_difference_vs_mujoco_max_translational"] < 1e-7
    assert out["finite_difference_vs_mujoco_max_rotational"] < 1e-7


def test_rotation_error_is_log_map():
    r = K.axis_angle_mat(np.array([0.0, 0.0, 1.0]), 0.3)
    assert np.allclose(K.rotation_error(r, np.eye(3)), [0, 0, 0.3])
    r = K.axis_angle_mat(np.array([1.0, 0.0, 0.0]), np.pi - 1e-8)
    assert np.linalg.norm(K.rotation_error(r, np.eye(3))) == pytest.approx(np.pi, abs=1e-6)


def test_ik_round_trip_on_the_arm_converges_inside_limits(g1):
    q0 = g1.key_qpos[0].copy()
    rng = np.random.default_rng(2)
    q_true = K.random_configuration(g1, rng, margin=0.05, joints=ARM, base=q0)
    targets = IK.targets_from_configuration(g1, q_true, ["left_hand"])
    res = IK.solve_ik(g1, targets, q0, joints=ARM, cfg=IK.IKConfig(restarts=20))
    assert res.converged
    assert res.pos_errors["left_hand"] <= 1e-4 and res.rot_errors["left_hand"] <= 1e-3
    assert res.limit_violation == 0.0
    # joints outside the active set are untouched
    others = [i for i in range(7, g1.nq) if i not in {g1.jnt_qposadr[g1.joint(n).id] for n in ARM}]
    assert np.array_equal(res.q[others], q0[others])


def test_ik_reports_unreachable_instead_of_converged(g1):
    q0 = g1.key_qpos[0].copy()
    far = IK.IKTarget("left_hand", np.array([1.5, 0.5, 1.0]))
    res = IK.solve_ik(g1, [far], q0, joints=ARM)
    assert res.status == "unreachable"
    assert res.pos_errors["left_hand"] > 0.5
    assert np.all(np.isfinite(res.q))


def test_adaptive_damping_bounds_steps_at_the_wrist_singularity(g1):
    s = C.singular_study()
    near = [r for r in s["wrist_cases"] if r["distance_to_singular_rad"] == 1e-4]
    raw = {r["damping"]: r["max_raw_step"] for r in near}
    assert raw["none"] > 100 * raw["adaptive"]
    assert raw["adaptive"] < 1.0
    beyond = [r for r in s["ray_cases"] if r["reach_fraction"] >= 1.02]
    assert all(r["status"] == "unreachable" for r in beyond)
    # the closest point found beats the best of 20,000 random arm poses and stays within 5 mm
    # of the distance past the straight-arm length
    assert all(r["residual_m"] <= r["sampling_best_m"] for r in beyond)
    assert all(abs(r["residual_m"] - r["distance_beyond_reach_m"]) < 5e-3 for r in beyond)


def test_orientation_only_target(g1):
    wrist = ["left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"]
    q0 = g1.key_qpos[0].copy()
    d = mujoco.MjData(g1)
    d.qpos[:] = q0
    mujoco.mj_kinematics(g1, d)
    rot = K.axis_angle_mat(np.array([0, 1.0, 0]), 0.2) @ d.site("left_hand").xmat.reshape(3, 3)
    res = IK.solve_ik(g1, [IK.IKTarget("left_hand", None, rot)], q0, joints=wrist)
    assert res.converged and res.pos_errors["left_hand"] == 0.0


def test_chain_joints_follow_the_tree(g1):
    chain = IK.chain_joints(g1, "left_foot")
    assert "left_knee_joint" in chain and "floating_base_joint" in chain
    assert not any(n.startswith("right_") or "shoulder" in n for n in chain)


def test_model_sheet_reports_hand_keyframe_outside_range(tmp_path):
    sheet = model_sheet("g1_hands")
    viol = sheet["stand_keyframe"]["outside_joint_range_rad"]
    assert set(viol) == {"left_hand_thumb_1_joint", "right_hand_thumb_1_joint"}
    assert all(0 < v < 0.01 for v in viol.values())
    md = sheet_markdown(sheet)
    assert "### left_knee_joint" in md and "outside the joint range" in md
    json.dumps(sheet)


def test_quick_check_run_writes_report(tmp_path):
    rep = C.run(tmp_path, quick=True)
    assert (tmp_path / "kinematics.json").exists()
    assert rep["unreachable"]["confusion"]["unreachable"]["converged"] == 0
    assert rep["round_trips"]["arm_r20"]["rate"] >= 0.9

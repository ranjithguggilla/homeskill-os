from __future__ import annotations

import mujoco
import numpy as np
import pytest

from robot_learning.envs.carry import (
    HELDOUT,
    NOMINAL,
    PAD_POINTS,
    SUBSTEPS,
    CarryScene,
    sample_scenario,
    scenario_seeds,
)


@pytest.fixture(scope="module")
def scene():
    s = CarryScene(sample_scenario(7_100_000, "dev"))
    s.reset()
    return s


def test_scenarios_are_deterministic_and_inside_their_bands():
    a, b = sample_scenario(7_000_003), sample_scenario(7_000_003)
    assert a.to_dict() == b.to_dict()
    for seed in scenario_seeds("nominal", 20):
        sc = sample_scenario(seed)
        assert NOMINAL.box_mass[0] <= sc.box_mass <= NOMINAL.box_mass[1]
        assert sc.dest_offsets["left"] > 0 > sc.dest_offsets["right"]
    for seed in scenario_seeds("heldout", 20):
        sc = sample_scenario(seed, "heldout")
        assert HELDOUT.box_mass[0] <= sc.box_mass <= HELDOUT.box_mass[1]
        assert sc.box_friction <= HELDOUT.box_friction[1] < NOMINAL.box_friction[0]


def test_hands_keyframe_is_clamped_into_the_joint_limits(scene):
    assert set(scene.clamped) == {"left_hand_thumb_1_joint", "right_hand_thumb_1_joint"}
    m = scene.model
    key = m.key_qpos[0]
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.jnt_limited[j]:
            lo, hi = m.jnt_range[j]
            assert lo - 1e-12 <= key[m.jnt_qposadr[j]] <= hi + 1e-12


def test_collision_masks_keep_robot_geoms_from_touching_each_other(scene):
    m = scene.model
    robot = sorted(scene.robot_geoms)
    for g1 in robot:
        for g2 in robot:
            hit = (m.geom_contype[g1] & m.geom_conaffinity[g2]) or (
                m.geom_contype[g2] & m.geom_conaffinity[g1]
            )
            assert not hit
    box = scene.box_geom
    for g in list(scene.table_geoms) + [scene.floor] + robot:
        hit = (m.geom_contype[g] & m.geom_conaffinity[box]) or (
            m.geom_contype[box] & m.geom_conaffinity[g]
        )
        assert hit


def test_hand_geoms_are_the_pads_and_the_thumb_boxes(scene):
    for side in ("left", "right"):
        mine = [g for g, s in scene.hand_geoms.items() if s == side]
        assert len(mine) == len(PAD_POINTS) + 1
        assert all(p in mine for p in scene.pads[side])


def test_box_rests_on_the_source_table_and_standing_holds():
    s = CarryScene(sample_scenario(7_100_001, "dev"))
    s.reset()
    p0, _ = s.box_pose()
    hold = s.data.ctrl.copy()
    for _ in range(50):
        s.step(hold + s.gravity_comp())
    p1, _ = s.box_pose()
    assert np.linalg.norm(p1 - p0) < 2e-3
    assert s.contacts().box_table == "source"
    assert s.data.qpos[2] > 0.7 and s.torso_tilt() < 0.05


def test_gravity_comp_ignores_velocity(scene):
    q = scene.data.qvel.copy()
    a = scene.gravity_comp()
    scene.data.qvel[:] = np.random.default_rng(0).normal(0, 2.0, scene.model.nv)
    b = scene.gravity_comp()
    scene.data.qvel[:] = q
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_assist_is_capped_and_zero_when_off(scene):
    gains = {"kp": 3000.0, "kd": 300.0, "kr": 600.0, "dr": 60.0, "torque_ref": 100.0}
    far = scene.data.qpos[0:3] + np.array([1.0, 0.0, 0.0])
    w = scene.apply_assist(far, 0.0, 0.1, gains)
    assert np.linalg.norm(w[:3]) == pytest.approx(0.1 * scene.total_mass * 9.81, rel=1e-6)
    assert np.allclose(scene.apply_assist(far, 0.0, 0.0, gains), 0)
    assert np.allclose(scene.data.xfrc_applied[scene.pelvis], 0)


def test_targets_ramp_across_substeps():
    s = CarryScene(sample_scenario(7_100_002, "dev"))
    s.reset()
    seen = []
    orig = mujoco.mj_step

    def spy(m, d):
        seen.append(d.ctrl[0])
        orig(m, d)

    base = s.data.ctrl.copy()
    s.step(base)
    target = base.copy()
    target[0] += 0.1
    mujoco.mj_step, saved = spy, mujoco.mj_step
    try:
        s.step(target)
    finally:
        mujoco.mj_step = saved
    assert len(seen) == SUBSTEPS
    np.testing.assert_allclose(np.diff(seen), 0.1 / SUBSTEPS, atol=1e-12)
    s2 = CarryScene(sample_scenario(7_100_002, "dev"), ramp=False)
    s2.reset()
    s2.step(base)
    s2.step(target)
    assert s2.data.ctrl[0] == pytest.approx(target[0])


def test_debug_weld_engages_without_moving_the_box():
    s = CarryScene(sample_scenario(7_100_003, "dev"), weld=True)
    s.reset()
    p0, _ = s.box_pose()
    s.set_weld(True)
    hold = s.data.ctrl.copy()
    for _ in range(10):
        s.step(hold + s.gravity_comp())
    p1, _ = s.box_pose()
    assert np.linalg.norm(p1 - p0) < 3e-3
    s.set_weld(False)
    assert s.data.eq_active[s.weld_id] == 0

import numpy as np

from robot_learning.envs.humanoid import (
    OBS_DIM,
    actuator_map,
    describe_spaces,
    make_env,
    obs_slices,
)
from robot_learning.envs.smoke import check_action_mapping, check_termination, run_smoke


def test_schema_matches_documentation():
    env = make_env(0)
    schema = describe_spaces(env)
    assert schema["observation_shape"] == [OBS_DIM] == [348]
    assert schema["action_shape"] == [17]
    assert schema["control_dt"] == 0.015
    assert obs_slices()["cfrc_ext"].stop == OBS_DIM
    names = [a["actuator"] for a in schema["actuators"]]
    assert names[0] == "abdomen_y" and names[6] == "right_knee"
    env.close()


def test_action_order_differs_from_qpos_order():
    # abdomen_y is action 0 but sits after abdomen_z in qpos: a classic mapping trap.
    env = make_env(0)
    mapping = actuator_map(env)
    assert mapping[0].qpos_index > mapping[1].qpos_index
    env.close()


def test_smoke_report_passes_without_video():
    report = run_smoke(seed=3, steps=40)
    assert report.passed, report.checks
    assert report.details["rollout_steps"] > 0
    assert report.to_dict()["passed"] is True


def test_mapping_and_termination_checks():
    assert check_action_mapping(seed=1)["mismatches"] == []
    term = check_termination(seed=1)
    assert term["terminated"] and term["torso_z"] < 1.0


def test_reset_is_seeded():
    a, _ = make_env().reset(seed=11)
    b, _ = make_env().reset(seed=11)
    assert np.array_equal(a, b)

"""Reality-gap model: ranges, held-out bands, consistent mass/inertia, actuator lag, sensing."""

import mujoco
import numpy as np
import pytest

from robot_learning.envs.command import CommandHumanoidEnv, CommandSegment, Scenario
from robot_learning.physics import randomization as rz


def test_train_draws_stay_in_range_and_heldout_draws_leave_it():
    rng = np.random.default_rng(0)
    for _ in range(200):
        d = rz.sample(rng, "train")
        assert all(rz.in_train_range(d).values())
        h = rz.sample(rng, "heldout")
        inside = rz.in_train_range(h)
        assert not any(inside[p] for p in rz.PARAMS)
        for p in rz.PARAMS:
            lo, hi = rz.HELDOUT_BANDS[p]
            assert lo - 1e-9 <= h[p] <= hi + 1e-9


def test_one_at_a_time_keeps_the_rest_nominal():
    d = rz.sample(np.random.default_rng(1), "heldout", only=("payload_kg",))
    assert d["payload_kg"] > rz.TRAIN_RANGES["payload_kg"][1]
    assert all(d[p] == rz.NOMINAL[p] for p in rz.PARAMS if p != "payload_kg")
    assert not d.is_nominal and rz.Dynamics().is_nominal


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError):
        rz.Dynamics({"gravity": 2.0})
    with pytest.raises(ValueError):
        rz.sample(np.random.default_rng(0), "test")
    with pytest.raises(ValueError):
        CommandHumanoidEnv(randomize="sometimes")
    with pytest.raises(ValueError):
        CommandHumanoidEnv(randomize="train", randomize_only=["gravity"])


def test_apply_scales_mass_and_inertia_together_and_restores():
    env = CommandHumanoidEnv(mode="unified")
    m, d = env.model, env.data
    nominal = rz.NominalModel.capture(m)
    dyn = rz.Dynamics(
        {
            "mass_scale": 1.2,
            "payload_kg": 3.0,
            "friction_scale": 0.5,
            "damping_scale": 1.3,
            "strength_scale": 0.9,
        }
    )
    info = rz.apply(
        m,
        d,
        nominal,
        dyn,
        torso=env.torso,
        floor=env.floor,
        dofs=env.didx,
        rng=np.random.default_rng(0),
    )
    assert info["total_mass"] == pytest.approx(1.2 * info["nominal_mass"] + 3.0)
    body = 3
    assert m.body_inertia[body] / nominal.body_inertia[body] == pytest.approx([1.2] * 3)
    assert rz.inertia_consistent(m)
    # every geom scaled: MuJoCo takes the larger coefficient of a contact pair
    assert np.allclose(m.geom_friction[:, 0], 0.5 * nominal.geom_friction[:, 0])
    assert np.allclose(m.dof_damping[env.didx], 1.3 * nominal.dof_damping[env.didx])
    assert np.allclose(m.actuator_gear[:, 0], 0.9 * nominal.actuator_gear[:, 0])
    rz.apply(
        m,
        d,
        nominal,
        rz.Dynamics(),
        torso=env.torso,
        floor=env.floor,
        dofs=env.didx,
        rng=np.random.default_rng(0),
    )
    assert np.array_equal(m.body_mass, nominal.body_mass)
    assert np.array_equal(m.geom_friction, nominal.geom_friction)


def test_mass_jitter_is_reproducible_from_the_seed():
    env = CommandHumanoidEnv(mode="unified")
    nominal = rz.NominalModel.capture(env.model)
    dyn = rz.Dynamics({"mass_jitter": 0.05})
    masses = []
    for _ in range(2):
        rz.apply(
            env.model,
            env.data,
            nominal,
            dyn,
            torso=env.torso,
            floor=env.floor,
            dofs=env.didx,
            rng=np.random.default_rng(42),
        )
        masses.append(env.model.body_mass.copy())
    assert np.array_equal(*masses)
    assert not np.array_equal(masses[0], nominal.body_mass)


def test_actuator_lag_is_first_order_and_zero_tau_passes_through():
    lag = rz.ActuatorLag(0.015, 0.015, 2)
    out = lag(np.ones(2))
    assert out == pytest.approx([0.5, 0.5])
    assert lag(np.ones(2)) == pytest.approx([0.75, 0.75])
    assert rz.ActuatorLag(0.0, 0.015, 2)(np.array([0.3, -0.2])) == pytest.approx([0.3, -0.2])


def _slices():
    env = CommandHumanoidEnv(mode="unified")
    return env.obs_slices


def test_sensor_delay_returns_old_measurement_but_current_command():
    s = _slices()
    d = rz.Dynamics({"obs_delay_steps": 2})
    sensor = rz.SensorModel(d, s, np.random.default_rng(0))
    assert sensor.active
    obs = [np.full(64, float(i)) for i in range(4)]
    assert np.all(sensor(obs[0], reset=True)[s["joint_pos"]] == 0.0)
    sensor(obs[1])
    out = sensor(obs[2])
    assert np.all(out[s["joint_pos"]] == 0.0)  # two steps old
    assert np.all(out[s["command"]] == 2.0)  # the operator's command is never delayed
    assert np.all(sensor(obs[3])[s["joint_pos"]] == 1.0)


def test_sensor_bias_and_noise_touch_only_measured_blocks():
    s = _slices()
    d = rz.Dynamics({"imu_noise": 0.05, "joint_noise": 0.01, "gyro_bias": 0.05})
    sensor = rz.SensorModel(d, s, np.random.default_rng(3))
    clean = np.zeros(64)
    out = sensor(clean, reset=True)
    for block in ("command", "prev_action", "foot_contact", "base_lin_vel"):
        assert np.all(out[s[block]] == 0.0)
    for block in ("projected_gravity", "base_ang_vel", "joint_pos", "joint_vel"):
        assert np.any(out[s[block]] != 0.0)
    assert not rz.SensorModel(rz.Dynamics(), s, np.random.default_rng(0)).active


def test_randomised_env_records_episode_dynamics_and_replays():
    env = CommandHumanoidEnv(mode="unified", randomize="train", max_steps=30)
    obs, info = env.reset(seed=5)
    first = dict(info["dynamics"])
    assert all(rz.in_train_range(rz.Dynamics(first)).values())
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(np.zeros(17))
        done = term or trunc
    assert info["episode_dynamics"]["values"] == first
    assert info["episode_dynamics"]["source"] == "train"
    _, info2 = env.reset(seed=5)
    assert info2["dynamics"] == first


def test_pinned_dynamics_override_and_nominal_matches_plain_env():
    plain = CommandHumanoidEnv(mode="scenario")
    pinned = CommandHumanoidEnv(mode="scenario", randomize="train")
    sc = Scenario([CommandSegment(0, 0.5, 0.0)], 40)
    plain.scenario = pinned.scenario = sc
    pinned.dynamics = rz.Dynamics()
    a, _ = plain.reset(seed=11)
    b, _ = pinned.reset(seed=11)
    for _ in range(20):
        act = np.full(17, 0.1)
        a, ra, *_ = plain.step(act)
        b, rb, *_ = pinned.step(act)
    assert np.array_equal(a, b) and ra == rb
    pinned.dynamics = rz.Dynamics({"payload_kg": 4.0})
    pinned.reset(seed=11)
    assert pinned.model.body_mass.sum() == pytest.approx(plain.model.body_mass.sum() + 4.0)
    assert mujoco.mj_name2id(pinned.model, mujoco.mjtObj.mjOBJ_BODY, "torso") == pinned.torso

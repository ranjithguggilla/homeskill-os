"""HomeStride-v0: observation contract, action mapping, reward terms, curriculum, terrain."""

import gymnasium as gym
import numpy as np
import pytest

from robot_learning.envs import command as cmd
from robot_learning.envs.command import (
    DEFAULT_WEIGHTS,
    OBS_DIM,
    CommandHumanoidEnv,
    CommandSegment,
    Curriculum,
    Push,
    Scenario,
    action_joint_check,
    sample_scenario,
    terrain_heights,
)


@pytest.fixture
def env():
    e = CommandHumanoidEnv(mode="scenario")
    yield e
    e.close()


def test_registered_and_shapes():
    e = gym.make("HomeStride-v0", mode="stand")
    obs, _ = e.reset(seed=0)
    assert obs.shape == (OBS_DIM,) == (64,)
    assert e.action_space.shape == (17,)
    assert e.action_space.low.min() == -1.0 and e.action_space.high.max() == 1.0
    e.close()


def test_every_action_drives_its_own_joint(env):
    rows = action_joint_check(env)
    assert len(rows) == 17
    assert all(r["ok"] for r in rows), [r for r in rows if not r["ok"]]
    for r in rows:
        assert r["actuator"] == r["joint"]
        assert r["force"] == pytest.approx(r["expected_force"])


def test_observation_holds_only_deployable_signals(env):
    env.scenario = Scenario([CommandSegment(0, 0.5, 0.25)], 50)
    obs, _ = env.reset(seed=3)
    assert obs[:2].tolist() == [0.5, 0.25]  # command
    np.testing.assert_allclose(np.linalg.norm(obs[2:5]), 1.0, atol=1e-6)  # gravity direction
    assert np.allclose(obs[11:28], 0.0, atol=0.05)  # joint offsets near the reset pose
    assert np.all(obs[45:62] == 0.0)  # previous action at reset
    # torso height (qpos[2]) and world x/y are not anywhere in the observation
    z = env.data.qpos[2]
    assert not np.any(np.isclose(obs, z, atol=1e-9))


def test_reward_terms_are_logged_and_weights_scale_them():
    e = CommandHumanoidEnv(mode="stand", weights={"upright": 0.0, "effort": 2.0})
    e.reset(seed=1)
    _, reward, *_, info = e.step(np.full(17, 0.5))
    terms = info["terms"]
    assert set(terms) == set(DEFAULT_WEIGHTS)
    assert terms["upright"] == 0.0
    assert terms["effort"] == pytest.approx(-2.0 * 17 * 0.25)
    assert reward == pytest.approx(sum(terms.values()))
    e.close()


def test_stand_command_has_no_forward_reward(env):
    """At command 0 the tracking kernel peaks at zero speed: moving forward costs reward."""
    env.scenario = Scenario([CommandSegment(0, 0.0, 0.0)], 10)
    env.reset(seed=0)
    f = env._frames()
    feet, other = env._contacts()
    still = env.reward_terms(f, feet, other, np.zeros(17))["lin_track"]
    f["v_heading"] = np.array([0.8, 0.0])
    moving = env.reward_terms(f, feet, other, np.zeros(17))["lin_track"]
    assert still > moving
    assert env.reward_terms(f, feet, other, np.zeros(17))["air_time"] == 0.0


def test_unknown_mode_and_terms_are_refused():
    with pytest.raises(ValueError):
        CommandHumanoidEnv(mode="dance")
    with pytest.raises(ValueError):
        CommandHumanoidEnv(weights={"speed_bonus": 1.0})


def test_scenario_mode_needs_a_scenario():
    e = CommandHumanoidEnv(mode="scenario")
    with pytest.raises(RuntimeError):
        e.reset(seed=0)
    e.close()


def test_command_schedule_and_push(env):
    env.scenario = Scenario(
        [CommandSegment(0, 0.0, 0.0), CommandSegment(3, 1.0, 0.0)],
        20,
        pushes=[Push(1, (500.0, 0.0), 2)],
    )
    env.reset(seed=0)
    seen, forces = [], []
    for _ in range(5):
        obs, *_ = env.step(np.zeros(17))
        seen.append(obs[0])
        forces.append(env.data.xfrc_applied[env.torso, 0])
    assert seen == [0.0, 0.0, 1.0, 1.0, 1.0]  # observation carries the next step's command
    assert forces == [0.0, 500.0, 500.0, 0.0, 0.0]


def test_episode_summary_and_truncation(env):
    env.scenario = Scenario([CommandSegment(0, 0.0, 0.0)], 5)
    env.reset(seed=0)
    for _ in range(5):
        *_, term, trunc, info = env.step(np.zeros(17))
    assert trunc and not term
    assert info["episode_summary"]["length"] == 5
    assert set(info["episode_terms"]) == set(DEFAULT_WEIGHTS)


def test_terrain_is_flat_at_start_and_bounded():
    h = terrain_heights(seed=5, amplitude=0.03)
    assert h.min() >= 0 and h.max() <= 0.3 + 1e-9
    centre = h.shape[0] // 2
    assert np.all(h[centre - 2 : centre + 3, centre - 2 : centre + 3] == 0.0)
    assert np.all(terrain_heights(seed=5, amplitude=0.0) == 0.0)


def test_rough_scenario_loads_heights(env):
    env.scenario = Scenario([CommandSegment(0, 0.5, 0.0)], 10, terrain_amplitude=0.03)
    env.reset(seed=2)
    assert env.model.hfield_data.max() > 0
    env.scenario = Scenario([CommandSegment(0, 0.5, 0.0)], 10)
    env.reset(seed=2)
    assert env.model.hfield_data.max() == 0


def test_sample_scenario_changes_commands():
    rng = np.random.default_rng(0)
    sc = sample_scenario(rng, {**cmd.STAGES[3]}, 1000)
    assert len(sc.segments) > 2
    assert all(s.vx in (0.0, 0.5, 1.0, 1.5) for s in sc.segments)


def test_curriculum_earned_and_forced_promotions():
    cur = Curriculum(total_timesteps=5000, window=3)  # 1000 steps per stage
    good = {"length": 100, "survive_frac": 0.9, "rms_speed_err": 0.1}
    for _ in range(3):
        cur.record(good, "stand")
    assert cur.stage_name == "slow_walk"
    assert cur.state.history[-1]["reason"] == "earned"
    bad = {"length": 600, "survive_frac": 0.1, "rms_speed_err": 0.9}
    cur.record(bad, "slow_walk")
    cur.record(bad, "slow_walk")
    assert cur.stage_name == "command_changes"
    assert cur.state.history[-1]["reason"] == "forced"
    restored = Curriculum(5000)
    restored.load(cur.to_dict())
    assert restored.stage_name == "command_changes"


def test_curriculum_rehearses_earlier_stages():
    cur = Curriculum(1000)
    cur.state.stage = 3
    rng = np.random.default_rng(0)
    names = {cur.spec(rng)["name"] for _ in range(200)}
    assert {"stand", "faster"} <= names


def test_curriculum_state_survives_env_method():
    e = CommandHumanoidEnv(mode="unified")
    e.curriculum.state.stage = 2
    st = e.get_curriculum_state()
    e2 = CommandHumanoidEnv(mode="unified")
    e2.set_curriculum_state(st)
    assert e2.curriculum.stage_name == "command_changes"
    assert CommandHumanoidEnv(mode="stand").get_curriculum_state() is None
    e.close()
    e2.close()

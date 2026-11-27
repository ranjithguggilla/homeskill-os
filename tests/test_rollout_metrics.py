import numpy as np
import pandas as pd
import pytest

from robot_learning.evaluation.health import HealthRules, check_training_health
from robot_learning.evaluation.metrics import (
    bootstrap_ci,
    summarize_across_seeds,
    summarize_episodes,
)
from robot_learning.evaluation.rollout import run_episode, run_suite
from robot_learning.evaluation.scenarios import suite_seeds, suite_tier
from robot_learning.policies.baselines import BASELINES, PDStandPolicy, RandomPolicy


@pytest.mark.parametrize("name", sorted(BASELINES))
def test_baselines_produce_valid_episodes(name):
    ep = run_episode(BASELINES[name](), seed=5, max_steps=60)
    assert 0 < ep["episode_length"] <= 60
    assert not ep["nonfinite"]
    assert ep["fell"] or ep["truncated"]


def test_random_policy_is_reproducible():
    a = run_suite(RandomPolicy(), [1, 2], max_steps=30)
    b = run_suite(RandomPolicy(), [1, 2], max_steps=30)
    assert a == b


def test_pd_actions_respect_limits():
    from robot_learning.envs.humanoid import make_env

    env = make_env(0)
    obs, _ = env.reset(seed=0)
    pd_policy = PDStandPolicy(kp=1e4, kd=0)
    pd_policy.reset(env, 0)
    env.unwrapped.data.qpos[7:] += 0.5
    act = pd_policy(obs, env)
    assert act.shape == (17,) and np.all(np.abs(act) <= 0.4 + 1e-6)


def test_suites_are_disjoint_from_training_seeds():
    assert min(suite_seeds("nominal")) >= 1_000_000 and len(suite_seeds("nominal")) == 30
    assert suite_tier("smoke") == "S0"
    with pytest.raises(KeyError):
        suite_seeds("nope")


def test_bootstrap_ci_brackets_mean():
    vals = np.random.default_rng(0).normal(5, 1, 200)
    lo, hi = bootstrap_ci(vals)
    assert lo < vals.mean() < hi and hi - lo < 0.5
    assert bootstrap_ci([3.0]) == (3.0, 3.0)
    assert np.isnan(bootstrap_ci([])[0])


def _episodes(lengths, fell):
    n = len(lengths)
    return pd.DataFrame(
        {
            "episode_return": np.arange(n, dtype=float),
            "episode_length": lengths,
            "mean_x_velocity": np.zeros(n),
            "x_distance": np.zeros(n),
            "ctrl_cost": np.ones(n),
            "fell": fell,
            "nonfinite": [False] * n,
        }
    )


def test_summaries():
    s = summarize_episodes(_episodes([1000, 500, 100], [False, True, True]))
    assert s["falls"] == 2 and s["full_episode_rate"] == pytest.approx(1 / 3)
    assert s["seconds_upright"] == pytest.approx(np.mean([1000, 500, 100]) * 0.015)
    across = summarize_across_seeds({0: 1.0, 1: 2.0, 2: 3.0})
    assert across["mean"] == 2.0 and across["n_seeds"] == 3 and across["per_seed"]["1"] == 2.0


def _train_frame(n=20, **over):
    base = {
        "run_id": "r",
        "timesteps": np.arange(1, n + 1) * 2048,
        "wall_time_s": np.arange(1, n + 1) * 8.0,
        "fps": 256.0,
        "ep_rew_mean": np.linspace(100, 400, n),
        "ep_len_mean": 30.0,
        "approx_kl": 0.01,
        "clip_fraction": 0.1,
        "entropy_loss": -20.0,
        "value_loss": 1.0,
        "policy_gradient_loss": -0.01,
        "explained_variance": 0.8,
        "std": 0.4,
    }
    df = pd.DataFrame(base)
    for k, (i, v) in over.items():
        df.loc[i, k] = v
    return df


def test_health_quiet_on_clean_run():
    assert check_training_health(_train_frame()).empty


def test_health_flags_each_rule():
    df = _train_frame(approx_kl=(10, 0.2), explained_variance=(12, -0.5), value_loss=(3, np.inf))
    df.loc[15, "wall_time_s"] = df.loc[14, "wall_time_s"] + 60  # one slow update
    df.loc[16:, "wall_time_s"] += 52
    rules = set(check_training_health(df)["rule"])
    assert {"kl_spike", "value_fit_poor", "non_finite_value_loss", "throughput_drop"} <= rules


def test_health_flags_plateau():
    df = _train_frame(n=70)
    df["ep_rew_mean"] = 200.0
    alerts = check_training_health(df, HealthRules(plateau_window=30))
    assert "return_plateau" in set(alerts["rule"])


def test_diag_gaussian_kl():
    from robot_learning.evaluation.checkpoints import diag_gaussian_kl

    mu = np.zeros((3, 2))
    sd = np.ones((3, 2))
    assert np.allclose(diag_gaussian_kl(mu, sd, mu, sd), 0.0)
    # KL(N(1,1) || N(0,1)) = 0.5 per dimension
    assert np.allclose(diag_gaussian_kl(mu + 1, sd, mu, sd), 1.0)
    assert np.all(diag_gaussian_kl(mu, sd, mu, 2 * sd) > 0)

"""Step eight: learning env, expert arms, pool, curriculum, PPO / BC / DAgger, evaluation."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import robot_learning.envs.carry_learn as CL
import robot_learning.evaluation.carry_eval as CE
import robot_learning.policies.carry_data as CD
from robot_learning.envs.carry import sample_scenario
from robot_learning.envs.carry_learn import (
    CURRICULUM,
    OBS_DIM,
    STAGES,
    CarryLearnEnv,
    first_failure,
    make_plan,
)
from robot_learning.policies import carry_rl
from robot_learning.policies.carry_rl import Curriculum, Normalizer, Policy, fit_bc

SEED = 7_100_003  # a dev scenario


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    """One recorded pick-place pool entry plus its demonstration, in a temp folder."""
    root = tmp_path_factory.mktemp("pool")
    old = (CL.POOL_DIR, CD.DEMO_DIR)
    CL.POOL_DIR = root / "pool"
    CD.DEMO_DIR = root / "demos"
    CD.POOL_DIR = CL.POOL_DIR
    CE.POOL_DIR = CL.POOL_DIR
    row = CD.build_one((SEED, "pickplace", 0.6))
    yield root, row
    CL.POOL_DIR, CD.DEMO_DIR = old
    CD.POOL_DIR = CE.POOL_DIR = old[0]


def test_expert_pickplace_in_learning_env(pool):
    _, row = pool
    assert row["success"], row
    entry = CL.load_pool_entry(SEED, "pickplace", 0.6)
    plan = make_plan(sample_scenario(SEED), "pickplace", 0.6)
    starts = {int(round(p.t0 / 0.02)) for p in plan.phases}
    assert set(entry["snapshots"]) == starts
    assert entry["legs"].shape[1] == 12
    assert entry["q_arm_ref"].shape[1] == 14


def test_reset_from_snapshot_restores_state(pool):
    env = CarryLearnEnv(stage="reach", seeds=[SEED])
    obs, info = env.reset(seed=1)
    entry = CL.load_pool_entry(SEED, "pickplace", 0.6)
    k = env.k
    assert k == int(round(env.plan.phase_span("reach")[0] / 0.02))
    np.testing.assert_array_equal(env.scene.data.qpos, entry["snapshots"][k]["qpos"])
    assert obs.shape == (OBS_DIM,) and np.isfinite(obs).all()
    assert info["stage"] == "reach"


def test_ready_arms_fail_reach_and_report_terms(pool):
    env = CarryLearnEnv(stage="reach", seeds=[SEED])
    env.reset(seed=0)
    done, total = False, 0.0
    while not done:
        _, r, te, tr, info = env.step(np.zeros(14))
        total += r
        done = te or tr
    s = info["episode_summary"]
    assert not s["success"] and s["failure"] == "no_grasp"
    assert set(s["terms"]) == set(CL.REWARD_WEIGHTS)
    assert s["steps"] == env.k_end - env.k_start


def test_expert_targets_round_trip_through_action_scaling(pool):
    env = CarryLearnEnv(stage="reach", seeds=[SEED], expert_arms=True)
    env.reset(seed=0)
    q = env.expert_target
    a = env.action_from_arm_targets(q)
    assert np.all(np.abs(a) <= 1)
    np.testing.assert_allclose(env.arm_targets_from_action(a), np.clip(q, env.lo_arm, env.hi_arm))


def test_tracking_reward_uses_reference(pool):
    env = CarryLearnEnv(stage="reach", seeds=[SEED], tracking="expert")
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.zeros(14))
    assert 0 < info["terms"]["tracking"] <= 1


def test_human_reference_warp_shapes(pool):
    from robot_learning.policies.references import _resample, warp_human_reference

    plan = make_plan(sample_scenario(SEED), "pickplace", 0.6)
    clip = {
        "clip": "x",
        "arms": np.linspace(0, 1, 30)[:, None] * np.ones((30, 14)),
        "reach_frame": 10,
    }
    ref = warp_human_reference(clip, plan, np.zeros(14), 700)
    assert ref.shape == (700, 14)
    k = int(round(plan.phase_span("grasp")[0] / 0.02))
    np.testing.assert_allclose(ref[k], clip["arms"][10])
    assert _resample(np.ones((1, 2)), 3).shape == (3, 2)


def test_leg_residual_widens_action(pool):
    env = CarryLearnEnv(stage="reach", seeds=[SEED], leg_residual=0.1)
    env.reset(seed=0)
    assert env.action_space.shape == (26,)
    env.step(np.ones(26))


def test_first_failure_order():
    assert first_failure({"drop": True, "fall": True}) == "fall"
    assert first_failure({"tilted": False}) == ""


def test_stage_table_is_consistent():
    assert set(CURRICULUM) <= set(STAGES)
    assert STAGES["full"].start is None and STAGES["payload_walk"].mode == "carry"


def test_curriculum_promotes_on_success_and_by_budget():
    c = Curriculum(1000)
    for _ in range(20):
        c.record("reach", True, 10)
    assert c.current == "pickplace" and c.promotions[0]["how"] == "earned"
    c.record("pickplace", False, 400)
    assert c.current == "payload_stand" and c.promotions[1]["how"] == "forced"
    rng = np.random.default_rng(0)
    picks = {c.sample(rng) for _ in range(200)}
    assert picks == {"reach", "pickplace", "payload_stand"}


def test_normalizer_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.normal(2, 3, (500, 4))
    n = Normalizer(4)
    n.update(x[:200])
    n.update(x[200:])
    np.testing.assert_allclose(n.mean, x.mean(0), atol=1e-6)
    np.testing.assert_allclose(n.var, x.var(0), rtol=1e-4)


def test_bc_fit_and_policy_reload_parity(tmp_path):
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(400, OBS_DIM)).astype(np.float32)
    act = np.tanh(obs[:, :14]).astype(np.float32)
    net, norm, losses = fit_bc(obs, act, 0, epochs=15)
    assert losses[-1] < losses[0]
    p = Policy(net, norm)
    p.save(tmp_path / "p.pt")
    q = Policy.load(tmp_path / "p.pt")
    assert np.abs(p(obs[:5]) - q(obs[:5])).max() == 0.0


def test_ppo_bc_and_dagger_tiny_runs(pool, tmp_path, monkeypatch):
    root, _ = pool
    monkeypatch.setattr(CD, "train_seeds", lambda: [SEED])
    torch.manual_seed(0)
    # PPO stays on the pick-place stages (the only plan this pool has)
    monkeypatch.setattr(carry_rl, "CURRICULUM", ("reach", "pickplace"))
    monkeypatch.setattr(carry_rl, "FORCED_SHARE", (0.5,))
    cfg = {
        "budget_steps": 400,
        "rollout": 200,
        "minibatch": 100,
        "epochs": 1,
        "ckpt_every": 200,
        "tracking": "expert",
        "critic_warmup_updates": 1,
    }
    orig = carry_rl.Curriculum.__init__

    def init(self, budget, stages=("reach", "pickplace")):
        orig(self, budget, stages)

    monkeypatch.setattr(carry_rl.Curriculum, "__init__", init)
    ppo_dir = tmp_path / "ppo"
    ppo_dir.mkdir()
    out = carry_rl.train_ppo(cfg, 0, ppo_dir)
    assert out["env_steps"] == 400
    rows = [json.loads(x) for x in (ppo_dir / "telemetry.jsonl").read_text().splitlines()]
    assert rows[0]["actor_on"] is False and rows[-1]["env_steps"] == 400
    assert (ppo_dir / "final.pt").exists() and (ppo_dir / "ckpt_200.pt").exists()
    # pause and resume (time-limited shells): the second call finishes the budget
    rs = tmp_path / "resume"
    rs.mkdir()
    out = carry_rl.train_ppo(cfg, 0, rs, session_budget_s=0.0)
    assert out["paused"] and (rs / "state.pt").exists()
    out = carry_rl.train_ppo(cfg, 0, rs)
    assert out["env_steps"] == 400 and out["sessions"] == 2 and not (rs / "state.pt").exists()
    bc_dir = tmp_path / "bc"
    bc_dir.mkdir()
    out = carry_rl.train_bc({"epochs": 3}, 0, bc_dir)
    assert out["demo_samples"] > 100
    # BC init into PPO with the leg residual rows zeroed
    cfg2 = dict(cfg, leg_residual=0.1, cap_schedule=[0.25, 0.0, 0.5], tracking=None)
    d2 = tmp_path / "ppo2"
    d2.mkdir()
    carry_rl.train_ppo(cfg2, 0, d2, init=bc_dir / "final.pt")
    ck = torch.load(d2 / "final.pt", weights_only=False)
    assert ck["net"]["log_std"].shape[0] == 26
    dag = tmp_path / "dag"
    dag.mkdir()
    out = carry_rl.train_dagger(
        {"budget_steps": 300, "iterations": 2, "epochs": 2, "refit_epochs": 1}, 0, dag
    )
    assert out["expert_queries"] == out["env_steps"] >= 300


def test_eval_agents_on_reach(pool, tmp_path, monkeypatch):
    monkeypatch.setattr(CE, "EVAL_DIR", tmp_path / "eval")
    s = CE.episode("ready", SEED, "nominal", 0.25, "reach", None, rng_seed=0)
    assert not s["success"]
    s = CE.episode("expert", SEED, "nominal", 0.25, "reach", None, rng_seed=0)
    assert s["success"]
    assert CE.agent_key("runs/x-s0/final.pt") == "x-s0__final"


def test_fail_closed_parser_needs_a_carry_verb():
    from robot_learning.planner.rules import FailClosedRuleParser, RuleParser, has_carry_verb
    from robot_learning.planner.scenes import LAYOUTS

    lay = LAYOUTS["E"]
    assert RuleParser().parse("Kick the tote towards the trolley.", lay).decision == "execute"
    r = FailClosedRuleParser().parse("Kick the tote towards the trolley.", lay)
    assert r.decision == "clarify" and r.category == "unknown_verb"
    assert FailClosedRuleParser().parse("Move the tote to the trolley.", lay).decision == "execute"
    assert has_carry_verb("box -> bench") and not has_carry_verb("deliver the box")


def test_pickplace_plan_and_retreat_keys():
    from robot_learning.motion.carry_expert import ExpertConfig, TaskSpec, plan_task

    sc = sample_scenario(SEED)
    p = plan_task(sc, TaskSpec(), mode="pickplace", hold_after_lift=4.0)
    assert p.dest_table == "source" and p.mode == "pickplace"
    np.testing.assert_allclose(p.place_target, sc.box_xy)
    t0, t1 = p.phase_span("transport")
    assert abs((t1 - t0) - 4.0) < 1e-9 and not any(t0 <= s[0] < t1 for s in p.steps)
    old = plan_task(sc, TaskSpec(), ExpertConfig(retreat_lift=False))
    new = plan_task(sc, TaskSpec())
    assert len(new.hand_keys) == len(old.hand_keys) + 1
    with pytest.raises(ValueError):
        plan_task(sc, TaskSpec(), mode="fly")


def test_box_priority_flag():
    from robot_learning.envs.carry import CarryScene

    sc = sample_scenario(SEED)
    assert CarryScene(sc).model.geom_priority[CarryScene(sc).box_geom] == 1
    s = CarryScene(sc, box_priority=False)
    assert s.model.geom_priority[s.box_geom] == 0


def test_hand_margin_default_keeps_step_six_solution():
    from robot_learning.motion import retarget
    from robot_learning.motion.retarget import solve_frame

    robot = retarget.make_robot()
    assert solve_frame.__kwdefaults__["hand_margin"] == 0.01
    assert retarget.ik_retarget.__kwdefaults__["hand_margin"] == 0.01
    assert robot.model.nq > 7


def test_report_helpers():
    from robot_learning.report_step8 import steps_to_threshold, wilson

    assert (
        steps_to_threshold(
            [{"steps": 5, "mean_stage_success": 0.1}, {"steps": 9, "mean_stage_success": 0.3}]
        )
        == 9
    )
    assert steps_to_threshold([{"steps": 5, "mean_stage_success": 0.1}]) is None
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi


def test_evaluate_caches_rows(pool, tmp_path, monkeypatch):
    monkeypatch.setattr(CE, "EVAL_DIR", tmp_path / "eval")
    rows = CE.evaluate(["ready"], "dev", 1, [0.25], "reach", procs=1, offset=3)
    assert len(rows) == 1 and rows[0]["seed"] == SEED
    assert CE.evaluate(["ready"], "dev", 1, [0.25], "reach", procs=1, offset=3) == []
    assert len(CE.load_rows("ready")) == 1

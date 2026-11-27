"""MCP lab tools, guardrails, the resumable sweep agent and the grid baseline (tiny budgets)."""

import asyncio
import json
import textwrap

import pytest
from fastmcp import Client

from robot_learning.agents import lab_server, sweep


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs/cpu").mkdir(parents=True)
    (tmp_path / "configs/cpu/hs_sweep_base.yaml").write_text(
        textwrap.dedent("""
        name: base
        env_id: HomeStride-v0
        total_timesteps: 512
        n_envs: 1
        checkpoint_every: 100000
        wall_clock_budget_s: 120
        eval_suite: dev
        env_kwargs:
          mode: mixed_slow
          max_steps: 120
        ppo:
          n_steps: 256
          batch_size: 128
          n_epochs: 1
          net_arch: [16, 16]
    """)
    )
    return tmp_path


def call(server, tool, args):
    async def go():
        async with Client(server) as c:
            return await c.call_tool(tool, args, raise_on_error=False)

    return asyncio.run(go())


def test_tools_listed_and_guardrails(lab):
    server = lab_server.build_server(workdir=lab)

    async def names():
        async with Client(server) as c:
            return sorted(t.name for t in await c.list_tools())

    assert asyncio.run(names()) == [
        "evaluate",
        "inspect",
        "list_reward_terms",
        "list_runs",
        "train",
    ]
    terms = call(server, "list_reward_terms", {}).data["terms"]
    assert "air_time" in terms
    bad = [
        ("train", {"name": "../escape", "total_timesteps": 256}),
        ("train", {"name": "x", "total_timesteps": 256, "weights": {"bonus": 1.0}}),
        ("train", {"name": "x", "total_timesteps": 256, "weights": {"slip": 99.0}}),
        ("train", {"name": "x", "total_timesteps": 10**9}),
        ("train", {"name": "x", "total_timesteps": 256, "stop_at": 512}),
        ("evaluate", {"run_id": "missing"}),
        ("evaluate", {"run_id": "x", "suite": "nominal"}),
        ("inspect", {"run_id": "missing"}),
    ]
    for tool, args in bad:
        assert call(server, tool, args).is_error, (tool, args)


def test_train_evaluate_inspect_roundtrip(lab):
    server = lab_server.build_server(workdir=lab)
    out = call(
        server,
        "train",
        {"name": "t1", "total_timesteps": 512, "stop_at": 256, "weights": {"slip": 0.0}},
    ).data
    assert out["timesteps"] == 256 and out["reached_target"] and not out["finished"]
    again = call(server, "train", {"name": "t1", "total_timesteps": 512, "weights": {"slip": 0.5}})
    assert again.is_error  # same name, different config
    out = call(
        server, "train", {"name": "t1", "total_timesteps": 512, "weights": {"slip": 0.0}}
    ).data
    assert out["finished"] and out["timesteps"] == 512
    ev = call(server, "evaluate", {"run_id": "t1", "suite": "dev"}).data
    assert ev["scenarios"]["stand"]["episodes"] == 10 and 0 <= ev["dev_score"] <= 1
    ins = call(server, "inspect", {"run_id": "t1"}).data
    assert ins["iterations"] == 2 and ins["terms_per_episode"]["slip"] == 0.0
    assert call(server, "list_runs", {}).data[0]["run_id"] == "t1"


def test_planned_budgets_match():
    assert sweep.planned_steps("grid") == sweep.planned_steps("agent") == 491_520


def test_decide_rejects_flags_and_breaks_ties():
    state = sweep.new_state("agent", 0)
    names = list(state["candidates"])
    for i, n in enumerate(names):
        c = state["candidates"][n]
        c["evals"]["0"] = {"dev_score": 0.5 - 0.01 * i, "dev_score_se": 0.05, "hacking_flags": []}
        c["inspect"]["0"] = {"nonfinite": False, "ep_len_slope_per_iter": float(i)}
    state["candidates"][names[0]]["evals"]["0"]["hacking_flags"] = [
        {"flag": "crawling", "value": 0.3}
    ]
    state["candidates"][names[1]]["inspect"]["0"]["nonfinite"] = True
    d = sweep.decide(state, sweep.Round(20480, 4), use_inspection=True)
    assert names[0] not in d["kept"] and names[1] not in d["kept"]
    assert state["candidates"][names[0]]["rejected"].startswith("reward-hacking")
    # ranks 2..5 kept by score, but rank 6 is within one SE and rising faster
    assert d["kept"] == [names[2], names[3], names[4], names[6]]
    assert any("tie within one SE" in note for note in d["notes"])


def test_decide_keeps_everyone_when_all_flagged():
    state = sweep.new_state("agent", 0)
    for c in state["candidates"].values():
        c["evals"]["0"] = {
            "dev_score": 0.1,
            "dev_score_se": 0.0,
            "hacking_flags": [{"flag": "crawling", "value": 0.5}],
        }
        c["inspect"]["0"] = {"nonfinite": False}
    d = sweep.decide(state, sweep.Round(20480, 2), use_inspection=True)
    assert len(d["kept"]) == 2 and "none rejected" in d["notes"][0]


@pytest.mark.parametrize("kind", ["agent", "grid"])
def test_sweep_runs_to_the_end_and_resumes(lab, monkeypatch, kind):
    monkeypatch.setattr(
        sweep, "CANDIDATES", {"full": {}, "no_slip": {"slip": 0.0}, "no_limits": {"limits": 0.0}}
    )
    monkeypatch.setattr(
        sweep,
        "PLANS",
        {
            "grid": {"total": 512, "rounds": (sweep.Round(512, None),)},
            "agent": {"total": 768, "rounds": (sweep.Round(256, 2), sweep.Round(768, None))},
        },
    )
    state_path = lab / "experiments/sweeps" / f"{kind}.json"
    # a session too short to do anything saves an untouched state and can be resumed
    s = asyncio.run(sweep.run_session(kind, state_path, 1.0, workdir=lab))
    assert not s["done"]
    for _ in range(20):
        s = asyncio.run(sweep.run_session(kind, state_path, 600, parallel=3, workdir=lab))
        if s["done"]:
            break
    assert s["done"] and s["choice"] in sweep.CANDIDATES
    assert s["confirm"]["suite"] == "heldout"
    assert s["confirm"]["scenarios"]["run_1.5"]["episodes"] == 30
    stats = sweep.tool_stats(state_path.with_suffix(".tools.jsonl"))
    assert stats["success_rate"] == 1.0
    assert stats["by_tool"]["train"]["calls"] >= 3
    if kind == "agent":
        assert len(s["decisions"]) == 2 and "inspect" in stats["by_tool"]
        assert sum(c["alive"] for c in s["candidates"].values()) == 1
    else:
        assert "inspect" not in stats["by_tool"]
    saved = json.loads(state_path.read_text())
    assert saved["choice"] == s["choice"]
    with pytest.raises(ValueError):
        asyncio.run(
            sweep.run_session("grid" if kind == "agent" else "agent", state_path, 1, workdir=lab)
        )

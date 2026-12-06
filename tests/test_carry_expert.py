from __future__ import annotations

import numpy as np
import pytest

from robot_learning.data_engine.demos import load_demo, manifest, save_demo
from robot_learning.envs.carry import sample_scenario
from robot_learning.motion.carry_bench import choose_cap, spec_for
from robot_learning.motion.carry_expert import (
    ExpertConfig,
    Recorder,
    Sensing,
    TaskSpec,
    commanded_speed,
    feet_targets,
    pelvis_target,
    plan_locomotion,
    plan_task,
    run_episode,
    run_locomotion,
)

SC = sample_scenario(7_100_000, "dev")


def test_task_spec_rejects_values_outside_the_allowed_sets():
    with pytest.raises(ValueError):
        TaskSpec(destination="kitchen")
    with pytest.raises(ValueError):
        TaskSpec(speed="fast")


def test_plan_has_every_phase_in_order_and_return_takes_longer():
    stay = plan_task(SC, TaskSpec("left"))
    back = plan_task(SC, TaskSpec("left", finish="return"))
    names = [p.name for p in stay.phases]
    assert names == [
        "approach",
        "reach",
        "grasp",
        "lift",
        "transport",
        "place",
        "release",
        "retreat",
        "stop",
    ]
    assert all(
        a.t1 == pytest.approx(b.t0) for a, b in zip(stay.phases, stay.phases[1:], strict=False)
    )
    assert back.duration > stay.duration
    assert plan_task(SC, TaskSpec("left", speed="slow")).duration > stay.duration


def test_footsteps_are_short_and_feet_never_cross():
    cfg = ExpertConfig()
    plan = plan_task(SC, TaskSpec("right", placement="centre"), cfg)
    for _, _, _, a, b in plan.steps:
        assert np.linalg.norm(b - a) <= cfg.max_step + 1e-9
    for t in np.arange(0, plan.duration, 0.05):
        ft = feet_targets(plan, t, cfg)
        assert ft["left"][1] - ft["right"][1] > 0.15


def test_place_targets_and_pelvis_clearance():
    cfg = ExpertConfig()
    for placement in ("front", "centre"):
        plan = plan_task(SC, TaskSpec("left", placement=placement), cfg)
        edge = SC.source_x - 0.25
        nearest = max(k[1][0] for k in plan.pelvis_knots)
        assert nearest <= edge - cfg.table_clearance + 1e-9
        assert edge < plan.place_target[0] < SC.source_x + 0.25


def test_weight_shift_is_held_through_the_swing():
    cfg = ExpertConfig(sway=0.05)
    plan = plan_task(SC, TaskSpec("left"), cfg)
    t0, t1, foot, _, _ = plan.steps[0]
    mid = pelvis_target(plan, 0.5 * (t0 + t1), cfg)
    base = pelvis_target(plan, 0.5 * (t0 + t1), ExpertConfig(sway=0.0))
    stance = -1.0 if foot == "left" else 1.0
    assert (mid - base)[1] == pytest.approx(stance * 0.05)


def test_expert_completes_a_dev_scenario_with_contact_grasp():
    r = run_episode(SC, spec_for(SC.seed), assist_cap=0.25)
    assert r.success, r.failure
    assert r.grasp == "contact"
    assert r.place_error_m < 0.08 and r.box_tilt_deg < 15
    assert list(r.events) == ["grasp", "lift", "transport", "place", "release", "stop"]
    assert 0 < r.assist_mean_frac <= 0.25 + 1e-9


def test_without_assist_the_scripted_gait_falls():
    r = run_episode(SC, TaskSpec(), assist_cap=0.0)
    assert not r.success and r.failure == "fall"
    assert r.assist_mean_frac == 0.0


def test_locomotion_gate_episodes():
    stand = run_locomotion(sample_scenario(7_400_000), "stand", duration=3.0)
    assert stand["passed"] and stand["assist_mean_frac"] == 0.0
    walk = run_locomotion(sample_scenario(7_400_000), "walk", duration=3.0, assist_cap=0.0)
    assert not walk["passed"] and walk["fell_at_s"] is not None
    assert plan_locomotion("walk").steps and commanded_speed(ExpertConfig()) == pytest.approx(0.2)


def test_sensing_off_is_exact():
    s = Sensing.off()
    assert s.imu_tilt_std == s.base_pos_std == s.force_std == 0.0


def test_demo_round_trip_and_tamper_check(tmp_path):
    rec = Recorder()
    r = run_episode(SC, spec_for(SC.seed), assist_cap=0.25, record=rec, sensing=Sensing.off())
    path = save_demo(tmp_path / "d.h5", rec, SC, spec_for(SC.seed), r)
    meta, arrays = load_demo(path)
    assert meta["success"] and arrays["ctrl"].shape[1] == 43
    m = manifest([path])
    assert m["valid_label_episodes"] == 1 and m["valid_label_steps"] == arrays["time"].shape[0]
    import h5py

    with h5py.File(path, "a") as f:
        f["ctrl"][0, 0] += 1.0
    with pytest.raises(ValueError, match="hash"):
        load_demo(path)


def test_cap_rule_takes_the_smallest_cap_reaching_ninety_percent():
    rows = [
        {"assist_cap": c, "success": s}
        for c, s in [(1.0, 1), (1.0, 1), (0.25, 1), (0.25, 1), (0.1, 1), (0.1, 0)]
    ]
    assert choose_cap(rows) == 0.25
    with pytest.raises(RuntimeError):
        choose_cap([{"assist_cap": 1.0, "success": 0}])


def test_bench_sweep_and_writer_without_simulating(tmp_path, monkeypatch):
    from robot_learning.motion import carry_bench as cb

    seen = []
    monkeypatch.setattr(
        cb,
        "_pool",
        lambda jobs, fn=None, procs=None: (
            seen.extend(jobs) or [{"assist_cap": j[2], "success": True, "seed": j[1]} for j in jobs]
        ),
    )
    monkeypatch.setattr(cb, "OUT", tmp_path)
    rows = cb.run_sweep("dev", 2, caps=(1.0, 0.25))
    assert len(seen) == 4 and {j[0] for j in seen} == {"dev"}
    path = cb._write("dev_sweep", rows)
    assert path.read_text().count("\n") == 4
    assert cb._chosen_cap() == 0.25
    assert spec_for(7_000_003) == TaskSpec("right", "centre")
    assert spec_for(7_000_001) == TaskSpec("right", "front")
    assert spec_for(7_000_002) == TaskSpec("left", "centre")
    assert set(cb.VARIANTS) >= {"expert", "weld_debug", "no_target_ramp"}

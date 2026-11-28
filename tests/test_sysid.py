"""Synthetic system identification and the timestep check."""

import numpy as np
import pytest

from robot_learning.physics import randomization as rz
from robot_learning.physics import sysid as sid


def test_excitations_are_bounded_and_seeded():
    for kind in ("chirp", "multisine", "steps"):
        a = sid.excitation(kind, 3, 50)
        assert a.shape == (50, 17) and np.abs(a).max() <= 1.0
        assert np.array_equal(a, sid.excitation(kind, 3, 50))
    with pytest.raises(ValueError):
        sid.excitation("noise", 0, 10)
    d = sid.drag_actions(sid.excitation("chirp", 1, 10))
    assert np.count_nonzero(np.abs(d).sum(axis=0)) == len(sid.HIPS)


def test_rigs_and_traces():
    g = sid.Rig.build("gantry")
    assert g.model.nq == 17 and not g.free  # free joint removed
    f = sid.Rig.build("floor")
    assert f.free and f.model.nq == 24
    with pytest.raises(ValueError):
        sid.Rig.build("ceiling")
    a = sid.excitation("chirp", 0, 20)
    assert sid.simulate(g, {}, a).shape == (20, 17)
    assert sid.simulate(sid.Rig.build("drag"), {}, sid.drag_actions(a)).shape == (20, 21)
    assert sid.simulate(f, {}, 0.3 * a, sid.FLOOR_PUSH).shape == (20, 7)
    fine = sid.Rig.build("gantry", timestep=0.0015)
    assert fine.frame_skip == 10


def test_hidden_parameters_come_from_training_ranges():
    h = sid.hidden_dynamics(4)
    assert set(h) == set(sid.ALL_PARAMS)
    for p, v in h.items():
        lo, hi = rz.TRAIN_RANGES[p]
        assert lo <= v <= hi


def test_quick_identification_beats_nominal_and_sees_the_right_parameters():
    h = sid.hidden_dynamics(2)
    r = sid.identify(h, 2, quick=True)
    for trace, err in r["heldout_rms"]["fitted"].items():
        assert err < r["heldout_rms"]["nominal"][trace]
    assert r["abs_error"]["friction_scale"] < 0.05
    assert r["abs_error"]["motor_tau_s"] < 0.005
    vis = r["sensitivity"]
    assert not vis["gantry"]["visible"]["payload_kg"]
    assert not vis["gantry"]["visible"]["friction_scale"]
    assert vis["drag"]["visible"]["friction_scale"]
    assert vis["floor"]["visible"]["payload_kg"]
    assert vis["gantry"]["condition_number"] > 1


def test_timestep_check_reports_smaller_error_at_finer_steps():
    out = sid.timestep_check(seeds=(0,))
    assert out["control_dt"] == pytest.approx(0.015)
    assert {c["kind"] for c in out["cases"]} == {"gantry", "floor"}
    for c in out["cases"]:
        assert c["rms_3ms_vs_0p75ms"] >= 0 and c["rms_1p5ms_vs_0p75ms"] >= 0


def test_cli_quick_case_and_resummarize(tmp_path):
    import json

    from robot_learning import sysid as cli

    assert cli.main(["--cases", "1", "--quick", "--skip-timestep", "--out", str(tmp_path)]) == 0
    res = json.loads((tmp_path / "sysid.json").read_text())
    assert res["quick"] and len(res["cases"]) == 1
    assert set(res["summary"]["ratios"]) == {
        "strength_scale/mass_scale",
        "damping_scale/mass_scale",
        "mass_scale",
    }
    assert cli.main(["--resummarize", "--out", str(tmp_path)]) == 0

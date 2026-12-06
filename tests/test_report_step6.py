"""Step six end to end on scripted clips: the prepare commands, the overlay and the report."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from robot_learning import report_step6
from robot_learning.motion import cmu, synthetic
from robot_learning.motion import prepare as P
from robot_learning.motion.resample import resample
from robot_learning.motion.schema import save

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fake_cmu(tmp_path, monkeypatch):
    """Scripted clips standing in for the fetched CMU files (two performers per split)."""
    monkeypatch.chdir(tmp_path)
    perf = {
        "91": synthetic.PERFORMERS[0],
        "92": synthetic.PERFORMERS[1],
        "93": synthetic.PERFORMERS[2],
        "94": synthetic.PERFORMERS[3],
    }
    split = {"91": "dev", "92": "dev", "93": "test", "94": "test"}
    clips = {f"{s}_0{i}": m for s in perf for i, m in enumerate(("reach", "squat_pick"), 1)}
    monkeypatch.setattr(cmu, "SPLIT", split)
    monkeypatch.setattr(cmu, "CLIPS", clips)

    def load_clip(clip, dest=None):
        ep = synthetic.make_episode(clips[clip], perf[clip[:2]], duration_s=3.0, fps=60.0)
        return ep.copy(
            episode_id=f"cmu-{clip}",
            subject_id=f"cmu{clip[:2]}",
            session_id=f"cmu{clip[:2]}",
            split=split[clip[:2]],
        )

    monkeypatch.setattr(cmu, "load_clip", load_clip)
    monkeypatch.setattr(
        cmu, "load_split", lambda s, dest=None: [load_clip(c) for c in clips if split[c[:2]] == s]
    )
    monkeypatch.setattr(cmu, "verify", lambda dest=None: {})
    return clips


def test_prepare_pipeline_on_scripted_clips(fake_cmu, tmp_path):
    out = tmp_path / "reports" / "step6"
    assert P.main(["ingest", "--out", str(out)]) == 0
    ing = json.loads((out / "ingest.json").read_text())
    assert ing["accepted"] == len(fake_cmu)
    assert len(list(P.EPISODES.glob("*.h5"))) == len(fake_cmu)
    assert P.main(["clean-bench", "--split", "test", "--n", "10", "--out", str(out)]) == 0
    cb = json.loads((out / "clean_bench_test.json").read_text())
    assert set(cb["arms"]) == set(P.ARMS) and cb["variants"] == 10
    assert (out / "bench_test" / "rejected_frames.csv").exists()
    assert P.main(["retarget", "--split", "test", "--out", str(out)]) == 0
    rt = json.loads((out / "retarget_test.json").read_text())
    assert rt["summary"]["ik"]["clips"] == 4
    assert rt["summary"]["ik"]["wrist_median_m"] < 0.05
    assert P.main(["augment", "--out", str(out)]) == 0
    assert json.loads((out / "augment.json").read_text())["planted_leak"] == "caught"
    gif, png = tmp_path / "o.gif", tmp_path / "o.png"
    assert P.main(["overlay", "--clip", "93_01", "--gif", str(gif), "--png", str(png)]) == 0
    assert gif.stat().st_size > 10_000 and png.stat().st_size > 10_000


def test_choose_rule_orders_by_written_priorities():
    base = {
        "retargetable": 8,
        "rejected_frame_fraction": 0.02,
        "foot_drift_median_m": 0.01,
        "feasible_fraction": 0.8,
    }
    s = {
        "a": base,
        "b": base | {"retargetable": 9},
        "c": base | {"rejected_frame_fraction": 0.01},
        "human_source": {"foot_drift_median_m": 0.03},
    }
    assert P.choose(s) == "b"
    del s["b"]
    assert P.choose(s) == "c"


def test_resample_preserves_metadata():
    ep = synthetic.make_episode("turn", synthetic.PERFORMERS[2], duration_s=2.0, fps=120.0)
    out = resample(ep, 30.0)
    assert out.frame_rate_hz == 30.0 and out.n_frames == 61
    assert out.cleaning_log[-1]["op"] == "resample"
    assert np.allclose(out.time[1] - out.time[0], 1 / 30)


def test_report_step6_on_the_committed_reports(tmp_path, monkeypatch):
    src = ROOT / "reports" / "step6"
    names = [
        "ingest.json", "resample.json", "clean_bench_dev.json", "clean_bench_test.json",
        "retarget_test.json", "retarget_test_first_run.json", "tune.json", "augment.json",
        "synthetic.json", "retarget_train.json", "retarget_dev.json",
    ]  # fmt: skip
    dst = tmp_path / "reports" / "step6"
    dst.mkdir(parents=True)
    for n in names:
        if (src / n).exists():
            shutil.copy(src / n, dst / n)
    (tmp_path / "metrics.json").write_text("{}")
    monkeypatch.chdir(tmp_path)
    assert report_step6.main([]) == 0
    block = json.loads((tmp_path / "metrics.json").read_text())["motionbridge_step6"]
    assert block["gates"]["wrist_error"]["status"] in ("met", "missed")
    for png in ("mb6_cleaning.png", "mb6_retarget.png", "mb6_resample.png"):
        assert (tmp_path / "assets" / png).stat().st_size > 10_000


def test_saved_episode_loads_for_retargeting(tmp_path):
    from robot_learning.motion.schema import load

    ep = resample(
        synthetic.make_episode("reach", synthetic.PERFORMERS[0], duration_s=1.0, fps=60.0), 30.0
    )
    p = save(ep, tmp_path / "e.h5")
    assert load(p).n_frames == ep.n_frames

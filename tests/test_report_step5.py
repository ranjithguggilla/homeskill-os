"""Step-five report, skeleton figure and the assistant CLI on small inputs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from robot_learning import report_step5
from robot_learning.assistant import corpus as Cp
from robot_learning.assistant import evaluate as E
from robot_learning.motion import skeleton
from robot_learning.motion.asset import main as asset_main

ROOT = Path(__file__).resolve().parents[1]


def test_skeleton_figure(tmp_path):
    out = skeleton.figure(tmp_path / "s.png")
    assert out.exists() and out.stat().st_size > 10_000


def test_asset_sheet_cli(tmp_path):
    assert asset_main(["sheet", "--out", str(tmp_path / "p"), "--json", str(tmp_path / "j")]) == 0
    sheet = json.loads((tmp_path / "j" / "g1_model_sheet.json").read_text())
    assert sheet["nu"] == 29 and (tmp_path / "p" / "G1_HANDS_MODEL.md").exists()


def test_assistant_cli_build_run_and_ask(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "PROGRESS.md").write_text(
        "# Progress\n\n## Hardware\n\nThe hardware backend refuses to start without a checklist.\n"
    )
    assert E.main(["build", "--out", "c.jsonl"]) == 0
    chunks = Cp.load_corpus(Path("c.jsonl"))
    assert chunks and chunks[0].kind == "notes"
    assert E.main(["ask", "does the hardware backend start?", "--corpus", "c.jsonl"]) == 0
    assert "PROGRESS.md#hardware" in capsys.readouterr().out
    assert E.main(["run", "--split", "dev", "--corpus", "c.jsonl", "--out", "r"]) == 0
    res = json.loads((tmp_path / "r" / "retrieval_dev.json").read_text())
    assert res["embedder"] == "HashEmbedder" and res["questions"] == 34


def test_report_step5_on_the_committed_reports(tmp_path, monkeypatch):
    src = ROOT / "reports" / "step5"
    needed = ["kinematics.json", "retrieval_dev.json", "retrieval_test.json"]
    needed += ["g1_model_sheet.json", "g1_hands_model_sheet.json"]
    dst = tmp_path / "reports" / "step5"
    dst.mkdir(parents=True)
    for name in needed:
        shutil.copy(src / name, dst / name)
    # a two-chunk corpus stands in for the gitignored one
    chunks = [
        Cp.Chunk("a.md#x", "notes", "a.md", "x", "x", "x\nsome words here", 1),
        Cp.Chunk("b.md#y", "asset", "b.md", "y", "y", "y\nmore words", 1),
    ]
    Cp.save_corpus(chunks, dst / "corpus.jsonl")
    (tmp_path / "metrics.json").write_text("{}")
    monkeypatch.chdir(tmp_path)
    assert report_step5.main([]) == 0
    m = json.loads((tmp_path / "metrics.json").read_text())
    block = m["motionbridge_step5"]
    assert block["validation_tier"] == "S0"
    assert block["unreachable"]["confusion"]["unreachable"]["converged"] == 0
    for png in ("mb5_ik_round_trips.png", "mb5_singular.png", "mb5_retrieval.png"):
        assert (tmp_path / "assets" / png).exists()
    assert json.loads((dst / "corpus_manifest.json").read_text())["by_source"] == {
        "a.md": 1,
        "b.md": 1,
    }

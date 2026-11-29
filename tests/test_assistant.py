"""Retrieval assistant: corpus chunking, tokenisers, retrievers, answers and the evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from robot_learning.assistant import corpus as Cp
from robot_learning.assistant import evaluate as E
from robot_learning.assistant.answer import extract, structured_lookup
from robot_learning.assistant.retrieval import (
    Assistant,
    BM25Retriever,
    HashEmbedder,
    build_retrievers,
    ident_tokens,
    plain_tokens,
    rrf,
)

SHEET_MD = """# g1 model sheet

## Timing and size

The physics timestep is 0.002 s with the mjINT_IMPLICITFAST integrator.

## Joints

### left_knee_joint

Joint left_knee_joint (hinge, joint index 4, qpos index 10) rotates body left_knee_link relative
to left_hip_yaw_link about axis [0.0, 1.0, 0.0]. Its range is -0.0873 to 2.8798 rad (-5.0 to
165.0 deg). It is driven by actuator left_knee_joint with kp 500 and a torque limit of 139.0 Nm.

### left_elbow_joint

Joint left_elbow_joint (hinge, joint index 19, qpos index 25) rotates body left_elbow_link. Its
range is -1.0472 to 2.0944 rad (-60.0 to 120.0 deg). It is driven by actuator left_elbow_joint
with kp 500 and a torque limit of 25.0 Nm.
"""

RST = """
.. _option:

option
~~~~~~

Options.

.. _option-timestep:

:at:`timestep`: :at-val:`real, "0.002"`
   Simulation time step in seconds. See :ref:`the guide <CGuide>`.

.. _body-joint-armature:

:at:`armature`: :at-val:`real, "0"`
   Additional inertia associated with movement of the joint that is not due to body mass, due
   to a rotor spinning faster than the joint.

.. mujoco-include:: mjModel
"""


def small_corpus(tmp_path: Path) -> list[Cp.Chunk]:
    (tmp_path / "sheet.md").write_text(SHEET_MD)
    (tmp_path / "x.rst").write_text(RST)
    (tmp_path / "notes.md").write_text(
        "# Notes\n\n## Hardware\n\nThe hardware backend refuses to start without enable=True.\n"
    )
    chunks = Cp.markdown_chunks(tmp_path / "sheet.md", "asset", "sheet.md")
    chunks += Cp.rst_chunks(tmp_path / "x.rst", "mujoco/doc/x.rst")
    chunks += Cp.markdown_chunks(tmp_path / "notes.md", "notes", "notes.md")
    return chunks


def test_markdown_and_rst_chunking_keep_anchors(tmp_path):
    chunks = small_corpus(tmp_path)
    cites = {c.cite() for c in chunks}
    assert "sheet.md#left-knee-joint" in cites
    assert "mujoco/doc/x.rst#option-timestep" in cites
    ts = next(c for c in chunks if c.anchor == "option-timestep")
    # docutils turned the custom roles into plain text and dropped the include directive
    assert "timestep" in ts.text and ":at:" not in ts.text
    assert "Simulation time step in seconds" in ts.text
    assert not any("mujoco-include" in c.text for c in chunks)


def test_long_sections_are_split_on_paragraphs():
    text = "\n\n".join(" ".join(["word"] * 100) for _ in range(5))
    pieces = Cp._split_words(text, 220)
    assert len(pieces) == 3 and all(len(p.split()) <= 220 for p in pieces)


def test_corpus_roundtrip(tmp_path):
    chunks = small_corpus(tmp_path)
    digest = Cp.save_corpus(chunks, tmp_path / "c.jsonl")
    assert len(digest) == 64
    again = Cp.load_corpus(tmp_path / "c.jsonl")
    assert [c.chunk_id for c in again] == [c.chunk_id for c in chunks]


def test_tokenisers():
    assert "left_knee_joint" in plain_tokens("left_knee_joint range")
    toks = ident_tokens("mj_jacSite for left_knee_joint")
    assert {"jac", "site", "left", "knee", "left_knee_joint"} <= set(toks)
    assert "what" not in ident_tokens("what is it")


def test_rrf_prefers_items_ranked_high_by_both():
    a = np.array([3.0, 2.0, 1.0])
    b = np.array([1.0, 3.0, 2.0])
    fused = rrf([a, b])
    assert int(np.argmax(fused)) == 1


def test_keyword_baseline_misses_paraphrase_that_assistant_finds(tmp_path):
    chunks = small_corpus(tmp_path)
    q = "How far can the left knee bend?"
    bm25 = BM25Retriever(chunks)
    asst = Assistant(chunks, HashEmbedder())
    assert asst.search(q, 1)[0].chunk.anchor == "left-knee-joint"
    rewritten, entities = asst.rewrite(q)
    assert "left_knee_joint" in entities and "range" in rewritten
    # plain BM25 has no token for "knee" inside "left_knee_joint"
    assert bm25.search(q, 1)[0].score == 0.0


def test_answer_is_extractive_and_cited(tmp_path):
    chunks = small_corpus(tmp_path)
    asst = Assistant(chunks, HashEmbedder())
    q = "What is the range of left_knee_joint?"
    ans = extract(q, asst.search(q, 5), hint=asst.rewrite(q)[0])
    assert "-0.0873 to 2.8798" in ans.text
    assert ans.citations[0] == "sheet.md#left-knee-joint"
    assert "[1]" in ans.render()
    none = extract("zzz qqq", asst.search("zzz qqq", 5))
    assert none.citations == [] and "could not find" in none.text


def test_structured_lookup_baseline():
    sheet = {
        "timestep_s": 0.002,
        "integrator": "x",
        "joints": [
            {
                "name": "left_knee_joint",
                "body": "left_knee_link",
                "lower": -0.0873,
                "upper": 2.8798,
                "force_limit": 139.0,
                "axis": [0, 1, 0],
                "qpos_adr": 10,
                "parent_body": "p",
                "armature": 0.01,
                "frictionloss": 0.3,
            }
        ],
    }
    a = structured_lookup("What is the range of left_knee_joint?", {"g1": sheet})
    assert "-0.0873" in a.text and "2.8798" in a.text
    assert structured_lookup("How far can the left knee bend?", {"g1": sheet}).citations == []


def test_evaluate_scores_every_retriever(tmp_path):
    chunks = small_corpus(tmp_path)
    questions = [
        {
            "id": "a",
            "split": "test",
            "category": "asset",
            "phrasing": "paraphrase",
            "question": "How far can the left knee bend?",
            "gold": ["sheet.md#left-knee-joint"],
            "answer": ["2.8798"],
        },
        {
            "id": "b",
            "split": "test",
            "category": "docs",
            "phrasing": "literal",
            "question": "What is the timestep attribute?",
            "gold": ["mujoco/doc/x.rst#option-timestep"],
            "answer": ["time step"],
        },
    ]
    res = E.evaluate(chunks, questions, HashEmbedder(), "test")
    s = res["summary"]
    assert set(s) >= {"grep", "bm25", "assistant", "structured_lookup"}
    assert s["assistant"]["all"]["hit@1"] == 1.0
    assert 0 <= s["bm25"]["all"]["mrr@10"] <= 1
    assert "vs_bm25" in s["assistant"]
    assert len(build_retrievers(chunks, HashEmbedder())) == 6


def test_labelled_questions_are_well_formed():
    qs = json.loads(E.QUESTIONS.read_text())
    assert len(qs) == 102
    assert {q["split"] for q in qs} == {"dev", "test"}
    assert sum(q["split"] == "test" for q in qs) == 68
    for q in qs:
        assert q["gold"] and q["answer"] and q["category"] in {"asset", "docs", "notes"}
        assert all("#" in g for g in q["gold"])


def test_hash_embedder_is_deterministic_and_normalised():
    e = HashEmbedder()
    v1 = e.encode(["left knee range"])
    v2 = e.encode(["left knee range"])
    assert np.array_equal(v1, v2)
    assert abs(np.linalg.norm(v1[0]) - 1) < 1e-6

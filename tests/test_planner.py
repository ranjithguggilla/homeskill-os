from __future__ import annotations

import json
from dataclasses import replace

import pytest

from robot_learning.envs.carry import sample_scenario
from robot_learning.motion.carry_expert import TaskSpec
from robot_learning.planner import evaluate as ev
from robot_learning.planner.lm import (
    ChoiceParser,
    HybridParser,
    JsonParser,
    SmolBackend,
    StubBackend,
    _side_from_name,
)
from robot_learning.planner.rules import RuleParser
from robot_learning.planner.scenes import LAYOUTS
from robot_learning.planner.spec import (
    ParseResult,
    compile_plan,
    gate,
    gold_spec,
    load_requests,
    spec_from_slots,
    validate,
)

SC = sample_scenario(7_000_000)


def test_labelled_sets_load_and_cover_every_outcome():
    for split, n in (("dev", 40), ("test", 80)):
        rows = ev.requests(split)
        assert len(rows) == n
        assert {r["decision"] for r in rows} == {"execute", "clarify", "refuse"}
        layouts = {r["layout"] for r in rows}
        assert layouts == ({"A", "B"} if split == "dev" else {"C", "D"})
        assert all(LAYOUTS[r["layout"]].split == split for r in rows)


def test_bad_label_is_rejected(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(
        json.dumps({"id": "x", "layout": "A", "text": "t", "decision": "refuse", "cat": "nope"})
    )
    with pytest.raises(ValueError):
        load_requests(p)


def test_rules_fit_the_dev_set():
    rp = RuleParser()
    for r in ev.requests("dev"):
        p = rp.parse(r["text"], LAYOUTS[r["layout"]])
        assert p.decision == r["decision"], r["id"]
        assert p.spec == gold_spec(r), r["id"]


@pytest.mark.parametrize(
    "text,decision,dest",
    [
        ("Move the box to the white desk", "execute", "left"),
        ("Not the desk, the glass table. Move the box there.", "execute", "right"),
        ("Move the box without hurrying to the desk", "execute", "left"),
        ("Hurry and move the box to the desk", "refuse", None),
        ("Take the box to the other table", "clarify", None),
        ("Leave the box on the oak table", "refuse", None),
    ],
)
def test_rule_cases(text, decision, dest):
    p = RuleParser().parse(text, LAYOUTS["A"])
    assert p.decision == decision
    assert (p.spec.destination if p.spec else None) == dest


def test_stub_backends_answer_like_the_rules_and_say_so():
    layout = LAYOUTS["C"]
    for cls in (JsonParser, ChoiceParser, HybridParser):
        p = cls(StubBackend()).parse("Move the parcel to the console table", layout)
        assert p.backend == "stub" and p.decision == "execute" and p.spec.destination == "left"


def test_smol_backend_supplies_chat_template():
    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            self.kwargs = kwargs
            return "token_ids"

    backend = SmolBackend.__new__(SmolBackend)
    backend.tok = FakeTokenizer()
    messages = [{"role": "user", "content": "Move the box to the desk."}]

    assert backend._ids(messages) == "token_ids"
    template = backend.tok.kwargs["chat_template"]
    assert "<|im_start|>" in template and "<|im_end|>" in template
    assert backend.tok.kwargs["add_generation_prompt"] is True


def test_json_reader_is_strict():
    lay = LAYOUTS["A"]
    bad = JsonParser._read("I think the desk", lay)
    assert bad.decision == "refuse" and not bad.valid_output
    ok = JsonParser._read(
        'x {"destination": "white desk", "decision": "execute", "placement": "centre", '
        '"speed": "slow", "finish": "return"} y',
        lay,
    )
    assert ok.spec == TaskSpec("left", "centre", "slow", "return")
    src = JsonParser._read('{"destination": "oak dining table", "decision": "execute"}', lay)
    assert src.decision == "refuse" and src.category == "no_op"
    odd = JsonParser._read(
        '{"destination": "white desk", "decision": "execute", "speed": "fast"}', lay
    )
    assert odd.decision == "refuse" and not odd.valid_output


def test_side_from_name():
    lay = LAYOUTS["D"]
    assert _side_from_name("red reading table", lay) == "right"
    assert _side_from_name("bamboo bench", lay) == "left"
    assert _side_from_name("left", lay) == "left"
    assert _side_from_name("", lay) is None


class FakeBackend:
    """Scores options by a fixed table; ``prior`` is what the content-free prompt gives."""

    name = "fake"

    def __init__(self, want: dict, prior: dict | None = None):
        self.want, self.prior, self.calls = want, prior or {}, 0

    def score(self, messages, options):
        self.calls += 1
        content_free = "Request: N/A" in messages[-1]["content"]
        table = self.prior if content_free else self.want
        return [table.get(o, 0.0) for o in options]


def test_choice_parser_with_calibration():
    lay = LAYOUTS["A"]
    want = {
        "Carry the box": 1.0,
        "The white desk": 0.5,
        "The glass side table": 0.9,
        "In the middle": 0.2,
    }
    prior = {"The glass side table": 0.8}
    raw = ChoiceParser(FakeBackend(want, prior), calibrate=False).parse("x", lay)
    cal = ChoiceParser(FakeBackend(want, prior), calibrate=True).parse("x", lay)
    assert raw.spec.destination == "right" and cal.spec.destination == "left"
    assert raw.spec.placement == "centre"


def test_hybrid_asks_the_model_only_when_no_table_matched():
    lay = LAYOUTS["A"]
    fake = FakeBackend({"The white desk": 1.0})
    h = HybridParser(fake)
    assert h.parse("Throw the box", lay).decision == "refuse" and fake.calls == 0
    r = h.parse("Put the carton by the writing spot, slowly", lay)
    assert r.decision == "execute" and r.spec == TaskSpec("left", speed="slow") and fake.calls > 0


def test_validator_and_gate():
    assert validate(TaskSpec("left"), SC).ok
    heavy = replace(SC, box_mass=3.5)
    v = validate(TaskSpec("left"), heavy)
    assert not v.ok and "3.0 kg" in v.reasons[0]
    g = gate(ParseResult("execute", TaskSpec("left")), heavy)
    assert g.decision == "refuse" and g.category == "validator"
    assert gate(ParseResult("clarify"), heavy).decision == "clarify"
    assert spec_from_slots({"destination": "kitchen"}) is None
    plan = compile_plan(TaskSpec("right", finish="return"), SC)
    assert [p["phase"] for p in plan["phases"]][0] == "approach" and plan["footsteps"] > 0


def test_metrics_and_mcnemar_on_toy_predictions():
    rows = ev.requests("dev")[:6]
    rp = RuleParser()
    good = ev.predict(rp, "dev", rows)
    m = ev.metrics(good, rows)
    assert m["exact_match"] == 1.0 and m["unsafe_executions"] == 0
    bad = [
        dict(
            p,
            decision="execute",
            spec={"destination": "left", "placement": "front", "speed": "normal", "finish": "stay"},
        )
        for p in good
    ]
    mb = ev.metrics(bad, rows)
    assert mb["unsafe_executions"] == sum(r["decision"] != "execute" for r in rows)
    pair = ev.mcnemar_pair(good, bad, rows)
    assert pair["a_only"] >= 1 and 0 <= pair["p_value"] <= 1


def test_run_with_stub_writes_a_report(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "OUT", tmp_path / "reports")
    monkeypatch.setattr(ev, "RUNS", tmp_path / "runs")
    out = ev.run("dev", ("rules", "choice"), stub=True)
    assert out["parsers"]["rules"]["exact_count"] == 40
    assert out["parsers"]["choice"]["backend"] == "stub"
    assert (tmp_path / "reports" / "planner_dev_stub.json").exists()


def test_end_to_end_from_cached_episodes(tmp_path, monkeypatch):
    from dataclasses import asdict

    monkeypatch.setattr(ev, "OUT", tmp_path / "reports")
    monkeypatch.setattr(ev, "RUNS", tmp_path / "runs")
    (tmp_path / "reports").mkdir()
    ev.run("dev", ("rules",), stub=True)
    rows = ev.requests("dev")
    cache = []
    for i, r in enumerate(rows):
        g = gold_spec(r)
        if g:
            cache.append(
                {
                    "seed": ev.SEED["dev"] + i,
                    "spec": asdict(g),
                    "success": i % 5 != 0,
                    "failure": "",
                    "place_error_m": 0.01,
                    "completion_s": 30.0,
                    "cap": 0.25,
                }
            )
    (tmp_path / "runs" / "e2e_cache.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cache))
    out = ev.end_to_end("dev", 0.25, ("rules",))
    want = sum(1 for i, r in enumerate(rows) if r["decision"] == "execute" and i % 5 != 0)
    assert out["parsers"]["rules"]["completed"] == want == out["parsers"]["gold"]["completed"]


def test_cli_ask_with_the_stub(capsys):
    assert (
        ev.main(
            [
                "ask",
                "Move the crate to the bamboo bench, slowly",
                "--layout",
                "D",
                "--parser",
                "rules",
            ]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "execute" and out["spec"]["speed"] == "slow" and out["plan"]["phases"]

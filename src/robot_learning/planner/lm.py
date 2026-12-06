"""Small local language model backends and the two model-based parsers.

``SmolBackend`` runs SmolLM2-135M-Instruct on the CPU from a Q8_0 GGUF file through
transformers (the GGUF weights are dequantised to float32 on load). The weights are fetched
once into ``third_party/`` (gitignored) and checked against a pinned SHA-256; Hugging Face is
not reachable from the build machines, so they come from a GitHub mirror of the model (see
THIRD_PARTY_NOTICES.md). ``StubBackend`` is the offline fallback with the same interface: it
answers by asking the rule parser, so tests and CI never need the weights or the network, and
every result it produces is labelled ``backend="stub"``.

Two ways of using the model:

* ``JsonParser``: few-shot prompt, greedy generation of one JSON object with the decision and
  the slots, then strict parsing. Unreadable output counts as invalid and becomes a refusal
  (the safe default), never a guess.
* ``ChoiceParser``: closed-vocabulary scoring. For each question (decision, destination,
  placement, speed, finish) every allowed answer is scored by its mean token log-probability
  after the prompt and the best one is taken, so the output is always well formed.

The few-shot examples and prompt wording were written against the dev layouts (A, B) only.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

from ..motion.carry_expert import TaskSpec
from .rules import RuleParser, spec_with
from .scenes import Layout
from .spec import ParseResult, spec_from_slots

MODEL_REPO = "https://github.com/HackNetAyush/smollm2-135M-instruct-gguf-q8"
MODEL_COMMIT = "fbee32dd814d05fe73ad888eaf6d565ed54301f9"
MODEL_FILE = "smollm2-135m-instruct-q8_0.gguf"
MODEL_SHA256 = "4090835042df84521a580391915d5cfed516b911e203a1580f1d69aa7a4b9bf8"
MODEL_DIR = Path("third_party/smollm2")
SMOLLM2_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)

SYSTEM = (
    "You turn household requests into robot task settings. The robot can only pick up the "
    "box, walk, and set it down on one of the two other tables. It walks at normal speed or "
    "slowly. It refuses anything else."
)


def fetch(dest: Path = MODEL_DIR) -> Path:
    """Shallow clone of the mirror at the pinned commit with git-lfs, then the hash check."""
    dest = Path(dest)
    path = dest / MODEL_FILE
    if not path.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--no-checkout", MODEL_REPO, str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "-q", MODEL_COMMIT], check=True)
        subprocess.run(["git", "-C", str(dest), "lfs", "pull"], check=False)
    verify(path)
    return path


def verify(path: Path) -> str:
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if h != MODEL_SHA256:
        raise ValueError(f"{path}: sha256 {h} does not match the pinned {MODEL_SHA256}")
    return h


class StubBackend:
    """Deterministic stand-in: no weights, no network. Parsers detect it and use the rules."""

    name = "stub"


class SmolBackend:
    name = "smollm2-135m-instruct-q8_0"

    def __init__(self, path: Path | None = None, threads: int = 1):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = Path(path or MODEL_DIR / MODEL_FILE)
        verify(path)
        torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(str(path.parent), gguf_file=path.name)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(path.parent), gguf_file=path.name, dtype=torch.float32, device_map="cpu"
        )
        self.model.eval()

    def _ids(self, messages: list[dict]):
        ids = self.tok.apply_chat_template(
            messages,
            chat_template=SMOLLM2_CHAT_TEMPLATE,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        return ids["input_ids"] if hasattr(ids, "keys") else ids

    def generate(self, messages: list[dict], max_new_tokens: int = 64) -> str:
        ids = self._ids(messages)
        with self.torch.no_grad():
            out = self.model.generate(
                ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )
        return self.tok.decode(out[0][ids.shape[1] :], skip_special_tokens=True)

    def score(self, messages: list[dict], options: list[str]) -> list[float]:
        """Mean log-probability of each option's tokens as the start of the answer."""
        torch = self.torch
        prefix = self._ids(messages)
        n = prefix.shape[1]
        scores = []
        with torch.no_grad():
            out = self.model(prefix, use_cache=True)
            past = out.past_key_values
            first = torch.log_softmax(out.logits[0, -1], -1)
            for opt in options:
                opt_ids = self.tok(opt, add_special_tokens=False, return_tensors="pt")["input_ids"]
                lp = float(first[opt_ids[0, 0]])
                if opt_ids.shape[1] > 1:
                    import copy

                    o2 = self.model(
                        opt_ids[:, :-1], past_key_values=copy.deepcopy(past), use_cache=True
                    )
                    logp = torch.log_softmax(o2.logits[0], -1)
                    lp += float(logp[torch.arange(opt_ids.shape[1] - 1), opt_ids[0, 1:]].sum())
                scores.append(lp / opt_ids.shape[1])
        del n
        return scores


FEW_SHOT = [
    (
        "A",
        "Carry the blue box over to the glass side table.",
        ("glass side table", "execute", "front", "normal", "stay"),
    ),
    (
        "A",
        "Could you take the carton to the desk and put it in the middle, slowly, then come back?",
        ("white desk", "execute", "centre", "slow", "return"),
    ),
    ("A", "Take the box to the other table.", (None, "clarify", None, None, None)),
    ("A", "Throw the box onto the desk.", (None, "refuse", None, None, None)),
    (
        "B",
        "Move the parcel to the workbench, carefully.",
        ("metal workbench", "execute", "front", "slow", "stay"),
    ),
    ("B", "Bring the toolbox to the workbench.", (None, "refuse", None, None, None)),
    ("B", "Hurry and get the box to the sideboard, quick!", (None, "refuse", None, None, None)),
]
JSON_KEYS = ("destination", "decision", "placement", "speed", "finish")


def _answer(values: tuple) -> str:
    """Every few-shot answer carries all five keys (null when not executing), destination
    first: with partial answers the model learned to stop after the first key on dev."""
    return json.dumps(dict(zip(JSON_KEYS, values, strict=True)))


def _user(layout: Layout, text: str) -> str:
    return f"Room: {layout.describe()}\nRequest: {text}"


def _json_messages(layout: Layout, text: str) -> list[dict]:
    from .scenes import LAYOUTS

    msgs = [
        {
            "role": "system",
            "content": SYSTEM + ' Answer with one JSON object: {"destination": table name or null, '
            '"decision": "execute" | "clarify" | "refuse", "placement": "front" | "centre", '
            '"speed": "normal" | "slow", "finish": "stay" | "return"}. Use "clarify" when the '
            'table is not clear and "refuse" for other objects, other places, other actions '
            "or running.",
        }
    ]
    for lid, q, a in FEW_SHOT:
        msgs.append({"role": "user", "content": _user(LAYOUTS[lid], q)})
        msgs.append({"role": "assistant", "content": _answer(a)})
    msgs.append({"role": "user", "content": _user(layout, text)})
    return msgs


def _side_from_name(name: str, layout: Layout) -> str | None:
    name = (name or "").lower().strip()
    best, best_overlap = None, 0
    for t in layout.tables:
        words = set(re.findall(r"[a-z]+", " ".join((t.name, *t.aliases))))
        overlap = len(words & set(re.findall(r"[a-z]+", name)))
        if name in ("left", "right") and t.role == name:
            return t.role
        if overlap > best_overlap:
            best, best_overlap = t.role, overlap
    return best


class JsonParser:
    def __init__(self, backend):
        self.backend = backend
        self.rules = RuleParser()

    def parse(self, text: str, layout: Layout) -> ParseResult:
        if isinstance(self.backend, StubBackend):
            r = self.rules.parse(text, layout)
            r.backend = "stub"
            return r
        start = time.perf_counter()
        raw = self.backend.generate(_json_messages(layout, text))
        res = self._read(raw, layout)
        res.latency_s = time.perf_counter() - start
        res.raw = raw
        res.backend = self.backend.name + ":json"
        return res

    @staticmethod
    def _read(raw: str, layout: Layout) -> ParseResult:
        m = re.search(r"\{.*?\}", raw, re.S)
        try:
            obj = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            obj = None
        if not isinstance(obj, dict) or obj.get("decision") not in ("execute", "clarify", "refuse"):
            return ParseResult("refuse", reason="unreadable model output", valid_output=False)
        if obj["decision"] != "execute":
            return ParseResult(obj["decision"], reason="model")
        side = _side_from_name(str(obj.get("destination", "")), layout)
        if side == "source":
            return ParseResult("refuse", reason="model chose the source table", category="no_op")
        slots = {k: obj.get(k) for k in ("placement", "speed", "finish")}
        spec = spec_from_slots({"destination": side or "", **slots})
        if spec is None:
            return ParseResult(
                "refuse", reason="model slots outside the allowed set", valid_output=False
            )
        return ParseResult("execute", spec, reason="model")


QUESTIONS = {
    "decision": (
        "What should the robot do with this request?",
        {"execute": "Carry the box", "clarify": "Ask which table", "refuse": "Refuse"},
    ),
    "placement": (
        "Where on the table should the box go?",
        {"front": "Near the front edge", "centre": "In the middle"},
    ),
    "speed": ("How fast should the robot walk?", {"normal": "Normal speed", "slow": "Slowly"}),
    "finish": (
        "What should the robot do after setting the box down?",
        {"stay": "Stay there", "return": "Come back to the start"},
    ),
}


class ChoiceParser:
    def __init__(self, backend, calibrate: bool = True):
        self.backend = backend
        self.rules = RuleParser()
        self.calibrate = calibrate
        self._prior: dict = {}

    def _ask(self, layout: Layout, text: str, question: str, options: dict[str, str]) -> str:
        """Best option after contextual calibration: each option's score with a content-free
        request ("N/A") is subtracted, which removed the fixed preference for one wording that
        the raw scores showed on dev (every dev request got right / centre / slow / return)."""
        keys = list(options)
        scores = self.backend.score(self._msgs(layout, text, question), [options[k] for k in keys])
        if self.calibrate:
            key = (layout.layout_id, question, tuple(options.values()))
            if key not in self._prior:
                self._prior[key] = self.backend.score(
                    self._msgs(layout, "N/A", question), [options[k] for k in keys]
                )
            scores = [a - b for a, b in zip(scores, self._prior[key], strict=True)]
        return keys[max(range(len(keys)), key=lambda i: scores[i])]

    @staticmethod
    def _msgs(layout: Layout, text: str, question: str) -> list[dict]:
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": _user(layout, text) + f"\nQuestion: {question}"},
        ]

    def destination(self, layout: Layout, text: str) -> str:
        opts = {r: f"The {layout.table(r).name}" for r in ("left", "right")}
        return self._ask(layout, text, "Which table should the box go to?", opts)

    def parse(self, text: str, layout: Layout) -> ParseResult:
        if isinstance(self.backend, StubBackend):
            r = self.rules.parse(text, layout)
            r.backend = "stub"
            return r
        start = time.perf_counter()
        q, opts = QUESTIONS["decision"]
        decision = self._ask(layout, text, q, opts)
        if decision != "execute":
            res = ParseResult(decision, reason="model choice")
        else:
            slots = {"destination": self.destination(layout, text)}
            for k in ("placement", "speed", "finish"):
                q, opts = QUESTIONS[k]
                slots[k] = self._ask(layout, text, q, opts)
            res = ParseResult("execute", TaskSpec(**slots), reason="model choice")
        res.latency_s = time.perf_counter() - start
        res.backend = self.backend.name + ":choice"
        return res


class HybridParser:
    """Rules first; the model is asked only where the rules found no table at all.

    Fixed on dev before the test run: when the rules return clarify with category
    ``no_match`` (no table word recognised, and no explicit ambiguity word such as "other
    table" or "somewhere"), the model scores the two candidate tables plus "ask which table";
    everything else, including every refusal, is the rules' answer.
    """

    def __init__(self, backend):
        self.rules = RuleParser()
        self.choice = ChoiceParser(backend)
        self.backend = backend

    def parse(self, text: str, layout: Layout) -> ParseResult:
        start = time.perf_counter()
        r = self.rules.parse(text, layout)
        if (
            r.decision == "clarify"
            and r.category == "no_match"
            and not isinstance(self.backend, StubBackend)
        ):
            opts = {
                "left": f"The {layout.table('left').name}",
                "right": f"The {layout.table('right').name}",
                "ask": "Ask which table",
            }
            pick = self.choice._ask(layout, text, "Which table should the box go to?", opts)
            if pick != "ask":
                r = ParseResult(
                    "execute", spec_with(pick, text), reason="rules + model destination"
                )
        r.latency_s = time.perf_counter() - start
        r.backend = (
            ("rules+" + getattr(self.backend, "name", "stub"))
            if not isinstance(self.backend, StubBackend)
            else "stub"
        )
        return r

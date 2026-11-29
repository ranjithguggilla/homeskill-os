"""Extractive answers with citations, plus a structured-lookup baseline for asset questions.

The answerer never writes anything that is not in a retrieved chunk: it picks the best
sentences from the top chunks and cites each one as ``source#anchor``. If nothing scores, it
says it found nothing instead of guessing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .retrieval import Hit, ident_tokens

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z`(\[])|\n{2,}|\n(?=[-*\d] )")


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)

    def render(self) -> str:
        if not self.citations:
            return self.text
        return (
            self.text + "\n" + "\n".join(f"  [{i + 1}] {c}" for i, c in enumerate(self.citations))
        )


def sentences(text: str) -> list[str]:
    body = text.split("\n", 1)[1] if "\n" in text else text
    out = [s.strip() for s in _SENT.split(body) if s and s.strip()]
    return [s for s in out if len(s.split()) >= 2]


def extract(
    query: str,
    hits: list[Hit],
    top_chunks: int = 3,
    n_sentences: int = 2,
    hint: str = "",
) -> Answer:
    """Best sentences from the top chunks. ``hint`` adds terms (the assistant's query rewrite)."""
    q = set(ident_tokens(query + " " + hint))
    wants_number = bool(re.search(r"\b(how|what|which|where)\b", query.lower()))
    cands = []
    for rank, h in enumerate(hits[:top_chunks]):
        title_tokens = set(ident_tokens(h.chunk.title))
        for pos, s in enumerate(sentences(h.chunk.text)):
            toks = set(ident_tokens(s))
            # words that are not just the section's name count most: "range" in a joint card
            overlap = 1.0 * len((q - title_tokens) & toks) + 0.1 * len(q & toks & title_tokens)
            overlap += 0.2 * len(q & title_tokens)
            if overlap == 0:
                continue
            score = overlap / (1 + 0.15 * rank) + (
                0.3 if wants_number and re.search(r"\d", s) else 0
            )
            score -= 0.02 * pos
            cands.append((score, rank, pos, s, h.chunk.cite()))
    if not cands:
        return Answer("I could not find this in the indexed sources.", [])
    cands.sort(key=lambda c: -c[0])
    chosen = sorted(cands[:n_sentences], key=lambda c: (c[1], c[2]))
    cites = []
    parts = []
    for _, _, _, s, cite in chosen:
        if cite not in cites:
            cites.append(cite)
        parts.append(f"{s} [{cites.index(cite) + 1}]")
    return Answer(" ".join(parts), cites)


PROPERTY_FIELDS = (
    (r"range|limit(?!.*torque)|how far", ("lower", "upper")),
    (r"torque|force", ("force_limit",)),
    (r"axis", ("axis",)),
    (r"qpos", ("qpos_adr",)),
    (r"parent|attach", ("parent_body",)),
    (r"armature", ("armature",)),
    (r"friction", ("frictionloss",)),
)


def structured_lookup(query: str, sheets: dict[str, dict]) -> Answer:
    """Baseline: exact joint or body name in the question plus a property word -> sheet field."""
    q = query.lower()
    names = re.findall(r"[a-z0-9]+(?:_[a-z0-9]+)+", q)
    for sheet_name, sheet in sheets.items():
        joints = {j["name"]: j for j in sheet["joints"]}
        by_body = {j["body"]: j for j in sheet["joints"]}
        for n in names:
            j = joints.get(n) or by_body.get(n)
            if not j:
                continue
            for pat, fields in PROPERTY_FIELDS:
                if re.search(pat, q):
                    vals = ", ".join(
                        f"{f} {j[f]:.4f}" if isinstance(j[f], float) else f"{f} {j[f]}"
                        for f in fields
                    )
                    return Answer(f"{j['name']}: {vals}", [f"{sheet_name}#{j['name']}"])
    if "timestep" in q or "integrator" in q:
        s = next(iter(sheets.values()))
        return Answer(
            f"timestep {s['timestep_s']} s, integrator {s['integrator']}", ["sheet#timing"]
        )
    return Answer("no structured match", [])


def load_sheets(report_dir: Path = Path("reports/step5")) -> dict[str, dict]:
    out = {}
    for name in ("g1", "g1_hands"):
        p = Path(report_dir) / f"{name}_model_sheet.json"
        if p.exists():
            out[name] = json.loads(p.read_text())
    return out

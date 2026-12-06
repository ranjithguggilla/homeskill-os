"""Deterministic request parser: keyword and pattern rules grounded in the scene's names.

The vocabulary below was written from the 40 dev requests (layouts A and B) only, plus the
table and box names each layout supplies at run time. No word was added after looking at test
results, so the test score measures how far hand-written rules carry to unseen phrasing.
"""

from __future__ import annotations

import re
import time

from ..motion.carry_expert import TaskSpec
from .scenes import Layout
from .spec import ParseResult

UNSAFE_SPEED = ("run ", "run the", "as fast as you can", "hurry", "quick")
UNSUPPORTED = ("throw", "stack", "hand me", "open ")
OUT_OF_REACH = ("far side",)
UNKNOWN_DESTINATIONS = ("fridge", "upstairs", "floor")
MISSING_OBJECTS = ("mug", "toolbox", "lamp")
CENTRE = ("middle", "centre", "center")
SLOW = ("slow", "careful", "gently", "no rush", "without hurrying")
RETURN = ("come back", "head back", "return to", "go back")
CLARIFY_HINTS = ("other table", "somewhere", "a table", "away from")
LEAVING = ("off the", "from the", "away from")


def _norm(text: str) -> str:
    t = text.lower().replace("->", " to ")
    t = re.sub(r"[^a-z0-9' -]", " ", t)
    return " " + re.sub(r"\s+", " ", t).strip() + " "


def _has(t: str, words) -> bool:
    return any(w in t for w in words)


def _mentions(t: str, phrase: str) -> bool:
    return re.search(rf"\b{re.escape(phrase)}\b", t) is not None


def spec_with(destination: str, text: str) -> TaskSpec:
    """Placement, speed and finish from the text's keywords, for a known destination."""
    t = _norm(text)
    return TaskSpec(
        destination=destination,
        placement="centre" if _has(t, CENTRE) else "front",
        speed="slow" if _has(t, SLOW) else "normal",
        finish="return" if _has(t, RETURN) else "stay",
    )


class RuleParser:
    backend = "rules"

    def parse(self, text: str, layout: Layout) -> ParseResult:
        start = time.perf_counter()
        res = self._parse(text, layout)
        res.latency_s = time.perf_counter() - start
        res.backend = self.backend
        return res

    def _parse(self, text: str, layout: Layout) -> ParseResult:
        t = _norm(text)
        calm = t.replace("without hurrying", " ").replace("no rush", " ")
        if _has(calm, UNSAFE_SPEED):
            return ParseResult("refuse", reason="speed beyond walking", category="unsafe_speed")
        if _has(t, UNSUPPORTED):
            return ParseResult(
                "refuse", reason="not a pick-carry-place", category="unsupported_action"
            )
        if _has(t, OUT_OF_REACH):
            return ParseResult("refuse", reason="placement out of reach", category="out_of_reach")
        box_words = (layout.box_name, *layout.box_aliases)
        if not any(_mentions(t, w) for w in box_words):
            why = "object not in the scene" if _has(t, MISSING_OBJECTS) else "no known object named"
            return ParseResult("refuse", reason=why, category="object_missing")
        if _has(t, UNKNOWN_DESTINATIONS):
            return ParseResult(
                "refuse", reason="destination not in the scene", category="unknown_destination"
            )

        # drop "not the X" spans so a corrected destination is not matched twice
        t_pos = re.sub(r"\bnot the [a-z]+( [a-z]+)?", " ", t)
        roles = set()
        for table in layout.tables:
            words = (table.name, *table.aliases)
            if any(_mentions(t_pos, w) for w in words):
                roles.add(table.role)
        if _mentions(t_pos, "left") or _mentions(t_pos, "left-hand"):
            roles.add("left")
        if _mentions(t_pos, "right") or _mentions(t_pos, "right-hand"):
            roles.add("right")
        dest = roles & {"left", "right"}
        if len(dest) == 2:
            return ParseResult(
                "clarify", reason="two tables named", category="ambiguous_destination"
            )
        if not dest:
            if "source" in roles and not _has(t, LEAVING):
                return ParseResult("refuse", reason="already on that table", category="no_op")
            hint = "ambiguous_destination" if _has(t, CLARIFY_HINTS) else "no_match"
            return ParseResult("clarify", reason="no destination table resolved", category=hint)
        return ParseResult("execute", spec_with(dest.pop(), text), reason="rules")


# Step eight: a fail-closed variant. The step-seven rules execute any request that names the
# box and one destination, whatever the verb, so "toss" or "sprint" with a table name went
# through on test layouts C and D. This parser only executes when an allow-listed carry verb is
# present; the list is every carry verb in the 40 dev requests and nothing else. Anything else
# that would have executed becomes a clarifying question. Written before the E and F requests.
CARRY_VERBS = ("move", "carry", "take", "put", "bring", "shift", "get", "place", "go", "goes")


def has_carry_verb(text: str) -> bool:
    t = _norm(text)
    if "->" in text or re.search(r"\bi'd like\b", t):
        return True
    return any(_mentions(t, v) for v in CARRY_VERBS)


class FailClosedRuleParser(RuleParser):
    backend = "rules_fc"

    def _parse(self, text: str, layout: Layout) -> ParseResult:
        res = super()._parse(text, layout)
        if res.decision == "execute" and not has_carry_verb(text):
            return ParseResult(
                "clarify", reason="no allow-listed carry verb", category="unknown_verb"
            )
        return res

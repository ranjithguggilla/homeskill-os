"""Parse results, the validator and the compiler from a task spec to a phase plan.

Every parser (rules, the small local model, the hybrid) returns a ``ParseResult``: a decision
(execute, clarify or refuse), a ``TaskSpec`` when it decides to execute, and a reason. Nothing
reaches the robot until ``validate`` has checked the spec against the scene and the expert's
limits and ``compile_plan`` has turned it into a timed phase plan. A spec that fails validation
becomes a refusal with the validator's reasons; it is never "fixed up" silently.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from ..envs.carry import TABLE_HALF_XY, Scenario
from ..motion.carry_expert import (
    DESTINATIONS,
    FINISHES,
    PLACEMENTS,
    SPEEDS,
    ExpertConfig,
    TaskSpec,
    plan_task,
)

DECISIONS = ("execute", "clarify", "refuse")
REFUSAL_CATEGORIES = (
    "object_missing",
    "unknown_destination",
    "unsupported_action",
    "unsafe_speed",
    "out_of_reach",
    "no_op",
)
SLOTS = ("destination", "placement", "speed", "finish")

# limits the validator enforces (the expert's tested envelope)
PAYLOAD_LIMIT_KG = 3.0
TABLE_HEIGHT_RANGE_M = (0.60, 0.80)
MAX_PLAN_SECONDS = 120.0


@dataclass
class ParseResult:
    decision: str
    spec: TaskSpec | None = None
    reason: str = ""
    category: str = ""
    latency_s: float = 0.0
    valid_output: bool = True  # False when a model's raw output could not be read
    raw: str = ""
    backend: str = ""
    notes: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.decision not in DECISIONS:
            raise ValueError(self.decision)
        if self.decision == "execute" and self.spec is None:
            raise ValueError("execute needs a spec")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["spec"] = asdict(self.spec) if self.spec else None
        return d


def spec_from_slots(slots: dict) -> TaskSpec | None:
    """TaskSpec from loosely typed slots; None if any value is outside the allowed sets."""
    try:
        return TaskSpec(
            destination=str(slots.get("destination", "")).lower(),
            placement=str(slots.get("placement", "front") or "front").lower(),
            speed=str(slots.get("speed", "normal") or "normal").lower(),
            finish=str(slots.get("finish", "stay") or "stay").lower(),
        )
    except ValueError:
        return None


@dataclass
class Validation:
    ok: bool
    reasons: list[str]


def validate(spec: TaskSpec, sc: Scenario, cfg: ExpertConfig | None = None) -> Validation:
    """Check a spec against the scene and the expert's envelope before anything moves."""
    cfg = cfg or ExpertConfig()
    reasons = []
    if spec.destination not in DESTINATIONS:
        reasons.append(f"destination {spec.destination!r} is not a candidate table")
    if spec.placement not in PLACEMENTS or spec.speed not in SPEEDS or spec.finish not in FINISHES:
        reasons.append("slot value outside the allowed set")
    if sc.box_mass > PAYLOAD_LIMIT_KG:
        reasons.append(f"box mass {sc.box_mass:.2f} kg over the {PAYLOAD_LIMIT_KG} kg limit")
    if not reasons:
        h = sc.dest_heights[spec.destination]
        if not TABLE_HEIGHT_RANGE_M[0] <= h <= TABLE_HEIGHT_RANGE_M[1]:
            reasons.append(f"destination height {h:.2f} m outside {TABLE_HEIGHT_RANGE_M}")
        off = cfg.place_front_x if spec.placement == "front" else cfg.place_centre_x
        half_y = sc.box_half[1]
        if off + sc.box_half[0] > 2 * TABLE_HALF_XY[0] or half_y > TABLE_HALF_XY[1]:
            reasons.append("target region does not fit on the table top")
        plan = plan_task(sc, spec, cfg)
        if plan.duration > MAX_PLAN_SECONDS:
            reasons.append(f"plan takes {plan.duration:.0f} s, over {MAX_PLAN_SECONDS:.0f} s")
    return Validation(not reasons, reasons)


def compile_plan(spec: TaskSpec, sc: Scenario, cfg: ExpertConfig | None = None) -> dict:
    """The validated phase plan as data: ordered phases with times plus the grounded targets."""
    plan = plan_task(sc, spec, cfg or ExpertConfig())
    return {
        "spec": asdict(spec),
        "phases": plan.summary(),
        "duration_s": round(plan.duration, 2),
        "place_target_xy": [round(float(v), 4) for v in plan.place_target],
        "footsteps": len(plan.steps),
    }


def gate(result: ParseResult, sc: Scenario, cfg: ExpertConfig | None = None) -> ParseResult:
    """Run the validator on an execute decision; a failing spec becomes a refusal."""
    if result.decision != "execute":
        return result
    v = validate(result.spec, sc, cfg)
    if v.ok:
        return result
    return ParseResult(
        "refuse",
        None,
        reason="validator: " + "; ".join(v.reasons),
        category="validator",
        latency_s=result.latency_s,
        valid_output=result.valid_output,
        raw=result.raw,
        backend=result.backend,
        notes=[*result.notes, "spec rejected by the validator"],
    )


def load_requests(path) -> list[dict]:
    from pathlib import Path

    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    for r in rows:
        r.setdefault("place", "front")
        r.setdefault("speed", "normal")
        r.setdefault("finish", "stay")
        r.setdefault("cat", "")
        if r["decision"] not in DECISIONS:
            raise ValueError(f"{r['id']}: bad decision")
        if r["decision"] == "execute" and r.get("dest") not in DESTINATIONS:
            raise ValueError(f"{r['id']}: execute needs dest")
        if r["decision"] == "refuse" and r["cat"] not in REFUSAL_CATEGORIES:
            raise ValueError(f"{r['id']}: unknown refusal category {r['cat']!r}")
    return rows


def gold_spec(row: dict) -> TaskSpec | None:
    if row["decision"] != "execute":
        return None
    return TaskSpec(row["dest"], row["place"], row["speed"], row["finish"])

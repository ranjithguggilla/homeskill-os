"""Motion-cleaning workbench as an MCP server: load, validate, fix, undo and decide through tools.

    python -m robot_learning.agents.motion_server          # stdio server for any MCP client

The agent team (``agents.motion_team``) works only through these tools, in-process via
``fastmcp.Client``. Clips live in the server's workspace with an undo stack, so every agent
action is reversible and logged; the server, not the agents, owns the data.

Guardrails: operations are a closed list (``OPERATIONS``) with typed parameters; units must be
known units; gap filling is capped at 0.5 s; a clip can be finalised once; performer memory is
written only for accepted clips and only with measured values.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from fastmcp import FastMCP

from robot_learning.motion import clean as C
from robot_learning.motion.human import bone_lengths, keypoint_index, standing_height
from robot_learning.motion.schema import Episode
from robot_learning.motion.validate import UNIT_TO_M, implied_height_m, validate

MAX_GAP_S = 0.5
BONE_TOL = 0.01  # median relative bone difference; CMU train performers differ by 2.6 % or more


def _bone_diff(ep: Episode, ref: dict[str, float]) -> float:
    diffs = []
    for n, b in zip(ep.joint_names, bone_lengths(ep), strict=True):
        r = ref.get(n)
        if r is not None and r > 0.01:
            diffs.append(abs(float(b) - r) / r)
    return float(np.median(diffs)) if diffs else float("inf")


class WorkbenchError(ValueError):
    pass


class Workbench:
    """Server-side state: clips with undo stacks, final decisions and performer memory."""

    def __init__(self, memory_path: Path | None = None):
        self.clips: dict[str, list[Episode]] = {}
        self.decisions: dict[str, dict] = {}
        self.outputs: dict[str, Episode] = {}
        self.memory_path = memory_path
        self.memory: dict[str, dict] = {}
        if memory_path is not None and Path(memory_path).exists():
            self.memory = json.loads(Path(memory_path).read_text())

    def add(self, ep: Episode) -> str:
        self.clips[ep.episode_id] = [ep]
        return ep.episode_id

    def current(self, clip_id: str) -> Episode:
        if clip_id not in self.clips:
            raise WorkbenchError(f"unknown clip {clip_id!r}")
        return self.clips[clip_id][-1]

    def save_memory(self) -> None:
        if self.memory_path is not None:
            Path(self.memory_path).parent.mkdir(parents=True, exist_ok=True)
            Path(self.memory_path).write_text(json.dumps(self.memory, indent=2, sort_keys=True))


def _summary(ep: Episode) -> dict:
    s = UNIT_TO_M.get(ep.coordinate_system["length_unit"])
    return {
        "frames": ep.n_frames,
        "duration_s": round(C.duration_s(ep), 4) if ep.n_frames > 1 else 0.0,
        "frame_rate_hz": ep.frame_rate_hz,
        "unit": ep.coordinate_system["length_unit"],
        "up": ep.coordinate_system["up"],
        "raw_height": round(standing_height(ep), 6),
        "height_m": None if s is None else round(implied_height_m(ep), 4),
        "subject_id": ep.subject_id,
        "keypoints_found": len(keypoint_index(ep)),
    }


def _limb_lengths(ep: Episode) -> dict[str, float]:
    """Arm and leg chain lengths in metres from rest offsets (episode must be in metres)."""
    idx = keypoint_index(ep)
    lengths = bone_lengths(ep)
    out = {}
    for side in ("left", "right"):
        for limb, (a, b) in {"arm": ("shoulder", "wrist"), "leg": ("hip", "ankle")}.items():
            k, stop = idx.get(f"{side}_{b}"), idx.get(f"{side}_{a}")
            total = 0.0
            while k is not None and stop is not None and k != stop and k > 0:
                total += float(lengths[k])
                k = ep.parents[k]
            out[f"{side}_{limb}"] = round(total, 4)
    return out


def build_server(bench: Workbench) -> FastMCP:
    mcp = FastMCP("motion-cleaning-workbench")

    @mcp.tool
    def list_clips() -> list[str]:
        """Clips loaded in the workbench that have no final decision yet."""
        return [c for c in bench.clips if c not in bench.decisions]

    @mcp.tool
    def describe(clip_id: str) -> dict:
        """Frame count, duration, declared rate and unit, implied height and keypoints found."""
        return _summary(bench.current(clip_id))

    @mcp.tool
    def run_checks(clip_id: str, only: list[str] | None = None) -> dict:
        """Run the validator (optionally only some checks) and return its findings."""
        rep = validate(bench.current(clip_id), only=only)
        d = rep.to_dict()
        for f in d["findings"]:
            f["frames_total"] = len(
                next(x for x in rep.findings if x.message == f["message"]).frames
            )
        return d

    @mcp.tool
    def apply(clip_id: str, operation: str, params: dict[str, Any] | None = None) -> dict:
        """Apply one cleaning operation; returns the new summary. Undo with ``undo``."""
        if clip_id in bench.decisions:
            raise WorkbenchError(f"{clip_id} is already finalised")
        if operation not in OPERATIONS:
            raise WorkbenchError(f"unknown operation {operation!r}; known: {sorted(OPERATIONS)}")
        ep = bench.current(clip_id)
        new = OPERATIONS[operation](ep, **(params or {}))
        bench.clips[clip_id].append(new)
        return _summary(new) | {"depth": len(bench.clips[clip_id]) - 1}

    @mcp.tool
    def undo(clip_id: str) -> dict:
        """Revert the last operation on a clip."""
        stack = bench.clips[clip_id]
        if len(stack) < 2:
            raise WorkbenchError("nothing to undo")
        stack.pop()
        return _summary(stack[-1]) | {"depth": len(stack) - 1}

    @mcp.tool
    def limb_lengths(clip_id: str) -> dict:
        """Arm and leg chain lengths (m) of a clip already in metres."""
        ep = bench.current(clip_id)
        if ep.coordinate_system["length_unit"] != "m":
            raise WorkbenchError("convert to metres first")
        return _limb_lengths(ep)

    @mcp.tool
    def body_match(clip_id: str) -> dict:
        """Compare a metres clip's bones with every body remembered for its performer.

        Memory keeps one cluster per distinct body seen under a performer id (median relative
        bone difference above ``BONE_TOL`` starts a new cluster). Returns the closest cluster's
        difference and support, and the largest support of any cluster.
        """
        ep = bench.current(clip_id)
        bodies = bench.memory.get(ep.subject_id, {}).get("bodies", [])
        if not bodies or ep.coordinate_system["length_unit"] != "m":
            return {"median_rel_diff": None, "support": 0, "max_support": 0}
        diffs = [_bone_diff(ep, b["bones"]) for b in bodies]
        k = int(np.argmin(diffs))
        return {
            "median_rel_diff": round(diffs[k], 5),
            "support": len(bodies[k]["clips"]),
            "max_support": max(len(b["clips"]) for b in bodies),
        }

    @mcp.tool
    def audit(subject_id: str) -> list[str]:
        """Accepted clips whose body sits in a minority cluster for their performer."""
        bodies = bench.memory.get(subject_id, {}).get("bodies", [])
        if len(bodies) < 2:
            return []
        top = max(len(b["clips"]) for b in bodies)
        if sum(len(b["clips"]) == top for b in bodies) > 1:
            return []  # no majority yet: nothing can be retracted with confidence
        return [c for b in bodies if len(b["clips"]) < top for c in b["clips"]]

    @mcp.tool
    def retract(clip_id: str, reason: str) -> dict:
        """Turn an earlier accept into a reject (the clip leaves the outputs)."""
        if bench.decisions.get(clip_id, {}).get("decision") != "accept":
            raise WorkbenchError("only accepted clips can be retracted")
        bench.outputs.pop(clip_id, None)
        bench.decisions[clip_id] = {"decision": "reject", "reason": reason, "retracted": True}
        return bench.decisions[clip_id]

    @mcp.tool
    def recall(subject_id: str) -> dict:
        """Long-term memory for a performer: height, limb lengths, rates seen, accepted clips."""
        return bench.memory.get(subject_id, {})

    @mcp.tool
    def remember(clip_id: str) -> dict:
        """Store a finalised, accepted clip's measured body sizes under its performer."""
        if bench.decisions.get(clip_id, {}).get("decision") != "accept":
            raise WorkbenchError("only accepted clips are remembered")
        ep = bench.outputs[clip_id]
        m = bench.memory.setdefault(ep.subject_id, {"clips": 0, "rates": []})
        h = standing_height(ep)
        n = m["clips"]
        m["height_m"] = round((m.get("height_m", h) * n + h) / (n + 1), 5)
        m["limbs"] = _limb_lengths(ep)
        bones = {
            n: round(float(b), 5) for n, b in zip(ep.joint_names, bone_lengths(ep), strict=True)
        }
        bodies = m.setdefault("bodies", [])
        diffs = [_bone_diff(ep, b["bones"]) for b in bodies]
        if diffs and min(diffs) <= BONE_TOL:
            bodies[int(np.argmin(diffs))]["clips"].append(clip_id)
        else:
            bodies.append({"bones": bones, "clips": [clip_id]})
        if ep.frame_rate_hz not in m["rates"]:
            m["rates"].append(ep.frame_rate_hz)
        m["clips"] = n + 1
        bench.save_memory()
        return m

    @mcp.tool
    def finalize(clip_id: str, decision: str, reason: str) -> dict:
        """Record accept or reject. Accepting requires metres, Z up and a clean validator run."""
        if decision not in ("accept", "reject"):
            raise WorkbenchError("decision is accept or reject")
        if clip_id in bench.decisions:
            raise WorkbenchError(f"{clip_id} is already finalised")
        ep = bench.current(clip_id)
        if decision == "accept":
            if ep.coordinate_system["length_unit"] != "m" or ep.coordinate_system["up"] != "z":
                raise WorkbenchError("accepting needs metres and Z up")
            rep = validate(ep)
            if not rep.ok:
                raise WorkbenchError(f"validator still fails: {rep.checks_failed}")
            if C.duration_s(ep) < C.MIN_CLIP_S:
                raise WorkbenchError("under the minimum clip length")
            bench.outputs[clip_id] = ep
        bench.decisions[clip_id] = {
            "decision": decision,
            "reason": reason,
            "ops": len(ep.cleaning_log),
        }
        return bench.decisions[clip_id]

    return mcp


def _fill(ep: Episode, max_gap_s: float = 0.2) -> Episode:
    if not 0 < max_gap_s <= MAX_GAP_S:
        raise WorkbenchError(f"max_gap_s must be in (0, {MAX_GAP_S}]")
    return C.fill_gaps(ep, max_gap_s)


def _set_unit(ep: Episode, unit: str) -> Episode:
    if unit not in UNIT_TO_M:
        raise WorkbenchError(f"unknown unit {unit!r}")
    return C.set_unit(ep, unit)


OPERATIONS = {
    "sort_by_time": lambda ep: C.sort_by_time(ep),
    "drop_duplicate_times": lambda ep: C.drop_duplicate_times(ep),
    "fix_frame_rate": lambda ep: C.fix_frame_rate(ep),
    "normalise_quats": lambda ep: C.normalise_quats(ep),
    "set_unit": _set_unit,
    "to_metres": lambda ep: C.to_metres(ep),
    "remap_names": lambda ep, mapping: C.remap_names(ep, dict(mapping)),
    "fuzzy_names": lambda ep: C.remap_names(ep, C.fuzzy_name_mapping(ep)),
    "swap_left_right": lambda ep, limbs=None: C.swap_left_right(ep, limbs),
    "fill_gaps": _fill,
    "remove_spikes": lambda ep, frames: C.remove_spikes(ep, [int(f) for f in frames]),
    "keep_longest_segment": lambda ep, cut_after=None: C.keep_longest_segment(
        ep, [int(f) for f in cut_after or []]
    ),
}


def main() -> int:
    import asyncio

    bench = Workbench(Path("reports/step6/performer_memory.json"))
    server = build_server(bench)
    if sys.stdin.isatty():
        print("motion-cleaning workbench: run under an MCP client (stdio)", file=sys.stderr)
    asyncio.run(server.run_async())
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    raise SystemExit(main())

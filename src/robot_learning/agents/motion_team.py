"""An agent team that cleans motion clips through the MCP workbench, and the comparison arms.

The team (all deterministic, no language model):

    profiler     runs the validator and posts findings on the clip's blackboard
    planner      picks the next issue to work on from a dependency order
                 (timestamps -> quaternions -> joint mapping -> units -> missing -> motion;
                 the height behind the unit check needs the keypoints mapped first)
                 and re-plans from fresh findings after every accepted action
    specialists  one per issue class; each proposes candidate repairs, best first:
                 timing (sort, de-duplicate, rate from timestamps), units (relabel to a unit
                 that gives a plausible height, preferring the performer's remembered height),
                 mapping (fuzzy renames, then left/right swaps by limb, ordered by what fixed
                 this before), gaps (fill short runs, cut long ones), motion (remove spikes,
                 cut at jumps)
    verifier     re-runs the validator after each candidate and keeps it only if the targeted
                 check improved without breaking another; otherwise undoes it and tries the
                 next candidate
    reviewer     accepts when the validator is clean, the clip is long enough and the body
                 matches the performer's usual body (median bone length within 1 % of the
                 largest body cluster remembered under that performer, once a cluster has two
                 clips); else rejects with the reason; remembers accepted clips' bodies
    auditor      after the batch, retracts accepted clips whose body ended up in a minority
                 cluster for their performer: the first clip seen under a name can be the
                 mislabelled one, and only later clips reveal it

Memory: a per-clip blackboard (findings, attempts, outcomes) is short-term; performer sizes
and the fix-success counts persist in ``performer_memory.json`` across clips and runs.

Two scripted arms run on the same clips: ``scripted`` (``motion.clean.scripted_clean``: fixed
order, trusts metadata, rejects what it cannot fix) and ``scripted_plus`` (the same repair
repertoire as the team in a fixed order with fixed choices, no verification and no memory).
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastmcp import Client

from robot_learning.motion import clean as C
from robot_learning.motion.schema import Episode
from robot_learning.motion.validate import HEIGHT_RANGE_M, validate

from .motion_server import BONE_TOL, Workbench, build_server

ORDER = ["timestamps", "quat_norm", "joint_mapping", "units", "missing", "outliers", "continuity"]
HEIGHT_TOL = 0.04


@dataclass
class Board:
    clip_id: str
    findings: list[dict] = field(default_factory=list)
    attempts: list[dict] = field(default_factory=list)
    detected: set[str] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)


class Tools:
    """Thin MCP caller that counts calls and keeps a JSONL log."""

    def __init__(self, client: Client, log: list[dict]):
        self.client = client
        self.log = log
        self.calls = 0

    async def __call__(self, tool: str, **args: Any) -> Any:
        self.calls += 1
        res = await self.client.call_tool(tool, args, raise_on_error=False)
        rec = {
            "tool": tool,
            "args": {k: v for k, v in args.items() if k != "frames"},
            "ok": not res.is_error,
        }
        if res.is_error:
            rec["error"] = res.content[0].text if res.content else ""
        self.log.append(rec)
        if res.is_error:
            raise RuntimeError(rec["error"])
        return res.data if res.data is not None else res.structured_content


def _failing(report: dict) -> list[dict]:
    out = []
    for f in report["findings"]:
        if f["severity"] == "info":
            continue
        out.append(f)
    return out


def _checks(report: dict) -> set[str]:
    return {f["check"] for f in _failing(report)}


class Team:
    def __init__(self, tools: Tools, memory_stats: dict, use_memory: bool = True):
        self.t = tools
        self.stats = memory_stats  # fix-success counts, persisted with performer memory
        self.use_memory = use_memory

    # ---- profiler / planner ------------------------------------------------------------
    async def profile(self, board: Board) -> dict:
        rep = await self.t("run_checks", clip_id=board.clip_id)
        board.findings = _failing(rep)
        board.detected |= _checks(rep)
        return rep

    def plan(self, board: Board) -> str | None:
        present = {f["check"] for f in board.findings}
        for c in ORDER:
            if c in present:
                return c
        return None

    # ---- verifier ------------------------------------------------------------------------
    async def try_candidates(
        self, board: Board, check: str, candidates: list[tuple[str, dict]]
    ) -> bool:
        before = await self.t("run_checks", clip_id=board.clip_id)
        n_before = sum(
            f.get("frames_total", 1) or 1 for f in _failing(before) if f["check"] == check
        )
        others_before = _checks(before) - {check}
        for op, params in candidates:
            try:
                await self.t("apply", clip_id=board.clip_id, operation=op, params=params)
            except RuntimeError as exc:
                board.attempts.append(
                    {
                        "check": check,
                        "op": op,
                        "params": params,
                        "kept": False,
                        "error": str(exc)[:120],
                    }
                )
                continue
            after = await self.t("run_checks", clip_id=board.clip_id)
            n_after = sum(
                f.get("frames_total", 1) or 1 for f in _failing(after) if f["check"] == check
            )
            new_breaks = (_checks(after) - {check}) - others_before
            # the motion checks only run once timestamps and units are sane, so a repair that
            # unlocks them has not broken them; they are judged on their own turn
            if check not in ("outliers", "continuity"):
                new_breaks -= {"outliers", "continuity"}
            improved = n_after < n_before or (check not in _checks(after))
            if improved and not new_breaks:
                board.attempts.append({"check": check, "op": op, "params": params, "kept": True})
                key = f"{check}:{op}:{json.dumps(params, sort_keys=True)}"
                self.stats[key] = self.stats.get(key, 0) + 1
                return True
            await self.t("undo", clip_id=board.clip_id)
            board.attempts.append({"check": check, "op": op, "params": params, "kept": False})
        return False

    def _rank(self, check: str, candidates: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
        def score(c):
            return -self.stats.get(f"{check}:{c[0]}:{json.dumps(c[1], sort_keys=True)}", 0)

        return sorted(candidates, key=score)

    # ---- specialists -----------------------------------------------------------------------
    async def timing(self, board: Board) -> bool:
        ok = False
        for op in ("sort_by_time", "drop_duplicate_times", "fix_frame_rate"):
            ok |= await self.try_candidates(board, "timestamps", [(op, {})])
        return ok

    async def quats(self, board: Board) -> bool:
        return await self.try_candidates(board, "quat_norm", [("normalise_quats", {})])

    async def units(self, board: Board, subject: str) -> bool:
        f = next(x for x in board.findings if x["check"] == "units")
        raw = f["value"] if f["extra"].get("raw_height") is None else f["extra"]["raw_height"]
        plausible = f["extra"].get("plausible_units", {})
        mem = await self.t("recall", subject_id=subject) if self.use_memory else {}
        if mem.get("height_m"):
            target = mem["height_m"]
            ranked = sorted(plausible, key=lambda u: abs(plausible[u] - target))
            ranked = [
                u for u in ranked if abs(plausible[u] - target) / target <= HEIGHT_TOL
            ] or ranked
            board.notes.append(f"units ranked against remembered height {target:.3f} m")
        else:
            mid = sum(HEIGHT_RANGE_M) / 2
            ranked = sorted(plausible, key=lambda u: abs(plausible[u] - mid))
        if raw is not None and not plausible:
            board.notes.append("no unit gives a plausible height")
        return await self.try_candidates(
            board, "units", [("set_unit", {"unit": u}) for u in ranked]
        )

    async def mapping(self, board: Board) -> bool:
        f = [x for x in board.findings if x["check"] == "joint_mapping"]
        ok = False
        if any("missing" in x["extra"] for x in f):
            ok |= await self.try_candidates(board, "joint_mapping", [("fuzzy_names", {})])
            rep = await self.profile(board)
            f = [x for x in _failing(rep) if x["check"] == "joint_mapping"]
        if any("swapped" in x["extra"] for x in f):
            swapped = next(x for x in f if "swapped" in x["extra"])["extra"]["swapped"]
            arms = any(p in ("shoulder", "elbow", "wrist", "hand") for p in swapped)
            legs = any(p in ("hip", "knee", "ankle", "toe") for p in swapped)
            guess = [x for x, on in (("arm", arms), ("leg", legs)) if on]
            cands = [("swap_left_right", {"limbs": guess})]
            for alt in (["arm"], ["leg"], ["arm", "leg"]):
                if alt != guess:
                    cands.append(("swap_left_right", {"limbs": alt}))
            ok |= await self.try_candidates(
                board, "joint_mapping", [cands[0], *self._rank("joint_mapping", cands[1:])]
            )
        return ok

    async def gaps(self, board: Board) -> bool:
        ok = await self.try_candidates(board, "missing", [("fill_gaps", {"max_gap_s": 0.2})])
        rep = await self.profile(board)
        if "missing" in _checks(rep):
            ok |= await self.try_candidates(board, "missing", [("keep_longest_segment", {})])
        return ok

    async def motion(self, board: Board, check: str) -> bool:
        f = next(x for x in board.findings if x["check"] == check)
        rep = await self.t("run_checks", clip_id=board.clip_id, only=["motion"])
        frames = next((x["frames"] for x in rep["findings"] if x["check"] == check), f["frames"])
        if check == "outliers":
            return await self.try_candidates(board, check, [("remove_spikes", {"frames": frames})])
        return await self.try_candidates(
            board, check, [("keep_longest_segment", {"cut_after": frames})]
        )

    # ---- reviewer ------------------------------------------------------------------------
    async def review(self, board: Board, subject: str) -> tuple[str, str]:
        rep = await self.profile(board)
        if not rep["ok"]:
            return "reject", f"unresolved: {rep['checks_failed']}"
        d = await self.t("describe", clip_id=board.clip_id)
        if d["unit"] != "m":
            return "reject", "not in metres"
        if d["duration_s"] < C.MIN_CLIP_S:
            return "reject", f"only {d['duration_s']:.2f} s usable"
        match = await self.t("body_match", clip_id=board.clip_id) if self.use_memory else {}
        if match.get("max_support", 0) >= 2:
            ok = match["median_rel_diff"] <= BONE_TOL and match["support"] == match["max_support"]
            if not ok:
                return "reject", (
                    f"bones differ from {subject}'s usual body by a median "
                    f"{100 * match['median_rel_diff']:.1f}% (provenance doubt)"
                )
        return "accept", "validator clean, performer consistent"

    async def clean(self, clip_id: str, subject: str) -> dict:
        board = Board(clip_id)
        await self.profile(board)
        failures: dict[str, int] = {}
        for _ in range(25):
            d = await self.t("describe", clip_id=clip_id)
            present = {f["check"] for f in board.findings}
            if d["unit"] != "m" and "units" not in present and "timestamps" not in present:
                # a plausible unit is settled: move to metres, Z up before the motion checks
                await self.t("apply", clip_id=clip_id, operation="to_metres")
                await self.profile(board)
                continue
            check = self.plan(board)
            if check is None:
                break
            if check == "timestamps":
                ok = await self.timing(board)
            elif check == "quat_norm":
                ok = await self.quats(board)
            elif check == "units":
                ok = await self.units(board, subject)
            elif check == "joint_mapping":
                ok = await self.mapping(board)
            elif check == "missing":
                ok = await self.gaps(board)
            else:
                ok = await self.motion(board, check)
            await self.profile(board)
            if not ok:
                failures[check] = failures.get(check, 0) + 1
                if failures[check] >= 2:
                    board.notes.append(f"gave up on {check}")
                    break
        decision, reason = await self.review(board, subject)
        await self.t("finalize", clip_id=clip_id, decision=decision, reason=reason)
        if decision == "accept" and self.use_memory:
            await self.t("remember", clip_id=clip_id)
        return {
            "decision": decision,
            "reason": reason,
            "detected": sorted(board.detected),
            "attempts": board.attempts,
        }


@dataclass
class ArmResult:
    clip_id: str
    decision: str
    reason: str
    episode: Episode | None
    tool_calls: int
    seconds: float
    detected: list[str]


def run_team(
    clips: list[Episode],
    memory_path: Path | None = None,
    log_path: Path | None = None,
    use_memory: bool = True,
) -> list[ArmResult]:
    bench = Workbench(memory_path if use_memory else None)
    stats = bench.memory.pop("_fix_stats", {})
    for ep in clips:
        bench.add(ep)
    server = build_server(bench)
    log: list[dict] = []
    results = []

    async def go():
        async with Client(server) as client:
            tools = Tools(client, log)
            team = Team(tools, stats if use_memory else {}, use_memory)
            for ep in clips:
                t0 = time.perf_counter()
                c0 = tools.calls
                try:
                    out = await team.clean(ep.episode_id, ep.subject_id)
                except RuntimeError as exc:
                    out = {
                        "decision": "reject",
                        "reason": f"tool error: {str(exc)[:100]}",
                        "detected": [],
                    }
                    if ep.episode_id not in bench.decisions:
                        bench.decisions[ep.episode_id] = {
                            "decision": "reject",
                            "reason": out["reason"],
                        }
                results.append(
                    ArmResult(
                        ep.episode_id,
                        out["decision"],
                        out["reason"],
                        bench.outputs.get(ep.episode_id),
                        tools.calls - c0,
                        time.perf_counter() - t0,
                        out.get("detected", []),
                    )
                )

        if use_memory:
            # auditor: retract accepts that the finished batch shows to be the odd body out
            async with Client(server) as client:
                tools = Tools(client, log)
                by_id = {r.clip_id: r for r in results}
                for subject in sorted({ep.subject_id for ep in clips}):
                    for cid in await tools("audit", subject_id=subject):
                        r = by_id.get(cid)
                        if r is not None and r.decision == "accept":
                            reason = f"retracted: body is in a minority cluster for {subject}"
                            await tools("retract", clip_id=cid, reason=reason)
                            r.decision, r.reason, r.episode = "reject", reason, None
                            r.tool_calls += 1

    asyncio.run(go())
    if use_memory:
        bench.memory["_fix_stats"] = stats
        bench.save_memory()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("".join(json.dumps(r) + "\n" for r in log))
    return results


def scripted_plus(ep: Episode) -> C.CleanResult:
    """Same repairs as the team in a fixed order with fixed choices; no verification, no memory.

    timestamps -> quaternions -> unit (if implausible: the plausible unit nearest 1.45 m) ->
    metres -> fuzzy names -> swap the limbs the check names -> fill 0.2 s gaps -> spikes ->
    cut at jumps and long gaps -> reject under 2 s or if the validator still fails.
    """
    t0 = time.perf_counter()
    calls = 0
    detected: set[str] = set()
    rep = validate(ep)
    calls += 1
    detected |= set(rep.checks_failed)
    ep = C.normalise_quats(C.fix_frame_rate(C.drop_duplicate_times(C.sort_by_time(ep))))
    calls += 4
    units = [f for f in validate(ep, only=["units"]).findings]
    calls += 1
    if units:
        plausible = units[0].extra.get("plausible_units", {})
        if not plausible:
            return C.CleanResult(
                None,
                "reject",
                "no plausible unit",
                calls,
                time.perf_counter() - t0,
                sorted(detected),
            )
        mid = sum(HEIGHT_RANGE_M) / 2
        ep = C.set_unit(ep, min(plausible, key=lambda u: abs(plausible[u] - mid)))
        calls += 1
    ep = C.to_metres(ep)
    ep = C.remap_names(ep, C.fuzzy_name_mapping(ep))
    calls += 2
    m = [f for f in validate(ep, only=["joint_mapping"]).findings if "swapped" in f.extra]
    calls += 1
    if m:
        sw = m[0].extra["swapped"]
        limbs = [
            x
            for x, parts in (
                ("arm", ("shoulder", "elbow", "wrist", "hand")),
                ("leg", ("hip", "knee", "ankle", "toe")),
            )
            if any(p in parts for p in sw)
        ]
        ep = C.swap_left_right(ep, limbs)
        calls += 1
    ep = C.fill_gaps(ep, 0.2)
    calls += 1
    rep = validate(ep, only=["motion"])
    calls += 1
    spikes = [f for f in rep.findings if f.check == "outliers"]
    if spikes:
        ep = C.remove_spikes(ep, spikes[0].frames)
        calls += 1
    jumps = [f for f in validate(ep, only=["motion"]).findings if f.check == "continuity"]
    ep = C.keep_longest_segment(ep, jumps[0].frames if jumps else None)
    calls += 2
    final = validate(ep)
    calls += 1
    if C.duration_s(ep) < C.MIN_CLIP_S:
        return C.CleanResult(
            None, "reject", "too short", calls, time.perf_counter() - t0, sorted(detected)
        )
    if not final.ok:
        return C.CleanResult(
            None,
            "reject",
            f"still failing {final.checks_failed}",
            calls,
            time.perf_counter() - t0,
            sorted(detected),
        )
    return C.CleanResult(ep, "accept", "passed", calls, time.perf_counter() - t0, sorted(detected))


def run_arm(arm: str, clips: list[Episode], **kw) -> list[ArmResult]:
    if arm == "team":
        return run_team(clips, **kw)
    if arm == "team_no_memory":
        return run_team(clips, use_memory=False, log_path=kw.get("log_path"))
    fn = C.scripted_clean if arm == "scripted" else scripted_plus
    out = []
    for ep in clips:
        try:
            r = fn(ep)
        except Exception as exc:  # a scripted pipeline that crashes has rejected the clip
            r = C.CleanResult(
                None, "reject", f"crashed: {type(exc).__name__}: {exc}"[:120], 0, 0.0, []
            )
        out.append(
            ArmResult(
                ep.episode_id, r.decision, r.reason, r.episode, r.tool_calls, r.seconds, r.detected
            )
        )
    return out

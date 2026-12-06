"""Cleaning operations and the scripted cleaning pipeline.

Every operation takes an episode and returns a new one with a ``cleaning_log`` entry, so a
cleaned clip says exactly what was done to it. The same operations are the tools the agent team
calls through MCP (``agents.motion_server``); the two cleaners differ only in which operations
they run, in what order, with which parameters, and in whether they check their own work.

Filtering is documented here because it changes data: gaps up to ``max_gap_s`` are filled
(positions linearly, rotations by slerp between the bracketing valid frames); spike frames are
replaced the same way; longer gaps and discontinuities are not filled but cut, keeping the
longest clean segment. No low-pass filter is applied to the clip itself. The only smoothing in
the pipeline is in retargeting, on the robot joint trajectory, and it is reported there.
"""

from __future__ import annotations

import difflib
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Slerp

from . import quat as Q
from .human import JOINT_ALIASES, KEYPOINTS, to_robot_frame
from .schema import Episode
from .validate import (
    HEIGHT_RANGE_M,
    UNIT_TO_M,
    implied_height_m,
    keypoint_index,
    missing_mask,
    runs,
    unit_scale,
    validate,
)

MIN_CLIP_S = 2.0


def _log(ep: Episode, op: str, **info) -> Episode:
    ep.cleaning_log = [*ep.cleaning_log, {"op": op, **info}]
    return ep


def take(ep: Episode, idx: np.ndarray) -> Episode:
    out = ep.copy()
    for name in ("time", "root_pos", "root_quat", "joint_quat", "valid"):
        setattr(out, name, getattr(ep, name)[idx])
    for name in ("camera_frames", "object_pose", "contacts", "actions"):
        v = getattr(ep, name)
        if v is not None:
            setattr(out, name, v[idx])
    return out


def sort_by_time(ep: Episode) -> Episode:
    order = np.argsort(ep.time, kind="stable")
    moved = int((order != np.arange(ep.n_frames)).sum())
    return _log(take(ep, order), "sort_by_time", moved=moved)


def drop_duplicate_times(ep: Episode) -> Episode:
    keep = np.concatenate([[True], np.diff(ep.time) > 0])
    return _log(take(ep, np.flatnonzero(keep)), "drop_duplicate_times", dropped=int((~keep).sum()))


def fix_frame_rate(ep: Episode) -> Episode:
    med = float(np.median(np.diff(ep.time)))
    out = ep.copy(frame_rate_hz=round(1.0 / med, 6))
    return _log(out, "fix_frame_rate", declared=ep.frame_rate_hz, measured=out.frame_rate_hz)


def normalise_quats(ep: Episode) -> Episode:
    out = ep.copy()
    out.root_quat = Q.normalize(ep.root_quat)
    out.joint_quat = Q.normalize(ep.joint_quat)
    return _log(out, "normalise_quats")


def set_unit(ep: Episode, unit: str) -> Episode:
    """Relabel the length unit (the data is not touched; ``to_metres`` converts)."""
    if unit not in UNIT_TO_M:
        raise ValueError(f"unknown unit {unit}")
    cs = dict(ep.coordinate_system) | {"length_unit": unit}
    return _log(
        ep.copy(coordinate_system=cs), "set_unit", old=ep.coordinate_system["length_unit"], new=unit
    )


def to_metres(ep: Episode) -> Episode:
    s = unit_scale(ep)
    if s is None:
        raise ValueError(f"unknown unit {ep.coordinate_system['length_unit']!r}")
    return to_robot_frame(ep, s)


def remap_names(ep: Episode, mapping: dict[str, str]) -> Episode:
    names = [mapping.get(n, n) for n in ep.joint_names]
    return _log(ep.copy(joint_names=names), "remap_names", mapping=mapping)


def fuzzy_name_mapping(ep: Episode, cutoff: float = 0.8) -> dict[str, str]:
    """Map near-miss joint names onto the known aliases (typos, case, separators)."""
    idx = keypoint_index(ep)
    known = {a for k in KEYPOINTS for a in JOINT_ALIASES[k]}
    mapping = {}
    for kp in KEYPOINTS:
        if kp in idx:
            continue
        aliases = JOINT_ALIASES[kp]
        for name in ep.joint_names:
            if name in known or name in mapping:
                continue
            m = difflib.get_close_matches(name.lower(), [a.lower() for a in aliases], 1, cutoff)
            if m:
                target = next(a for a in aliases if a.lower() == m[0])
                mapping[name] = target
                break
    return mapping


LIMB_WORDS = {
    "arm": ("shoulder", "arm", "elbow", "wrist", "hand", "finger", "thumb", "index"),
    "leg": ("hip", "upleg", "leg", "knee", "ankle", "foot", "toe"),
}
SIDE_PREFIXES = (("Left", "Right"), ("left_", "right_"), ("L", "R"))


def _swap_name(n: str) -> str:
    for a, b in SIDE_PREFIXES:
        if n.startswith(a) and (len(a) > 1 or n[1:2].isupper()):
            return b + n[len(a) :]
        if n.startswith(b) and (len(b) > 1 or n[1:2].isupper()):
            return a + n[len(b) :]
    return n


def limb_of(name: str) -> str | None:
    low = name.lower()
    if _swap_name(name) == name:
        return None
    for limb in ("arm", "leg"):
        if any(w in low for w in LIMB_WORDS[limb]) and not (limb == "arm" and "upleg" in low):
            if limb == "arm" and ("hip" in low or "leg" in low or "foot" in low or "toe" in low):
                continue
            return limb
    return None


def swap_left_right(ep: Episode, limbs: list[str] | None = None) -> Episode:
    """Swap the Left/Right labels of every sided joint, or only those on the given limbs."""
    names = [_swap_name(n) if limbs is None or limb_of(n) in limbs else n for n in ep.joint_names]
    return _log(ep.copy(joint_names=names), "swap_left_right", limbs=limbs)


def _interp_frames(ep: Episode, fill: np.ndarray) -> Episode:
    """Fill frames marked in ``fill`` (N,) from valid neighbours: lerp positions, slerp "
    "rotations."""
    out = ep.copy()
    good = ~fill & ~missing_mask(ep).any(axis=1)
    gi = np.flatnonzero(good)
    if len(gi) < 2:
        return out
    t = ep.time
    ti = t[fill]
    ti = np.clip(ti, t[gi[0]], t[gi[-1]])
    for d in range(3):
        out.root_pos[fill, d] = np.interp(ti, t[gi], ep.root_pos[gi, d])
    rq = Q.normalize(ep.root_quat[gi])
    out.root_quat[fill] = Q.from_scipy(Slerp(t[gi], Q.to_scipy(rq))(ti))
    for j in range(ep.n_joints):
        jq = Q.normalize(ep.joint_quat[gi, j])
        out.joint_quat[fill, j] = Q.from_scipy(Slerp(t[gi], Q.to_scipy(jq))(ti))
    out.valid[fill] = True
    return out


def fill_gaps(ep: Episode, max_gap_s: float = 0.2) -> Episode:
    """Fill missing runs no longer than ``max_gap_s``; longer runs stay invalid (to be cut)."""
    bad = missing_mask(ep).any(axis=1)
    dt = float(np.median(np.diff(ep.time)))
    fill = np.zeros(ep.n_frames, dtype=bool)
    long_runs = 0
    for a, b in runs(bad):
        inner = a > 0 and b < ep.n_frames
        if inner and (b - a) * dt <= max_gap_s + 1e-9:
            fill[a:b] = True
        else:
            long_runs += 1
    out = _interp_frames(ep, fill)
    still = bad & ~fill
    out.valid[still] = False
    out.root_pos[still] = np.nan
    return _log(out, "fill_gaps", filled=int(fill.sum()), long_runs=long_runs, max_gap_s=max_gap_s)


def remove_spikes(ep: Episode, frames: list[int]) -> Episode:
    fill = np.zeros(ep.n_frames, dtype=bool)
    fill[[f for f in frames if 0 < f < ep.n_frames - 1]] = True
    return _log(_interp_frames(ep, fill), "remove_spikes", frames=len(frames))


def keep_longest_segment(ep: Episode, cut_after: list[int] | None = None) -> Episode:
    """Cut at invalid frames and at ``cut_after`` indices (a jump between i-1 and i); keep "
    "the longest run."""
    ok = ~missing_mask(ep).any(axis=1)
    seg_id = np.zeros(ep.n_frames, dtype=int)
    for i in cut_after or []:
        seg_id[i:] += 1
    best, best_len = None, 0
    for a, b in runs(ok):
        for s in np.unique(seg_id[a:b]):
            idx = np.arange(a, b)[seg_id[a:b] == s]
            if len(idx) > best_len:
                best, best_len = idx, len(idx)
    if best is None:
        return _log(take(ep, np.arange(0)), "keep_longest_segment", kept=0)
    out = take(ep, best)
    return _log(out, "keep_longest_segment", kept=int(best_len), of=ep.n_frames)


def duration_s(ep: Episode) -> float:
    return float(ep.time[-1] - ep.time[0]) if ep.n_frames > 1 else 0.0


# ---------------------------------------------------------------------------------------------
# scripted pipeline


@dataclass
class CleanResult:
    episode: Episode | None
    decision: str  # "accept" or "reject"
    reason: str
    tool_calls: int
    seconds: float
    detected: list[str] = field(default_factory=list)


def scripted_clean(ep: Episode, max_gap_s: float = 0.2) -> CleanResult:
    """Fixed order, fixed thresholds, trusts the declared metadata, no checking of its own work.

    1 sort timestamps, drop duplicates, take the frame rate from the timestamps
    2 normalise quaternions
    3 reject if the declared unit gives an implausible height, else convert to metres, Z up
    4 reject if a canonical keypoint is missing or left/right labels are on the wrong side
    5 fill gaps up to 0.2 s, remove spikes, cut at root jumps and long gaps, keep the longest part
    6 reject if under 2 s remain
    """
    t0 = time.perf_counter()
    calls = 0
    detected: list[str] = []

    def done(e, decision, reason):
        return CleanResult(
            e, decision, reason, calls, time.perf_counter() - t0, sorted(set(detected))
        )

    rep = validate(ep, only=["timestamps"])
    calls += 1
    if rep.findings:
        detected.append("timestamps")
    ep = fix_frame_rate(drop_duplicate_times(sort_by_time(ep)))
    calls += 3
    rep = validate(ep, only=["quat_norm"])
    calls += 1
    if any(f.severity != "info" for f in rep.findings):
        detected.append("quat_norm")
    ep = normalise_quats(ep)
    calls += 1
    h = implied_height_m(ep)
    calls += 1
    if not (HEIGHT_RANGE_M[0] <= h <= HEIGHT_RANGE_M[1]):
        detected.append("units")
        return done(None, "reject", f"implausible height {h:.2f} m for the declared unit")
    ep = to_metres(ep)
    calls += 1
    rep = validate(ep, only=["joint_mapping"])
    calls += 1
    if rep.findings:
        detected.append("joint_mapping")
        return done(None, "reject", rep.findings[0].message)
    rep = validate(ep, only=["missing"])
    calls += 1
    if rep.findings:
        detected.append("missing")
    ep = fill_gaps(ep, max_gap_s)
    calls += 1
    rep = validate(ep, only=["motion"])
    calls += 1
    spikes = [f for f in rep.findings if f.check == "outliers"]
    jumps = [f for f in rep.findings if f.check == "continuity"]
    if spikes:
        detected.append("outliers")
        ep = remove_spikes(ep, spikes[0].frames)
        calls += 1
    if jumps:
        detected.append("continuity")
    ep = keep_longest_segment(ep, jumps[0].frames if jumps else None)
    calls += 1
    if duration_s(ep) < MIN_CLIP_S:
        return done(None, "reject", f"only {duration_s(ep):.2f} s left after cleaning")
    return done(ep, "accept", "passed")

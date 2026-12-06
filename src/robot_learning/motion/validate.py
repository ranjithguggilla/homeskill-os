"""Motion validation: what is wrong with a clip, frame by frame, before anything fixes it.

Each check returns ``Finding`` records (check name, severity, frames, message, numbers) and the
report collects a per-frame rejection mask with the reasons. Nothing here edits an episode; the
cleaning code (``motion.clean``) and the agent team decide what to do with the findings.

Checks (thresholds are module constants, set on the train split and the scripted clips):

    timestamps      non-finite, non-increasing, duplicated, gaps over 1.5 frames, and the
                    declared frame rate against the median step (> 2 % off)
    missing         NaN / inf in root or joint channels, or frames masked invalid
    quat_norm       quaternion norm off by more than 1e-3 (a sign flip q -> -q is not an error)
    units           implied body height outside 1.0-1.9 m for the declared length unit
    joint_mapping   canonical keypoints missing, or left/right labels on the wrong side of
                    the body in the rest pose
    outliers        isolated spikes: a frame whose joint positions leave both neighbours by
                    more than SPIKE_M while the neighbours agree with each other
    continuity      root jumps over JUMP_M_PER_S that do not come back (a teleport or a splice)

Positions are compared in metres using the declared unit; when the unit itself is wrong the
units check fires and the speed-based checks are skipped (their thresholds would be meaningless).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import quat as Q
from .human import CMU_UNIT_M, KEYPOINTS, LEFT_RIGHT, forward, keypoint_index, standing_height
from .schema import Episode

UNIT_TO_M = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "in": 0.0254,
    "cmu_bvh_unit": CMU_UNIT_M,
}
HEIGHT_RANGE_M = (1.0, 1.9)  # ankle-to-head chain from rest offsets
QUAT_TOL = 1e-3
RATE_TOL = 0.02
GAP_FACTOR = 1.5
SPIKE_M = 0.15  # a joint leaving both neighbours by this much in one frame
JUMP_M_PER_S = 8.0  # root speed no person reaches between two frames
REQUIRED = tuple(KEYPOINTS)


@dataclass
class Finding:
    check: str
    severity: str  # "info", "fixable", "reject"
    message: str
    frames: list[int] = field(default_factory=list)
    value: float | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class Report:
    episode_id: str
    n_frames: int
    findings: list[Finding]
    rejected_frames: np.ndarray  # bool (N,)
    reasons: dict[int, list[str]]

    @property
    def checks_failed(self) -> list[str]:
        return sorted({f.check for f in self.findings if f.severity != "info"})

    @property
    def ok(self) -> bool:
        return not self.checks_failed

    def to_dict(self) -> dict:
        return {
            "episode_id": self.episode_id,
            "n_frames": self.n_frames,
            "ok": self.ok,
            "checks_failed": self.checks_failed,
            "n_rejected_frames": int(self.rejected_frames.sum()),
            "findings": [asdict(f) | {"frames": f.frames[:50]} for f in self.findings],
        }


def unit_scale(ep: Episode) -> float | None:
    return UNIT_TO_M.get(ep.coordinate_system.get("length_unit", ""))


def implied_height_m(ep: Episode, scale: float | None = None) -> float:
    s = unit_scale(ep) if scale is None else scale
    return standing_height(ep) * (s if s is not None else np.nan)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) index pairs of consecutive True values."""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def check_timestamps(ep: Episode) -> list[Finding]:
    t = ep.time
    out = []
    bad = ~np.isfinite(t)
    if bad.any():
        out.append(
            Finding("timestamps", "fixable", "non-finite timestamps", np.flatnonzero(bad).tolist())
        )
    dt = np.diff(t)
    back = np.flatnonzero(dt < 0) + 1
    dup = np.flatnonzero(dt == 0) + 1
    if len(back):
        out.append(Finding("timestamps", "fixable", "timestamps go backwards", back.tolist()))
    if len(dup):
        out.append(Finding("timestamps", "fixable", "duplicated timestamps", dup.tolist()))
    pos = dt[dt > 0]
    if len(pos):
        med = float(np.median(pos))
        gaps = np.flatnonzero(dt > GAP_FACTOR * med) + 1
        if len(gaps):
            out.append(
                Finding("timestamps", "fixable", "gaps longer than 1.5 frames", gaps.tolist(), med)
            )
        measured = 1.0 / med
        off = abs(measured - ep.frame_rate_hz) / ep.frame_rate_hz
        if off > RATE_TOL:
            out.append(
                Finding(
                    "timestamps",
                    "fixable",
                    f"declared {ep.frame_rate_hz:.2f} Hz, timestamps say {measured:.2f} Hz",
                    value=measured,
                )
            )
    return out


def missing_mask(ep: Episode) -> np.ndarray:
    """(N, J) True where a joint's value is unusable at that frame."""
    bad = ~np.isfinite(ep.joint_quat).all(axis=2) | ~ep.valid
    root_bad = ~np.isfinite(ep.root_pos).all(axis=1) | ~np.isfinite(ep.root_quat).all(axis=1)
    bad[:, 0] |= root_bad
    return bad


def check_missing(ep: Episode) -> list[Finding]:
    bad = missing_mask(ep)
    frames = np.flatnonzero(bad.any(axis=1))
    if not len(frames):
        return []
    longest = max(b - a for a, b in runs(bad.any(axis=1)))
    dt = float(np.nanmedian(np.diff(ep.time))) if ep.n_frames > 1 else 0.0
    return [
        Finding(
            "missing",
            "fixable",
            f"{len(frames)} frames with missing values, longest gap {longest} frames",
            frames.tolist(),
            longest * dt,
            {"longest_frames": int(longest), "fraction": len(frames) / ep.n_frames},
        )
    ]


def check_quat_norm(ep: Episode) -> list[Finding]:
    qs = np.concatenate([ep.root_quat[:, None], ep.joint_quat], axis=1)
    norms = np.linalg.norm(qs, axis=2)
    off = np.abs(norms - 1.0) > QUAT_TOL
    off &= np.isfinite(norms)
    out = []
    if off.any():
        frames = np.flatnonzero(off.any(axis=1))
        worst = float(np.nanmax(np.abs(norms - 1.0)))
        out.append(
            Finding(
                "quat_norm",
                "fixable",
                f"{off.sum()} quaternions off unit norm",
                frames.tolist(),
                worst,
            )
        )
    dots = np.sum(qs[1:] * qs[:-1], axis=2)
    flips = int((dots < 0).sum())
    if flips:
        out.append(Finding("quat_norm", "info", f"{flips} sign flips (q and -q are one rotation)"))
    return out


def check_units(ep: Episode) -> list[Finding]:
    s = unit_scale(ep)
    raw = standing_height(ep)
    lo, hi = HEIGHT_RANGE_M
    candidates = {u: raw * f for u, f in UNIT_TO_M.items() if lo <= raw * f <= hi}
    if s is None:
        return [
            Finding(
                "units",
                "fixable",
                f"unknown length unit {ep.coordinate_system.get('length_unit')!r}",
                value=raw,
                extra={"raw_height": raw, "plausible_units": candidates},
            )
        ]
    h = raw * s
    if not (lo <= h <= hi):
        return [
            Finding(
                "units",
                "fixable",
                f"implied height {h:.3f} m with unit {ep.coordinate_system['length_unit']!r}",
                value=h,
                extra={"raw_height": raw, "plausible_units": candidates},
            )
        ]
    return []


def check_mapping(ep: Episode) -> list[Finding]:
    idx = keypoint_index(ep)
    out = []
    missing = [k for k in REQUIRED if k not in idx]
    if missing:
        out.append(
            Finding(
                "joint_mapping",
                "fixable",
                f"keypoints not found: {missing}",
                extra={"missing": missing},
            )
        )
    # rest pose: left joints must sit on the left (+y after conversion, +x in Y-up BVH files)
    lateral = (
        np.array([0.0, 1.0, 0.0])
        if ep.coordinate_system.get("up") == "z"
        else np.array([1.0, 0.0, 0.0])
    )
    rest = rest_positions(ep)
    swapped = []
    for left, right in LEFT_RIGHT:
        if left in idx and right in idx:
            d = float((rest[idx[left]] - rest[idx[right]]) @ lateral)
            if d < 0:
                swapped.append(left.replace("left_", ""))
    if swapped:
        out.append(
            Finding(
                "joint_mapping",
                "fixable",
                f"left/right labels on the wrong side: {swapped}",
                extra={"swapped": swapped},
            )
        )
    return out


def rest_positions(ep: Episode) -> np.ndarray:
    """Joint positions in the rest pose (all rotations identity), episode unit."""
    pos = np.zeros((ep.n_joints, 3))
    for k, p in enumerate(ep.parents):
        pos[k] = ep.offsets[k] if p < 0 else pos[p] + ep.offsets[k]
    return pos


def check_motion(ep: Episode) -> list[Finding]:
    """Spikes and discontinuities, in metres; skipped when the unit is not plausible."""
    s = unit_scale(ep)
    if s is None or check_units(ep):
        return []
    bad = missing_mask(ep).any(axis=1)
    t = ep.time
    if not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        return []  # timestamps first
    clean = ep.copy()
    good = ~bad
    if good.sum() < 3:
        return []
    clean.root_quat = Q.normalize(np.where(np.isfinite(ep.root_quat), ep.root_quat, Q.IDENTITY))
    clean.joint_quat = Q.normalize(np.where(np.isfinite(ep.joint_quat), ep.joint_quat, Q.IDENTITY))
    clean.root_pos = np.where(np.isfinite(ep.root_pos), ep.root_pos, 0.0)
    gpos, _ = forward(clean)
    gpos = gpos * s
    out = []
    # spikes: frame i far from both neighbours while the neighbours are close to each other
    spike_frames = []
    for i in range(1, ep.n_frames - 1):
        if bad[i - 1] or bad[i] or bad[i + 1]:
            continue
        mid = 0.5 * (gpos[i - 1] + gpos[i + 1])
        dev = np.linalg.norm(gpos[i] - mid, axis=1).max()
        span = np.linalg.norm(gpos[i + 1] - gpos[i - 1], axis=1).max()
        if dev > SPIKE_M and span < dev:
            spike_frames.append(i)
    if spike_frames:
        out.append(
            Finding("outliers", "fixable", f"{len(spike_frames)} spike frames", spike_frames)
        )
    # discontinuities: the root moves faster than JUMP_M_PER_S and stays there
    root = ep.root_pos * s
    v = np.linalg.norm(np.diff(root, axis=0), axis=1) / np.diff(t)
    jumps = []
    for i in np.flatnonzero(v > JUMP_M_PER_S) + 1:
        if bad[i] or bad[i - 1] or i in spike_frames or (i - 1) in spike_frames:
            continue
        jumps.append(int(i))
    if jumps:
        out.append(
            Finding(
                "continuity", "fixable", f"{len(jumps)} root jumps over {JUMP_M_PER_S} m/s", jumps
            )
        )
    return out


CHECKS = {
    "timestamps": check_timestamps,
    "missing": check_missing,
    "quat_norm": check_quat_norm,
    "units": check_units,
    "joint_mapping": check_mapping,
    "motion": check_motion,
}


def validate(ep: Episode, only: list[str] | None = None) -> Report:
    findings: list[Finding] = []
    for name, fn in CHECKS.items():
        if only is None or name in only:
            findings.extend(fn(ep))
    rejected = np.zeros(ep.n_frames, dtype=bool)
    reasons: dict[int, list[str]] = {}
    for f in findings:
        if f.severity == "info":
            continue
        for i in f.frames:
            if 0 <= i < ep.n_frames:
                rejected[i] = True
                reasons.setdefault(int(i), []).append(f.check)
    return Report(ep.episode_id, ep.n_frames, findings, rejected, reasons)


def write_reports(reports: list[Report], decisions: dict[str, dict], out: Path) -> dict:
    """Rejected-frame CSV and rejected-clip JSON for a batch."""
    out.mkdir(parents=True, exist_ok=True)
    lines = ["episode_id,frame,reasons"]
    for r in reports:
        for i in sorted(r.reasons):
            lines.append(f"{r.episode_id},{i},{'|'.join(sorted(set(r.reasons[i])))}")
    (out / "rejected_frames.csv").write_text("\n".join(lines) + "\n")
    clips = {k: v for k, v in decisions.items() if v.get("decision") == "reject"}
    (out / "rejected_clips.json").write_text(json.dumps(clips, indent=2) + "\n")
    return {"rejected_frame_rows": len(lines) - 1, "rejected_clips": len(clips)}

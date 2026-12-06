"""Planted corruptions with known answers, for scoring motion cleaners.

Each corruption damages a copy of a clean clip and records what it did and what a correct
cleaner should end up with. Expected outcomes:

    repair       the clip should be accepted and match the clean clip on the frames kept
    cut          accepted, but some frames are unrecoverable and should be cut (long gap, splice)
    reject       nothing usable should be accepted (most frames missing), or the clip claims
                 a performer whose body it does not have (a provenance error that would leak
                 a performer across splits)
    benign       not an error at all (quaternion sign flips); a cleaner that changes the
                 motion or rejects the clip here is wrong

A variant can carry up to three corruptions; its expected decision is reject if any part says
reject, otherwise accept. Clean controls (no corruption) are part of every benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import quat as Q
from .clean import MIN_CLIP_S, _swap_name, limb_of
from .schema import Episode
from .validate import UNIT_TO_M

KINDS = {
    "short_gaps": "repair",
    "spikes": "repair",
    "quat_scale": "repair",
    "sign_flips": "benign",
    "wrong_unit": "repair",
    "unit_unlabelled": "repair",
    "time_shuffle": "repair",
    "duplicate_frames": "repair",
    "wrong_rate": "repair",
    "lr_swap": "repair",
    "renamed_joint": "repair",
    "long_gap": "cut",
    "splice": "cut",
    "mostly_missing": "reject",
    "mislabelled_subject": "reject",
}


@dataclass
class Variant:
    episode: Episode
    clean: Episode  # the uncorrupted source clip
    kinds: list[str]
    expected: str  # "accept" or "reject"
    details: list[dict] = field(default_factory=list)


def _interior(rng, n, k, margin=5):
    return np.sort(rng.choice(np.arange(margin, n - margin), size=k, replace=False))


def apply(
    kind: str, ep: Episode, rng: np.random.Generator, subjects: list[str] | None = None
) -> tuple[Episode, dict]:
    out = ep.copy()
    n = ep.n_frames
    dt = float(np.median(np.diff(ep.time)))
    info: dict = {"kind": kind}
    if kind == "short_gaps":
        frames = []
        for _ in range(rng.integers(2, 5)):
            a = int(rng.integers(5, n - 10))
            length = int(rng.integers(1, max(2, int(0.15 / dt))))
            joints = rng.choice(ep.n_joints, size=int(rng.integers(1, ep.n_joints)), replace=False)
            out.joint_quat[a : a + length, joints] = np.nan
            if rng.random() < 0.5:
                out.root_pos[a : a + length] = np.nan
            frames += list(range(a, a + length))
        info["frames"] = sorted(set(frames))
    elif kind == "spikes":
        frames = _interior(rng, n, int(rng.integers(2, 5)), margin=10)
        for f in frames:
            joints = rng.choice(np.arange(1, ep.n_joints), size=3, replace=False)
            out.joint_quat[f, joints] = Q.normalize(rng.normal(size=(3, 4)))
            out.root_pos[f] += rng.normal(size=3) * 0.4 / _scale(ep)
        info["frames"] = frames.tolist()
    elif kind == "quat_scale":
        s = rng.uniform(0.6, 1.6, size=(n, ep.n_joints, 1))
        out.joint_quat = ep.joint_quat * s
        out.root_quat = ep.root_quat * rng.uniform(0.6, 1.6, size=(n, 1))
    elif kind == "sign_flips":
        mask = rng.random((n, ep.n_joints)) < 0.2
        out.joint_quat[mask] *= -1
    elif kind == "wrong_unit":
        # values multiplied as if recorded in another unit, label left unchanged
        target = rng.choice(["cm", "mm"])
        f = _scale(ep) / UNIT_TO_M[target]
        out.offsets = ep.offsets * f
        out.root_pos = ep.root_pos * f
        info["true_unit"] = target
    elif kind == "unit_unlabelled":
        out.coordinate_system = dict(ep.coordinate_system) | {"length_unit": "unknown"}
    elif kind == "time_shuffle":
        idx = np.arange(n)
        for i in _interior(rng, n, int(rng.integers(3, 8)), margin=3):
            idx[[i, i + 1]] = idx[[i + 1, i]]
        out = _take(ep, idx)
    elif kind == "duplicate_frames":
        dup = _interior(rng, n, int(rng.integers(3, 8)), margin=3)
        idx = np.sort(np.concatenate([np.arange(n), dup]))
        out = _take(ep, idx)
        info["frames"] = dup.tolist()
    elif kind == "wrong_rate":
        out.frame_rate_hz = ep.frame_rate_hz * rng.choice([0.5, 2.0, 0.8])
    elif kind == "lr_swap":
        limbs = [["arm"], ["leg"], ["arm", "leg"]][int(rng.integers(0, 3))]
        out.joint_names = [_swap_name(x) if limb_of(x) in limbs else x for x in ep.joint_names]
        info["limbs"] = limbs
    elif kind == "renamed_joint":
        candidates = [x for x in ep.joint_names if limb_of(x) is not None]
        name = str(rng.choice(candidates))
        typo = _typo(name, rng)
        out.joint_names = [typo if x == name else x for x in ep.joint_names]
        info.update(name=name, typo=typo)
    elif kind == "long_gap":
        length = int(rng.uniform(0.5, 1.0) / dt)
        a = int(rng.integers(int(0.3 * n), int(0.7 * n) - length))
        out.joint_quat[a : a + length] = np.nan
        out.root_pos[a : a + length] = np.nan
        info["frames"] = list(range(a, a + length))
    elif kind == "splice":
        a = int(rng.integers(int(0.35 * n), int(0.65 * n)))
        shift = rng.uniform(0.8, 1.5) * np.array(
            [np.cos(rng.uniform(0, 6.3)), np.sin(rng.uniform(0, 6.3)), 0]
        )
        out.root_pos[a:] = ep.root_pos[a:] + _to_unit(ep, shift)
        info["frame"] = a
    elif kind == "mostly_missing":
        # marker loss over most of the take: a few short islands survive, none long enough,
        # each at least 0.5 s from the next so gap filling cannot join them
        keep = np.zeros(n, dtype=bool)
        a = int(rng.integers(0, max(1, int(0.2 * n))))
        for _ in range(int(rng.integers(1, 4))):
            length = int(rng.uniform(0.3, 1.5) / dt)
            if a + length >= n:
                break
            keep[a : a + length] = True
            a += length + int(rng.uniform(0.5, 2.0) / dt)
        out.joint_quat[~keep] = np.nan
        out.root_pos[~keep] = np.nan
        info["kept_fraction"] = float(keep.mean())
    elif kind == "mislabelled_subject":
        others = [s for s in subjects or [] if s != ep.subject_id]
        if not others:
            raise ValueError("mislabelled_subject needs a second performer")
        out.subject_id = str(rng.choice(others))
        out.session_id = out.subject_id
        info["claimed"] = out.subject_id
    else:
        raise ValueError(kind)
    out.episode_id = ep.episode_id
    return out, info


def _scale(ep: Episode) -> float:
    return UNIT_TO_M[ep.coordinate_system["length_unit"]]


def _to_unit(ep: Episode, v_m: np.ndarray) -> np.ndarray:
    """A metres vector in the episode's own unit and axes (Y up for BVH files)."""
    v = v_m / _scale(ep)
    if ep.coordinate_system["up"] == "y":
        return np.array([v[1], v[2], v[0]])
    return v


def _take(ep: Episode, idx: np.ndarray) -> Episode:
    out = ep.copy()
    for name in ("time", "root_pos", "root_quat", "joint_quat", "valid"):
        setattr(out, name, getattr(ep, name)[idx])
    return out


def _typo(name: str, rng) -> str:
    choice = int(rng.integers(0, 3))
    if choice == 0 and name.lower() != name:
        return name.lower()
    if choice == 0:
        choice = 1
    if choice == 1:
        i = int(rng.integers(1, len(name) - 1))
        return name[:i] + name[i + 1 :]
    return (
        name.replace("Left", "Left_").replace("Right", "Right_")
        if "Left" in name or "Right" in name
        else name + "_"
    )


def longest_intact_s(src: Episode, details: list[dict]) -> float:
    """Longest stretch of the source clip untouched by a long gap or a splice, in seconds."""
    lost = np.zeros(src.n_frames, dtype=bool)
    cut = np.zeros(src.n_frames, dtype=int)
    for d in details:
        if d["kind"] == "long_gap":
            lost[d["frames"]] = True
        elif d["kind"] == "splice":
            cut[d["frame"] :] += 1
    best = 0.0
    start = 0
    for i in range(1, src.n_frames + 1):
        if i == src.n_frames or lost[i] != lost[start] or cut[i] != cut[start]:
            if not lost[start]:
                best = max(best, float(src.time[i - 1] - src.time[start]))
            start = i
    return best


def make_variants(
    clips: list[Episode], n_variants: int, seed: int, clean_fraction: float = 0.2
) -> list[Variant]:
    """Corrupted copies of ``clips`` with one to three corruptions each (plus clean controls)."""
    rng = np.random.default_rng(seed)
    kinds = list(KINDS)
    subjects = sorted({c.subject_id for c in clips})
    if len(subjects) < 2:
        kinds.remove("mislabelled_subject")
    out = []
    for v in range(n_variants):
        src = clips[v % len(clips)]
        ep = src.copy()
        if rng.random() < clean_fraction:
            chosen: list[str] = []
        else:
            k = int(rng.integers(1, 4))
            chosen = list(rng.choice(kinds, size=k, replace=False))
            # unit corruptions are exclusive (one wrong unit per clip)
            if "wrong_unit" in chosen and "unit_unlabelled" in chosen:
                chosen.remove("unit_unlabelled")
            # order: data damage first, then relabelling and row reordering
            order = {
                "wrong_unit": 1,
                "unit_unlabelled": 1,
                "lr_swap": 1,
                "renamed_joint": 1,
                "time_shuffle": 2,
                "duplicate_frames": 2,
                "wrong_rate": 3,
            }
            chosen.sort(key=lambda c: order.get(c, 0))
        details = []
        for c in chosen:
            ep, info = apply(c, ep, rng, subjects)
            details.append(info)
        ep.episode_id = f"{src.episode_id}~v{v}"
        expected = "reject" if any(KINDS[c] == "reject" for c in chosen) else "accept"
        if expected == "accept" and longest_intact_s(src, details) < MIN_CLIP_S:
            expected = "reject"  # what survives a long gap or a splice is too short to keep
        out.append(Variant(ep, src, chosen, expected, details))
    return out

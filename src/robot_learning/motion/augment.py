"""Split by performer first, then augment inside each split.

Augmentation creates new clips from old ones, and a mirrored or re-timed copy of a test
performer's clip in the training set would leak that performer's body and style into training.
So the order is fixed: ``assign_splits`` labels every clip by its performer (one performer, one
split), and only then ``augment`` makes copies, each inheriting its parent's subject, session and
split. ``check_no_leakage`` fails if any performer or any augmented child crosses splits.

Augmentations (on cleaned clips in metres, Z up, Y left):

    mirror   reflect across the sagittal plane (y -> -y; quaternion (w, x, y, z) ->
             (w, -x, y, -z)) and swap left/right joint labels
    speed    re-time by a factor (0.85 and 1.15) with slerp resampling back to the clip's rate
"""

from __future__ import annotations

import numpy as np

from .clean import swap_left_right
from .resample import resample
from .schema import Episode

REFLECT = np.diag([1.0, -1.0, 1.0])


def assign_splits(episodes: list[Episode], split_of_subject: dict[str, str]) -> list[Episode]:
    out = []
    for ep in episodes:
        if ep.subject_id not in split_of_subject:
            raise KeyError(f"no split for performer {ep.subject_id}")
        out.append(ep.copy(split=split_of_subject[ep.subject_id]))
    return out


def mirror(ep: Episode) -> Episode:
    if ep.coordinate_system["up"] != "z":
        raise ValueError("mirror expects Z up, Y left")
    out = ep.copy()
    out.offsets = ep.offsets @ REFLECT
    out.root_pos = ep.root_pos @ REFLECT
    flip = np.array([1.0, -1.0, 1.0, -1.0])
    out.root_quat = ep.root_quat * flip
    out.joint_quat = ep.joint_quat * flip
    out = swap_left_right(out)
    out.episode_id = f"{ep.episode_id}+mirror"
    out.parent_id = ep.episode_id
    out.cleaning_log = [*ep.cleaning_log, {"op": "augment_mirror"}]
    return out


def speed(ep: Episode, factor: float) -> Episode:
    stretched = ep.copy(time=ep.time / factor, frame_rate_hz=ep.frame_rate_hz * factor)
    out = resample(stretched, ep.frame_rate_hz)
    out.episode_id = f"{ep.episode_id}+speed{factor:g}"
    out.parent_id = ep.episode_id
    out.cleaning_log = [*ep.cleaning_log, {"op": "augment_speed", "factor": factor}]
    return out


def augment(episodes: list[Episode], factors: tuple[float, ...] = (0.85, 1.15)) -> list[Episode]:
    out = []
    for ep in episodes:
        if ep.split == "unassigned":
            raise ValueError(f"{ep.episode_id}: assign splits before augmenting")
        out.append(mirror(ep))
        out.extend(speed(ep, f) for f in factors)
    return out


def check_no_leakage(episodes: list[Episode]) -> dict:
    split_of: dict[str, set[str]] = {}
    by_id = {e.episode_id: e for e in episodes}
    for e in episodes:
        split_of.setdefault(e.subject_id, set()).add(e.split)
    crossing = {s: sorted(v) for s, v in split_of.items() if len(v) > 1}
    orphans = []
    for e in episodes:
        if e.parent_id is not None:
            p = by_id.get(e.parent_id)
            if p is None or p.split != e.split or p.subject_id != e.subject_id:
                orphans.append(e.episode_id)
    if crossing or orphans:
        raise AssertionError(
            f"leakage: performers in several splits {crossing}, children off their parent's "
            f"split {orphans}"
        )
    counts: dict[str, dict[str, int]] = {}
    for e in episodes:
        c = counts.setdefault(e.split, {"clips": 0, "augmented": 0, "performers": 0})
        c["augmented" if e.parent_id else "clips"] += 1
    for split in counts:
        counts[split]["performers"] = len({e.subject_id for e in episodes if e.split == split})
    return counts

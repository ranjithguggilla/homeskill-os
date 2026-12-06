"""Score motion cleaners on planted corruptions with known answers.

For every corrupted variant and every arm:

    decision      accept / reject against the expected decision
    good accept   accepted, expected to be accepted, and within MPJPE_OK of the clean clip on
                  every frame kept (keypoint positions in metres after both are converted)
    bad accept    accepted when it should have been rejected, or accepted with a larger error
                  (the worst outcome: damaged data that looks clean downstream)
    kept          frames kept as a fraction of the clean clip's frames
    detection     per corruption kind, whether the arm flagged the matching check

Positions are compared after moving both clips so the first kept root position is at the
origin (a cut clip may legitimately start somewhere else).

Seeds: dev variants 7,000,000+ (used while building the arms), test variants 7,100,000+ (run
once the arms were frozen). Clean controls are 20 % of each set.
"""

from __future__ import annotations

import numpy as np

from . import quat as Q
from .clean import normalise_quats, to_metres
from .corrupt import KINDS, Variant
from .human import keypoint_index, keypoints
from .schema import Episode

MPJPE_OK_M = 0.02
KIND_CHECK = {
    "short_gaps": "missing",
    "spikes": "outliers",
    "quat_scale": "quat_norm",
    "sign_flips": None,
    "wrong_unit": "units",
    "unit_unlabelled": "units",
    "time_shuffle": "timestamps",
    "duplicate_frames": "timestamps",
    "wrong_rate": "timestamps",
    "lr_swap": "joint_mapping",
    "renamed_joint": "joint_mapping",
    "long_gap": "missing",
    "splice": "continuity",
    "mostly_missing": "missing",
    "mislabelled_subject": None,
}


def reference(src: Episode) -> Episode:
    return to_metres(normalise_quats(src))


def compare(out: Episode, ref: Episode) -> dict:
    """Keypoint error of a cleaned clip against the clean reference on matching timestamps."""
    if out.n_frames == 0:
        return {"mpjpe_m": float("nan"), "max_m": float("nan"), "kept": 0.0, "matched": 0}
    idx = np.searchsorted(ref.time, out.time)
    idx = np.clip(idx, 0, ref.n_frames - 1)
    match = np.abs(ref.time[idx] - out.time) < 1e-6
    kp_out = keypoints(out)
    kp_ref = keypoints(ref)
    names = [k for k in kp_ref if k in kp_out]
    if not names or not match.any():
        return {"mpjpe_m": float("inf"), "max_m": float("inf"), "kept": 0.0, "matched": 0}
    a = np.stack([kp_out[k][match] for k in names], axis=1)
    b = np.stack([kp_ref[k][idx[match]] for k in names], axis=1)
    # a clip's absolute start position carries no meaning: align the first kept root position
    a = a - out.root_pos[np.flatnonzero(match)[0]]
    b = b - ref.root_pos[idx[match][0]]
    err = np.linalg.norm(a - b, axis=2)
    missing_kp = len(keypoint_index(ref)) - len(names)
    return {
        "mpjpe_m": float(err.mean()),
        "max_m": float(err.max()),
        "kept": float(match.sum() / ref.n_frames),
        "matched": int(match.sum()),
        "missing_keypoints": missing_kp,
        "rot_err_rad": float(
            np.nanmax(Q.angle_between(out.root_quat[match], ref.root_quat[idx[match]]))
        ),
    }


def score(variants: list[Variant], results: list, arm: str) -> dict:
    rows = []
    for v, r in zip(variants, results, strict=True):
        row = {
            "arm": arm,
            "clip": v.episode.episode_id,
            "kinds": "+".join(v.kinds) or "clean",
            "expected": v.expected,
            "decision": r.decision,
            "reason": r.reason,
            "tool_calls": r.tool_calls,
            "seconds": r.seconds,
            "detected": "+".join(r.detected),
        }
        if r.decision == "accept" and r.episode is not None:
            c = compare(r.episode, reference(v.clean))
            row.update(c)
            ok = c["mpjpe_m"] <= MPJPE_OK_M and c.get("missing_keypoints", 0) == 0
            row["outcome"] = "good_accept" if (v.expected == "accept" and ok) else "bad_accept"
        else:
            row["outcome"] = "correct_reject" if v.expected == "reject" else "wrong_reject"
        rows.append(row)
    n = len(rows)
    outcome = {
        o: sum(r["outcome"] == o for r in rows)
        for o in ("good_accept", "bad_accept", "wrong_reject", "correct_reject")
    }
    correct = outcome["good_accept"] + outcome["correct_reject"]
    det = {}
    for kind, check in KIND_CHECK.items():
        hits = [r for r, v in zip(rows, variants, strict=True) if kind in v.kinds]
        if not hits or check is None:
            continue
        det[kind] = {
            "n": len(hits),
            "detected": sum(check in r["detected"].split("+") for r in hits),
        }
    per_kind = {}
    for kind in KINDS:
        hits = [r for r, v in zip(rows, variants, strict=True) if kind in v.kinds]
        if hits:
            per_kind[kind] = {
                "n": len(hits),
                "correct": sum(r["outcome"] in ("good_accept", "correct_reject") for r in hits),
                "bad_accept": sum(r["outcome"] == "bad_accept" for r in hits),
            }
    clean_rows = [r for r in rows if r["kinds"] == "clean"]
    accepted_good = [r for r in rows if r["outcome"] == "good_accept"]
    return {
        "arm": arm,
        "n": n,
        "correct": correct,
        "accuracy": correct / n,
        "outcomes": outcome,
        "bad_accept_rate": outcome["bad_accept"] / n,
        "clean_controls": {
            "n": len(clean_rows),
            "accepted_good": sum(r["outcome"] == "good_accept" for r in clean_rows),
        },
        "kept_fraction_mean": float(np.mean([r["kept"] for r in accepted_good]))
        if accepted_good
        else None,
        "mpjpe_mm_median_good": float(np.median([r["mpjpe_m"] for r in accepted_good]) * 1000)
        if accepted_good
        else None,
        "tool_calls_mean": float(np.mean([r["tool_calls"] for r in rows])),
        "seconds_total": float(sum(r["seconds"] for r in rows)),
        "detection": det,
        "per_kind": per_kind,
        "rows": rows,
    }


def paired_bootstrap(a: list[bool], b: list[bool], n_boot: int = 10_000, seed: int = 0) -> dict:
    """Difference in accuracy (a - b) over the same variants with a percentile interval."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return {
        "diff": float(a.mean() - b.mean()),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "p_a_better": float((d > 0).mean()),
    }

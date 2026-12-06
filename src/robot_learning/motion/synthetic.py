"""Scripted human trajectories with exact ground truth at any time.

Every motion is a closed-form function of time: joint rotations are axis-angle curves and the
root follows an analytic path. That gives three things the recorded data cannot: an exact
answer for resampling (evaluate the function at the new times), clean clips for the S0 tests,
and performers whose proportions are known exactly (the body scale and limb ratios are inputs).

Skeleton: 20 joints named after the canonical keypoints (``human.KEYPOINTS``), metres, Z up,
X forward, Y left, rest pose standing with arms down.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import quat as Q
from .human import KEYPOINTS
from .schema import Episode

PARENT = {
    "pelvis": None,
    "spine": "pelvis",
    "neck": "spine",
    "head": "neck",
    "left_hip": "pelvis",
    "left_knee": "left_hip",
    "left_ankle": "left_knee",
    "left_toe": "left_ankle",
    "right_hip": "pelvis",
    "right_knee": "right_hip",
    "right_ankle": "right_knee",
    "right_toe": "right_ankle",
    "left_shoulder": "spine",
    "left_elbow": "left_shoulder",
    "left_wrist": "left_elbow",
    "left_hand": "left_wrist",
    "right_shoulder": "spine",
    "right_elbow": "right_shoulder",
    "right_wrist": "right_elbow",
    "right_hand": "right_wrist",
}

# rest offsets of a 1.75 m reference body (metres)
BASE_OFFSETS = {
    "pelvis": (0, 0, 0),
    "spine": (0, 0, 0.30),
    "neck": (0, 0, 0.22),
    "head": (0, 0, 0.12),
    "left_hip": (0, 0.09, -0.07),
    "left_knee": (0, 0, -0.42),
    "left_ankle": (0, 0, -0.41),
    "left_toe": (0.14, 0, -0.06),
    "right_hip": (0, -0.09, -0.07),
    "right_knee": (0, 0, -0.42),
    "right_ankle": (0, 0, -0.41),
    "right_toe": (0.14, 0, -0.06),
    "left_shoulder": (0, 0.18, 0.18),
    "left_elbow": (0, 0, -0.29),
    "left_wrist": (0, 0, -0.26),
    "left_hand": (0, 0, -0.08),
    "right_shoulder": (0, -0.18, 0.18),
    "right_elbow": (0, 0, -0.29),
    "right_wrist": (0, 0, -0.26),
    "right_hand": (0, 0, -0.08),
}
PELVIS_HEIGHT = 0.96  # m, for the reference body
MOTIONS = ("stand", "walk", "reach", "squat_pick", "wave", "turn")


@dataclass(frozen=True)
class Performer:
    subject_id: str
    scale: float = 1.0  # overall body scale against the 1.75 m reference
    arm_ratio: float = 1.0  # extra scale on arm segments
    leg_ratio: float = 1.0


def skeleton(p: Performer) -> tuple[list[str], list[int], np.ndarray]:
    names = list(KEYPOINTS)
    parents = [-1 if PARENT[n] is None else names.index(PARENT[n]) for n in names]
    off = []
    for n in names:
        o = np.array(BASE_OFFSETS[n], dtype=float) * p.scale
        if n.endswith(("elbow", "wrist", "hand")):
            o *= p.arm_ratio
        if n.endswith(("knee", "ankle")):
            o *= p.leg_ratio
        off.append(o)
    return names, parents, np.stack(off)


def _rot(axis: tuple[float, float, float], angle: np.ndarray) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    return Q.exp(np.outer(angle, a / np.linalg.norm(a)))


def pose_at(motion: str, t: np.ndarray, p: Performer, phase: float = 0.0):
    """Root position, root quaternion and local joint quaternions at times ``t`` (s)."""
    t = np.asarray(t, dtype=float)
    n = t.size
    names = list(KEYPOINTS)
    jq = np.tile(Q.IDENTITY, (n, len(names), 1))
    h = PELVIS_HEIGHT * p.scale * p.leg_ratio
    root = np.zeros((n, 3))
    root[:, 2] = h
    yaw = np.zeros(n)
    w = 2 * np.pi * 0.9  # gait / gesture frequency, rad/s
    s = np.sin(w * t + phase)

    def put(name, axis, angle):
        k = names.index(name)
        jq[:, k] = Q.mul(jq[:, k], _rot(axis, angle))

    # a small breathing sway everywhere so no clip is perfectly static
    put("spine", (0, 1, 0), 0.03 * np.sin(1.3 * t + phase))
    if motion == "walk":
        root[:, 0] = 1.1 * p.scale * t
        root[:, 2] = h - 0.02 + 0.02 * np.cos(2 * (w * t + phase))
        put("left_hip", (0, 1, 0), -0.45 * s)
        put("right_hip", (0, 1, 0), 0.45 * s)
        put("left_knee", (0, 1, 0), 0.6 * np.clip(s, 0, None))
        put("right_knee", (0, 1, 0), 0.6 * np.clip(-s, 0, None))
        put("left_shoulder", (0, 1, 0), 0.35 * s)
        put("right_shoulder", (0, 1, 0), -0.35 * s)
        put("left_elbow", (0, 1, 0), -0.3 - 0.1 * s)
        put("right_elbow", (0, 1, 0), -0.3 + 0.1 * s)
    elif motion == "reach":
        r = 0.5 - 0.5 * np.cos(0.8 * t + phase)
        put("right_shoulder", (0, 1, 0), -1.3 * r)
        put("right_elbow", (0, 1, 0), -0.4 * (1 - r))
        put("spine", (0, 1, 0), 0.25 * r)
    elif motion == "squat_pick":
        r = 0.5 - 0.5 * np.cos(0.9 * t + phase)
        root[:, 2] = h - 0.35 * p.scale * r
        for side in ("left", "right"):
            put(f"{side}_hip", (0, 1, 0), -1.1 * r)
            put(f"{side}_knee", (0, 1, 0), 1.6 * r)
            put(f"{side}_ankle", (0, 1, 0), -0.5 * r)
            put(f"{side}_shoulder", (0, 1, 0), -0.9 * r)
        put("spine", (0, 1, 0), 0.4 * r)
    elif motion == "wave":
        put("left_shoulder", (1, 0, 0), -2.4 * np.ones(n))
        put("left_elbow", (0, 1, 0), -0.5 + 0.4 * s)
    elif motion == "turn":
        yaw = 0.9 * t
        put("left_hip", (0, 1, 0), -0.2 * s)
        put("right_hip", (0, 1, 0), 0.2 * s)
    elif motion != "stand":
        raise ValueError(f"unknown motion {motion}")
    root_quat = _rot((0, 0, 1), yaw)
    return root, root_quat, jq


def make_episode(
    motion: str,
    p: Performer,
    *,
    duration_s: float = 4.0,
    fps: float = 30.0,
    phase: float = 0.0,
    session_id: str = "s1",
    split: str = "unassigned",
) -> Episode:
    names, parents, offsets = skeleton(p)
    t = np.arange(int(round(duration_s * fps)) + 1) / fps
    root, rq, jq = pose_at(motion, t, p, phase)
    return Episode(
        episode_id=f"syn-{p.subject_id}-{session_id}-{motion}",
        source="synthetic (motion.synthetic, closed-form)",
        licence="MIT (generated by this repository)",
        consent="not applicable (no human subject)",
        subject_id=p.subject_id,
        session_id=session_id,
        split=split,
        time=t,
        frame_rate_hz=fps,
        coordinate_system={"up": "z", "forward": "x", "handedness": "right", "length_unit": "m"},
        joint_names=names,
        parents=parents,
        offsets=offsets,
        root_pos=root,
        root_quat=rq,
        joint_quat=jq,
        description=f"scripted {motion}, phase {phase:.2f}",
    )


PERFORMERS = [
    Performer("syn01", 1.00, 1.00, 1.00),
    Performer("syn02", 0.92, 1.05, 0.97),
    Performer("syn03", 1.08, 0.96, 1.04),
    Performer("syn04", 0.85, 1.00, 1.00),
    Performer("syn05", 1.02, 1.08, 0.94),
    Performer("syn06", 0.97, 0.94, 1.06),
]

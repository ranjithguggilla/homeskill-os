"""Human skeletons: BVH reading, forward kinematics and the canonical keypoints.

BVH stores, per joint, a rest offset from its parent and Euler channels in the order they are
listed (``Zrotation Yrotation Xrotation`` means R = Rz Ry Rx, intrinsic). The reader keeps the
file's own axes and units and records them in the episode's ``coordinate_system``; conversion to
the robot convention (metres, Z up, X forward) is a separate, logged cleaning step
(``to_robot_frame``) so the raw file can always be reproduced.

Keypoints are the joints retargeting cares about, named once here (``KEYPOINTS``) and looked up
by name in any skeleton through ``JOINT_ALIASES``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import quat as Q
from .schema import Episode

# The CMU BVH conversion uses the ASF unit: 1 unit = 1 / 0.45 inch.
CMU_UNIT_M = 0.0254 / 0.45

# Y-up (BVH) to Z-up, X-forward: new x = old z, new y = old x, new z = old y (a proper rotation)
Y_UP_TO_Z_UP = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

KEYPOINTS = (
    "pelvis",
    "spine",
    "neck",
    "head",
    "left_hip",
    "left_knee",
    "left_ankle",
    "left_toe",
    "right_hip",
    "right_knee",
    "right_ankle",
    "right_toe",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "left_hand",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "right_hand",
)

JOINT_ALIASES = {
    "pelvis": ("Hips", "pelvis"),
    "spine": ("Spine1", "spine3", "spine"),
    "neck": ("Neck", "neck"),
    "head": ("Head", "head"),
    "left_hip": ("LeftUpLeg", "left_hip"),
    "left_knee": ("LeftLeg", "left_knee"),
    "left_ankle": ("LeftFoot", "left_ankle"),
    "left_toe": ("LeftToeBase", "left_foot", "left_toe"),
    "right_hip": ("RightUpLeg", "right_hip"),
    "right_knee": ("RightLeg", "right_knee"),
    "right_ankle": ("RightFoot", "right_ankle"),
    "right_toe": ("RightToeBase", "right_foot", "right_toe"),
    "left_shoulder": ("LeftArm", "left_shoulder"),
    "left_elbow": ("LeftForeArm", "left_elbow"),
    "left_wrist": ("LeftHand", "left_wrist"),
    "left_hand": ("LeftFingerBase", "left_hand"),
    "right_shoulder": ("RightArm", "right_shoulder"),
    "right_elbow": ("RightForeArm", "right_elbow"),
    "right_wrist": ("RightHand", "right_wrist"),
    "right_hand": ("RightFingerBase", "right_hand"),
}

# mirror pairs used by the mapping check and by mirroring augmentation
LEFT_RIGHT = [(a, a.replace("left", "right")) for a in KEYPOINTS if a.startswith("left")]


@dataclass
class BVHJoint:
    name: str
    parent: int
    offset: np.ndarray
    channels: list[str]


def parse_bvh(text: str) -> tuple[list[BVHJoint], float, np.ndarray]:
    """Joints, frame time (s) and the raw channel matrix (frames x channels)."""
    tokens = text.split()
    joints: list[BVHJoint] = []
    stack: list[int] = []
    i = 0
    pending_end = False
    while i < len(tokens):
        t = tokens[i]
        if t in ("ROOT", "JOINT"):
            joints.append(BVHJoint(tokens[i + 1], stack[-1] if stack else -1, np.zeros(3), []))
            i += 2
        elif t == "End":
            pending_end = True
            i += 2
        elif t == "{":
            stack.append(-2 if pending_end else len(joints) - 1)
            pending_end = False
            i += 1
        elif t == "}":
            stack.pop()
            i += 1
        elif t == "OFFSET":
            vals = np.array([float(x) for x in tokens[i + 1 : i + 4]])
            if stack and stack[-1] >= 0:
                joints[stack[-1]].offset = vals
            i += 4
        elif t == "CHANNELS":
            n = int(tokens[i + 1])
            joints[stack[-1]].channels = tokens[i + 2 : i + 2 + n]
            i += 2 + n
        elif t == "MOTION":
            break
        else:
            i += 1
    # the End-site markers pushed -2 on the stack, so a JOINT inside never sees them as parents
    m = re.search(r"Frames:\s*(\d+)\s*Frame Time:\s*([0-9.eE+-]+)", text)
    if m is None:
        raise ValueError("BVH has no MOTION header")
    n_frames, frame_time = int(m.group(1)), float(m.group(2))
    body = text[m.end() :].split()
    n_ch = sum(len(j.channels) for j in joints)
    data = np.array(body[: n_frames * n_ch], dtype=float).reshape(n_frames, n_ch)
    return joints, frame_time, data


def bvh_to_episode(
    path: Path,
    *,
    episode_id: str,
    subject_id: str,
    session_id: str,
    source: str,
    licence: str,
    consent: str,
    length_unit: str,
    split: str = "unassigned",
    skip_frames: int = 0,
    max_seconds: float | None = None,
    description: str = "",
) -> Episode:
    joints, frame_time, data = parse_bvh(Path(path).read_text())
    data = data[skip_frames:]
    if max_seconds is not None:
        data = data[: int(round(max_seconds / frame_time)) + 1]
    n = data.shape[0]
    jq = np.tile(Q.IDENTITY, (n, len(joints), 1))
    root_pos = np.zeros((n, 3))
    col = 0
    for k, j in enumerate(joints):
        rot_ch = [c for c in j.channels if c.endswith("rotation")]
        pos_ch = [c for c in j.channels if c.endswith("position")]
        idx = {c: col + j.channels.index(c) for c in j.channels}
        if pos_ch:
            root_pos = np.stack([data[:, idx[f"{a}position"]] for a in "XYZ"], axis=1)
        if rot_ch:
            order = "".join(c[0] for c in rot_ch)
            ang = np.deg2rad(np.stack([data[:, idx[c]] for c in rot_ch], axis=1))
            jq[:, k] = Q.from_euler(order, ang)
        col += len(j.channels)
    root_quat = jq[:, 0].copy()
    jq[:, 0] = Q.IDENTITY
    return Episode(
        episode_id=episode_id,
        source=source,
        licence=licence,
        consent=consent,
        subject_id=subject_id,
        session_id=session_id,
        split=split,
        time=np.arange(n) * frame_time,
        frame_rate_hz=1.0 / frame_time,
        coordinate_system={
            "up": "y",
            "forward": "z",
            "handedness": "right",
            "length_unit": length_unit,
        },
        joint_names=[j.name for j in joints],
        parents=[j.parent for j in joints],
        offsets=np.stack([j.offset for j in joints]),
        root_pos=root_pos,
        root_quat=root_quat,
        joint_quat=jq,
        description=description,
    )


def forward(ep: Episode) -> tuple[np.ndarray, np.ndarray]:
    """Global joint positions (N, J, 3) and rotations as quaternions (N, J, 4)."""
    n, j = ep.n_frames, ep.n_joints
    gpos = np.zeros((n, j, 3))
    grot = np.zeros((n, j, 4))
    for k, p in enumerate(ep.parents):
        if p < 0:
            grot[:, k] = Q.mul(ep.root_quat, ep.joint_quat[:, k])
            gpos[:, k] = ep.root_pos + Q.rotate(
                ep.root_quat, np.broadcast_to(ep.offsets[k], (n, 3))
            )
        else:
            grot[:, k] = Q.mul(grot[:, p], ep.joint_quat[:, k])
            gpos[:, k] = gpos[:, p] + Q.rotate(grot[:, p], np.broadcast_to(ep.offsets[k], (n, 3)))
    return gpos, grot


def keypoint_index(ep: Episode) -> dict[str, int]:
    """Canonical keypoint name -> joint index (keypoints the skeleton lacks are left out)."""
    names = {n: i for i, n in enumerate(ep.joint_names)}
    out = {}
    for kp in KEYPOINTS:
        for alias in JOINT_ALIASES[kp]:
            if alias in names:
                out[kp] = names[alias]
                break
    return out


def keypoints(ep: Episode) -> dict[str, np.ndarray]:
    gpos, _ = forward(ep)
    return {k: gpos[:, i] for k, i in keypoint_index(ep).items()}


def bone_lengths(ep: Episode) -> np.ndarray:
    """Rest bone length of every joint (distance to its parent), in the episode's unit."""
    return np.linalg.norm(ep.offsets, axis=1)


def standing_height(ep: Episode) -> float:
    """Ankle-to-head chain length from rest offsets (episode unit): a pose-free height proxy."""
    idx = keypoint_index(ep)
    total = 0.0
    for chain_end, chain_start in (("left_ankle", "pelvis"), ("head", "pelvis")):
        k = idx.get(chain_end)
        stop = idx.get(chain_start, 0)
        while k is not None and k > stop:
            total += float(np.linalg.norm(ep.offsets[k]))
            k = ep.parents[k]
    return total


def to_robot_frame(ep: Episode, scale_to_m: float) -> Episode:
    """Rotate to Z up / X forward and scale lengths to metres (a logged cleaning operation)."""
    cs = ep.coordinate_system
    if cs["up"] == "y":
        c = Y_UP_TO_Z_UP
    elif cs["up"] == "z":
        c = np.eye(3)
    else:
        raise ValueError(f"unsupported up axis {cs['up']}")
    cq = Q.from_mat(c[None])[0]
    out = ep.copy()
    out.offsets = ep.offsets @ c.T * scale_to_m
    out.root_pos = ep.root_pos @ c.T * scale_to_m
    out.root_quat = Q.mul(Q.mul(np.broadcast_to(cq, ep.root_quat.shape), ep.root_quat), Q.conj(cq))
    out.joint_quat = Q.mul(
        Q.mul(np.broadcast_to(cq, ep.joint_quat.shape), ep.joint_quat), Q.conj(cq)
    )
    out.coordinate_system = {"up": "z", "forward": "x", "handedness": "right", "length_unit": "m"}
    out.cleaning_log = [*ep.cleaning_log, {"op": "to_robot_frame", "scale_to_m": scale_to_m}]
    return out

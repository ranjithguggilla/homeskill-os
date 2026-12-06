"""AMASS reader, gated until a licence holder runs it against a local copy.

AMASS needs an individual sign-up and its licence forbids redistribution, and turning its
pose parameters into positions needs the SMPL body model's joint template (also licensed). So
this module never downloads anything and refuses to run unless

    HOMESKILL_AMASS_LICENCE=accepted     is set by the person who holds the licence,
    the npz and the joint template are local files they supply, and
    the output goes under runs/ (gitignored), never into the tracked tree.

Input: an AMASS npz (``poses`` (N, >= 66) axis-angle in SMPL joint order, ``trans`` (N, 3),
``mocap_framerate``) and a (22, 3) rest joint template in metres for that subject's body shape.
Output: an episode with the 22 SMPL body joints plus two end joints (``left_hand`` and
``right_hand``) placed 8 cm beyond each wrist along the forearm, because the 22-joint body has
no hand point. AMASS is Z up, Y forward; the reader turns it to this project's X forward.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import quat as Q
from .schema import Episode

SMPL_JOINTS = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar",
    "right_collar", "head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
]  # fmt: skip
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
HAND_M = 0.08
# AMASS: Z up, -Y is forward for most captures; rotate +90 deg about Z so forward becomes +X
TO_X_FORWARD = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


class AmassGateError(PermissionError):
    pass


def _check_gate(out_dir: Path | None) -> None:
    if os.environ.get("HOMESKILL_AMASS_LICENCE") != "accepted":
        raise AmassGateError(
            "set HOMESKILL_AMASS_LICENCE=accepted only if you hold an AMASS licence"
        )
    if out_dir is not None:
        parts = Path(out_dir).resolve().parts
        if "runs" not in parts:
            raise AmassGateError("AMASS-derived files may only be written under runs/ (gitignored)")


def read(
    npz_path: Path,
    template: np.ndarray,
    *,
    subject_id: str,
    session_id: str,
    out_dir: Path | None = None,
) -> Episode:
    _check_gate(out_dir)
    d = np.load(npz_path)
    poses = d["poses"][:, : 22 * 3].reshape(-1, 22, 3)
    trans = d["trans"]
    fps = float(d["mocap_framerate"])
    n = poses.shape[0]
    jq = Q.exp(poses)  # local rotations, root rotation at joint 0
    template = np.asarray(template, dtype=float)
    offsets = np.zeros((24, 3))
    for k, p in enumerate(SMPL_PARENTS):
        offsets[k] = template[k] - (template[p] if p >= 0 else 0.0)
    for k, wrist, elbow in ((22, 20, 18), (23, 21, 19)):
        v = template[wrist] - template[elbow]
        offsets[k] = HAND_M * v / np.linalg.norm(v)
    c = Q.from_mat(TO_X_FORWARD[None])[0]
    cn = np.broadcast_to(c, (n, 4))
    root_quat = Q.mul(Q.mul(cn, jq[:, 0]), Q.conj(cn))
    local = np.concatenate([jq, np.tile(Q.IDENTITY, (n, 2, 1))], axis=1)
    local[:, 0] = Q.IDENTITY
    # the template is in the original frame: rotate offsets so the rest pose faces +X, and
    # conjugate the local rotations the same way
    offsets = offsets @ TO_X_FORWARD.T
    cc = np.broadcast_to(c, local.shape)
    local = Q.mul(Q.mul(cc, local), Q.conj(cc))
    root_pos = (trans + template[0]) @ TO_X_FORWARD.T
    offsets[0] = 0.0
    return Episode(
        episode_id=f"amass-{Path(npz_path).stem}",
        source=f"AMASS {Path(npz_path).name} (local copy, not redistributed)",
        licence="AMASS licence held by the person who ran the reader; no redistribution",
        consent="as recorded by the original AMASS sub-dataset",
        subject_id=subject_id,
        session_id=session_id,
        split="unassigned",
        time=np.arange(n) / fps,
        frame_rate_hz=fps,
        coordinate_system={"up": "z", "forward": "x", "handedness": "right", "length_unit": "m"},
        joint_names=[*SMPL_JOINTS, "left_hand", "right_hand"],
        parents=[*SMPL_PARENTS, 20, 21],
        offsets=offsets,
        root_pos=root_pos,
        root_quat=root_quat,
        joint_quat=local,
    )

"""Resampling motion clips to a new frame rate, translations and rotations handled separately.

Translations are interpolated per axis (linear, or a natural cubic spline). Rotations live on
SO(3), so they are interpolated with slerp between neighbouring keyframes (SciPy's ``Slerp``,
which takes the short arc). Two common shortcuts are kept as baselines so the difference is
measured rather than asserted:

    nlerp_naive   lerp the four quaternion components, then normalise, without first making
                  neighbouring quaternions agree in sign; across a q -> -q flip it swings
                  through the long way round
    euler         lerp the joints' Euler angles (XYZ), which wraps at +-pi and is not uniform

Downsampling can alias fast motion; ``prefilter="butter"`` applies a zero-phase 4th-order
Butterworth low-pass at 80 % of the new Nyquist frequency to positions and to sign-aligned
quaternion components (renormalised) before decimation. That approximation is fine for the
small per-frame rotations of 120 Hz capture and is measured in the step-six report.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation, Slerp

from . import quat as Q
from .schema import Episode

ROT_METHODS = ("slerp", "nlerp_naive", "euler")
POS_METHODS = ("linear", "cubic")


def _interp_pos(t: np.ndarray, x: np.ndarray, tn: np.ndarray, method: str) -> np.ndarray:
    if method == "cubic":
        return CubicSpline(t, x, axis=0, bc_type="natural")(tn)
    return np.stack([np.interp(tn, t, x[:, d]) for d in range(x.shape[1])], axis=1)


def _interp_rot(t: np.ndarray, q: np.ndarray, tn: np.ndarray, method: str) -> np.ndarray:
    if method == "slerp":
        return Q.from_scipy(Slerp(t, Q.to_scipy(Q.normalize(q)))(tn))
    if method == "nlerp_naive":
        out = np.stack([np.interp(tn, t, q[:, d]) for d in range(4)], axis=1)
        return Q.normalize(out)
    if method == "euler":
        e = Q.to_scipy(Q.normalize(q)).as_euler("XYZ")
        en = np.stack([np.interp(tn, t, e[:, d]) for d in range(3)], axis=1)
        return Q.from_scipy(Rotation.from_euler("XYZ", en))
    raise ValueError(method)


def lowpass(ep: Episode, cutoff_hz: float, order: int = 4) -> Episode:
    fs = ep.frame_rate_hz
    if cutoff_hz >= 0.5 * fs or ep.n_frames < 3 * (order + 1):
        return ep.copy()
    b, a = butter(order, cutoff_hz / (0.5 * fs))
    out = ep.copy()
    out.root_pos = filtfilt(b, a, ep.root_pos, axis=0)
    out.root_quat = Q.normalize(filtfilt(b, a, Q.hemisphere_align(ep.root_quat), axis=0))
    out.joint_quat = Q.normalize(filtfilt(b, a, Q.hemisphere_align(ep.joint_quat), axis=0))
    out.cleaning_log = [*ep.cleaning_log, {"op": "lowpass", "cutoff_hz": cutoff_hz, "order": order}]
    return out


def resample(
    ep: Episode,
    target_hz: float,
    rot: str = "slerp",
    pos: str = "linear",
    prefilter: str = "none",
    times: np.ndarray | None = None,
) -> Episode:
    """New clip on a uniform grid at ``target_hz`` (or at explicit ``times``) inside the clip."""
    src = ep
    if prefilter == "butter" and target_hz < ep.frame_rate_hz:
        src = lowpass(ep, 0.8 * 0.5 * target_hz)
    t = src.time
    if times is None:
        n = int(np.floor((t[-1] - t[0]) * target_hz + 1e-9)) + 1
        tn = t[0] + np.arange(n) / target_hz
    else:
        tn = np.asarray(times, dtype=float)
    out = ep.copy()
    out.time = tn
    out.frame_rate_hz = float(target_hz)
    out.root_pos = _interp_pos(t, src.root_pos, tn, pos)
    out.root_quat = _interp_rot(t, src.root_quat, tn, rot)
    jq = np.zeros((len(tn), ep.n_joints, 4))
    for j in range(ep.n_joints):
        jq[:, j] = _interp_rot(t, src.joint_quat[:, j], tn, rot)
    out.joint_quat = jq
    out.valid = np.ones((len(tn), ep.n_joints), dtype=bool)
    for name in ("camera_frames", "object_pose", "contacts", "actions"):
        setattr(out, name, None)  # these need their own rules; the clips here carry none
    out.cleaning_log = [
        *ep.cleaning_log,
        {"op": "resample", "target_hz": target_hz, "rot": rot, "pos": pos, "prefilter": prefilter},
    ]
    return out

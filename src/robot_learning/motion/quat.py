"""Quaternion helpers in MuJoCo order (w, x, y, z), vectorised over leading axes.

SciPy's ``Rotation`` uses (x, y, z, w); the two converters here are the only place the order
changes, so every array that leaves this module is (w, x, y, z).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def to_scipy(q: np.ndarray) -> Rotation:
    q = np.asarray(q, dtype=float)
    return Rotation.from_quat(q.reshape(-1, 4)[:, [1, 2, 3, 0]])


def from_scipy(r: Rotation, shape: tuple[int, ...] | None = None) -> np.ndarray:
    q = r.as_quat().reshape(-1, 4)[:, [3, 0, 1, 2]]
    return q.reshape((*shape, 4)) if shape is not None else q


def normalize(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.where(n > 0, n, 1.0)


def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def conj(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors ``v`` (..., 3) by unit quaternions ``q`` (..., 4)."""
    w = q[..., :1]
    u = q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def to_mat(q: np.ndarray) -> np.ndarray:
    shape = q.shape[:-1]
    return to_scipy(normalize(q)).as_matrix().reshape((*shape, 3, 3))


def from_mat(m: np.ndarray) -> np.ndarray:
    shape = m.shape[:-2]
    return from_scipy(Rotation.from_matrix(m.reshape(-1, 3, 3)), shape)


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation angle (rad) between unit quaternions, sign-invariant."""
    d = np.abs(np.sum(normalize(a) * normalize(b), axis=-1))
    return 2.0 * np.arccos(np.clip(d, -1.0, 1.0))


def hemisphere_align(q: np.ndarray, axis: int = 0) -> np.ndarray:
    """Flip signs along ``axis`` so consecutive quaternions have a positive dot product.

    q and -q are the same rotation; interpolating or filtering components without this step
    sends the interpolant through the long way round.
    """
    q = np.moveaxis(np.array(q, dtype=float), axis, 0)
    for i in range(1, q.shape[0]):
        d = np.sum(q[i] * q[i - 1], axis=-1, keepdims=True)
        q[i] = np.where(d < 0, -q[i], q[i])
    return np.moveaxis(q, 0, axis)


def from_euler(order: str, angles_rad: np.ndarray) -> np.ndarray:
    """Intrinsic rotations in the given axis order (upper-case letters, as in BVH channels)."""
    shape = angles_rad.shape[:-1]
    r = Rotation.from_euler(order.upper(), angles_rad.reshape(-1, len(order)))
    return from_scipy(r, shape)


def log(q: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of each quaternion."""
    shape = q.shape[:-1]
    return to_scipy(normalize(q)).as_rotvec().reshape((*shape, 3))


def exp(v: np.ndarray) -> np.ndarray:
    shape = v.shape[:-1]
    return from_scipy(Rotation.from_rotvec(v.reshape(-1, 3)), shape)

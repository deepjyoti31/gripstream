"""Rotation formats and conversions (NumPy, float64 inside).

Formats, each a vector per sample:

    quat_xyzw   4  unit quaternion, scalar last (ROS, SciPy, robosuite)
    quat_wxyz   4  unit quaternion, scalar first (MuJoCo)
    euler_xyz   3  roll, pitch, yaw about the fixed x, y, z axes (R = Rz(yaw) Ry(pitch) Rx(roll),
                   URDF's rpy)
    axis_angle  3  rotation vector (axis times angle in radians)
    rot6d       6  first two columns of the rotation matrix (Zhou et al. 2019), continuous
    matrix      9  the rotation matrix, row-major

Every conversion goes through rotation matrices. Converting to a quaternion gives the one with
a non-negative scalar part. An all-zero quaternion or rot6d vector (a masked component) reads
as the identity.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

ROTATION_FORMATS = {
    "quat_xyzw": 4,
    "quat_wxyz": 4,
    "euler_xyz": 3,
    "axis_angle": 3,
    "rot6d": 6,
    "matrix": 9,
}

F64 = npt.NDArray[np.float64]


def rotation_size(fmt: str) -> int:
    """Vector length of a rotation format."""
    if fmt not in ROTATION_FORMATS:
        raise ValueError(f"unknown rotation format {fmt!r}; one of {sorted(ROTATION_FORMATS)}")
    return ROTATION_FORMATS[fmt]


def quat_to_matrix(q: Any, scalar_first: bool = False) -> F64:
    """(..., 4) quaternions to (..., 3, 3) matrices (normalised first)."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    unit = np.array([1.0, 0, 0, 0]) if scalar_first else np.array([0, 0, 0, 1.0])
    q = np.where(n == 0, unit, q / np.where(n == 0, 1.0, n))  # all zeros: the identity
    if scalar_first:
        w, x, y, z = np.moveaxis(q, -1, 0)
    else:
        x, y, z, w = np.moveaxis(q, -1, 0)
    r = np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    )  # fmt: skip
    return r.reshape(*q.shape[:-1], 3, 3)


def matrix_to_quat(r: Any, scalar_first: bool = False) -> F64:
    """(..., 3, 3) matrices to (..., 4) quaternions with w >= 0 (Shepperd's method)."""
    r = np.asarray(r, dtype=np.float64)
    m = r.reshape(-1, 3, 3)
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    cands = np.stack(
        [
            np.stack([m21 - m12, m02 - m20, m10 - m01, 1 + tr], -1),
            np.stack([1 + m00 - m11 - m22, m01 + m10, m02 + m20, m21 - m12], -1),
            np.stack([m01 + m10, 1 - m00 + m11 - m22, m12 + m21, m02 - m20], -1),
            np.stack([m02 + m20, m12 + m21, 1 - m00 - m11 + m22, m10 - m01], -1),
        ],
        axis=1,
    )  # (N, 4 candidates, xyzw)
    diag = np.stack([tr, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], -1)
    best = np.argmax(diag, axis=-1)
    q = cands[np.arange(m.shape[0]), best]
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    q *= np.where(q[:, 3:4] < 0, -1.0, 1.0)
    q = q.reshape(*r.shape[:-2], 4)
    out: F64 = q[..., [3, 0, 1, 2]] if scalar_first else q
    return out


def euler_to_matrix(e: Any) -> F64:
    """(..., 3) roll, pitch, yaw (fixed x, y, z axes) to matrices: Rz(yaw) Ry(pitch) Rx(roll)."""
    e = np.asarray(e, dtype=np.float64)
    cr, cp, cy = np.cos(e[..., 0]), np.cos(e[..., 1]), np.cos(e[..., 2])
    sr, sp, sy = np.sin(e[..., 0]), np.sin(e[..., 1]), np.sin(e[..., 2])
    r = np.stack(
        [
            cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
            sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
            -sp, cp * sr, cp * cr,
        ],
        axis=-1,
    )  # fmt: skip
    return r.reshape(*e.shape[:-1], 3, 3)


def matrix_to_euler(r: Any) -> F64:
    """Matrices to roll, pitch, yaw (the inverse of `euler_to_matrix`, pitch in [-pi/2, pi/2])."""
    r = np.asarray(r, dtype=np.float64)
    pitch = np.arcsin(np.clip(-r[..., 2, 0], -1.0, 1.0))
    roll = np.arctan2(r[..., 2, 1], r[..., 2, 2])
    yaw = np.arctan2(r[..., 1, 0], r[..., 0, 0])
    return np.stack([roll, pitch, yaw], axis=-1)


def axis_angle_to_matrix(v: Any) -> F64:
    """(..., 3) rotation vectors to matrices (Rodrigues)."""
    v = np.asarray(v, dtype=np.float64)
    theta = np.linalg.norm(v, axis=-1)
    small = theta < 1e-12
    axis = v / np.where(small, 1.0, theta)[..., None]
    x, y, z = np.moveaxis(axis, -1, 0)
    c, s = np.cos(theta), np.sin(theta)
    t = 1 - c
    r = np.stack(
        [
            c + x * x * t, x * y * t - z * s, x * z * t + y * s,
            y * x * t + z * s, c + y * y * t, y * z * t - x * s,
            z * x * t - y * s, z * y * t + x * s, c + z * z * t,
        ],
        axis=-1,
    ).reshape(*v.shape[:-1], 3, 3)  # fmt: skip
    return np.where(small[..., None, None], np.eye(3), r)


def matrix_to_axis_angle(r: Any) -> F64:
    """Matrices to rotation vectors (angle in [0, pi]), through the quaternion."""
    q = matrix_to_quat(r)  # w >= 0
    xyz, w = q[..., :3], np.clip(q[..., 3], -1.0, 1.0)
    s = np.linalg.norm(xyz, axis=-1)
    angle = 2 * np.arctan2(s, w)
    scale = np.where(s < 1e-12, 2.0, angle / np.where(s < 1e-12, 1.0, s))
    vec: F64 = xyz * scale[..., None]
    return vec


def rot6d_to_matrix(d: Any) -> F64:
    """(..., 6) first two columns to matrices (Gram-Schmidt, as Zhou et al.)."""
    d = np.asarray(d, dtype=np.float64)
    zero = np.linalg.norm(d, axis=-1, keepdims=True) == 0  # a masked (all-zero) rotation
    d = np.where(zero, np.array([1.0, 0, 0, 0, 1, 0]), d)
    a1, a2 = d[..., 0:3], d[..., 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    a2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = a2 / np.linalg.norm(a2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def to_matrix(x: Any, fmt: str) -> F64:
    """Rotations in format `fmt`, shape (..., size), to (..., 3, 3) matrices."""
    rotation_size(fmt)
    x = np.asarray(x, dtype=np.float64)
    if fmt == "quat_xyzw":
        return quat_to_matrix(x)
    if fmt == "quat_wxyz":
        return quat_to_matrix(x, scalar_first=True)
    if fmt == "euler_xyz":
        return euler_to_matrix(x)
    if fmt == "axis_angle":
        return axis_angle_to_matrix(x)
    if fmt == "rot6d":
        return rot6d_to_matrix(x)
    out: F64 = x.reshape(*x.shape[:-1], 3, 3)
    return out


def from_matrix(r: Any, fmt: str) -> F64:
    """(..., 3, 3) matrices to format `fmt`."""
    rotation_size(fmt)
    r = np.asarray(r, dtype=np.float64)
    if fmt == "quat_xyzw":
        return matrix_to_quat(r)
    if fmt == "quat_wxyz":
        return matrix_to_quat(r, scalar_first=True)
    if fmt == "euler_xyz":
        return matrix_to_euler(r)
    if fmt == "axis_angle":
        return matrix_to_axis_angle(r)
    if fmt == "rot6d":
        return np.concatenate([r[..., :, 0], r[..., :, 1]], axis=-1)
    flat: F64 = r.reshape(*r.shape[:-2], 9)
    return flat


def convert(x: Any, src: str, dst: str) -> F64:
    """Rotations from format `src` to `dst` (float64)."""
    if src == dst:
        return np.asarray(x, dtype=np.float64)
    if {src, dst} == {"quat_xyzw", "quat_wxyz"}:  # a reorder keeps the sign
        x = np.asarray(x, dtype=np.float64)
        out: F64 = x[..., [3, 0, 1, 2]] if dst == "quat_wxyz" else x[..., [1, 2, 3, 0]]
        return out
    return from_matrix(to_matrix(x, src), dst)

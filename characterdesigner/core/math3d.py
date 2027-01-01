"""Small vector helpers."""

from __future__ import annotations

import numpy as np


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def smoothstep(low: float, high: float, x: np.ndarray) -> np.ndarray:
    s = np.clip((np.asarray(x, float) - low) / (high - low), 0, 1)
    return s * s * (3 - 2 * s)


def lerp(a, b, t):
    return a + (b - a) * t


def spow(x: np.ndarray, exponent) -> np.ndarray:
    return np.sign(x) * np.abs(x) ** exponent


def rotation(axis: np.ndarray, degrees: float) -> np.ndarray:
    x, y, z = unit(axis)
    a = np.radians(degrees)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def euler(x: float, y: float, z: float) -> np.ndarray:
    """Rotate around the world axes, first x, then y, then z (degrees)."""
    return rotation([0, 0, 1], z) @ rotation([0, 1, 0], y) @ rotation([1, 0, 0], x)


def quaternion(m: np.ndarray) -> np.ndarray:
    """Rotation matrix to x, y, z, w."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(m).as_quat()


def curve(points: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Smooth curve through points (Catmull-Rom), parameter 0 to 1."""
    points = np.asarray(points, float)
    if len(points) == 2:
        t = np.asarray(at, float)[:, None]
        return points[0] * (1 - t) + points[1] * t
    padded = np.concatenate([[2 * points[0] - points[1]], points, [2 * points[-1] - points[-2]]])
    x = np.clip(np.asarray(at, float), 0, 1) * (len(points) - 1)
    i = np.minimum(x.astype(int), len(points) - 2)
    t = (x - i)[:, None]
    p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
    return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)


def interpolate(x: np.ndarray, xs: list, ys: list) -> np.ndarray:
    """Smooth interpolation without overshoot."""
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(xs, ys, extrapolate=False)(np.clip(x, xs[0], xs[-1]))


def frames(path: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tangent, side and up along a path without twisting."""
    tangent = unit(np.gradient(path, axis=0))
    side, ups = np.zeros_like(path), np.zeros_like(path)
    current = np.asarray(up, float)
    for i, t in enumerate(tangent):
        current = unit(current - t * (current @ t))
        ups[i], side[i] = current, np.cross(current, t)
    return tangent, side, ups

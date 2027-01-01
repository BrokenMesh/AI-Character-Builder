"""Soft random patterns in space."""

from __future__ import annotations

import numpy as np


def _hash(i: np.ndarray, seed: int) -> np.ndarray:
    n = (i[..., 0] * 374761393 + i[..., 1] * 668265263 + i[..., 2] * 1274126177 + seed * 144665) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


def noise(p: np.ndarray, seed: int = 0) -> np.ndarray:
    """Smooth values from 0 to 1, one bump per unit."""
    base = np.floor(p).astype(np.int64)
    f = p - base
    f = f * f * (3 - 2 * f)
    result = np.zeros(len(p))
    for corner in range(8):
        step = np.array([corner & 1, corner >> 1 & 1, corner >> 2 & 1])
        weight = np.prod(np.where(step, f, 1 - f), axis=1)
        result += weight * _hash(base + step, seed)
    return result


def layered(p: np.ndarray, octaves: int = 3, seed: int = 0) -> np.ndarray:
    total, weight, result = 0.0, 1.0, np.zeros(len(p))
    for i in range(octaves):
        result += noise(p * 2 ** i, seed + i) * weight
        total += weight
        weight *= 0.5
    return result / total

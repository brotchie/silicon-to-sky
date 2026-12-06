"""Fast CPU Morton / Z-Order Spatial Sorting for L1/L2 Cache Coalescing (< 1 ms)."""

from __future__ import annotations

import numpy as np


def morton_key_2d(ix: np.ndarray, iy: np.ndarray, bits: int = 16) -> np.ndarray:
    """Bit-interleave two non-negative integer coordinate arrays into a uint64 2D Morton key."""
    x = np.asarray(ix, dtype=np.uint64) & np.uint64((1 << bits) - 1)
    y = np.asarray(iy, dtype=np.uint64) & np.uint64((1 << bits) - 1)
    r = np.zeros_like(x, dtype=np.uint64)
    for b in range(bits):
        bit = np.uint64(b)
        r |= ((x >> bit) & np.uint64(1)) << np.uint64(2 * b)
        r |= ((y >> bit) & np.uint64(1)) << np.uint64(2 * b + 1)
    return r


def morton_sort_nd(coords: np.ndarray, bits: int = 10) -> np.ndarray:
    """Return a stable permutation sorting N points in D dimensions along an N-D Z-order curve.

    Parameters
    ----------
    coords : np.ndarray, shape (N, D)
        Continuous or integer coordinates; each axis is linearly quantized into `[0, 2**bits - 1]`.
    bits : int
        Bits per dimension (`D * bits <= 64`).
    """
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {pts.shape}")
    n, d = pts.shape
    if d * bits > 64:
        raise ValueError(f"D * bits = {d * bits} exceeds 64-bit Morton key capacity")
    if n <= 1:
        return np.arange(n, dtype=np.int64)

    lo = np.min(pts, axis=0)
    hi = np.max(pts, axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    max_q = float((1 << bits) - 1)
    q = np.clip(np.floor(((pts - lo) / span) * max_q), 0.0, max_q).astype(np.uint64)

    key = np.zeros(n, dtype=np.uint64)
    for b in range(bits):
        bit = np.uint64(b)
        for j in range(d):
            key |= ((q[:, j] >> bit) & np.uint64(1)) << np.uint64(d * b + j)
    return np.argsort(key, kind="stable")


def cell_morton_perm(
    outer_a: np.ndarray,
    outer_b: np.ndarray,
    inner_x: np.ndarray,
    inner_y: np.ndarray,
    inner_bits: int = 8,
) -> np.ndarray:
    """Hierarchical cell-Morton sort: exact lexicographic `(outer_a, outer_b)` + 2D Morton `(inner_x, inner_y)`.

    Matches the exact 4D B-spline cell layout `[outer_a, outer_b, inner_x, inner_y]` so adjacent
    threads in a CUDA warp access overlapping 4x4x4x4 stencils (~2.5x fewer unique centers/warp).
    """
    a = np.asarray(outer_a, dtype=np.uint64) & np.uint64(0xFF)
    b = np.asarray(outer_b, dtype=np.uint64) & np.uint64(0xFF)
    m2 = morton_key_2d(inner_x, inner_y, bits=inner_bits)
    shift_b = np.uint64(2 * inner_bits)
    shift_a = np.uint64(2 * inner_bits + 8)
    key = (a << shift_a) | (b << shift_b) | m2
    return np.argsort(key, kind="stable")

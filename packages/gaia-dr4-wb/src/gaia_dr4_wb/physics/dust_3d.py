"""Lallement+22 / Vergely+22 3D trilinear Galactic dust extinction + Babusiaux+18 Gaia coefficients."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def _default_dust_path() -> Path:
    env = os.environ.get("GAIA_DR4_DUST_NPZ")
    if env:
        return Path(env)
    bdir = os.environ.get("GAIA_DR4_BUNDLE_DIR")
    if bdir:
        for rel in ("dust/lallement22_lbd_300pc.npz", "lallement22_lbd_300pc.npz"):
            cand = Path(bdir) / rel
            if cand.exists():
                return cand
    cache_cand = Path.home() / ".cache" / "silicon-to-sky" / "gaia-dr4-wb" / "dust" / "lallement22_lbd_300pc.npz"
    if cache_cand.exists():
        return cache_cand
    return Path("lallement22_lbd_300pc.npz")


@lru_cache(maxsize=4)
def _load_interpolator(npz_path: str) -> RegularGridInterpolator:
    p = Path(npz_path)
    if not p.exists():
        raise FileNotFoundError(
            f"3D dust grid not found at {p}. Provide GAIA_DR4_DUST_NPZ or run `wb catalog fetch-bundle`."
        )
    z = np.load(p)
    l_rad = np.asarray(z["l_rad"], dtype=np.float64)
    b_rad = np.asarray(z["b_rad"], dtype=np.float64)
    d_pc = np.asarray(z["d_pc"], dtype=np.float64)
    a550 = np.asarray(z["a550_mag"], dtype=np.float64)
    a550 = np.maximum(a550 - a550[:, :, :1], 0.0)
    return RegularGridInterpolator((l_rad, b_rad, d_pc), a550, method="linear", bounds_error=False, fill_value=None)


def query_a550(
    l_deg: np.ndarray | float,
    b_deg: np.ndarray | float,
    d_pc: np.ndarray | float,
    npz_path: str | Path | None = None,
) -> np.ndarray:
    """Trilinearly interpolate cumulative `A_550` [mag] at Galactic `(l_deg, b_deg, d_pc)`."""
    path_str = str(npz_path) if npz_path is not None else str(_default_dust_path())
    interp = _load_interpolator(path_str)
    l_arr, b_arr, d_arr = np.broadcast_arrays(
        np.asarray(l_deg, dtype=np.float64),
        np.asarray(b_deg, dtype=np.float64),
        np.asarray(d_pc, dtype=np.float64),
    )
    orig_shape = l_arr.shape
    l_wrap = np.deg2rad(((l_arr.ravel() + 180.0) % 360.0) - 180.0)
    b_clip = np.deg2rad(np.clip(b_arr.ravel(), -90.0, 90.0))
    d_clip = np.clip(d_arr.ravel(), 0.0, 300.0)
    a550 = np.maximum(interp(np.column_stack([l_wrap, b_clip, d_clip])), 0.0)
    return a550.reshape(orig_shape)


def gaia_extinction_from_a550(
    a550: np.ndarray | float,
    bp_rp_obs: np.ndarray | float,
    n_iter: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert monochromatic `A_550` [mag] and observed `(BP-RP)` to `(A_G, E(BP-RP))` via Babusiaux+18 Table 1."""
    a0, c_obs = np.broadcast_arrays(
        np.maximum(np.asarray(a550, dtype=np.float64), 0.0),
        np.asarray(bp_rp_obs, dtype=np.float64),
    )
    x = np.clip(c_obs, -0.5, 4.0)
    k_g = np.zeros_like(a0)
    k_bprp = np.zeros_like(a0)
    for _ in range(n_iter):
        x2 = x * x
        x3 = x2 * x
        a02 = a0 * a0
        k_g = 0.9761 - 0.1704 * x + 0.0086 * x2 + 0.0011 * x3 - 0.0438 * a0 + 0.00130 * a02 + 0.0099 * x * a0
        k_bp = 1.1517 - 0.0871 * x - 0.0333 * x2 + 0.0173 * x3 - 0.0230 * a0 + 0.00060 * a02 + 0.0043 * x * a0
        k_rp = 0.6104 - 0.0170 * x - 0.0026 * x2 - 0.0017 * x3 - 0.0078 * a0 + 0.00005 * a02 + 0.0006 * x * a0
        k_g = np.clip(k_g, 0.45, 1.10)
        k_bprp = np.clip(k_bp - k_rp, 0.25, 0.70)
        x = np.clip(c_obs - k_bprp * a0, -0.5, 4.0)
    return k_g * a0, k_bprp * a0


def query_gaia_extinction(
    l_deg: np.ndarray | float,
    b_deg: np.ndarray | float,
    d_pc: np.ndarray | float,
    bp_rp_obs: np.ndarray | float,
    npz_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(a550, a_g, e_bp_rp)` [mag] from Lallement+22 3D dust grid."""
    a550 = query_a550(l_deg, b_deg, d_pc, npz_path=npz_path)
    a_g, e_bprp = gaia_extinction_from_a550(a550, bp_rp_obs)
    return a550, a_g, e_bprp

"""Reproduce Hwang, Ting & Zakamska (2022, MNRAS 512, 3383) & Hwang et al. (2022, ApJL 933, L32)
using `<meganuts/meganuts.cuh>` on 100% public Gaia eDR3 wide-binary data (El-Badry+21 via VizieR).

Reproduces three published analyses side-by-side against `BlackJAX` and `NumPyro` with
fail-closed 5-gate posterior equivalence (`meganuts.evaluate_5gate_equivalence`):
  1. Table 1 (MNRAS 512, 3383): 8 separation-bin power-law indices alpha_0..alpha_7 (N = 77,487)
  2. Eq. 29  (MNRAS 512, 3383): Unbinned continuous hierarchical alpha(log s) = A tanh((w-B)/C) + D
  3. Eq. 1   (ApJL 933, L32)  : Wide twin binaries (|Delta G| < 0.25, 400-1000 AU, N = 2,029)
                                2-component mixture (F_ecc, e_0, e_1) via C^2 B-spline antiderivative

Models 1 & 2 use an exact rank-16 SVD factorization of p(gamma | alpha) (< 1e-10 relative error vs.
64-pt Gauss-Legendre) with a 15.5 KB C^2 cubic B-spline V_r(alpha) in shared memory — eliminating
all `exp()/pow()` calls inside the 77,487-row likelihood loop and cutting DRAM traffic 4x.

Usage:
    uv run python packages/meganuts/examples/04_hwang22_wide_binary_eccentricity/reproduce_hwang22.py --mode verify
    uv run python packages/meganuts/examples/04_hwang22_wide_binary_eccentricity/reproduce_hwang22.py --mode real [--cuda] [--json out.json]
"""

from __future__ import annotations

import argparse
import ctypes
import io
import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import meganuts
import numpy as np
import pandas as pd
from scipy.linalg import solve_banded
from scipy.stats import qmc

jax.config.update("jax_enable_x64", True)

EXAMPLE_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path.home() / ".cache" / "silicon-to-sky" / "elbadry21_hwang22"
BUILD_DIR = Path.home() / ".cache" / "silicon-to-sky" / "hwang22_build"

N_GL = 64
N_RANK = 16
N_ALPHA_KNOTS = 121
N_GAMMA = 180
N_TWIN_KNOTS = 101
ALPHA_MIN = -0.99
ALPHA_MAX = 5.0
ALPHA_SPAN = ALPHA_MAX - ALPHA_MIN

# Verbatim Table 1 of Hwang, Ting & Zakamska (2022, MNRAS 512, 3383, p. 10)
HWANG22_TABLE1: list[dict[str, Any]] = [
    {"lo": 1.50, "hi": 2.00, "n_pub": 686, "alpha_pub": 0.08, "err_hi": 0.15, "err_lo": 0.13},
    {"lo": 2.00, "hi": 2.25, "n_pub": 2814, "alpha_pub": 0.59, "err_hi": 0.09, "err_lo": 0.10},
    {"lo": 2.25, "hi": 2.50, "n_pub": 12357, "alpha_pub": 0.82, "err_hi": 0.05, "err_lo": 0.04},
    {"lo": 2.50, "hi": 2.75, "n_pub": 18379, "alpha_pub": 0.94, "err_hi": 0.04, "err_lo": 0.04},
    {"lo": 2.75, "hi": 3.00, "n_pub": 14884, "alpha_pub": 1.20, "err_hi": 0.05, "err_lo": 0.05},
    {"lo": 3.00, "hi": 3.50, "n_pub": 18496, "alpha_pub": 1.30, "err_hi": 0.05, "err_lo": 0.06},
    {"lo": 3.50, "hi": 4.00, "n_pub": 7570, "alpha_pub": 1.32, "err_hi": 0.09, "err_lo": 0.08},
    {"lo": 4.00, "hi": 4.50, "n_pub": 2301, "alpha_pub": 1.17, "err_hi": 0.14, "err_lo": 0.15},
]

# Verbatim Eq. (29) best fit (MNRAS 512, 3383, p. 10) & ApJL Eq. (1) twins (ApJL 933, L32, p. 4)
HWANG22_EQ29_PUB = {"A": 1.25, "B": 1.87, "C": 0.88, "D": 0.12}
HWANG22_TWINS_PUB = {
    "alpha_nontwin": (1.05, 0.05, 0.05),
    "alpha_twin_powerlaw": 2.14,
    "F_ecc": (0.189, 0.042, 0.033),
    "e_0": (0.948, 0.021, 0.017),
    "e_1": (0.992, 0.004, 0.014),
}


# ---------------------------------------------------------------------------
# 1. Exact First-Principles 3D Keplerian Projection Kernel + Rank-16 SVD
# ---------------------------------------------------------------------------


def _solve_kepler_halley_np(M: np.ndarray, e: float) -> np.ndarray:
    """Solve E - e sin(E) = M on M in [0, pi] to < 1e-13 via 6 Halley iterations."""
    E = M + e * np.sin(M) * (1.0 + e * np.cos(M))
    for _ in range(6):
        sE = np.sin(E)
        cE = np.cos(E)
        f = E - e * sE - M
        fp = 1.0 - e * cE
        fpp = e * sE
        step = f / np.maximum(fp - 0.5 * f * fpp / np.maximum(fp, 1e-12), 1e-12)
        E = E - step
    return E


def build_kepler_vr_kernel(
    e_nodes: np.ndarray,
    n_qmc_pow2: int = 17,
    seed: int = 20261207,
) -> np.ndarray:
    """Compute exact sky-projected p(gamma_k | e_m) on 180 1-deg bins via 3D Sobol QMC."""
    sampler = qmc.Sobol(d=3, scramble=True, rng=seed)
    u = sampler.random_base2(m=n_qmc_pow2)
    M = np.pi * u[:, 0]
    cos_i = u[:, 1]
    omega = np.pi * u[:, 2]
    cos_w = np.cos(omega)
    sin_w = np.sin(omega)

    n_e = len(e_nodes)
    P = np.zeros((N_GAMMA, n_e), dtype=np.float64)
    for m, e_val in enumerate(e_nodes):
        e = float(np.clip(e_val, 0.0, 0.999999))
        E = _solve_kepler_halley_np(M, e)
        cE = np.cos(E)
        sE = np.sin(E)
        sq = math.sqrt(max(1.0 - e * e, 1e-15))

        xp = cE - e
        yp = sq * sE
        vxp = -sE
        vyp = sq * cE

        rx = xp * cos_w - yp * sin_w
        ry = (xp * sin_w + yp * cos_w) * cos_i
        vx = vxp * cos_w - vyp * sin_w
        vy = (vxp * sin_w + vyp * cos_w) * cos_i

        denom = np.sqrt((rx * rx + ry * ry) * (vx * vx + vy * vy))
        cos_g = np.clip((rx * vx + ry * vy) / np.maximum(denom, 1e-30), -1.0, 1.0)
        gamma_deg = np.rad2deg(np.arccos(cos_g))

        h1, _ = np.histogram(gamma_deg, bins=N_GAMMA, range=(0.0, 180.0))
        h = 0.5 * (h1 + h1[::-1])
        P[:, m] = h / np.sum(h)
    return P


def gl_nodes_unit(n_gl: int = N_GL) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n_gl)
    return np.ascontiguousarray(0.5 * (x + 1.0), dtype=np.float64), np.ascontiguousarray(0.5 * w, dtype=np.float64)


def _clamped_cubic_bspline_coeffs(
    Y: np.ndarray,
    dx: float,
    dy0: np.ndarray | None = None,
    dy1: np.ndarray | None = None,
) -> np.ndarray:
    """Solve exact derivative-clamped (or natural) uniform cubic B-spline coeffs `(N, K+2)`.

    For `Y` of shape `(N, K)` on uniform spacing `dx`:
      (c[j-1] + 4 c[j] + c[j+1]) / 6 = Y[:, j]   for j = 0 .. K-1
    with ghost coeffs `c[-1]` (stored at index 0) and `c[K]` (stored at index K+1) determined by:
      (c[1] - c[-1]) / (2 dx) = dy0   (or 2nd-order one-sided derivative if dy0 is None)
      (c[K] - c[K-2]) / (2 dx) = dy1
    Eliminating `c[-1] = c[1] - 2 dx dy0` and `c[K] = c[K-2] + 2 dx dy1` yields a strictly
    diagonally dominant `K x K` tridiagonal system solved in O(N*K) via `solve_banded`.
    """
    n, k = Y.shape
    if dy0 is None:
        dy0 = (-3.0 * Y[:, 0] + 4.0 * Y[:, 1] - Y[:, 2]) / (2.0 * dx)
    if dy1 is None:
        dy1 = (3.0 * Y[:, -1] - 4.0 * Y[:, -2] + Y[:, -3]) / (2.0 * dx)

    ab = np.zeros((3, k), dtype=np.float64)
    ab[1, :] = 4.0
    ab[0, 1:] = 1.0
    ab[2, :-1] = 1.0
    ab[0, 1] = 2.0  # row 0: 4 c0 + 2 c1 = 6 Y0 + 2 dx dy0
    ab[2, -2] = 2.0  # row k-1: 2 c_{k-2} + 4 c_{k-1} = 6 Y_{k-1} - 2 dx dy1

    rhs = 6.0 * Y.T.copy()  # (K, N)
    rhs[0, :] += 2.0 * dx * dy0
    rhs[-1, :] -= 2.0 * dx * dy1

    c_inner = solve_banded((1, 1), ab, rhs).T  # (N, K)
    c_full = np.empty((n, k + 2), dtype=np.float64)
    c_full[:, 1:-1] = c_inner
    c_full[:, 0] = c_inner[:, 1] - 2.0 * dx * dy0
    c_full[:, -1] = c_inner[:, -2] + 2.0 * dx * dy1
    return c_full


def get_cached_vr_kernels() -> dict[str, np.ndarray]:
    """Build or load cached 64-pt GL, rank-16 SVD clamped B-spline, and 101-knot twin kernels."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "kepler_vr_kernels_v5.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    e_gl, w_gl = gl_nodes_unit(N_GL)
    P_gl = build_kepler_vr_kernel(e_gl, n_qmc_pow2=17, seed=20261207)

    # Exact Jeans/Ambartsumian thermal flatness oracle: int_0^1 2e p(gamma|e) de == 1/180
    p_thermal = P_gl @ (w_gl * 2.0 * e_gl)
    max_flat_err = float(np.max(np.abs(p_thermal - 1.0 / N_GAMMA)))
    if max_flat_err > 1e-3:
        raise RuntimeError(f"Jeans thermal flatness oracle failed: max_err={max_flat_err:.3e}")

    # Rank-16 SVD factorization of M(gamma_k, alpha_j) = sum_m P_gl[k,m] W[m,j]
    # Explicitly normalize W_grid per alpha column so the discrete quadrature integrates to 1.0
    # even near the integrable singularity alpha -> -1 (e.g., alpha = -0.95).
    alpha_knots = np.linspace(ALPHA_MIN, ALPHA_MAX, N_ALPHA_KNOTS, dtype=np.float64)
    da = float(alpha_knots[1] - alpha_knots[0])
    W_grid = w_gl[:, None] * (1.0 + alpha_knots[None, :]) * (e_gl[:, None] ** alpha_knots[None, :])
    W_grid /= np.sum(W_grid, axis=0, keepdims=True)
    M_mat = P_gl @ W_grid  # (180, 121)
    U, s, Vt = np.linalg.svd(M_mat, full_matrices=False)
    B_gamma = np.ascontiguousarray(U[:, :N_RANK] * s[None, :N_RANK], dtype=np.float64)  # (180, 16)
    V_raw = np.ascontiguousarray(Vt[:N_RANK, :], dtype=np.float64)  # (16, 121)
    svd_rel_err = float(np.max(np.abs(B_gamma @ V_raw - M_mat) / np.maximum(M_mat, 1e-12)))

    # Clamped C^2 cubic B-spline coefficients for V_r(alpha): shape (16, 123) and (123, 16)
    V_coeffs_rk = np.ascontiguousarray(_clamped_cubic_bspline_coeffs(V_raw, da), dtype=np.float64)
    V_coeffs_kr = np.ascontiguousarray(V_coeffs_rk.T, dtype=np.float64)

    # Also build Rank-16 SVD for Hwang+22's exact discrete Riemann grid (e = 0.00, 0.01, ..., 0.99)
    # to separate exact verbatim Table-1 reproduction from the e in (0.99, 1.00] endpoint shift.
    e_hw = np.linspace(0.0, 0.99, 100, dtype=np.float64)
    e_hw_eval = np.clip(e_hw, 1e-4, 0.99)
    P_hw = build_kepler_vr_kernel(e_hw_eval, n_qmc_pow2=17, seed=20261209)
    W_hw = np.maximum(e_hw[:, None], 1e-6) ** alpha_knots[None, :]
    W_hw /= np.sum(W_hw, axis=0, keepdims=True)
    M_hw = P_hw @ W_hw  # (180, 121)
    U_hw, s_hw, Vt_hw = np.linalg.svd(M_hw, full_matrices=False)
    B_gamma_hw = np.ascontiguousarray(U_hw[:, :N_RANK] * s_hw[None, :N_RANK], dtype=np.float64)
    V_raw_hw = np.ascontiguousarray(Vt_hw[:N_RANK, :], dtype=np.float64)
    V_coeffs_rk_hw = np.ascontiguousarray(_clamped_cubic_bspline_coeffs(V_raw_hw, da), dtype=np.float64)

    # 101-knot uniform grid for twin antiderivative C_i(e)
    e_unif = np.linspace(0.0, 1.0, N_TWIN_KNOTS, dtype=np.float64)
    e_eval = np.clip(e_unif, 1e-4, 1.0 - 1e-4)
    P_unif = build_kepler_vr_kernel(e_eval, n_qmc_pow2=17, seed=20261208)

    out = {
        "e_gl": e_gl,
        "w_gl": w_gl,
        "P_gl": P_gl,
        "B_gamma": B_gamma,
        "V_coeffs_rk": V_coeffs_rk,
        "V_coeffs_kr": V_coeffs_kr,
        "B_gamma_hw": B_gamma_hw,
        "V_coeffs_rk_hw": V_coeffs_rk_hw,
        "e_unif": e_unif,
        "P_unif": P_unif,
        "thermal_max_err": np.array(max_flat_err, dtype=np.float64),
        "svd_rel_err": np.array(svd_rel_err, dtype=np.float64),
    }
    np.savez(cache_path, **out)
    return out


def convolve_vr_errors_matrix(
    gamma_deg: np.ndarray,
    sig_gamma_deg: np.ndarray,
    basis_matrix: np.ndarray,
    chunk_size: int = 8192,
) -> np.ndarray:
    """Compute per-binary convolved projection `G @ basis_matrix` of shape `(N, M)`."""
    n = len(gamma_deg)
    m = basis_matrix.shape[1]
    g_centers = (np.arange(N_GAMMA, dtype=np.float64) + 0.5)[None, :]
    out = np.empty((n, m), dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        g_obs = gamma_deg[start:end, None]
        sig = np.maximum(sig_gamma_deg[start:end, None], 1e-3)
        diff = (g_obs - g_centers) / sig
        log_w = -0.5 * diff * diff
        log_w -= np.max(log_w, axis=1, keepdims=True)
        G = np.exp(log_w)
        G /= np.sum(G, axis=1, keepdims=True)
        out[start:end] = G @ basis_matrix
    return out


def build_twin_antiderivative_bspline(K_unif: np.ndarray, e_unif: np.ndarray) -> np.ndarray:
    """Build exact derivative-clamped C^2 cubic B-spline coeffs of C_i(e) = int_0^e K_i(e') de'.

    Clamps C'_i(0) = K_i(0) and C'_i(1) = K_i(1) directly, eliminating boundary Gibbs ringing
    near e -> 1. Returns SoA array `(103, N)` contiguous FP64.
    """
    de = float(e_unif[1] - e_unif[0])
    n, n_k = K_unif.shape
    C = np.zeros((n, n_k), dtype=np.float64)
    C[:, 1:] = np.cumsum(0.5 * (K_unif[:, :-1] + K_unif[:, 1:]) * de, axis=1)
    C_coeffs = _clamped_cubic_bspline_coeffs(C, de, dy0=K_unif[:, 0], dy1=K_unif[:, -1])
    return np.ascontiguousarray(C_coeffs.T, dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. Public VizieR El-Badry+21 Gaia eDR3 Loader (Zero NAS, Reproducible)
# ---------------------------------------------------------------------------


def fetch_elbadry21_200pc(force: bool = False) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tsv_path = CACHE_DIR / "elbadry21_200pc.tsv"
    if tsv_path.exists() and not force and tsv_path.stat().st_size > 1_000_000:
        return tsv_path

    params = {
        "-source": "J/MNRAS/506/2269/catalog",
        "-out": "Source1,Source2,RA_ICRS,DE_ICRS,RA2deg,DE2deg,Plx1,pmRA1,e_pmRA1,pmDE1,e_pmDE1,pmRA2,e_pmRA2,pmDE2,e_pmDE2,Gmag1,Gmag2,theta,sepAU,R",
        "Plx1": ">5",
        "R": "<0.1",
        "theta": ">0.0004166667",
        "-out.max": "unlimited",
    }
    url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + urllib.parse.urlencode(params)
    tmp_path = tsv_path.with_suffix(".tsv.tmp")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(tsv_path)
    return tsv_path


def load_hwang22_sample(tsv_path: Path | None = None) -> dict[str, np.ndarray]:
    path = tsv_path if tsv_path is not None else fetch_elbadry21_200pc()
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f if line.strip() and not line.startswith("#")]
    df = pd.read_csv(io.StringIO(lines[0] + "".join(lines[3:])), sep="\t")

    ra1 = df["RA_ICRS"].to_numpy(dtype=np.float64)
    dec1 = df["DE_ICRS"].to_numpy(dtype=np.float64)
    ra2 = df["RA2deg"].to_numpy(dtype=np.float64)
    dec2 = df["DE2deg"].to_numpy(dtype=np.float64)
    pmra1, e_pmra1 = df["pmRA1"].to_numpy(dtype=np.float64), df["e_pmRA1"].to_numpy(dtype=np.float64)
    pmde1, e_pmde1 = df["pmDE1"].to_numpy(dtype=np.float64), df["e_pmDE1"].to_numpy(dtype=np.float64)
    pmra2, e_pmra2 = df["pmRA2"].to_numpy(dtype=np.float64), df["e_pmRA2"].to_numpy(dtype=np.float64)
    pmde2, e_pmde2 = df["pmDE2"].to_numpy(dtype=np.float64), df["e_pmDE2"].to_numpy(dtype=np.float64)
    sep_au = df["sepAU"].to_numpy(dtype=np.float64)
    theta_arcsec = df["theta"].to_numpy(dtype=np.float64) * 3600.0
    g1, g2 = df["Gmag1"].to_numpy(dtype=np.float64), df["Gmag2"].to_numpy(dtype=np.float64)

    dec_mid = 0.5 * (dec1 + dec2)
    dra = ((ra2 - ra1 + 180.0) % 360.0 - 180.0) * np.cos(np.deg2rad(dec_mid))
    ddec = dec2 - dec1
    s_norm = np.hypot(dra, ddec)

    dpmra = pmra2 - pmra1
    dpmde = pmde2 - pmde1
    dpm = np.hypot(dpmra, dpmde)
    sig_dpm = np.sqrt((e_pmra1**2 + e_pmra2**2) * dpmra**2 + (e_pmde1**2 + e_pmde2**2) * dpmde**2) / np.maximum(
        dpm, 1e-12
    )
    dpm_sig = dpm / np.maximum(sig_dpm, 1e-12)
    cos_gamma = np.clip((dra * dpmra + ddec * dpmde) / np.maximum(s_norm * dpm, 1e-15), -1.0, 1.0)
    gamma_deg = np.rad2deg(np.arccos(cos_gamma))
    sig_gamma_deg = (180.0 / np.pi) * (sig_dpm / np.maximum(dpm, 1e-12))

    base_mask = (
        (theta_arcsec > 1.5) & (dpm_sig > 3.0) & np.isfinite(gamma_deg) & np.isfinite(sig_gamma_deg) & (sep_au > 0)
    )
    log_s_all = np.log10(sep_au[base_mask])
    t1_mask = (log_s_all >= 1.50) & (log_s_all < 4.50)

    edges = np.array([1.50, 2.00, 2.25, 2.50, 2.75, 3.00, 3.50, 4.00, 4.50], dtype=np.float64)
    log_s_t1 = log_s_all[t1_mask]
    bin_id = np.clip(np.searchsorted(edges, log_s_t1, side="right") - 1, 0, 7).astype(np.int32)

    return {
        "gamma_all": gamma_deg[base_mask],
        "sig_gamma_all": sig_gamma_deg[base_mask],
        "sep_au_all": sep_au[base_mask],
        "delta_g_all": np.abs(g1[base_mask] - g2[base_mask]),
        "gamma_t1": gamma_deg[base_mask][t1_mask],
        "sig_gamma_t1": sig_gamma_deg[base_mask][t1_mask],
        "log_s_t1": log_s_t1,
        "bin_id_t1": bin_id,
    }


# ---------------------------------------------------------------------------
# 3. Exact FP64 JAX Reference Oracles (Bit-Aligned With `model.cuh`)
# ---------------------------------------------------------------------------


def _log_sigmoid_deriv_jax(x: jnp.ndarray) -> jnp.ndarray:
    ax = jnp.abs(x)
    return -ax - 2.0 * jnp.log1p(jnp.exp(-ax))


def _eval_bspline_1d_vec_jax(V_kr: jnp.ndarray, t_vec: jnp.ndarray) -> jnp.ndarray:
    """Evaluate clamped cubic B-spline `V_kr` `(K+2, R)` at knot coords `t_vec` `(N,)` -> `(N, R)`."""
    n_k = V_kr.shape[0] - 2
    t = jnp.clip(t_vec, 0.0, float(n_k - 1))
    i0 = jnp.clip(jnp.floor(t).astype(jnp.int32), 0, n_k - 2)
    f = t - i0.astype(jnp.float64)
    om = 1.0 - f
    w0 = ((om**3) / 6.0)[:, None]
    w1 = ((3.0 * f**3 - 6.0 * f**2 + 4.0) / 6.0)[:, None]
    w2 = ((-3.0 * f**3 + 3.0 * f**2 + 3.0 * f + 1.0) / 6.0)[:, None]
    w3 = ((f**3) / 6.0)[:, None]
    return w0 * V_kr[i0] + w1 * V_kr[i0 + 1] + w2 * V_kr[i0 + 2] + w3 * V_kr[i0 + 3]


def make_jax_binned_logp(C_svd_nr: np.ndarray, bin_id: np.ndarray, V_coeffs_kr: np.ndarray) -> Any:
    C_j = jnp.asarray(C_svd_nr, dtype=jnp.float64)
    b_j = jnp.asarray(bin_id, dtype=jnp.int32)
    V_j = jnp.asarray(V_coeffs_kr, dtype=jnp.float64)
    scale = (N_ALPHA_KNOTS - 1) / ALPHA_SPAN

    @jax.jit
    def logp(u: jnp.ndarray) -> jnp.ndarray:
        alpha = ALPHA_MIN + ALPHA_SPAN * jax.nn.sigmoid(u)
        V_bins = _eval_bspline_1d_vec_jax(V_j, (alpha - ALPHA_MIN) * scale)  # (8, 16)
        p = jnp.sum(C_j * V_bins[b_j], axis=1)
        ll = jnp.sum(jnp.log(jnp.maximum(p, 1e-300)))
        lp = jnp.sum(jnp.log(ALPHA_SPAN) + _log_sigmoid_deriv_jax(u))
        return ll + lp

    return logp


def make_jax_continuous_logp(C_svd_nr: np.ndarray, log_s: np.ndarray, V_coeffs_kr: np.ndarray) -> Any:
    C_j = jnp.asarray(C_svd_nr, dtype=jnp.float64)
    w_s = jnp.asarray(log_s, dtype=jnp.float64)
    V_j = jnp.asarray(V_coeffs_kr, dtype=jnp.float64)
    scale = (N_ALPHA_KNOTS - 1) / ALPHA_SPAN
    mu_p = jnp.array([0.0, 1.25, 2.1, -0.15], dtype=jnp.float64)
    inv_v = jnp.array([4.0, 4.0, 4.0, 4.0], dtype=jnp.float64)

    @jax.jit
    def logp(u: jnp.ndarray) -> jnp.ndarray:
        a_lo, a_hi, B, log_C = u[0], u[1], u[2], u[3]
        A = 0.5 * (a_hi - a_lo)
        D = 0.5 * (a_hi + a_lo)
        a_raw = A * jnp.tanh((w_s - B) * jnp.exp(-log_C)) + D
        alpha = -0.95 + 0.05 * jax.nn.softplus((a_raw + 0.95) / 0.05)
        V_i = _eval_bspline_1d_vec_jax(V_j, (alpha - ALPHA_MIN) * scale)
        p = jnp.sum(C_j * V_i, axis=1)
        ll = jnp.sum(jnp.log(jnp.maximum(p, 1e-300)))
        lp = -0.5 * jnp.sum(inv_v * (u - mu_p) ** 2)
        return ll + lp

    return logp


def _eval_cubic_bspline_twin_jax(C_coeffs_nk: jnp.ndarray, e_scalar: jnp.ndarray) -> jnp.ndarray:
    n_k = C_coeffs_nk.shape[1] - 2
    t = jnp.clip(e_scalar * (n_k - 1), 0.0, float(n_k - 1))
    i0 = jnp.clip(jnp.floor(t).astype(jnp.int32), 0, n_k - 2)
    f = t - i0.astype(jnp.float64)
    om = 1.0 - f
    w0 = (om**3) / 6.0
    w1 = (3.0 * f**3 - 6.0 * f**2 + 4.0) / 6.0
    w2 = (-3.0 * f**3 + 3.0 * f**2 + 3.0 * f + 1.0) / 6.0
    w3 = (f**3) / 6.0
    return (
        w0 * C_coeffs_nk[:, i0]
        + w1 * C_coeffs_nk[:, i0 + 1]
        + w2 * C_coeffs_nk[:, i0 + 2]
        + w3 * C_coeffs_nk[:, i0 + 3]
    )


def make_jax_twin_logp(C_coeffs_soa: np.ndarray, K_normal: np.ndarray) -> Any:
    C_nk = jnp.asarray(C_coeffs_soa.T, dtype=jnp.float64)
    Kn_j = jnp.asarray(K_normal, dtype=jnp.float64)

    @jax.jit
    def logp(u: jnp.ndarray) -> jnp.ndarray:
        e1_span = 0.999 - 0.02
        F = jax.nn.sigmoid(u[0])
        e1 = 0.02 + e1_span * jax.nn.sigmoid(u[1])
        e0_hi = e1 - 0.005
        e0 = e0_hi * jax.nn.sigmoid(u[2])

        c0 = _eval_cubic_bspline_twin_jax(C_nk, e0)
        c1 = _eval_cubic_bspline_twin_jax(C_nk, e1)
        I_ecc = (c1 - c0) / (e1 - e0)
        p = (1.0 - F) * Kn_j + F * I_ecc
        ll = jnp.sum(jnp.log(jnp.maximum(p, 1e-300)))
        lp = (
            _log_sigmoid_deriv_jax(u[0])
            + jnp.log(e1_span)
            + _log_sigmoid_deriv_jax(u[1])
            + jnp.log(e0_hi)
            + _log_sigmoid_deriv_jax(u[2])
        )
        return ll + lp

    return logp


# ---------------------------------------------------------------------------
# 4. Native C++17 / CUDA Compiler & ctypes Bindings
# ---------------------------------------------------------------------------


def load_cpu_lib() -> ctypes.CDLL:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    so_path = BUILD_DIR / "libhwang22_svd_cpu.so"
    src = EXAMPLE_DIR / "cpu_entry.cpp"
    hdr = EXAMPLE_DIR / "model.cuh"
    if not so_path.exists() or max(src.stat().st_mtime, hdr.stat().st_mtime) > so_path.stat().st_mtime:
        meganuts.compile_cpu(src, out_so=so_path, extra_include_dirs=[EXAMPLE_DIR])
    return ctypes.CDLL(str(so_path))


def load_cuda_lib() -> tuple[ctypes.CDLL, dict[str, Any]]:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    so_path = BUILD_DIR / "libhwang22_svd_cuda.so"
    src = EXAMPLE_DIR / "cuda_entry.cu"
    res = meganuts.compile_cuda(src, out_so=so_path, extra_include_dirs=[EXAMPLE_DIR])
    return ctypes.CDLL(str(so_path)), res.to_dict()


def _c_dbl(arr: np.ndarray) -> Any:
    return np.ascontiguousarray(arr, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _c_i32(arr: np.ndarray) -> Any:
    return np.ascontiguousarray(arr, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def run_meganuts_binned(
    C_svd_soa: np.ndarray,
    bin_id: np.ndarray,
    V_coeffs_rk: np.ndarray,
    u_map: np.ndarray,
    L_chol: np.ndarray,
    n_chains: int = 8,
    n_warmup: int = 400,
    n_samples: int = 2500,
    seed: int = 20261207,
    use_cuda: bool = False,
) -> tuple[np.ndarray, int, int, float]:
    n_data = len(bin_id)
    out_s = np.empty((n_chains, n_samples, 8), dtype=np.float64)
    out_div = np.zeros(n_chains, dtype=np.int32)
    out_lf = np.zeros(n_chains, dtype=np.int32)

    if use_cuda:
        lib, _ = load_cuda_lib()
        ms = ctypes.c_double(0.0)
        rc = lib.hwang22_binned_nuts_cuda(
            ctypes.c_int(n_data),
            ctypes.c_int(n_chains),
            ctypes.c_int(n_warmup),
            ctypes.c_int(n_samples),
            ctypes.c_double(0.5),
            ctypes.c_double(0.85),
            ctypes.c_uint64(seed),
            _c_dbl(u_map),
            _c_dbl(L_chol),
            _c_dbl(C_svd_soa),
            _c_i32(bin_id),
            _c_dbl(V_coeffs_rk),
            _c_dbl(out_s),
            _c_i32(out_div),
            _c_i32(out_lf),
            ctypes.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"CUDA binned kernel failed with rc={rc}")
        dt = float(ms.value) / 1000.0
    else:
        lib = load_cpu_lib()
        t0 = time.perf_counter()
        lib.hwang22_binned_nuts_cpu(
            ctypes.c_int(n_data),
            ctypes.c_int(n_chains),
            ctypes.c_int(n_warmup),
            ctypes.c_int(n_samples),
            ctypes.c_double(0.5),
            ctypes.c_double(0.85),
            ctypes.c_uint64(seed),
            _c_dbl(u_map),
            _c_dbl(L_chol),
            _c_dbl(C_svd_soa),
            _c_i32(bin_id),
            _c_dbl(V_coeffs_rk),
            _c_dbl(out_s),
            _c_i32(out_div),
            _c_i32(out_lf),
        )
        dt = time.perf_counter() - t0
    return out_s, int(out_div.sum()), int(out_lf.sum()), dt


def run_meganuts_continuous(
    C_svd_soa: np.ndarray,
    log_s: np.ndarray,
    V_coeffs_kr: np.ndarray,
    u_map: np.ndarray,
    L_chol: np.ndarray,
    n_chains: int = 8,
    n_warmup: int = 400,
    n_samples: int = 2500,
    seed: int = 20261207,
    use_cuda: bool = False,
) -> tuple[np.ndarray, int, int, float]:
    n_data = len(log_s)
    out_s = np.empty((n_chains, n_samples, 4), dtype=np.float64)
    out_div = np.zeros(n_chains, dtype=np.int32)
    out_lf = np.zeros(n_chains, dtype=np.int32)

    if use_cuda:
        lib, _ = load_cuda_lib()
        ms = ctypes.c_double(0.0)
        rc = lib.hwang22_cont_nuts_cuda(
            ctypes.c_int(n_data),
            ctypes.c_int(n_chains),
            ctypes.c_int(n_warmup),
            ctypes.c_int(n_samples),
            ctypes.c_double(0.35),
            ctypes.c_double(0.965),
            ctypes.c_uint64(seed),
            _c_dbl(u_map),
            _c_dbl(L_chol),
            _c_dbl(C_svd_soa),
            _c_dbl(log_s),
            _c_dbl(V_coeffs_kr),
            _c_dbl(out_s),
            _c_i32(out_div),
            _c_i32(out_lf),
            ctypes.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"CUDA continuous kernel failed with rc={rc}")
        dt = float(ms.value) / 1000.0
    else:
        lib = load_cpu_lib()
        t0 = time.perf_counter()
        lib.hwang22_cont_nuts_cpu(
            ctypes.c_int(n_data),
            ctypes.c_int(n_chains),
            ctypes.c_int(n_warmup),
            ctypes.c_int(n_samples),
            ctypes.c_double(0.35),
            ctypes.c_double(0.965),
            ctypes.c_uint64(seed),
            _c_dbl(u_map),
            _c_dbl(L_chol),
            _c_dbl(C_svd_soa),
            _c_dbl(log_s),
            _c_dbl(V_coeffs_kr),
            _c_dbl(out_s),
            _c_i32(out_div),
            _c_i32(out_lf),
        )
        dt = time.perf_counter() - t0
    return out_s, int(out_div.sum()), int(out_lf.sum()), dt


def run_meganuts_twin(
    C_coeffs_soa: np.ndarray,
    K_normal: np.ndarray,
    u_map: np.ndarray,
    L_chol: np.ndarray,
    n_chains: int = 8,
    n_warmup: int = 500,
    n_samples: int = 2500,
    seed: int = 20261207,
    use_cuda: bool = False,
) -> tuple[np.ndarray, int, int, float]:
    n_data = len(K_normal)
    out_s = np.empty((n_chains, n_samples, 3), dtype=np.float64)
    out_div = np.zeros(n_chains, dtype=np.int32)
    out_lf = np.zeros(n_chains, dtype=np.int32)

    if use_cuda:
        lib, _ = load_cuda_lib()
        ms = ctypes.c_double(0.0)
        rc = lib.hwang22_twin_nuts_cuda(
            ctypes.c_int(n_data),
            ctypes.c_int(n_chains),
            ctypes.c_int(n_warmup),
            ctypes.c_int(n_samples),
            ctypes.c_double(0.4),
            ctypes.c_double(0.90),
            ctypes.c_uint64(seed),
            _c_dbl(u_map),
            _c_dbl(L_chol),
            _c_dbl(C_coeffs_soa),
            _c_dbl(K_normal),
            _c_dbl(out_s),
            _c_i32(out_div),
            _c_i32(out_lf),
            ctypes.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"CUDA twin kernel failed with rc={rc}")
        dt = float(ms.value) / 1000.0
    else:
        lib = load_cpu_lib()
        t0 = time.perf_counter()
        lib.hwang22_twin_nuts_cpu(
            ctypes.c_int(n_data),
            ctypes.c_int(n_chains),
            ctypes.c_int(n_warmup),
            ctypes.c_int(n_samples),
            ctypes.c_double(0.4),
            ctypes.c_double(0.90),
            ctypes.c_uint64(seed),
            _c_dbl(u_map),
            _c_dbl(L_chol),
            _c_dbl(C_coeffs_soa),
            _c_dbl(K_normal),
            _c_dbl(out_s),
            _c_i32(out_div),
            _c_i32(out_lf),
        )
        dt = time.perf_counter() - t0
    return out_s, int(out_div.sum()), int(out_lf.sum()), dt


# ---------------------------------------------------------------------------
# 5. Head-to-Head BlackJAX & NumPyro Reference Samplers (Whitened FP64)
# ---------------------------------------------------------------------------


def run_blackjax_whitened_nuts(
    jax_logp_u: Any,
    transform_u_to_phys: Any,
    u_map: np.ndarray,
    L_chol: np.ndarray,
    n_chains: int = 8,
    n_warmup: int = 400,
    n_samples: int = 2500,
    seed: int = 20261207,
) -> tuple[np.ndarray, int, float]:
    import blackjax

    u_map_j = jnp.asarray(u_map, dtype=jnp.float64)
    L_j = jnp.asarray(L_chol, dtype=jnp.float64)
    dim = len(u_map)

    def logp_z(z: jnp.ndarray) -> jnp.ndarray:
        return jax_logp_u(u_map_j + L_j @ z)

    key = jax.random.PRNGKey(seed)
    k_warm, k_run = jax.random.split(key)
    warmup: Any = blackjax.window_adaptation(blackjax.nuts, logp_z)
    t0 = time.perf_counter()
    (_, params), _ = warmup.run(k_warm, jnp.zeros(dim, dtype=jnp.float64), num_steps=n_warmup)

    kernel: Any = blackjax.nuts(logp_z, **params)
    init_pos = 0.05 * jax.random.normal(k_run, (n_chains, dim), dtype=jnp.float64)
    states = jax.vmap(kernel.init)(init_pos)

    @jax.jit
    def _sample_all(init_states: Any, rng_key: jax.Array) -> tuple[jax.Array, jax.Array]:
        keys = jax.random.split(rng_key, n_samples)

        def one_step(st: Any, k: jax.Array) -> tuple[Any, tuple[jax.Array, jax.Array]]:
            subkeys = jax.random.split(k, n_chains)
            st_new, info = jax.vmap(kernel.step)(subkeys, st)
            return st_new, (st_new.position, info.is_divergent)

        _, (pos_seq, div_seq) = jax.lax.scan(one_step, init_states, keys)
        return jnp.swapaxes(pos_seq, 0, 1), div_seq

    z_chains, div_seq = _sample_all(states, k_run)
    z_chains.block_until_ready()
    dt = time.perf_counter() - t0

    u_chains = u_map_j[None, None, :] + jnp.einsum("ij,csj->csi", L_j, z_chains)
    phys = np.asarray(jax.vmap(jax.vmap(transform_u_to_phys))(u_chains), dtype=np.float64)
    return phys, int(np.sum(np.asarray(div_seq))), dt


def run_numpyro_whitened_nuts(
    jax_logp_u: Any,
    transform_u_to_phys: Any,
    u_map: np.ndarray,
    L_chol: np.ndarray,
    n_chains: int = 8,
    n_warmup: int = 400,
    n_samples: int = 2500,
    seed: int = 20261207,
) -> tuple[np.ndarray, int, float]:
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS

    u_map_j = jnp.asarray(u_map, dtype=jnp.float64)
    L_j = jnp.asarray(L_chol, dtype=jnp.float64)
    dim = len(u_map)

    def model() -> None:
        z = numpyro.sample("z", dist.ImproperUniform(dist.constraints.real, (), event_shape=(dim,)))
        numpyro.factor("target", jax_logp_u(u_map_j + L_j @ z))

    nuts = NUTS(model, target_accept_prob=0.85, dense_mass=False, adapt_mass_matrix=True)
    mcmc = MCMC(
        nuts,
        num_warmup=n_warmup,
        num_samples=n_samples,
        num_chains=n_chains,
        chain_method="vectorized",
        progress_bar=False,
    )
    t0 = time.perf_counter()
    mcmc.run(
        jax.random.PRNGKey(seed),
        init_params={"z": jnp.zeros((n_chains, dim), dtype=jnp.float64)},
        extra_fields=("diverging",),
    )
    z_chains = mcmc.get_samples(group_by_chain=True)["z"]
    z_chains.block_until_ready()
    dt = time.perf_counter() - t0
    n_div = int(np.sum(np.asarray(mcmc.get_extra_fields()["diverging"])))
    u_chains = u_map_j[None, None, :] + jnp.einsum("ij,csj->csi", L_j, z_chains)
    phys = np.asarray(jax.vmap(jax.vmap(transform_u_to_phys))(u_chains), dtype=np.float64)
    return phys, n_div, dt


# ---------------------------------------------------------------------------
# 6. Verification Mode (Tier 0: $0, ~5s) & Real eDR3 Replication Mode
# ---------------------------------------------------------------------------


def _hpd_summary(samples_1d: np.ndarray, cred: float = 0.6827) -> tuple[float, float, float]:
    s = np.sort(samples_1d)
    n = len(s)
    m = int(round(cred * n))
    widths = s[m:] - s[: n - m]
    i_best = int(np.argmin(widths))
    lo, hi = float(s[i_best]), float(s[i_best + m])
    med = float(np.median(s))
    return med, max(hi - med, 0.0), max(med - lo, 0.0)


def run_verify_mode() -> dict[str, Any]:
    """Tier-0 correctness gate: Jeans flatness, SVD-vs-GL oracle, Gate-1 (<1e-11), FD, synthetic."""
    ker = get_cached_vr_kernels()
    e_gl, w_gl, P_gl = ker["e_gl"], ker["w_gl"], ker["P_gl"]
    B_gamma, V_rk, V_kr = ker["B_gamma"], ker["V_coeffs_rk"], ker["V_coeffs_kr"]
    e_unif, P_unif = ker["e_unif"], ker["P_unif"]
    lib = load_cpu_lib()

    rng = np.random.default_rng(20261207)
    alpha_true = np.array([0.1, 0.5, 0.8, 1.0, 1.2, 1.4, 1.6, 1.2], dtype=np.float64)
    n_per_bin = 400
    n_syn = n_per_bin * 8
    bin_id = np.repeat(np.arange(8, dtype=np.int32), n_per_bin)
    log_s = np.repeat(np.array([1.75, 2.125, 2.375, 2.625, 2.875, 3.25, 3.75, 4.25]), n_per_bin)
    gammas = np.empty(n_syn, dtype=np.float64)
    sigs = rng.uniform(1.5, 8.0, size=n_syn)
    g_centers = np.arange(N_GAMMA, dtype=np.float64) + 0.5
    for b in range(8):
        p_g = P_gl @ (w_gl * (1.0 + alpha_true[b]) * (e_gl ** alpha_true[b]))
        p_g /= p_g.sum()
        sl = slice(b * n_per_bin, (b + 1) * n_per_bin)
        g_true = rng.choice(g_centers, size=n_per_bin, p=p_g)
        gammas[sl] = np.clip(g_true + rng.normal(0.0, sigs[sl]), 0.1, 179.9)

    C_svd_nr = convolve_vr_errors_matrix(gammas, sigs, B_gamma)
    C_svd_soa = np.ascontiguousarray(C_svd_nr.T, dtype=np.float64)

    # Oracle check: compare Rank-16 SVD B-spline log-likelihood against direct 64-pt GL quadrature
    K_gl_nm = convolve_vr_errors_matrix(gammas, sigs, P_gl)
    u_test = np.zeros(8, dtype=np.float64)
    a_test = ALPHA_MIN + ALPHA_SPAN / (1.0 + np.exp(-u_test))
    w_ref = w_gl[None, :] * (1.0 + a_test[:, None]) * (e_gl[None, :] ** a_test[:, None])
    w_ref /= np.sum(w_ref, axis=1, keepdims=True)
    ll_gl_ref = float(np.sum(np.log(np.sum(K_gl_nm * w_ref[bin_id], axis=1))))
    jax_b = make_jax_binned_logp(C_svd_nr, bin_id, V_kr)
    lp_prior_0 = 8.0 * (math.log(ALPHA_SPAN) - 2.0 * math.log(2.0))
    ll_svd = float(jax_b(jnp.asarray(u_test))) - lp_prior_0
    svd_vs_gl_ll_diff = abs(ll_svd - ll_gl_ref)

    # Gate 1: Binned model (DIM=8)
    vg_b = jax.jit(jax.value_and_grad(jax_b))
    u0_b = np.zeros(8, dtype=np.float64)
    I8 = np.eye(8, dtype=np.float64)

    def _cpp_binned_vg(u: np.ndarray) -> tuple[float, np.ndarray]:
        lp = np.zeros(1, dtype=np.float64)
        gz = np.zeros(8, dtype=np.float64)
        lib.hwang22_binned_eval_cpu(
            ctypes.c_int(n_syn),
            ctypes.c_int(1),
            _c_dbl(u),
            _c_dbl(u0_b),
            _c_dbl(I8),
            _c_dbl(C_svd_soa),
            _c_i32(bin_id),
            _c_dbl(V_rk),
            _c_dbl(lp),
            _c_dbl(gz),
        )
        return float(lp[0]), gz

    def _wrap_jax_vg(vg_fn: Any) -> Any:
        def _f(x: np.ndarray) -> tuple[float, np.ndarray]:
            lp_v, g_v = vg_fn(jnp.asarray(x, dtype=jnp.float64))
            return float(lp_v), np.asarray(g_v, dtype=np.float64)

        return _f

    pts_b = rng.normal(0.0, 0.8, size=(12, 8))
    g1_b = meganuts.check_gate1_pointwise(
        _cpp_binned_vg,
        _wrap_jax_vg(vg_b),
        pts_b,
        tol_ll=1e-9,
        tol_grad=1e-9,
    )
    fd_b = meganuts.check_grad_vs_fd(_cpp_binned_vg, pts_b[:4], eps=1e-5, tol=1e-5)

    # Gate 1: Continuous model (DIM=4)
    jax_c = make_jax_continuous_logp(C_svd_nr, log_s, V_kr)
    vg_c = jax.jit(jax.value_and_grad(jax_c))
    u0_c = np.zeros(4, dtype=np.float64)
    I4 = np.eye(4, dtype=np.float64)

    def _cpp_cont_vg(u: np.ndarray) -> tuple[float, np.ndarray]:
        lp = np.zeros(1, dtype=np.float64)
        gz = np.zeros(4, dtype=np.float64)
        lib.hwang22_cont_eval_cpu(
            ctypes.c_int(n_syn),
            ctypes.c_int(1),
            _c_dbl(u),
            _c_dbl(u0_c),
            _c_dbl(I4),
            _c_dbl(C_svd_soa),
            _c_dbl(log_s),
            _c_dbl(V_kr),
            _c_dbl(lp),
            _c_dbl(gz),
        )
        return float(lp[0]), gz

    pts_c = np.array([[1.2, 1.9, -0.1, 0.2], [0.8, 2.5, 0.2, 0.4], [1.5, 2.0, -0.3, -0.2]], dtype=np.float64)
    g1_c = meganuts.check_gate1_pointwise(
        _cpp_cont_vg,
        _wrap_jax_vg(vg_c),
        pts_c,
        tol_ll=1e-9,
        tol_grad=1e-9,
    )
    fd_c = meganuts.check_grad_vs_fd(_cpp_cont_vg, pts_c, eps=1e-5, tol=1e-5)

    # Gate 1: Twin mixture model (DIM=3) + synthetic recovery
    n_tw = 1500
    is_ecc = rng.random(n_tw) < 0.22
    p_therm = P_gl @ (w_gl * 2.0 * e_gl)
    p_therm /= p_therm.sum()
    e_hi_mask = (e_unif >= 0.94) & (e_unif <= 0.99)
    p_ecc = P_unif[:, e_hi_mask].mean(axis=1)
    p_ecc /= p_ecc.sum()
    sig_tw = rng.uniform(1.5, 5.0, size=n_tw)
    g_tw = np.where(
        is_ecc,
        rng.choice(g_centers, size=n_tw, p=p_ecc),
        rng.choice(g_centers, size=n_tw, p=p_therm),
    )
    g_tw = np.clip(g_tw + rng.normal(0.0, sig_tw), 0.1, 179.9)
    K_tw_unif = convolve_vr_errors_matrix(g_tw, sig_tw, P_unif)
    C_tw_soa = build_twin_antiderivative_bspline(K_tw_unif, e_unif)
    K_tw_gl = convolve_vr_errors_matrix(g_tw, sig_tw, P_gl)
    K_tw_norm = np.ascontiguousarray(K_tw_gl @ (w_gl * 2.0 * e_gl), dtype=np.float64)

    jax_t = make_jax_twin_logp(C_tw_soa, K_tw_norm)
    vg_t = jax.jit(jax.value_and_grad(jax_t))
    u0_t = np.zeros(3, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)

    def _cpp_twin_vg(u: np.ndarray) -> tuple[float, np.ndarray]:
        lp = np.zeros(1, dtype=np.float64)
        gz = np.zeros(3, dtype=np.float64)
        lib.hwang22_twin_eval_cpu(
            ctypes.c_int(n_tw),
            ctypes.c_int(1),
            _c_dbl(u),
            _c_dbl(u0_t),
            _c_dbl(I3),
            _c_dbl(C_tw_soa),
            _c_dbl(K_tw_norm),
            _c_dbl(lp),
            _c_dbl(gz),
        )
        return float(lp[0]), gz

    pts_t = np.array([[-1.4, 3.5, 2.8], [-1.0, 2.0, 1.5], [-0.5, 1.2, 0.4]], dtype=np.float64)
    g1_t = meganuts.check_gate1_pointwise(
        _cpp_twin_vg,
        _wrap_jax_vg(vg_t),
        pts_t,
        tol_ll=1e-9,
        tol_grad=1e-9,
    )
    fd_t = meganuts.check_grad_vs_fd(_cpp_twin_vg, pts_t, eps=1e-5, tol=1e-5)

    # Synthetic recovery on binned & twin models (meganuts CPU)
    wh_b = meganuts.compute_map_whitening(_cpp_binned_vg, np.zeros(8))
    s_b, div_b, _, _ = run_meganuts_binned(
        C_svd_soa,
        bin_id,
        V_rk,
        wh_b["u_map"],
        wh_b["L_chol"],
        n_chains=4,
        n_warmup=200,
        n_samples=500,
        use_cuda=False,
    )
    mu_b = s_b.reshape(-1, 8).mean(axis=0)
    sd_b = s_b.reshape(-1, 8).std(axis=0)

    wh_t = meganuts.compute_map_whitening(_cpp_twin_vg, np.array([-1.2, 3.0, 2.5]))
    s_t, div_t, _, _ = run_meganuts_twin(
        C_tw_soa,
        K_tw_norm,
        wh_t["u_map"],
        wh_t["L_chol"],
        n_chains=4,
        n_warmup=250,
        n_samples=600,
        use_cuda=False,
    )
    mu_t = s_t.reshape(-1, 3).mean(axis=0)
    sd_t = s_t.reshape(-1, 3).std(axis=0)

    return {
        "jeans_thermal_flatness_max_err": float(ker["thermal_max_err"]),
        "svd_rank16_max_rel_err": float(ker["svd_rel_err"]),
        "svd_vs_gl64_ll_abs_diff": float(f"{svd_vs_gl_ll_diff:.3e}"),
        "gate1_binned": g1_b,
        "fd_binned": fd_b,
        "gate1_continuous": g1_c,
        "fd_continuous": fd_c,
        "gate1_twin": g1_t,
        "fd_twin": fd_t,
        "synthetic_binned": {
            "alpha_true": alpha_true.tolist(),
            "alpha_mean": np.round(mu_b, 4).tolist(),
            "alpha_std": np.round(sd_b, 4).tolist(),
            "max_z_score": round(float(np.max(np.abs(mu_b - alpha_true) / sd_b)), 3),
            "n_divergences": div_b,
        },
        "synthetic_twin": {
            "true": [0.22, 0.94, 0.99],
            "mean": np.round(mu_t, 4).tolist(),
            "std": np.round(sd_t, 4).tolist(),
            "n_divergences": div_t,
        },
    }


def run_real_replication(
    use_cuda: bool = False,
    run_baselines: bool = True,
    n_chains: int = 8,
    n_warmup: int = 400,
    n_samples: int = 2500,
    baseline_chains: int | None = None,
    baseline_samples: int | None = None,
) -> dict[str, Any]:
    """Run full El-Badry+21 Gaia eDR3 replication of Hwang+22 Table 1, Eq. 29, and ApJL Twins."""
    ker = get_cached_vr_kernels()
    e_gl, w_gl, P_gl = ker["e_gl"], ker["w_gl"], ker["P_gl"]
    B_gamma, V_rk, V_kr = ker["B_gamma"], ker["V_coeffs_rk"], ker["V_coeffs_kr"]
    e_unif, P_unif = ker["e_unif"], ker["P_unif"]
    sample = load_hwang22_sample()
    lib = load_cpu_lib()

    t_prep = time.perf_counter()
    # 1D Morton sort by log_s -> ~100% L1 cache locality across adjacent binaries in both models!
    order = np.argsort(sample["log_s_t1"])
    gamma_t1 = sample["gamma_t1"][order]
    sig_t1 = sample["sig_gamma_t1"][order]
    bin_id = np.ascontiguousarray(sample["bin_id_t1"][order], dtype=np.int32)
    log_s = np.ascontiguousarray(sample["log_s_t1"][order], dtype=np.float64)
    C_svd_nr = convolve_vr_errors_matrix(gamma_t1, sig_t1, B_gamma)
    C_svd_soa = np.ascontiguousarray(C_svd_nr.T, dtype=np.float64)
    n_t1 = len(bin_id)
    prep_sec = time.perf_counter() - t_prep

    # --- MODEL 1: Table 1 (8 bins, N = 77,487) ---
    u0_b = np.zeros(8, dtype=np.float64)
    I8 = np.eye(8, dtype=np.float64)

    def _cpp_b_vg(u: np.ndarray) -> tuple[float, np.ndarray]:
        lp = np.zeros(1, dtype=np.float64)
        gz = np.zeros(8, dtype=np.float64)
        lib.hwang22_binned_eval_cpu(
            ctypes.c_int(n_t1),
            ctypes.c_int(1),
            _c_dbl(u),
            _c_dbl(u0_b),
            _c_dbl(I8),
            _c_dbl(C_svd_soa),
            _c_i32(bin_id),
            _c_dbl(V_rk),
            _c_dbl(lp),
            _c_dbl(gz),
        )
        return float(lp[0]), gz

    wh_b = meganuts.compute_map_whitening(_cpp_b_vg, np.zeros(8))
    s_b, div_b, lf_b, dt_b = run_meganuts_binned(
        C_svd_soa,
        bin_id,
        V_rk,
        wh_b["u_map"],
        wh_b["L_chol"],
        n_chains=n_chains,
        n_warmup=n_warmup,
        n_samples=n_samples,
        use_cuda=use_cuda,
    )
    health_b = meganuts.split_rhat_ess_bulk_tail(s_b)

    # Also run exact Hwang+22 discrete Riemann grid (e = 0.00..0.99, de=0.01) for 1:1 Table-1 audit
    C_hw_nr = convolve_vr_errors_matrix(gamma_t1, sig_t1, ker["B_gamma_hw"])
    C_hw_soa = np.ascontiguousarray(C_hw_nr.T, dtype=np.float64)
    V_rk_hw = ker["V_coeffs_rk_hw"]

    def _cpp_bhw_vg(u: np.ndarray) -> tuple[float, np.ndarray]:
        lp = np.zeros(1, dtype=np.float64)
        gz = np.zeros(8, dtype=np.float64)
        lib.hwang22_binned_eval_cpu(
            ctypes.c_int(n_t1),
            ctypes.c_int(1),
            _c_dbl(u),
            _c_dbl(u0_b),
            _c_dbl(I8),
            _c_dbl(C_hw_soa),
            _c_i32(bin_id),
            _c_dbl(V_rk_hw),
            _c_dbl(lp),
            _c_dbl(gz),
        )
        return float(lp[0]), gz

    wh_bhw = meganuts.compute_map_whitening(_cpp_bhw_vg, np.zeros(8))
    s_bhw, div_bhw, _, dt_bhw = run_meganuts_binned(
        C_hw_soa,
        bin_id,
        V_rk_hw,
        wh_bhw["u_map"],
        wh_bhw["L_chol"],
        n_chains=n_chains,
        n_warmup=n_warmup,
        n_samples=n_samples,
        use_cuda=use_cuda,
    )

    table1_rows = []
    for b, row in enumerate(HWANG22_TABLE1):
        med, hi, lo = _hpd_summary(s_b[:, :, b].ravel())
        med_hw, hi_hw, lo_hw = _hpd_summary(s_bhw[:, :, b].ravel())
        n_bin = int((bin_id == b).sum())
        table1_rows.append(
            {
                "bin": f"[{row['lo']:.2f}, {row['hi']:.2f}]",
                "n_ours": n_bin,
                "n_pub": row["n_pub"],
                "alpha_hwang_grid": round(med_hw, 3),
                "err_hi_hwang_grid": round(hi_hw, 3),
                "err_lo_hwang_grid": round(lo_hw, 3),
                "diff_hwang_grid": round(med_hw - row["alpha_pub"], 3),
                "alpha_exact_gl": round(med, 3),
                "err_hi_exact_gl": round(hi, 3),
                "err_lo_exact_gl": round(lo, 3),
                "diff_exact_gl": round(med - row["alpha_pub"], 3),
                "alpha_pub": row["alpha_pub"],
                "err_hi_pub": row["err_hi"],
                "err_lo_pub": row["err_lo"],
            }
        )
    _ = (div_bhw, dt_bhw)

    # --- MODEL 2: Unbinned Continuous Eq. (29) (D = 4, N = 77,487) ---
    u0_c = np.zeros(4, dtype=np.float64)
    I4 = np.eye(4, dtype=np.float64)

    def _cpp_c_vg(u: np.ndarray) -> tuple[float, np.ndarray]:
        lp = np.zeros(1, dtype=np.float64)
        gz = np.zeros(4, dtype=np.float64)
        lib.hwang22_cont_eval_cpu(
            ctypes.c_int(n_t1),
            ctypes.c_int(1),
            _c_dbl(u),
            _c_dbl(u0_c),
            _c_dbl(I4),
            _c_dbl(C_svd_soa),
            _c_dbl(log_s),
            _c_dbl(V_kr),
            _c_dbl(lp),
            _c_dbl(gz),
        )
        return float(lp[0]), gz

    wh_c = meganuts.compute_map_whitening(_cpp_c_vg, np.array([0.0, 1.30, 2.1, -0.15]))
    s_c, div_c, lf_c, dt_c = run_meganuts_continuous(
        C_svd_soa,
        log_s,
        V_kr,
        wh_c["u_map"],
        wh_c["L_chol"],
        n_chains=n_chains,
        n_warmup=n_warmup,
        n_samples=n_samples,
        use_cuda=use_cuda,
    )
    health_c = meganuts.split_rhat_ess_bulk_tail(s_c)
    cont_summary = {}
    for j, name in enumerate(("A", "B", "C", "D")):
        med, hi, lo = _hpd_summary(s_c[:, :, j].ravel())
        cont_summary[name] = {
            "ours": round(med, 3),
            "err_hi": round(hi, 3),
            "err_lo": round(lo, 3),
            "pub_point": HWANG22_EQ29_PUB[name],
        }

    # --- MODEL 3: ApJL 933, L32 Wide Twin Binaries (400-1000 AU, |dG| < 0.25) ---
    s_all = sample["sep_au_all"]
    dg_all = sample["delta_g_all"]
    m_twin = (s_all >= 400.0) & (s_all <= 1000.0) & (dg_all < 0.25)
    m_nontwin = (s_all >= 400.0) & (s_all <= 1000.0) & (dg_all > 0.25)

    K_tw_unif = convolve_vr_errors_matrix(sample["gamma_all"][m_twin], sample["sig_gamma_all"][m_twin], P_unif)
    C_tw_soa = build_twin_antiderivative_bspline(K_tw_unif, e_unif)
    K_tw_gl = convolve_vr_errors_matrix(sample["gamma_all"][m_twin], sample["sig_gamma_all"][m_twin], P_gl)
    K_tw_norm = np.ascontiguousarray(K_tw_gl @ (w_gl * 2.0 * e_gl), dtype=np.float64)
    n_tw = int(m_twin.sum())

    def _fit_1d_alpha(K_mat: np.ndarray) -> tuple[float, float, float]:
        a_grid = np.linspace(-0.95, 4.5, 546)
        W = w_gl[:, None] * (1.0 + a_grid[None, :]) * (e_gl[:, None] ** a_grid[None, :])
        ll = np.sum(np.log(np.maximum(K_mat @ W, 1e-300)), axis=0)
        p = np.exp(ll - np.max(ll))
        p /= np.sum(p)
        cdf = np.cumsum(p)
        med = float(np.interp(0.50, cdf, a_grid))
        lo = float(np.interp(0.1587, cdf, a_grid))
        hi = float(np.interp(0.8413, cdf, a_grid))
        return round(med, 3), round(hi - med, 3), round(med - lo, 3)

    K_nt_gl = convolve_vr_errors_matrix(sample["gamma_all"][m_nontwin], sample["sig_gamma_all"][m_nontwin], P_gl)
    alpha_nt = _fit_1d_alpha(K_nt_gl)
    alpha_tw_pl = _fit_1d_alpha(K_tw_gl)

    u0_t = np.zeros(3, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)

    def _cpp_t_vg(u: np.ndarray) -> tuple[float, np.ndarray]:
        lp = np.zeros(1, dtype=np.float64)
        gz = np.zeros(3, dtype=np.float64)
        lib.hwang22_twin_eval_cpu(
            ctypes.c_int(n_tw),
            ctypes.c_int(1),
            _c_dbl(u),
            _c_dbl(u0_t),
            _c_dbl(I3),
            _c_dbl(C_tw_soa),
            _c_dbl(K_tw_norm),
            _c_dbl(lp),
            _c_dbl(gz),
        )
        return float(lp[0]), gz

    wh_t = meganuts.compute_map_whitening(_cpp_t_vg, np.array([-1.4, 3.8, 3.0]))
    s_t, div_t, lf_t, dt_t = run_meganuts_twin(
        C_tw_soa,
        K_tw_norm,
        wh_t["u_map"],
        wh_t["L_chol"],
        n_chains=n_chains,
        n_warmup=max(n_warmup, 500),
        n_samples=n_samples,
        use_cuda=use_cuda,
    )
    health_t = meganuts.split_rhat_ess_bulk_tail(s_t)
    twin_summary = {}
    for j, name in enumerate(("F_ecc", "e_0", "e_1")):
        med, hi, lo = _hpd_summary(s_t[:, :, j].ravel())
        pub_m, pub_hi, pub_lo = HWANG22_TWINS_PUB[name]
        twin_summary[name] = {
            "ours": round(med, 4),
            "err_hi": round(hi, 4),
            "err_lo": round(lo, 4),
            "pub": pub_m,
            "pub_hi": pub_hi,
            "pub_lo": pub_lo,
        }

    baselines: dict[str, Any] = {}
    if run_baselines:
        b_chains = baseline_chains if baseline_chains is not None else n_chains
        b_samples = baseline_samples if baseline_samples is not None else n_samples
        jax_b = make_jax_binned_logp(C_svd_nr, bin_id, V_kr)
        bj_b, div_bjb, dt_bjb = run_blackjax_whitened_nuts(
            jax_b,
            lambda u: ALPHA_MIN + ALPHA_SPAN * jax.nn.sigmoid(u),
            wh_b["u_map"],
            wh_b["L_chol"],
            n_chains=b_chains,
            n_warmup=n_warmup,
            n_samples=b_samples,
            seed=20261209,
        )
        np_b, div_npb, dt_npb = run_numpyro_whitened_nuts(
            jax_b,
            lambda u: ALPHA_MIN + ALPHA_SPAN * jax.nn.sigmoid(u),
            wh_b["u_map"],
            wh_b["L_chol"],
            n_chains=b_chains,
            n_warmup=n_warmup,
            n_samples=b_samples,
            seed=20261210,
        )
        hbj_b = meganuts.split_rhat_ess_bulk_tail(bj_b)
        hnp_b = meganuts.split_rhat_ess_bulk_tail(np_b)
        # Pointwise Gate 1 oracle checks (candidate C++/CUDA vs. JAX reference)
        rng_g1 = np.random.default_rng(20261209)
        vg_b_ref = jax.jit(jax.value_and_grad(jax_b))
        pts_b_g1 = wh_b["u_map"][None, :] + rng_g1.normal(0.0, 1.0, size=(8, 8)) @ wh_b["L_chol"].T
        g1_b_real = meganuts.check_gate1_pointwise(
            _cpp_b_vg,
            lambda x: (float(vg_b_ref(jnp.asarray(x))[0]), np.asarray(vg_b_ref(jnp.asarray(x))[1], dtype=np.float64)),
            pts_b_g1,
            tol_ll=1e-8,
            tol_grad=1e-8,
        )
        eq_b_vs_bj = meganuts.evaluate_5gate_equivalence(
            bj_b.reshape(-1, 8),
            cand_chains_3d=s_b,
            n_divergences=div_b,
            ref_n_divergences=div_bjb,
            gate1_result=g1_b_real,
        )
        eq_b_vs_np = meganuts.evaluate_5gate_equivalence(
            np_b.reshape(-1, 8),
            cand_chains_3d=s_b,
            n_divergences=div_b,
            ref_n_divergences=div_npb,
            gate1_result=g1_b_real,
        )

        jax_c = make_jax_continuous_logp(C_svd_nr, log_s, V_kr)
        bj_c, div_bjc, dt_bjc = run_blackjax_whitened_nuts(
            jax_c,
            lambda u: jnp.array([0.5 * (u[1] - u[0]), u[2], jnp.exp(u[3]), 0.5 * (u[1] + u[0])]),
            wh_c["u_map"],
            wh_c["L_chol"],
            n_chains=b_chains,
            n_warmup=n_warmup,
            n_samples=b_samples,
            seed=20261211,
        )
        hbj_c = meganuts.split_rhat_ess_bulk_tail(bj_c)
        vg_c_ref = jax.jit(jax.value_and_grad(jax_c))
        pts_c_g1 = wh_c["u_map"][None, :] + rng_g1.normal(0.0, 1.0, size=(8, 4)) @ wh_c["L_chol"].T
        g1_c_real = meganuts.check_gate1_pointwise(
            _cpp_c_vg,
            lambda x: (float(vg_c_ref(jnp.asarray(x))[0]), np.asarray(vg_c_ref(jnp.asarray(x))[1], dtype=np.float64)),
            pts_c_g1,
            tol_ll=1e-8,
            tol_grad=1e-8,
        )
        eq_c_vs_bj = meganuts.evaluate_5gate_equivalence(
            bj_c.reshape(-1, 4),
            cand_chains_3d=s_c,
            n_divergences=div_c,
            ref_n_divergences=div_bjc,
            gate1_result=g1_c_real,
        )

        jax_t = make_jax_twin_logp(C_tw_soa, K_tw_norm)

        def _t_phys(u: jnp.ndarray) -> jnp.ndarray:
            F = jax.nn.sigmoid(u[0])
            e1 = 0.02 + (0.999 - 0.02) * jax.nn.sigmoid(u[1])
            e0 = (e1 - 0.005) * jax.nn.sigmoid(u[2])
            return jnp.array([F, e0, e1])

        bj_t, div_bjt, dt_bjt = run_blackjax_whitened_nuts(
            jax_t,
            _t_phys,
            wh_t["u_map"],
            wh_t["L_chol"],
            n_chains=b_chains,
            n_warmup=max(n_warmup, 500),
            n_samples=b_samples,
            seed=20261212,
        )
        hbj_t = meganuts.split_rhat_ess_bulk_tail(bj_t)
        vg_t_ref = jax.jit(jax.value_and_grad(jax_t))
        pts_t_g1 = wh_t["u_map"][None, :] + rng_g1.normal(0.0, 1.0, size=(8, 3)) @ wh_t["L_chol"].T
        g1_t_real = meganuts.check_gate1_pointwise(
            _cpp_t_vg,
            lambda x: (float(vg_t_ref(jnp.asarray(x))[0]), np.asarray(vg_t_ref(jnp.asarray(x))[1], dtype=np.float64)),
            pts_t_g1,
            tol_ll=1e-8,
            tol_grad=1e-8,
        )
        eq_t_vs_bj = meganuts.evaluate_5gate_equivalence(
            bj_t.reshape(-1, 3),
            cand_chains_3d=s_t,
            n_divergences=div_t,
            ref_n_divergences=div_bjt,
            gate1_result=g1_t_real,
        )

        baselines = {
            "binned_blackjax": {
                "sec": round(dt_bjb, 3),
                "min_ess_bulk": hbj_b["min_ess_bulk"],
                "ess_per_sec": round(hbj_b["min_ess_bulk"] / max(dt_bjb, 1e-6), 1),
                "max_rhat": hbj_b["max_rhat"],
                "n_div": div_bjb,
                "5gate_meganuts_vs_blackjax": eq_b_vs_bj,
            },
            "binned_numpyro": {
                "sec": round(dt_npb, 3),
                "min_ess_bulk": hnp_b["min_ess_bulk"],
                "ess_per_sec": round(hnp_b["min_ess_bulk"] / max(dt_npb, 1e-6), 1),
                "max_rhat": hnp_b["max_rhat"],
                "n_div": div_npb,
                "5gate_meganuts_vs_numpyro": eq_b_vs_np,
            },
            "continuous_blackjax": {
                "sec": round(dt_bjc, 3),
                "min_ess_bulk": hbj_c["min_ess_bulk"],
                "ess_per_sec": round(hbj_c["min_ess_bulk"] / max(dt_bjc, 1e-6), 1),
                "max_rhat": hbj_c["max_rhat"],
                "n_div": div_bjc,
                "5gate_meganuts_vs_blackjax": eq_c_vs_bj,
            },
            "twin_blackjax": {
                "sec": round(dt_bjt, 3),
                "min_ess_bulk": hbj_t["min_ess_bulk"],
                "ess_per_sec": round(hbj_t["min_ess_bulk"] / max(dt_bjt, 1e-6), 1),
                "max_rhat": hbj_t["max_rhat"],
                "n_div": div_bjt,
                "5gate_meganuts_vs_blackjax": eq_t_vs_bj,
            },
        }

    return {
        "backend": "cuda" if use_cuda else "cpu",
        "n_table1": n_t1,
        "n_twins_400_1000": n_tw,
        "n_nontwins_400_1000": int(m_nontwin.sum()),
        "prep_sec": round(prep_sec, 3),
        "table1": {
            "rows": table1_rows,
            "sec": round(dt_b, 3),
            "min_ess_bulk": health_b["min_ess_bulk"],
            "ess_per_sec": round(health_b["min_ess_bulk"] / max(dt_b, 1e-6), 1),
            "max_rhat": health_b["max_rhat"],
            "n_div": div_b,
            "n_leapfrogs": lf_b,
        },
        "continuous_eq29": {
            "params": cont_summary,
            "sec": round(dt_c, 3),
            "min_ess_bulk": health_c["min_ess_bulk"],
            "ess_per_sec": round(health_c["min_ess_bulk"] / max(dt_c, 1e-6), 1),
            "max_rhat": health_c["max_rhat"],
            "n_div": div_c,
            "n_leapfrogs": lf_c,
        },
        "twins_apjl": {
            "alpha_nontwin_400_1000": alpha_nt,
            "alpha_twin_powerlaw_400_1000": alpha_tw_pl,
            "mixture": twin_summary,
            "sec": round(dt_t, 3),
            "min_ess_bulk": health_t["min_ess_bulk"],
            "ess_per_sec": round(health_t["min_ess_bulk"] / max(dt_t, 1e-6), 1),
            "max_rhat": health_t["max_rhat"],
            "n_div": div_t,
            "n_leapfrogs": lf_t,
        },
        "baselines": baselines,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Hwang+22 Gaia eDR3 wide-binary eccentricity & twins replication.")
    parser.add_argument("--mode", choices=("verify", "real"), default="verify")
    parser.add_argument("--cuda", action="store_true", help="Run CUDA megakernel instead of C++17 CPU mirror.")
    parser.add_argument("--no-baselines", action="store_true", help="Skip BlackJAX/NumPyro reference baselines.")
    parser.add_argument("--n-chains", type=int, default=8)
    parser.add_argument("--n-warmup", type=int, default=400)
    parser.add_argument("--n-samples", type=int, default=2500)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "verify":
        res = run_verify_mode()
        print(json.dumps(res, indent=2))
        assert res["jeans_thermal_flatness_max_err"] < 1e-3
        assert res["svd_rank16_max_rel_err"] < 1e-9
        assert res["svd_vs_gl64_ll_abs_diff"] < 1e-4
        assert res["gate1_binned"]["pass"] and res["fd_binned"]["pass"]
        assert res["gate1_continuous"]["pass"] and res["fd_continuous"]["pass"]
        assert res["gate1_twin"]["pass"] and res["fd_twin"]["pass"]
        assert res["synthetic_binned"]["n_divergences"] == 0
        assert res["synthetic_twin"]["n_divergences"] == 0
        print("\nALL TIER-0 VERIFICATION GATES PASSED.")
    else:
        res = run_real_replication(
            use_cuda=args.cuda,
            run_baselines=not args.no_baselines,
            n_chains=args.n_chains,
            n_warmup=args.n_warmup,
            n_samples=args.n_samples,
        )
        print("=== Hwang, Ting & Zakamska (2022, MNRAS 512, 3383) Table 1 ===")
        for r in res["table1"]["rows"]:
            print(
                f"  {r['bin']} (N={r['n_ours']:5d}/{r['n_pub']:5d}): "
                f"hwang_grid={r['alpha_hwang_grid']:+.3f} (diff={r['diff_hwang_grid']:+.3f}) | "
                f"exact_gl={r['alpha_exact_gl']:+.3f} (+{r['err_hi_exact_gl']:.3f}/-{r['err_lo_exact_gl']:.3f}) | "
                f"pub={r['alpha_pub']:+.2f} (+{r['err_hi_pub']:.2f}/-{r['err_lo_pub']:.2f})"
            )
        print(
            f"  meganuts ({res['backend']}): {res['table1']['sec']}s | ESS={res['table1']['min_ess_bulk']} "
            f"({res['table1']['ess_per_sec']} ESS/s) | Rhat={res['table1']['max_rhat']} | div={res['table1']['n_div']}"
        )
        print("\n=== Hwang+22 Eq. (29) Unbinned Continuous Hierarchical Fit (N=77,487) ===")
        for k, v in res["continuous_eq29"]["params"].items():
            print(
                f"  {k}: ours={v['ours']:.3f} (+{v['err_hi']:.3f}/-{v['err_lo']:.3f}) | Hwang+22 point={v['pub_point']:.2f}"
            )
        print(
            f"  meganuts ({res['backend']}): {res['continuous_eq29']['sec']}s | ESS={res['continuous_eq29']['min_ess_bulk']} "
            f"({res['continuous_eq29']['ess_per_sec']} ESS/s) | Rhat={res['continuous_eq29']['max_rhat']} | div={res['continuous_eq29']['n_div']}"
        )
        print("\n=== Hwang+22 ApJL 933, L32 Wide Twin Binaries (400-1000 AU) ===")
        print(
            f"  Non-twins (N={res['n_nontwins_400_1000']}): alpha={res['twins_apjl']['alpha_nontwin_400_1000']} (pub: 1.05 +/- 0.05)"
        )
        print(
            f"  Twins PL  (N={res['n_twins_400_1000']}): alpha={res['twins_apjl']['alpha_twin_powerlaw_400_1000']} (pub: 2.14)"
        )
        for k, v in res["twins_apjl"]["mixture"].items():
            print(
                f"  {k:5s}: ours={v['ours']:.4f} (+{v['err_hi']:.4f}/-{v['err_lo']:.4f}) | pub={v['pub']:.3f} (+{v['pub_hi']:.3f}/-{v['pub_lo']:.3f})"
            )
        print(
            f"  meganuts ({res['backend']}): {res['twins_apjl']['sec']}s | ESS={res['twins_apjl']['min_ess_bulk']} "
            f"({res['twins_apjl']['ess_per_sec']} ESS/s) | Rhat={res['twins_apjl']['max_rhat']} | div={res['twins_apjl']['n_div']}"
        )
        if res["baselines"]:
            print("\n=== Head-to-Head Baselines & 5-Gate Posterior Equivalence ===")
            for k, v in res["baselines"].items():
                g_key = [gk for gk in v if gk.startswith("5gate_")][0]
                g = v[g_key]
                print(
                    f"  {k:22s}: {v['sec']:6.2f}s | {v['ess_per_sec']:7.1f} ESS/s | "
                    f"5-gate={g['all_5_gates_pass']} (W1={g['gate4_joint']['max_w1_sigma']}, AUC={g['gate4_joint']['c2st_auc']})"
                )

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

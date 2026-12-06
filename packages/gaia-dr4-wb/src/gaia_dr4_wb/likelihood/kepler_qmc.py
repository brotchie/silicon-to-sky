"""Scrambled 5D Sobol Quasi-Monte-Carlo Kepler orbit generator in pair-aligned frame."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import qmc


def solve_kepler_np(M: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Solve `E - e sin(E) = M` to `< 1e-13` via Halley's cubic iteration up to `e = 0.999`."""
    M_mod = np.mod(M, 2.0 * np.pi)
    E = np.where(
        e < 0.8,
        M_mod + e * np.sin(M_mod) + 0.5 * (e**2) * np.sin(2.0 * M_mod),
        M_mod + 0.85 * e * np.sign(np.sin(M_mod)),
    )
    for _ in range(24):
        sin_E = np.sin(E)
        cos_E = np.cos(E)
        f = E - e * sin_E - M_mod
        fp = 1.0 - e * cos_E
        fpp = e * sin_E
        denom = fp - 0.5 * f * fpp / np.maximum(fp, 1e-12)
        dE = f / np.maximum(denom, 1e-12)
        E = E - dE
        if np.max(np.abs(dE)) < 1e-13:
            break
    return E


def build_kepler_crn_library(n_draws: int = 4096, seed: int = 20261204, e_max: float = 0.999) -> dict[str, np.ndarray]:
    """Generate `n_draws` scrambled 5D Sobol QMC dimensionless 3D Keplerian orbits projected into `(vpar_tilde, vperp_tilde)`."""
    m_pow = int(round(math.log2(n_draws)))
    if (1 << m_pow) == n_draws:
        sampler = qmc.Sobol(d=5, scramble=True, seed=seed)
        u = sampler.random_base2(m=m_pow)
    else:
        rng = np.random.default_rng(seed)
        u = rng.uniform(0.0, 1.0, size=(n_draws, 5))

    ecc = 0.005 + (float(e_max) - 0.005) * u[:, 0]
    M = 2.0 * np.pi * u[:, 1]
    omega = 2.0 * np.pi * u[:, 2]
    Omega = 2.0 * np.pi * u[:, 3]
    cos_i = 2.0 * u[:, 4] - 1.0
    sin_i = np.sqrt(np.maximum(0.0, 1.0 - cos_i**2))

    E = solve_kepler_np(M, ecc)
    cos_E, sin_E = np.cos(E), np.sin(E)
    sq = np.sqrt(1.0 - ecc**2)

    x_o = cos_E - ecc
    y_o = sq * sin_E
    r_o = 1.0 - ecc * cos_E
    vx_o = -sin_E / r_o
    vy_o = (sq * cos_E) / r_o

    cw, sw = np.cos(omega), np.sin(omega)
    cO, sO = np.cos(Omega), np.sin(Omega)

    Px = cO * cw - sO * sw * cos_i
    Py = sO * cw + cO * sw * cos_i
    Pz = sw * sin_i
    Qx = -cO * sw - sO * cw * cos_i
    Qy = -sO * sw + cO * cw * cos_i
    Qz = cw * sin_i

    X = Px * x_o + Qx * y_o
    Y = Py * x_o + Qy * y_o
    Z = Pz * x_o + Qz * y_o
    VX = Px * vx_o + Qx * vy_o
    VY = Py * vx_o + Qy * vy_o
    VZ = Pz * vx_o + Qz * vy_o

    s_over_a = np.maximum(np.hypot(X, Y), 1e-4)
    r_3d = np.sqrt(X * X + Y * Y + Z * Z)
    ux = X / s_over_a
    uy = Y / s_over_a
    vpar_a = VX * ux + VY * uy
    vperp_a = -VX * uy + VY * ux

    scale = np.sqrt(s_over_a)
    vpar_tilde = vpar_a * scale
    vperp_tilde = vperp_a * scale
    vz_tilde = VZ * scale
    v_tilde = np.hypot(vpar_tilde, vperp_tilde)

    return {
        "ecc": ecc,
        "s_over_a": s_over_a,
        "s_to_r3d": s_over_a / r_3d,
        "vpar_tilde": vpar_tilde,
        "vperp_tilde": vperp_tilde,
        "vx_tilde": vpar_tilde,
        "vy_tilde": vperp_tilde,
        "vz_tilde": vz_tilde,
        "v_tilde": v_tilde,
    }

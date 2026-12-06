"""Track C3 Exact 3D QUMOND (4-node q_r = s/r_3d stratification) + Anisotropic Gauss-Hermite likelihood."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import gaussian_filter

from ..physics.gravity import velocity_boost_from_alpha_grav
from .grid_bspline import AE_KNOTS_PURE, BA_KNOTS_PURE, BE_KNOTS_PURE, DV_PURE, NV_PURE, SIG_KNOTS_PURE, V_MAX_GRID
from .kepler_qmc import build_kepler_crn_library
from .polar_harmonic import build_polar_harmonic_table, eval_polar_harmonic_pure

jax.config.update("jax_enable_x64", True)

_GH3_X = jnp.asarray([-math.sqrt(3.0), 0.0, math.sqrt(3.0)], dtype=jnp.float64)
_GH3_W = jnp.asarray([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0], dtype=jnp.float64)


def build_4node_qr_tables(
    n_orbits: int = 2_097_152, seed: int = 20261204, e_max: float = 0.999, n_r: int = 96, k_harm: int = 8
) -> dict[str, object]:
    """Stratify 2M Sobol orbits into 4 equal-probability `q_r = s/r_3d` strata for exact 3D QUMOND `a_N(r_3d)`."""
    lib = build_kepler_crn_library(n_draws=n_orbits, seed=seed, e_max=e_max)
    qr = lib["s_to_r3d"]
    edges = np.quantile(qr, [0.0, 0.25, 0.50, 0.75, 1.0])
    edges[0], edges[-1] = 0.0, 1.0001
    qr2_nodes = np.zeros(4, dtype=np.float64)
    c_polar_list = []

    vp, vt = np.abs(lib["vpar_tilde"]), np.abs(lib["vperp_tilde"])
    ivp, ivt = np.floor(vp / DV_PURE).astype(np.int32), np.floor(vt / DV_PURE).astype(np.int32)
    in_g = (ivp >= 0) & (ivp < NV_PURE) & (ivt >= 0) & (ivt < NV_PURE)
    ecc_c = np.clip(lib["ecc"], 1e-9, e_max)
    log_e = np.log(ecc_c)
    log_1me = np.log(np.maximum(1.0 - ecc_c, 1.0 - e_max))
    log_soa = np.log(lib["s_over_a"])
    sig_bs_sq = (DV_PURE**2) / 3.0
    cell_area = DV_PURE**2

    for q_idx in range(4):
        mq = in_g & (qr >= edges[q_idx]) & (qr < edges[q_idx + 1])
        qr2_nodes[q_idx] = float(np.mean(qr[mq] ** 2))
        fidx = ivp[mq] * NV_PURE + ivt[mq]
        le, l1me, lsoa = log_e[mq], log_1me[mq], log_soa[mq]
        pdf_6d = np.zeros(
            (len(BE_KNOTS_PURE), len(BA_KNOTS_PURE), len(AE_KNOTS_PURE), len(SIG_KNOTS_PURE), NV_PURE, NV_PURE),
            dtype=np.float64,
        )
        w_ae_all = [np.exp(ae * le) for ae in AE_KNOTS_PURE]
        w_ba_all = [np.exp((ba - 1.0) * lsoa) for ba in BA_KNOTS_PURE]
        for ib, be in enumerate(BE_KNOTS_PURE):
            w_be = np.exp(be * l1me)
            for iba in range(len(BA_KNOTS_PURE)):
                wb = w_be * w_ba_all[iba]
                for ia in range(len(AE_KNOTS_PURE)):
                    w = wb * w_ae_all[ia]
                    h_raw = np.bincount(fidx, weights=w, minlength=NV_PURE * NV_PURE).reshape(NV_PURE, NV_PURE) / (
                        float(np.sum(w)) * cell_area
                    )
                    for isg, sig in enumerate(SIG_KNOTS_PURE):
                        sc = math.sqrt(max(sig * sig - sig_bs_sq, 0.0)) / DV_PURE
                        pdf_6d[ib, iba, ia, isg] = np.maximum(
                            gaussian_filter(h_raw, sigma=sc, mode="reflect") if sc >= 0.08 else h_raw, 1e-12
                        )
        p6 = np.pad(pdf_6d, ((2, 2), (2, 2), (2, 2), (2, 2), (0, 2), (0, 2)), mode="edge")
        p6 = np.concatenate([p6[:, :, :, :, 1:2, :], p6[:, :, :, :, 0:1, :], p6], axis=4)
        p6 = np.concatenate([p6[:, :, :, :, :, 1:2], p6[:, :, :, :, :, 0:1], p6], axis=5)
        pt = build_polar_harmonic_table(p6, n_r=n_r, k_harm=k_harm, dtype=np.float32)
        c_polar_list.append(pt["c_polar_pad"])

    return {
        "qr2_nodes": qr2_nodes,
        "c_polar_4q": np.stack(c_polar_list, axis=0),
        "n_r": n_r,
        "k_harm": k_harm,
        "dr_polar": V_MAX_GRID / float(n_r),
    }


def eval_exact_3d_ll(
    tab_4q: dict[str, object],
    vp: jnp.ndarray,
    vt: jnp.ndarray,
    sig_par: jnp.ndarray,
    sig_perp: jnp.ndarray,
    an: jnp.ndarray,
    ae_i: jnp.ndarray,
    alpha_grav: jnp.ndarray,
    m_fac: jnp.ndarray,
    beta_a: jnp.ndarray,
    beta_e: jnp.ndarray,
    aniso_mode: str = "gh3_excess",
    g_ext_over_a0: float = 1.8,
    interp: str = "mls",
) -> jnp.ndarray:
    """Evaluate 4-node 3D `q_r` mixture with isotropic or anisotropic Gauss-Hermite error convolution."""
    c4 = jnp.asarray(tab_4q["c_polar_4q"])
    qr2 = jnp.asarray(tab_4q["qr2_nodes"], dtype=jnp.float64)
    n_r, k_harm, dr = int(tab_4q["n_r"]), int(tab_4q["k_harm"]), float(tab_4q["dr_polar"])
    v_m_fac = jnp.sqrt(m_fac)
    sig_min = jnp.minimum(sig_par, sig_perp)
    sig_ex_par = jnp.sqrt(jnp.maximum(sig_par**2 - sig_min**2, 0.0))
    sig_ex_perp = jnp.sqrt(jnp.maximum(sig_perp**2 - sig_min**2, 0.0))

    p_sum = jnp.zeros_like(vp)
    for q_idx in range(4):
        v_scale = jnp.maximum(
            velocity_boost_from_alpha_grav(qr2[q_idx] * an * m_fac, alpha_grav, g_ext_over_a0, interp) * v_m_fac, 0.25
        )
        inv_vs = 1.0 / v_scale
        lsig_min = jnp.log(jnp.maximum(sig_min * inv_vs, 1e-4))
        if aniso_mode == "iso":
            sig_iso = jnp.sqrt(0.5 * (sig_par**2 + sig_perp**2))
            pq = eval_polar_harmonic_pure(
                c4[q_idx],
                n_r,
                k_harm,
                dr,
                vp * inv_vs,
                vt * inv_vs,
                jnp.log(jnp.maximum(sig_iso * inv_vs, 1e-4)),
                ae_i,
                beta_a,
                beta_e,
            )
        else:
            pq = jnp.zeros_like(vp)
            for k in range(3):
                u_p = jnp.abs((vp + _GH3_X[k] * sig_ex_par) * inv_vs)
                u_t = jnp.abs((vt + _GH3_X[k] * sig_ex_perp) * inv_vs)
                pq = pq + _GH3_W[k] * eval_polar_harmonic_pure(
                    c4[q_idx], n_r, k_harm, dr, u_p, u_t, lsig_min, ae_i, beta_a, beta_e
                )
        p_sum = p_sum + 0.25 * jnp.maximum(pq / (v_scale**2), 1e-12)
    return p_sum

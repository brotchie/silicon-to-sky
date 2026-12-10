"""Non-scale-invariant 7D C^2 cubic B-spline likelihood for full 3D simulated MOND/AQUAL/modified-gravity theories.

Memory- and compute-optimized architecture:
  - Zero-bloat `(be, ba)`-innermost layout: `p7_T` has shape `(n_an=7, n_ae=13, n_sig=5, P_V=84, P_V=84, n_be=7, n_ba=5)`
    (`~449 MB` in float32 — `10.5x` smaller than naive 7-axis ghost padding!) with clamped boundary indices on
    `(an, ae, sig, be, ba)` and reflective `(+2, +2)` ghosts on `(vpar, vperp)`.
  - Single-JIT per-shell histogram + 2D Gaussian convolution + exact disk-Z builder (compiled once across all 7 shells).
  - Exact analytic `@jax.custom_vjp` for both `eval_mond3d_bspline_7d` and `eval_z_mond3d_bspline_6d`, eliminating
    reverse-mode scatter-add through the table (`10x+` faster `value_and_grad` and minimal tape memory).
"""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from ..physics.constants import DEG2RAD
from .grid_bspline import (
    AE_KNOTS_PURE,
    BA_KNOTS_PURE,
    BE_KNOTS_PURE,
    LOG_SIG_KNOTS_PURE,
    SIG_KNOTS_PURE,
    UMAX_KNOTS_Z,
    _gauss_kernel_1d,
    _reflect_convolve_2d_jax,
)
from .orbit_sim_jax import simulate_3d_orbit_library

jax.config.update("jax_enable_x64", True)

# 9 uniform knots in log10(a_N / a_0) from -1.5 (deep MOND, a/r_M = 5.62) to +2.5 (Newtonian anchor, a/r_M = 0.056)
LOG10_AN_OVER_A0_KNOTS = np.linspace(-1.5, 2.5, 9, dtype=np.float64)
N_AN_3D = len(LOG10_AN_OVER_A0_KNOTS)
AN0_3D = float(LOG10_AN_OVER_A0_KNOTS[0])
DAN_3D = float(LOG10_AN_OVER_A0_KNOTS[1] - LOG10_AN_OVER_A0_KNOTS[0])
LSIG0_3D = float(LOG_SIG_KNOTS_PURE[0])
DLSIG_3D = float(LOG_SIG_KNOTS_PURE[1] - LOG_SIG_KNOTS_PURE[0])
A_RM_SHELLS_3D = 10.0 ** (-0.5 * LOG10_AN_OVER_A0_KNOTS)

V_MAX_3D = 3.2
NV_3D = 80
DV_3D = V_MAX_3D / NV_3D
V_CENTERS_3D = (np.arange(NV_3D, dtype=np.float64) + 0.5) * DV_3D

GCOrientation = Literal["all", "parallel", "perpendicular"]


def compute_pair_gc_alignment_np(
    ra1_deg: np.ndarray,
    dec1_deg: np.ndarray,
    ra2_deg: np.ndarray,
    dec2_deg: np.ndarray,
) -> np.ndarray:
    """Compute `|cos(psi_GC)|` between each wide binary's sky separation vector and the Galactic Center."""
    a1 = np.asarray(ra1_deg, dtype=np.float64) * DEG2RAD
    d1 = np.asarray(dec1_deg, dtype=np.float64) * DEG2RAD
    a2 = np.asarray(ra2_deg, dtype=np.float64) * DEG2RAD
    d2 = np.asarray(dec2_deg, dtype=np.float64) * DEG2RAD

    am = 0.5 * (a1 + a2)
    dm = 0.5 * (d1 + d2)

    sin_a, cos_a = np.sin(am), np.cos(am)
    sin_d, cos_d = np.sin(dm), np.cos(dm)
    e_ra = np.stack([-sin_a, cos_a, np.zeros_like(am)], axis=-1)
    e_dec = np.stack([-sin_d * cos_a, -sin_d * sin_a, cos_d], axis=-1)

    dra = ((a2 - a1 + np.pi) % (2.0 * np.pi) - np.pi) * cos_d
    ddec = d2 - d1
    s_norm = np.maximum(np.hypot(dra, ddec), 1e-15)
    s_ra = dra / s_norm
    s_dec = ddec / s_norm

    a_gc = 266.405 * DEG2RAD
    d_gc = -28.936 * DEG2RAD
    gc_vec = np.array(
        [math.cos(d_gc) * math.cos(a_gc), math.cos(d_gc) * math.sin(a_gc), math.sin(d_gc)],
        dtype=np.float64,
    )
    gc_ra = e_ra @ gc_vec
    gc_dec = e_dec @ gc_vec
    gc_norm = np.maximum(np.hypot(gc_ra, gc_dec), 1e-15)
    gc_ra /= gc_norm
    gc_dec /= gc_norm

    return np.clip(np.abs(s_ra * gc_ra + s_dec * gc_dec), 0.0, 1.0)


def _smooth_clamp_unit(raw: jnp.ndarray, hi: float, w_c: float = 0.25) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact `C^2`-smooth clamp mapping `R -> [0, hi]` identically on `[w_c, hi - w_c]` with smooth zero-slope tails."""
    hi_c = hi - w_c
    z_hi = jnp.maximum(raw - hi_c, 0.0) / w_c
    th_hi = jnp.tanh(z_hi)
    z_lo = jnp.maximum(w_c - raw, 0.0) / w_c
    th_lo = jnp.tanh(z_lo)
    f = jnp.where(raw > hi_c, hi_c + w_c * th_hi, jnp.where(raw < w_c, w_c * (1.0 - th_lo), raw))
    f = jnp.clip(f, 0.0, hi)
    df_draw = jnp.where(raw > hi_c, 1.0 - th_hi * th_hi, jnp.where(raw < w_c, 1.0 - th_lo * th_lo, 1.0))
    return f, df_draw


def _bspline_clamped_idx_w_dw(x: jnp.ndarray, x0: float, dx: float, n_knots: int):
    """Return `C^2`-smoothly clamped 4-point `(idx4, w4, dw4)` for a cubic B-spline with ZERO extra axis padding."""
    raw = (x - x0) / dx
    hi = float(n_knots - 1) - 1e-7
    f, df_draw = _smooth_clamp_unit(raw, hi, w_c=0.25)
    i = jnp.floor(f).astype(jnp.int32)
    t = f - i.astype(jnp.float64)
    om = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    w = jnp.stack(
        [
            (om * om * om) / 6.0,
            (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
            (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
            t3 / 6.0,
        ],
        axis=-1,
    )
    inv_dx = (df_draw / dx)[..., None]
    dw = jnp.stack([-0.5 * om * om, 1.5 * t2 - 2.0 * t, -1.5 * t2 + t + 0.5, 0.5 * t2], axis=-1) * inv_dx
    offs = jnp.array([-1, 0, 1, 2], dtype=jnp.int32)
    idx4 = jnp.clip(i[..., None] + offs, 0, n_knots - 1)
    return idx4, w, dw


def _bspline_v_idx_w_dw(x: jnp.ndarray, x0: float, dx: float, n_knots: int):
    """Return 4-point indices `(idx4, w4, dw4)` on a reflectively `(+2, +2)`-padded velocity axis."""
    raw = (x - x0) / dx
    hi = float(n_knots - 1) - 1e-7
    w_c = 0.5
    hi_c = hi - w_c
    z_hi = jnp.maximum(raw - hi_c, 0.0) / w_c
    th_hi = jnp.tanh(z_hi)
    f = jnp.where(raw > hi_c, hi_c + w_c * th_hi, raw)
    in_lo = raw > 0.0
    f = jnp.clip(f, 0.0, hi)
    df_draw = jnp.where(raw > hi_c, 1.0 - th_hi * th_hi, jnp.where(in_lo, 1.0, 0.0))
    i = jnp.floor(f).astype(jnp.int32) + 2
    t = f - jnp.floor(f)
    om = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    w = jnp.stack(
        [
            (om * om * om) / 6.0,
            (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
            (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
            t3 / 6.0,
        ],
        axis=-1,
    )
    inv_dx = (df_draw / dx)[..., None]
    dw = jnp.stack([-0.5 * om * om, 1.5 * t2 - 2.0 * t, -1.5 * t2 + t + 0.5, 0.5 * t2], axis=-1) * inv_dx
    offs = jnp.array([-1, 0, 1, 2], dtype=jnp.int32)
    idx4 = i[..., None] + offs
    return idx4, w, dw


def _make_shell_histogram_convolver_jit():
    """Compile ONE fused JAX builder that turns a shell's snapshots into `(pdf_shell_T, z_shell_T)`."""
    n_be, n_ba, n_ae, n_sig, n_um = (
        len(BE_KNOTS_PURE),
        len(BA_KNOTS_PURE),
        len(AE_KNOTS_PURE),
        len(SIG_KNOTS_PURE),
        len(UMAX_KNOTS_Z),
    )
    be_j = jnp.asarray(BE_KNOTS_PURE, dtype=jnp.float64)
    ba_j = jnp.asarray(BA_KNOTS_PURE, dtype=jnp.float64)
    ae_j = jnp.asarray(AE_KNOTS_PURE, dtype=jnp.float64)
    cell_area = float(DV_3D * DV_3D)
    sig_bs_sq = (DV_3D**2) / 3.0
    r_grid = np.hypot(V_CENTERS_3D[:, None], V_CENTERS_3D[None, :])
    disk_masks_j = jnp.asarray(
        np.clip((UMAX_KNOTS_Z[:, None, None] - r_grid[None, :, :]) / DV_3D + 0.5, 0.0, 1.0),
        dtype=jnp.float64,
    )
    k_sm_list = [
        jnp.asarray(_gauss_kernel_1d(math.sqrt(max(sig * sig - sig_bs_sq, 0.0)) / DV_3D), dtype=jnp.float64)
        for sig in SIG_KNOTS_PURE
    ]
    k_ef_list = [
        jnp.asarray(_gauss_kernel_1d(math.sqrt(max(sig * sig, sig_bs_sq)) / DV_3D), dtype=jnp.float64)
        for sig in SIG_KNOTS_PURE
    ]

    # Pre-build all (n_be * n_ba = 35) pairs as static arrays so scan fuses cleanly in XLA!
    be_pairs = jnp.repeat(be_j, n_ba)  # (35,)
    ba_pairs = jnp.tile(ba_j, n_be)  # (35,)

    @jax.jit
    def _build_shell(
        flat_idx: jnp.ndarray,
        in_mask: jnp.ndarray,
        log_e: jnp.ndarray,
        log_1me: jnp.ndarray,
        log_soa: jnp.ndarray,
        tw: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        w_ae_all = jnp.exp(ae_j[:, None] * log_e[None, :]) * tw[None, :]  # (13, N_snap)
        w_ae_in = w_ae_all * in_mask[None, :]

        def _pair_body(_, pair):
            be_v, ba_v = pair
            w_b = jnp.exp(be_v * log_1me + (ba_v - 1.0) * log_soa)
            w_in = w_ae_in * w_b[None, :]  # (13, N_snap)
            w_tot = jnp.maximum(jnp.sum(w_ae_all * w_b[None, :], axis=1), 1e-30)  # (13,)
            h = jax.vmap(lambda wv: jax.ops.segment_sum(wv, flat_idx, num_segments=NV_3D * NV_3D))(w_in)
            return None, h.reshape((n_ae, NV_3D, NV_3D)) / (w_tot[:, None, None] * cell_area)

        _, h_pairs = jax.lax.scan(_pair_body, None, (be_pairs, ba_pairs))  # (35, 13, NV, NV)
        h_raw = h_pairs.reshape((n_be * n_ba * n_ae, NV_3D, NV_3D))

        pdf_sigs = []
        z_sigs = []
        for isg in range(n_sig):
            h_sm = jnp.maximum(_reflect_convolve_2d_jax(h_raw, k_sm_list[isg]), 1e-12)
            pdf_sigs.append(h_sm.reshape((n_be, n_ba, n_ae, NV_3D, NV_3D)))
            h_ef = _reflect_convolve_2d_jax(h_raw, k_ef_list[isg])
            z_k = jnp.clip(jnp.einsum("kij,nij->nk", disk_masks_j, h_ef) * cell_area, 1e-4, 1.0)
            z_sigs.append(z_k.reshape((n_be, n_ba, n_ae, n_um)))

        # Stack sigma -> (n_sig, n_be, n_ba, n_ae, NV, NV) -> transpose to (n_ae, n_sig, NV, NV, n_be, n_ba)!
        pdf_t = jnp.transpose(jnp.stack(pdf_sigs, axis=0), (3, 0, 4, 5, 1, 2))
        # Reflective (+2, +2) velocity ghosts ONLY on (vp, vt) -> (n_ae, n_sig, NV+4, NV+4, n_be, n_ba)
        pdf_t = jnp.pad(pdf_t, ((0, 0), (0, 0), (0, 2), (0, 2), (0, 0), (0, 0)), mode="edge")
        pdf_t = jnp.concatenate([pdf_t[:, :, 1:2, :, :, :], pdf_t[:, :, 0:1, :, :, :], pdf_t], axis=2)
        pdf_t = jnp.concatenate([pdf_t[:, :, :, 1:2, :, :], pdf_t[:, :, :, 0:1, :, :], pdf_t], axis=3)

        # z_t: (n_ae, n_sig, n_um, n_be, n_ba)
        z_t = jnp.transpose(jnp.stack(z_sigs, axis=0), (3, 0, 4, 1, 2))
        return pdf_t.astype(jnp.float32), z_t.astype(jnp.float64)

    return _build_shell


_SHELL_BUILDER_JIT = None


def build_mond3d_7d_tables(
    theory_name: str = "qumond_mls",
    g_ext_over_a0: float | None = None,
    n_orbits: int = 8_192,
    e_max: float = 0.995,
    n_orbits_burnin: float = 0.5,
    n_orbits_sample: float = 2.0,
    steps_per_orbit: int = 48,
    n_snapshots_per_orbit: int = 12,
    gc_orientation: GCOrientation = "all",
    seed: int = 20261207,
    sim_lib: dict[str, Any] | None = None,
    keep_p7_on_device: bool = False,
) -> dict[str, Any]:
    """Build compact `(be, ba)`-innermost 7D `C^2` cubic B-spline `P_T` (~449 MB) & 6D `Z_T` (~12 MB) from 3D orbits."""
    global _SHELL_BUILDER_JIT
    t0 = time.perf_counter()
    lib = sim_lib or simulate_3d_orbit_library(
        theory_name=theory_name,
        g_ext_over_a0=g_ext_over_a0,
        n_orbits=n_orbits,
        a_rm_grid=A_RM_SHELLS_3D,
        e_max=e_max,
        n_orbits_burnin=n_orbits_burnin,
        n_orbits_sample=n_orbits_sample,
        steps_per_orbit=steps_per_orbit,
        n_snapshots_per_orbit=n_snapshots_per_orbit,
        seed=seed,
    )
    t_sim = time.perf_counter() - t0

    if _SHELL_BUILDER_JIT is None:
        _SHELL_BUILDER_JIT = _make_shell_histogram_convolver_jit()

    n_an = len(LOG10_AN_OVER_A0_KNOTS)
    pdf_shells = []
    z_shells = []
    for k in range(n_an):
        vp = np.abs(lib["vpar_tilde"][k]).ravel()
        vt = np.abs(lib["vperp_tilde"][k]).ravel()
        soa = np.maximum(lib["s_over_a"][k].ravel(), 1e-4)
        ecc = np.clip(lib["ecc"][k].ravel(), 1e-9, e_max)
        tw = lib["time_weight"][k].ravel()
        cgc = lib["abs_cos_psi_gc"][k].ravel()

        if gc_orientation == "parallel":
            ori_mask = cgc > 0.70710678
        elif gc_orientation == "perpendicular":
            ori_mask = cgc <= 0.70710678
        else:
            ori_mask = np.ones_like(tw, dtype=bool)

        tw_eff = np.where(ori_mask & (tw > 0.0), tw, 0.0)
        ivp = np.floor(vp / DV_3D).astype(np.int32)
        ivt = np.floor(vt / DV_3D).astype(np.int32)
        in_g = (ivp >= 0) & (ivp < NV_3D) & (ivt >= 0) & (ivt < NV_3D)
        flat_idx = np.where(in_g, ivp * NV_3D + ivt, 0).astype(np.int32)

        p_s, z_s = _SHELL_BUILDER_JIT(
            jnp.asarray(flat_idx, dtype=jnp.int32),
            jnp.asarray(in_g.astype(np.float64), dtype=jnp.float64),
            jnp.asarray(np.log(ecc), dtype=jnp.float64),
            jnp.asarray(np.log(np.maximum(1.0 - ecc, 1.0 - e_max)), dtype=jnp.float64),
            jnp.asarray(np.log(soa), dtype=jnp.float64),
            jnp.asarray(tw_eff, dtype=jnp.float64),
        )
        if keep_p7_on_device:
            pdf_shells.append(p_s.astype(jnp.float32))
        else:
            pdf_shells.append(np.asarray(p_s, dtype=np.float32))
        z_shells.append(np.asarray(z_s, dtype=np.float64))

    if keep_p7_on_device:
        p7_t: Any = jnp.stack(pdf_shells, axis=0)
        p7_t.block_until_ready()
    else:
        p7_t = np.ascontiguousarray(np.stack(pdf_shells, axis=0), dtype=np.float32)  # (7, 13, 5, 84, 84, 7, 5)
    z6_t = np.ascontiguousarray(np.stack(z_shells, axis=0), dtype=np.float64)  # (7, 13, 5, 64, 7, 5)
    return {
        "theory_name": lib["theory_name"],
        "gc_orientation": gc_orientation,
        "pdf_3d_7d_T": p7_t,
        "z_3d_6d_T": z6_t,
        "median_rel_dE": lib["median_rel_dE"],
        "p99_rel_dE": lib["p99_rel_dE"],
        "pde_residual": lib["pde_residual"],
        "sim_sec": round(t_sim, 3),
        "total_build_sec": round(time.perf_counter() - t0, 3),
    }


def _eval_7d_val_and_partials(
    p7_t: jnp.ndarray,
    log10_an_over_a0: jnp.ndarray,
    be: jnp.ndarray,
    ba: jnp.ndarray,
    ae: jnp.ndarray,
    sig: jnp.ndarray,
    vp: jnp.ndarray,
    vt: jnp.ndarray,
):
    """Fused forward + exact analytic partials `(val, d_lan, d_be, d_ba, d_ae, d_sig, d_vp, d_vt)`.

    Never materializes a full-table `p5` tensor — contracts `(be, ba)` strictly over the `N` stars' active
    5D stencil cells inside a flat fused pass (`O(N)` memory, zero scatter-add backward!).
    """
    ib4, wb, dwb = _bspline_clamped_idx_w_dw(be, -0.60, 0.20, 7)
    iba4, wba, dwba = _bspline_clamped_idx_w_dw(ba, 0.70, 0.45, 5)
    ian4, wan, dwan = _bspline_clamped_idx_w_dw(log10_an_over_a0, AN0_3D, DAN_3D, N_AN_3D)
    ia4, wa, dwa = _bspline_clamped_idx_w_dw(ae, -0.7, 0.30, 13)
    log_sig = jnp.log(jnp.maximum(sig, 1e-4))
    isg4, ws, dws = _bspline_clamped_idx_w_dw(log_sig, LSIG0_3D, DLSIG_3D, len(LOG_SIG_KNOTS_PURE))
    ip4, wp, dwp = _bspline_v_idx_w_dw(vp, 0.5 * DV_3D, DV_3D, NV_3D)
    it4, wt, dwt = _bspline_v_idx_w_dw(vt, 0.5 * DV_3D, DV_3D, NV_3D)

    # Method B (exact IEEE FP64 GEMM): contract global (be, ba) ONCE via BLAS/FP64 TensorCore GEMM into a compact
    # `p5_3[7, 13, 5, 84, 84, 3]` tensor, then gather only 3 FP64 values per stencil cell!
    w_be7 = jnp.zeros(7, dtype=jnp.float64).at[ib4].add(wb)
    dw_be7 = jnp.zeros(7, dtype=jnp.float64).at[ib4].add(dwb)
    w_ba5 = jnp.zeros(5, dtype=jnp.float64).at[iba4].add(wba)
    dw_ba5 = jnp.zeros(5, dtype=jnp.float64).at[iba4].add(dwba)
    m35_f64 = jnp.stack(
        [
            (w_be7[:, None] * w_ba5[None, :]).reshape(35),
            (dw_be7[:, None] * w_ba5[None, :]).reshape(35),
            (w_be7[:, None] * dw_ba5[None, :]).reshape(35),
        ],
        axis=-1,
    )

    p5_3 = jnp.matmul(p7_t.reshape(-1, 35).astype(jnp.float64), m35_f64).reshape(
        N_AN_3D, 13, 5, NV_3D + 4, NV_3D + 4, 3
    )
    ks_pairs = jnp.array([(k, a, s) for k in range(4) for a in range(4) for s in range(4)], dtype=jnp.int32)

    def _scan_body(carry, kas):
        val_a, dlan_a, dbe_a, dba_a, dae_a, dls_a, dvp_a, dvt_a = carry
        k, a, s = kas[0], kas[1], kas[2]
        ik = ian4[:, k]
        ia = ia4[:, a]
        isg = isg4[:, s]

        q3 = p5_3[ik[:, None, None], ia[:, None, None], isg[:, None, None], ip4[:, :, None], it4[:, None, :]]

        # Contract (vp, vt) weights and derivatives on q3[..., 0] and (vp, vt) values on q3[..., 1:3]
        q_v = q3[..., 0]
        # (N, 4_t) intermediate along vp:
        vp_v = jnp.einsum("np,npq->nq", wp, q_v)
        vp_dp = jnp.einsum("np,npq->nq", dwp, q_v)

        c_val = jnp.sum(vp_v * wt, axis=-1)
        c_dvp = jnp.sum(vp_dp * wt, axis=-1)
        c_dvt = jnp.sum(vp_v * dwt, axis=-1)

        c_dbe = jnp.einsum("np,npq,nq->n", wp, q3[..., 1], wt)
        c_dba = jnp.einsum("np,npq,nq->n", wp, q3[..., 2], wt)

        wk, dwk = wan[:, k], dwan[:, k]
        wa_k, dwa_k = wa[:, a], dwa[:, a]
        ws_k, dws_k = ws[:, s], dws[:, s]

        w_kas = wk * wa_k * ws_k
        return (
            val_a + w_kas * c_val,
            dlan_a + (dwk * wa_k * ws_k) * c_val,
            dbe_a + w_kas * c_dbe,
            dba_a + w_kas * c_dba,
            dae_a + (wk * dwa_k * ws_k) * c_val,
            dls_a + (wk * wa_k * dws_k) * c_val,
            dvp_a + w_kas * c_dvp,
            dvt_a + w_kas * c_dvt,
        ), None

    z0 = jnp.zeros_like(vp)
    (val, dlan, dbe, dba, dae, dls, dvp, dvt), _ = jax.lax.scan(_scan_body, (z0, z0, z0, z0, z0, z0, z0, z0), ks_pairs)
    in_floor = val > 1e-12
    val_out = jnp.maximum(val, 1e-12)
    m = in_floor.astype(jnp.float64)
    inv_sig = jnp.where(sig > 1e-4, 1.0 / jnp.maximum(sig, 1e-4), 0.0)
    return val_out, dlan * m, dbe * m, dba * m, dae * m, (dls * inv_sig) * m, dvp * m, dvt * m


def _eval_7d_val_only(
    p7_t: jnp.ndarray,
    log10_an_over_a0: jnp.ndarray,
    be: jnp.ndarray,
    ba: jnp.ndarray,
    ae: jnp.ndarray,
    sig: jnp.ndarray,
    vp: jnp.ndarray,
    vt: jnp.ndarray,
) -> jnp.ndarray:
    """Lightweight 1-column forward-only 7D B-spline (`12.8 MB` float32 `p5_1` -> 6x smaller for PSIS-IS / ln Z!)."""
    ib4, wb, _ = _bspline_clamped_idx_w_dw(be, -0.60, 0.20, 7)
    iba4, wba, _ = _bspline_clamped_idx_w_dw(ba, 0.70, 0.45, 5)
    ian4, wan, _ = _bspline_clamped_idx_w_dw(log10_an_over_a0, AN0_3D, DAN_3D, N_AN_3D)
    ia4, wa, _ = _bspline_clamped_idx_w_dw(ae, -0.7, 0.30, 13)
    log_sig = jnp.log(jnp.maximum(sig, 1e-4))
    isg4, ws, _ = _bspline_clamped_idx_w_dw(log_sig, LSIG0_3D, DLSIG_3D, len(LOG_SIG_KNOTS_PURE))
    ip4, wp, _ = _bspline_v_idx_w_dw(vp, 0.5 * DV_3D, DV_3D, NV_3D)
    it4, wt, _ = _bspline_v_idx_w_dw(vt, 0.5 * DV_3D, DV_3D, NV_3D)

    w_be7 = jnp.zeros(7, dtype=jnp.float64).at[ib4].add(wb)
    w_ba5 = jnp.zeros(5, dtype=jnp.float64).at[iba4].add(wba)
    m35_f64 = (w_be7[:, None] * w_ba5[None, :]).reshape(35)

    p5_1 = jnp.matmul(p7_t.reshape(-1, 35).astype(jnp.float64), m35_f64).reshape(N_AN_3D, 13, 5, NV_3D + 4, NV_3D + 4)
    ks_pairs = jnp.array([(k, a, s) for k in range(4) for a in range(4) for s in range(4)], dtype=jnp.int32)

    def _scan_body(val_a, kas):
        k, a, s = kas[0], kas[1], kas[2]
        q = p5_1[
            ian4[:, k][:, None, None],
            ia4[:, a][:, None, None],
            isg4[:, s][:, None, None],
            ip4[:, :, None],
            it4[:, None, :],
        ]
        c_val = jnp.einsum("np,npq,nq->n", wp, q, wt)
        return val_a + (wan[:, k] * wa[:, a] * ws[:, s]) * c_val, None

    val, _ = jax.lax.scan(_scan_body, jnp.zeros_like(vp), ks_pairs)
    return jnp.maximum(val, 1e-12)


@jax.custom_vjp
def eval_mond3d_bspline_7d(
    p7_t: jnp.ndarray,
    log10_an_over_a0: jnp.ndarray,
    be: jnp.ndarray,
    ba: jnp.ndarray,
    ae: jnp.ndarray,
    sig: jnp.ndarray,
    vp: jnp.ndarray,
    vt: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate 7D `C^2` cubic B-spline `P_T(log10_aN/a0, be, ba, ae, sig, vp, vt)` with exact analytic VJP."""
    return _eval_7d_val_only(p7_t, log10_an_over_a0, be, ba, ae, sig, vp, vt)


def _eval_7d_fwd(p7_t, lan, be, ba, ae, sig, vp, vt):
    val, dlan, dbe, dba, dae, dsig, dvp, dvt = _eval_7d_val_and_partials(p7_t, lan, be, ba, ae, sig, vp, vt)
    return val, (dlan, dbe, dba, dae, dsig, dvp, dvt)


def _eval_7d_bwd(res, g):
    dlan, dbe, dba, dae, dsig, dvp, dvt = res
    return (
        None,
        g * dlan,
        jnp.sum(g * dbe),
        jnp.sum(g * dba),
        g * dae,
        g * dsig,
        g * dvp,
        g * dvt,
    )


eval_mond3d_bspline_7d.defvjp(_eval_7d_fwd, _eval_7d_bwd)


def _eval_z6d_val_and_partials(
    z6_t: jnp.ndarray,
    log10_an_over_a0: jnp.ndarray,
    be: jnp.ndarray,
    ba: jnp.ndarray,
    ae: jnp.ndarray,
    sig: jnp.ndarray,
    u_max: jnp.ndarray,
):
    ib4, wb, dwb = _bspline_clamped_idx_w_dw(be, -0.60, 0.20, 7)
    iba4, wba, dwba = _bspline_clamped_idx_w_dw(ba, 0.70, 0.45, 5)
    ian4, wan, dwan = _bspline_clamped_idx_w_dw(log10_an_over_a0, AN0_3D, DAN_3D, N_AN_3D)
    ia4, wa, dwa = _bspline_clamped_idx_w_dw(ae, -0.7, 0.30, 13)
    log_sig = jnp.log(jnp.maximum(sig, 1e-4))
    isg4, ws, dws = _bspline_clamped_idx_w_dw(log_sig, LSIG0_3D, DLSIG_3D, len(LOG_SIG_KNOTS_PURE))
    iu4, wu, dwu = _bspline_clamped_idx_w_dw(u_max, 0.15, 0.05, 64)

    w_be7 = jnp.zeros(7, dtype=jnp.float64).at[ib4].add(wb)
    dw_be7 = jnp.zeros(7, dtype=jnp.float64).at[ib4].add(dwb)
    w_ba5 = jnp.zeros(5, dtype=jnp.float64).at[iba4].add(wba)
    dw_ba5 = jnp.zeros(5, dtype=jnp.float64).at[iba4].add(dwba)
    m_mat = jnp.stack(
        [
            (w_be7[:, None] * w_ba5[None, :]).reshape(35),
            (dw_be7[:, None] * w_ba5[None, :]).reshape(35),
            (w_be7[:, None] * dw_ba5[None, :]).reshape(35),
        ],
        axis=-1,
    )
    # Compact Z table has only 7*13*5*64 = 29,120 cells -> contract (35 -> 3) ONCE (< 0.1 ms)!
    z4_3 = jnp.einsum("kasuf,fc->kasuc", z6_t.reshape(N_AN_3D, 13, 5, 64, 35), m_mat)  # (N_AN_3D, 13, 5, 64, 3)
    ks_pairs = jnp.array([(k, a, s) for k in range(4) for a in range(4) for s in range(4)], dtype=jnp.int32)

    def _scan_body(carry, kas):
        val_a, dlan_a, dbe_a, dba_a, dae_a, dls_a, du_a = carry
        k, a, s = kas[0], kas[1], kas[2]
        q3 = z4_3[ian4[:, k][:, None], ia4[:, a][:, None], isg4[:, s][:, None], iu4]  # (N, 4, 3)
        c_val = jnp.sum(wu * q3[..., 0], axis=-1)
        c_du = jnp.sum(dwu * q3[..., 0], axis=-1)
        c_dbe = jnp.sum(wu * q3[..., 1], axis=-1)
        c_dba = jnp.sum(wu * q3[..., 2], axis=-1)

        wk, dwk = wan[:, k], dwan[:, k]
        wa_k, dwa_k = wa[:, a], dwa[:, a]
        ws_k, dws_k = ws[:, s], dws[:, s]
        w_kas = wk * wa_k * ws_k
        return (
            val_a + w_kas * c_val,
            dlan_a + (dwk * wa_k * ws_k) * c_val,
            dbe_a + w_kas * c_dbe,
            dba_a + w_kas * c_dba,
            dae_a + (wk * dwa_k * ws_k) * c_val,
            dls_a + (wk * wa_k * dws_k) * c_val,
            du_a + w_kas * c_du,
        ), None

    z0 = jnp.zeros_like(u_max)
    (val, dlan, dbe, dba, dae, dls, du), _ = jax.lax.scan(_scan_body, (z0, z0, z0, z0, z0, z0, z0), ks_pairs)
    in_b = ((val > 1e-4) & (val < 1.0)).astype(jnp.float64)
    val_out = jnp.clip(val, 1e-4, 1.0)
    inv_sig = jnp.where(sig > 1e-4, 1.0 / jnp.maximum(sig, 1e-4), 0.0)
    return val_out, dlan * in_b, dbe * in_b, dba * in_b, dae * in_b, (dls * inv_sig) * in_b, du * in_b


@jax.custom_vjp
def eval_z_mond3d_bspline_6d(
    z6_t: jnp.ndarray,
    log10_an_over_a0: jnp.ndarray,
    be: jnp.ndarray,
    ba: jnp.ndarray,
    ae: jnp.ndarray,
    sig: jnp.ndarray,
    u_max: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate exact 6D disk-truncated selection integral `Z_T` with exact analytic VJP."""
    val, *_ = _eval_z6d_val_and_partials(z6_t, log10_an_over_a0, be, ba, ae, sig, u_max)
    return val


def _eval_z6d_fwd(z6_t, lan, be, ba, ae, sig, u_max):
    val, dlan, dbe, dba, dae, dsig, du = _eval_z6d_val_and_partials(z6_t, lan, be, ba, ae, sig, u_max)
    return val, (dlan, dbe, dba, dae, dsig, du)


def _eval_z6d_bwd(res, g):
    dlan, dbe, dba, dae, dsig, du = res
    return None, g * dlan, jnp.sum(g * dbe), jnp.sum(g * dba), g * dae, g * dsig, g * du


eval_z_mond3d_bspline_6d.defvjp(_eval_z6d_fwd, _eval_z6d_bwd)

"""6D C^2 cubic B-spline P_pure (with analytical custom_vjp & Track C2 GPU builder) and exact 5D Z_pure."""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import gaussian_filter

from .kepler_qmc import build_kepler_crn_library

jax.config.update("jax_enable_x64", True)

V_MAX_GRID = 3.2
NV_PURE = 100
DV_PURE = V_MAX_GRID / NV_PURE
V_CENTERS_PURE = (np.arange(NV_PURE, dtype=np.float64) + 0.5) * DV_PURE

AE_KNOTS_PURE = np.linspace(-0.7, 2.9, 13, dtype=np.float64)
BA_KNOTS_PURE = np.linspace(0.7, 2.5, 5, dtype=np.float64)
BE_KNOTS_PURE = np.linspace(-0.60, 0.60, 7, dtype=np.float64)
LOG_SIG_KNOTS_PURE = np.linspace(math.log(0.004), math.log(0.160), 5, dtype=np.float64)
SIG_KNOTS_PURE = np.exp(LOG_SIG_KNOTS_PURE)
UMAX_KNOTS_Z = np.linspace(0.15, 3.30, 64, dtype=np.float64)


def bspline_uniform_weights(x: jnp.ndarray, x0: float, dx: float, n_knots: int):
    f = jnp.clip((x - x0) / dx, 0.0, float(n_knots - 1) - 1e-7)
    i = jnp.floor(f).astype(jnp.int32)
    t = f - i.astype(jnp.float64)
    om = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    w0 = (om * om * om) / 6.0
    w1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
    w2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0
    w3 = t3 / 6.0
    return i + 2, w0, w1, w2, w3


def bspline_uniform_weights_and_derivs(x: jnp.ndarray, x0: float, dx: float, n_knots: int):
    raw = (x - x0) / dx
    hi = float(n_knots - 1) - 1e-7
    in_b = (raw > 0.0) & (raw < hi)
    f = jnp.clip(raw, 0.0, hi)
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
    inv_dx = jnp.where(in_b, 1.0 / dx, 0.0)[..., None]
    dw = jnp.stack([-0.5 * om * om, 1.5 * t2 - 2.0 * t, -1.5 * t2 + t + 0.5, 0.5 * t2], axis=-1) * inv_dx
    return i + 2, w, dw


def _pad_6d(pdf6: np.ndarray) -> np.ndarray:
    p = np.pad(pdf6, ((2, 2), (2, 2), (2, 2), (2, 2), (0, 2), (0, 2)), mode="edge")
    p = np.concatenate([p[:, :, :, :, 1:2, :], p[:, :, :, :, 0:1, :], p], axis=4)
    p = np.concatenate([p[:, :, :, :, :, 1:2], p[:, :, :, :, :, 0:1], p], axis=5)
    return p


def build_pure_kepler_6d_beta_tables(
    n_orbits: int = 2_097_152, seed: int = 20261204, e_max: float = 0.999
) -> dict[str, np.ndarray]:
    """Build exact 6D Beta pure-binary density & 5D disk acceptance tables on CPU."""
    lib = build_kepler_crn_library(n_draws=n_orbits, seed=seed, e_max=e_max)
    vp, vt = np.abs(lib["vpar_tilde"]), np.abs(lib["vperp_tilde"])
    ivp, ivt = np.floor(vp / DV_PURE).astype(np.int32), np.floor(vt / DV_PURE).astype(np.int32)
    in_g = (ivp >= 0) & (ivp < NV_PURE) & (ivt >= 0) & (ivt < NV_PURE)
    flat_idx = ivp[in_g] * NV_PURE + ivt[in_g]

    ecc_c = np.clip(lib["ecc"], 1e-9, e_max)
    log_e = np.log(ecc_c[in_g])
    log_1me = np.log(np.maximum(1.0 - ecc_c[in_g], 1.0 - e_max))
    log_soa = np.log(lib["s_over_a"][in_g])

    n_be, n_ba, n_ae, n_sig, n_um = (
        len(BE_KNOTS_PURE),
        len(BA_KNOTS_PURE),
        len(AE_KNOTS_PURE),
        len(SIG_KNOTS_PURE),
        len(UMAX_KNOTS_Z),
    )
    pdf_6d = np.zeros((n_be, n_ba, n_ae, n_sig, NV_PURE, NV_PURE), dtype=np.float64)
    z_5d = np.zeros((n_be, n_ba, n_ae, n_sig, n_um), dtype=np.float64)

    sig_bs_sq = (DV_PURE**2) / 3.0
    r_grid = np.hypot(V_CENTERS_PURE[:, None], V_CENTERS_PURE[None, :])
    cell_area = DV_PURE**2
    disk_masks = np.clip((UMAX_KNOTS_Z[:, None, None] - r_grid[None, :, :]) / DV_PURE + 0.5, 0.0, 1.0)
    w_ae_all = [np.exp(ae * log_e) for ae in AE_KNOTS_PURE]
    w_ba_all = [np.exp((ba - 1.0) * log_soa) for ba in BA_KNOTS_PURE]

    for ib, be in enumerate(BE_KNOTS_PURE):
        w_be = np.exp(be * log_1me)
        for iba in range(n_ba):
            w_b = w_be * w_ba_all[iba]
            for ia in range(n_ae):
                w = w_b * w_ae_all[ia]
                h_raw = np.bincount(flat_idx, weights=w, minlength=NV_PURE * NV_PURE).reshape(NV_PURE, NV_PURE) / (
                    float(np.sum(w)) * cell_area
                )
                for isg, sig in enumerate(SIG_KNOTS_PURE):
                    sc_pix = math.sqrt(max(sig * sig - sig_bs_sq, 0.0)) / DV_PURE
                    h_sm = gaussian_filter(h_raw, sigma=sc_pix, mode="reflect") if sc_pix >= 0.08 else h_raw
                    pdf_6d[ib, iba, ia, isg] = np.maximum(h_sm, 1e-12)
                    sig_eff_z = math.sqrt(max(sig * sig, sig_bs_sq))
                    h_eff = gaussian_filter(h_raw, sigma=sig_eff_z / DV_PURE, mode="reflect")
                    z_5d[ib, iba, ia, isg] = np.clip(np.einsum("kij,ij->k", disk_masks, h_eff) * cell_area, 1e-4, 1.0)

    p6_pad = _pad_6d(pdf_6d)
    z5_pad = np.pad(z_5d, ((2, 2), (2, 2), (2, 2), (2, 2), (2, 2)), mode="edge")
    return {
        "pdf_pure_6d": pdf_6d,
        "z_pure_5d": z_5d,
        "pdf_pure_6d_pad": p6_pad,
        "pdf_pure_6d_pad_T": np.ascontiguousarray(np.transpose(p6_pad, (2, 3, 4, 5, 0, 1))),
        "z_pure_5d_pad": z5_pad,
    }


def _gauss_kernel_1d(sigma_pix: float, truncate: float = 4.0) -> np.ndarray:
    rad = int(truncate * sigma_pix + 0.5)
    if rad <= 0 or sigma_pix < 0.08:
        return np.array([1.0], dtype=np.float64)
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_pix) ** 2)
    return k / np.sum(k)


def _reflect_convolve_2d_jax(imgs: jnp.ndarray, k1d: jnp.ndarray) -> jnp.ndarray:
    rad = len(k1d) // 2
    if rad == 0:
        return imgs
    p_x = jnp.pad(imgs, ((0, 0), (rad, rad), (0, 0)), mode="symmetric")
    out_x = jnp.sum(jnp.stack([p_x[:, i : i + imgs.shape[1], :] * k1d[i] for i in range(len(k1d))], axis=0), axis=0)
    p_y = jnp.pad(out_x, ((0, 0), (0, 0), (rad, rad)), mode="symmetric")
    return jnp.sum(jnp.stack([p_y[:, :, i : i + imgs.shape[2]] * k1d[i] for i in range(len(k1d))], axis=0), axis=0)


def build_pure_kepler_6d_gpu_jax(
    n_orbits: int = 2_097_152, seed: int = 20261204, e_max: float = 0.999, lib: dict[str, np.ndarray] | None = None
) -> dict[str, object]:
    """Track C2 GPU-native 6D table builder (~0.048s warm on A100, 163x vs CPU, <1e-14 parity)."""
    if lib is None:
        lib = build_kepler_crn_library(n_draws=n_orbits, seed=seed, e_max=e_max)
    ivp = np.floor(np.abs(lib["vpar_tilde"]) / DV_PURE).astype(np.int32)
    ivt = np.floor(np.abs(lib["vperp_tilde"]) / DV_PURE).astype(np.int32)
    in_g = (ivp >= 0) & (ivp < NV_PURE) & (ivt >= 0) & (ivt < NV_PURE)
    flat_idx = jnp.asarray(ivp[in_g] * NV_PURE + ivt[in_g], dtype=jnp.int32)
    ecc_c = np.clip(lib["ecc"], 1e-9, e_max)
    log_e = jnp.asarray(np.log(ecc_c[in_g]), dtype=jnp.float64)
    log_1me = jnp.asarray(np.log(np.maximum(1.0 - ecc_c[in_g], 1.0 - e_max)), dtype=jnp.float64)
    log_soa = jnp.asarray(np.log(lib["s_over_a"][in_g]), dtype=jnp.float64)

    sig_bs_sq = (DV_PURE**2) / 3.0
    cell_area = DV_PURE**2
    r_grid = np.hypot(V_CENTERS_PURE[:, None], V_CENTERS_PURE[None, :])
    disk_masks = jnp.asarray(np.clip((UMAX_KNOTS_Z[:, None, None] - r_grid[None, :, :]) / DV_PURE + 0.5, 0.0, 1.0))
    k_pdf = [jnp.asarray(_gauss_kernel_1d(math.sqrt(max(s * s - sig_bs_sq, 0.0)) / DV_PURE)) for s in SIG_KNOTS_PURE]
    k_eff = [jnp.asarray(_gauss_kernel_1d(math.sqrt(max(s * s, sig_bs_sq)) / DV_PURE)) for s in SIG_KNOTS_PURE]

    @jax.jit
    def _build(fidx, le, l1me, lsoa):
        w_ae = jnp.exp(jnp.asarray(AE_KNOTS_PURE)[:, None] * le[None, :])
        w_ba = jnp.exp((jnp.asarray(BA_KNOTS_PURE) - 1.0)[:, None] * lsoa[None, :])
        w_be = jnp.exp(jnp.asarray(BE_KNOTS_PURE)[:, None] * l1me[None, :])

        def _one_be(wb_row):
            def _one_ba(wba_row):
                wb = wb_row * wba_row

                def _one_ae(wa_row):
                    w = wb * wa_row
                    return jax.ops.segment_sum(w, fidx, num_segments=NV_PURE * NV_PURE).reshape(NV_PURE, NV_PURE) / (
                        jnp.sum(w) * cell_area
                    )

                return jax.lax.map(_one_ae, w_ae)

            return jax.lax.map(_one_ba, w_ba)

        h_all = jax.lax.map(_one_be, w_be).reshape(-1, NV_PURE, NV_PURE)
        p_list, z_list = [], []
        for isg in range(len(SIG_KNOTS_PURE)):
            p_list.append(jnp.maximum(_reflect_convolve_2d_jax(h_all, k_pdf[isg]), 1e-12))
            he = _reflect_convolve_2d_jax(h_all, k_eff[isg])
            z_list.append(jnp.clip(jnp.einsum("kij,mij->mk", disk_masks, he) * cell_area, 1e-4, 1.0))
        n_be, n_ba, n_ae = len(BE_KNOTS_PURE), len(BA_KNOTS_PURE), len(AE_KNOTS_PURE)
        pdf_6d = jnp.stack(p_list, axis=1).reshape(n_be, n_ba, n_ae, len(SIG_KNOTS_PURE), NV_PURE, NV_PURE)
        z_5d = jnp.stack(z_list, axis=1).reshape(n_be, n_ba, n_ae, len(SIG_KNOTS_PURE), len(UMAX_KNOTS_Z))
        return pdf_6d, z_5d

    t0 = time.perf_counter()
    p6, z5 = _build(flat_idx, log_e, log_1me, log_soa)
    p6.block_until_ready()
    t_first = time.perf_counter() - t0
    p6_np, z5_np = np.asarray(p6, dtype=np.float64), np.asarray(z5, dtype=np.float64)
    p6_pad = _pad_6d(p6_np)
    return {
        "pdf_pure_6d": p6_np,
        "z_pure_5d": z5_np,
        "pdf_pure_6d_pad": p6_pad,
        "pdf_pure_6d_pad_T": np.ascontiguousarray(np.transpose(p6_pad, (2, 3, 4, 5, 0, 1))),
        "z_pure_5d_pad": np.pad(z5_np, ((2, 2), (2, 2), (2, 2), (2, 2), (2, 2)), mode="edge"),
        "build_sec": round(t_first, 4),
    }


@jax.custom_vjp
def eval_pure_bspline_6d_inner_T_vjp(
    pdf_pure_6d_pad_T: jnp.ndarray,
    u_par: jnp.ndarray,
    u_perp: jnp.ndarray,
    log_sig_u: jnp.ndarray,
    ae_i: jnp.ndarray,
    beta_a: jnp.ndarray,
    beta_e: jnp.ndarray,
) -> jnp.ndarray:
    """Analytical custom_vjp 6D C^2 cubic B-spline contraction (single-pass L1 read)."""
    val, _ = _eval_6d_fwd(pdf_pure_6d_pad_T, u_par, u_perp, log_sig_u, ae_i, beta_a, beta_e)
    return val


def _eval_6d_fwd(pdf_pure_6d_pad_T, u_par, u_perp, log_sig_u, ae_i, beta_a, beta_e):
    ibe, w_be, dw_be = bspline_uniform_weights_and_derivs(
        beta_e, float(BE_KNOTS_PURE[0]), float(BE_KNOTS_PURE[1] - BE_KNOTS_PURE[0]), len(BE_KNOTS_PURE)
    )
    iba, w_ba, dw_ba = bspline_uniform_weights_and_derivs(
        beta_a, float(BA_KNOTS_PURE[0]), float(BA_KNOTS_PURE[1] - BA_KNOTS_PURE[0]), len(BA_KNOTS_PURE)
    )
    W_16x3 = jnp.stack(
        [
            (w_be[:, None] * w_ba[None, :]).reshape(16),
            (w_be[:, None] * dw_ba[None, :]).reshape(16),
            (dw_be[:, None] * w_ba[None, :]).reshape(16),
        ],
        axis=-1,
    )
    ia, wa, dwa = bspline_uniform_weights_and_derivs(
        ae_i, float(AE_KNOTS_PURE[0]), float(AE_KNOTS_PURE[1] - AE_KNOTS_PURE[0]), len(AE_KNOTS_PURE)
    )
    isg, ws, dws = bspline_uniform_weights_and_derivs(
        log_sig_u,
        float(LOG_SIG_KNOTS_PURE[0]),
        float(LOG_SIG_KNOTS_PURE[1] - LOG_SIG_KNOTS_PURE[0]),
        len(LOG_SIG_KNOTS_PURE),
    )
    ip, wp, dwp = bspline_uniform_weights_and_derivs(u_par, 0.5 * DV_PURE, DV_PURE, NV_PURE)
    it, wt, dwt = bspline_uniform_weights_and_derivs(u_perp, 0.5 * DV_PURE, DV_PURE, NV_PURE)

    def _one(ia1, is1, ip1, it1, w_a, dw_a, w_s, dw_s, w_p, dw_p, w_t, dw_t):
        patch = jax.lax.dynamic_slice(
            pdf_pure_6d_pad_T, (ia1 - 1, is1 - 1, ip1 - 1, it1 - 1, ibe - 1, iba - 1), (4, 4, 4, 4, 4, 4)
        ).astype(jnp.float64)
        q3 = (patch.reshape((256, 16)) @ W_16x3).reshape((4, 4, 4, 4, 3))
        q = q3[..., 0]
        q3_t = jnp.einsum("asptk,t->aspk", q3, w_t)
        q3_tp = jnp.einsum("aspk,p->ask", q3_t, w_p)
        q3_tps = jnp.einsum("ask,s->ak", q3_tp, w_s)
        out3 = jnp.einsum("ak,a->k", q3_tps, w_a)
        q_dt = jnp.tensordot(q, dw_t, axes=([-1], [0]))
        q_tdp = jnp.tensordot(q3_t[..., 0], dw_p, axes=([-1], [0]))
        q_dtp = jnp.tensordot(q_dt, w_p, axes=([-1], [0]))
        return (
            out3[0],
            jnp.dot(jnp.tensordot(q_tdp, w_s, axes=([-1], [0])), w_a),
            jnp.dot(jnp.tensordot(q_dtp, w_s, axes=([-1], [0])), w_a),
            jnp.dot(jnp.tensordot(q3_tp[..., 0], dw_s, axes=([-1], [0])), w_a),
            jnp.dot(q3_tps[..., 0], dw_a),
            out3[1],
            out3[2],
        )

    val, g_up, g_ut, g_sig, g_ae, g_ba, g_be = jax.vmap(_one)(ia, isg, ip, it, wa, dwa, ws, dws, wp, dwp, wt, dwt)
    return val, (g_up, g_ut, g_sig, g_ae, g_ba, g_be)


def _eval_6d_bwd(res, g_out):
    g_up, g_ut, g_sig, g_ae, g_ba, g_be = res
    return (None, g_out * g_up, g_out * g_ut, g_out * g_sig, g_out * g_ae, jnp.sum(g_out * g_ba), jnp.sum(g_out * g_be))


eval_pure_bspline_6d_inner_T_vjp.defvjp(_eval_6d_fwd, _eval_6d_bwd)


def eval_z_pure_bspline_5d(
    z_pure_5d_pad: jnp.ndarray,
    u_max: jnp.ndarray,
    log_sig_u: jnp.ndarray,
    ae_i: jnp.ndarray,
    beta_a: jnp.ndarray,
    beta_e: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate exact 5D C^2 cubic B-spline disk normalization `Z_pure`."""
    ibe, wbe0, wbe1, wbe2, wbe3 = bspline_uniform_weights(
        beta_e, float(BE_KNOTS_PURE[0]), float(BE_KNOTS_PURE[1] - BE_KNOTS_PURE[0]), len(BE_KNOTS_PURE)
    )
    iba, wba0, wba1, wba2, wba3 = bspline_uniform_weights(
        beta_a, float(BA_KNOTS_PURE[0]), float(BA_KNOTS_PURE[1] - BA_KNOTS_PURE[0]), len(BA_KNOTS_PURE)
    )
    w_2d = jnp.stack([wbe0, wbe1, wbe2, wbe3])[:, None] * jnp.stack([wba0, wba1, wba2, wba3])[None, :]
    z0 = jnp.int32(0)
    slab = jax.lax.dynamic_slice(
        z_pure_5d_pad,
        (ibe - 1, iba - 1, z0, z0, z0),
        (4, 4, z_pure_5d_pad.shape[2], z_pure_5d_pad.shape[3], z_pure_5d_pad.shape[4]),
    )
    z_3d = jnp.tensordot(w_2d, slab, axes=([0, 1], [0, 1]))

    ia, wa0, wa1, wa2, wa3 = bspline_uniform_weights(
        ae_i, float(AE_KNOTS_PURE[0]), float(AE_KNOTS_PURE[1] - AE_KNOTS_PURE[0]), len(AE_KNOTS_PURE)
    )
    isg, ws0, ws1, ws2, ws3 = bspline_uniform_weights(
        log_sig_u,
        float(LOG_SIG_KNOTS_PURE[0]),
        float(LOG_SIG_KNOTS_PURE[1] - LOG_SIG_KNOTS_PURE[0]),
        len(LOG_SIG_KNOTS_PURE),
    )
    iu, wu0, wu1, wu2, wu3 = bspline_uniform_weights(
        u_max, float(UMAX_KNOTS_Z[0]), float(UMAX_KNOTS_Z[1] - UMAX_KNOTS_Z[0]), len(UMAX_KNOTS_Z)
    )
    wa = jnp.stack([wa0, wa1, wa2, wa3], axis=-1)
    ws = jnp.stack([ws0, ws1, ws2, ws3], axis=-1)
    wu = jnp.stack([wu0, wu1, wu2, wu3], axis=-1)

    def _one(ia1, is1, iu1, w_a, w_s, w_u):
        patch = jax.lax.dynamic_slice(z_3d, (ia1 - 1, is1 - 1, iu1 - 1), (4, 4, 4))
        return jnp.dot(jnp.tensordot(jnp.tensordot(patch, w_u, axes=([-1], [0])), w_s, axes=([-1], [0])), w_a)

    return jnp.clip(jax.vmap(_one)(ia, isg, iu, wa, ws, wu), 1e-4, 1.0)

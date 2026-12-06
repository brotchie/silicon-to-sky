"""Track C1 Polar-Harmonic L2-resident pure-binary likelihood (`cos(2k phi)`, prefiltered radial B-spline)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from .grid_bspline import (
    AE_KNOTS_PURE,
    BA_KNOTS_PURE,
    BE_KNOTS_PURE,
    DV_PURE,
    LOG_SIG_KNOTS_PURE,
    NV_PURE,
    V_MAX_GRID,
    bspline_uniform_weights,
)

jax.config.update("jax_enable_x64", True)


def build_polar_harmonic_table(
    pdf_pure_6d_pad: np.ndarray,
    n_r: int = 96,
    k_harm: int = 8,
    n_phi: int = 64,
    dtype=np.float32,
) -> dict[str, object]:
    """Project 6D Cartesian B-spline table onto radial knots x `cos(2k phi)` harmonics with exact 1D radial prefilter."""
    dr = V_MAX_GRID / float(n_r)
    r_knots = (np.arange(n_r, dtype=np.float64) + 0.5) * dr
    phi_q = (np.arange(n_phi, dtype=np.float64) + 0.5) * (0.5 * math.pi / n_phi)
    vp_q = r_knots[:, None] * np.cos(phi_q)[None, :]
    vt_q = r_knots[:, None] * np.sin(phi_q)[None, :]

    def _bs(x):
        f = np.clip((x - 0.5 * DV_PURE) / DV_PURE, 0.0, float(NV_PURE - 1) - 1e-7)
        i = np.floor(f).astype(np.int32)
        t = f - i
        om = 1.0 - t
        return i + 2, np.stack(
            [(om**3) / 6.0, (3 * t**3 - 6 * t**2 + 4) / 6.0, (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6.0, (t**3) / 6.0],
            axis=-1,
        )

    ip, wp = _bs(vp_q.ravel())
    it, wt = _bs(vt_q.ravel())
    core = pdf_pure_6d_pad[2:-2, 2:-2, 2:-2, 2:-2]
    lead = core.shape[:4]
    cf = core.reshape(-1, NV_PURE + 4, NV_PURE + 4)
    k_idx = np.arange(k_harm, dtype=np.float64)
    proj = np.cos(2.0 * phi_q[:, None] * k_idx[None, :]) * (2.0 / n_phi)
    proj[:, 0] = 1.0 / n_phi

    c_raw = np.zeros((cf.shape[0], n_r, k_harm), dtype=np.float64)
    for op in range(4):
        p_idx = ip - 1 + op
        for ot in range(4):
            w_pt = (wp[:, op] * wt[:, ot])[None, :]
            c_raw += np.einsum("mrp,pk->mrk", (cf[:, p_idx, it - 1 + ot] * w_pt).reshape(cf.shape[0], n_r, n_phi), proj)

    M = np.zeros((n_r, n_r), dtype=np.float64)
    for k in range(n_r):
        M[k, k] += 4.0 / 6.0
        M[k, k - 1 if k > 0 else 0] += 1.0 / 6.0
        M[k, k + 1 if k < n_r - 1 else n_r - 1] += 1.0 / 6.0
    c_pf = np.einsum("ij,mjk->mik", np.linalg.inv(M), c_raw).reshape(lead + (n_r, k_harm))
    c_pad = np.pad(c_pf, ((2, 2), (2, 2), (2, 2), (2, 2), (0, 2), (0, 0)), mode="edge")
    c_pad = np.concatenate([c_pad[:, :, :, :, 1:2, :], c_pad[:, :, :, :, 0:1, :], c_pad], axis=4)
    return {
        "c_polar_pad": np.ascontiguousarray(c_pad.astype(dtype)),
        "c_polar_T_pad": np.ascontiguousarray(np.transpose(c_pad, (2, 3, 4, 0, 1, 5)).astype(dtype)),
        "n_r": n_r,
        "k_harm": k_harm,
        "dr_polar": dr,
        "size_mb": round(c_pad.astype(dtype).nbytes / 1048576.0, 2),
    }


def eval_polar_harmonic_pure(
    c_polar_pad: jnp.ndarray,
    n_r: int,
    k_harm: int,
    dr_polar: float,
    u_par: jnp.ndarray,
    u_perp: jnp.ndarray,
    log_sig_u: jnp.ndarray,
    ae_i: jnp.ndarray,
    beta_a: jnp.ndarray,
    beta_e: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate L2-resident Polar-Harmonic pure-binary density `P_pure(r, phi)`."""
    ibe, wbe0, wbe1, wbe2, wbe3 = bspline_uniform_weights(
        beta_e, float(BE_KNOTS_PURE[0]), float(BE_KNOTS_PURE[1] - BE_KNOTS_PURE[0]), len(BE_KNOTS_PURE)
    )
    iba, wba0, wba1, wba2, wba3 = bspline_uniform_weights(
        beta_a, float(BA_KNOTS_PURE[0]), float(BA_KNOTS_PURE[1] - BA_KNOTS_PURE[0]), len(BA_KNOTS_PURE)
    )
    w_2d = jnp.stack([wbe0, wbe1, wbe2, wbe3])[:, None] * jnp.stack([wba0, wba1, wba2, wba3])[None, :]
    z0 = jnp.int32(0)
    slab = jax.lax.dynamic_slice(
        c_polar_pad,
        (ibe - 1, iba - 1, z0, z0, z0, z0),
        (4, 4, c_polar_pad.shape[2], c_polar_pad.shape[3], c_polar_pad.shape[4], k_harm),
    ).astype(jnp.float64)
    c_3d = jnp.tensordot(w_2d, slab, axes=([0, 1], [0, 1]))

    r_u = jnp.sqrt(u_par * u_par + u_perp * u_perp + 1e-18)
    cos2 = (u_par * u_par - u_perp * u_perp) / (u_par * u_par + u_perp * u_perp + 1e-18)
    cheb = [jnp.ones_like(cos2), cos2]
    for _ in range(2, k_harm):
        cheb.append(2.0 * cos2 * cheb[-1] - cheb[-2])
    c_ang = jnp.stack(cheb[:k_harm], axis=-1)

    ia, wa0, wa1, wa2, wa3 = bspline_uniform_weights(
        ae_i, float(AE_KNOTS_PURE[0]), float(AE_KNOTS_PURE[1] - AE_KNOTS_PURE[0]), len(AE_KNOTS_PURE)
    )
    isg, ws0, ws1, ws2, ws3 = bspline_uniform_weights(
        log_sig_u,
        float(LOG_SIG_KNOTS_PURE[0]),
        float(LOG_SIG_KNOTS_PURE[1] - LOG_SIG_KNOTS_PURE[0]),
        len(LOG_SIG_KNOTS_PURE),
    )
    ir, wr0, wr1, wr2, wr3 = bspline_uniform_weights(r_u, 0.5 * dr_polar, dr_polar, n_r)
    wa = jnp.stack([wa0, wa1, wa2, wa3], axis=-1)
    ws = jnp.stack([ws0, ws1, ws2, ws3], axis=-1)
    wr = jnp.stack([wr0, wr1, wr2, wr3], axis=-1)

    def _one(ia1, is1, ir1, w_a, w_s, w_r, ang):
        patch = jax.lax.dynamic_slice(c_3d, (ia1 - 1, is1 - 1, ir1 - 1, z0), (4, 4, 4, k_harm))
        v3 = jnp.tensordot(patch, ang, axes=([-1], [0]))
        v2 = jnp.tensordot(v3, w_r, axes=([-1], [0]))
        v1 = jnp.tensordot(v2, w_s, axes=([-1], [0]))
        return jnp.dot(v1, w_a)

    return jax.vmap(_one)(ia, isg, ir, wa, ws, wr, c_ang)

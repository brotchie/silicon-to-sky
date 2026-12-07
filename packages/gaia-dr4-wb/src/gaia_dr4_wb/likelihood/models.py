"""Model A (alpha_grav) & Model B (binned gamma_g) hierarchical log-posterior & prior definitions."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..contracts import RunSpec
from ..physics.constants import A0_MOND
from ..physics.gravity import velocity_boost_from_alpha_grav
from .exact_3d import eval_exact_3d_ll
from .grid_bspline import eval_pure_bspline_6d_inner_T_vjp, eval_z_pure_bspline_5d
from .grid_bspline_3d import eval_mond3d_bspline_7d, eval_z_mond3d_bspline_6d
from .polar_harmonic import eval_polar_harmonic_pure
from .triples import eval_sym_triple_2d

jax.config.update("jax_enable_x64", True)

PARAM_NAMES = (
    "alpha_grav",
    "alpha_e0",
    "alpha_e_slope",
    "beta_e",
    "log10_mass_scale",
    "f_triple_raw",
    "f_bg_scale",
    "beta_a",
)

MODEL_B_S_EDGES_AU = (0.0, 2000.0, 5000.0, 10_000.0, 1e9)
MODEL_B_PARAM_NAMES = (
    "gamma_g_lt2kau",
    "gamma_g_2_5kau",
    "gamma_g_5_10kau",
    "gamma_g_gt10kau",
    "alpha_e0",
    "alpha_e_slope",
    "beta_e",
    "log10_mass_scale",
    "f_triple_raw",
    "f_bg_scale",
    "beta_a",
)


MOND3D_FIXED_PARAM_NAMES = (
    "alpha_e0",
    "alpha_e_slope",
    "beta_e",
    "log10_mass_scale",
    "f_triple_raw",
    "f_bg_scale",
    "beta_a",
)

MOND3D_FREE_A0_PARAM_NAMES = (
    "log10_a0_over_fid",
    "alpha_e0",
    "alpha_e_slope",
    "beta_e",
    "log10_mass_scale",
    "f_triple_raw",
    "f_bg_scale",
    "beta_a",
)


def param_names_for_spec(spec: RunSpec) -> tuple[str, ...]:
    """Return ordered physical parameter names for `spec.model_family`."""
    if spec.model_family == "model_b_binned_gamma":
        return MODEL_B_PARAM_NAMES
    if spec.model_family == "mond3d_fixed_theory":
        return MOND3D_FIXED_PARAM_NAMES
    if spec.model_family == "mond3d_free_a0":
        return MOND3D_FREE_A0_PARAM_NAMES
    return PARAM_NAMES


_LOG_NORM_GAUSS = (
    -0.5 * math.log(2.0 * math.pi * 1.0**2)
    - 0.5 * math.log(2.0 * math.pi * 0.7**2)
    - 0.5 * math.log(2.0 * math.pi * 1.0**2)
    - 0.5 * math.log(2.0 * math.pi * 0.35**2)
    - 0.5 * math.log(2.0 * math.pi * 0.04**2)
    - 0.5 * math.log(2.0 * math.pi * 1.2**2)
    - 0.5 * math.log(2.0 * math.pi * 0.20**2)
)
_LOG_BETA_NORM = -(math.lgamma(1.2) + math.lgamma(6.0) - math.lgamma(7.2))
TOTAL_PRIOR_LOG_NORM = _LOG_NORM_GAUSS + _LOG_BETA_NORM

_BOUNDS = [
    (-0.45, 2.40),
    (-0.65, 2.85),
    None,
    (-0.58, 0.58),
    None,
    (0.0, 1.0),
    (0.10, 6.00),
    (0.75, 2.45),
]


def log_prior_physical(th: jnp.ndarray) -> jnp.ndarray:
    ag, ae0, aes, be, dm, ftr, fbg, ba = th[0], th[1], th[2], th[3], th[4], th[5], th[6], th[7]
    lp = TOTAL_PRIOR_LOG_NORM
    lp = lp - 0.5 * ((ag - 0.5) / 1.0) ** 2
    lp = lp - 0.5 * ((ae0 - 1.2) / 0.7) ** 2
    lp = lp - 0.5 * (aes / 1.0) ** 2
    lp = lp - 0.5 * (be / 0.35) ** 2
    lp = lp - 0.5 * (dm / 0.04) ** 2
    ftr_c = jnp.clip(ftr, 1e-12, 1.0 - 1e-12)
    lp = lp + 0.2 * jnp.log(ftr_c) + 5.0 * jnp.log(1.0 - ftr_c)
    lp = lp - 0.5 * ((fbg - 1.5) / 1.2) ** 2
    lp = lp - 0.5 * ((ba - 1.55) / 0.20) ** 2
    return lp


def unconstrained_to_physical_jax(u: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Smooth bijector `u in R^8 -> (theta, log_det_J)` matching exact v1.1 priors."""
    vals = []
    ldj = jnp.asarray(0.0, dtype=jnp.float64)
    for j, bnd in enumerate(_BOUNDS):
        uj = u[j]
        if bnd is None:
            vals.append(uj)
        else:
            lo, hi = bnd
            s = jax.nn.sigmoid(uj)
            vals.append(lo + (hi - lo) * s)
            ldj = ldj + math.log(hi - lo) - jax.nn.softplus(-uj) - jax.nn.softplus(uj)
    return jnp.stack(vals), ldj


def physical_to_unconstrained_np(th: np.ndarray) -> np.ndarray:
    u = np.zeros(8, dtype=np.float64)
    for j, bnd in enumerate(_BOUNDS):
        if bnd is None:
            u[j] = float(th[j])
        else:
            lo, hi = bnd
            p = np.clip((float(th[j]) - lo) / (hi - lo), 1e-7, 1.0 - 1e-7)
            u[j] = math.log(p / (1.0 - p))
    return u


_BOUNDS_MODEL_B = [
    (0.65, 1.65),
    (0.65, 1.65),
    (0.65, 1.65),
    (0.65, 1.65),
    (-0.65, 2.85),
    None,
    (-0.58, 0.58),
    None,
    (0.0, 1.0),
    (0.10, 6.00),
    (0.75, 2.45),
]

_LOG_NORM_MODEL_B = (
    4.0 * (-0.5 * math.log(2.0 * math.pi * 0.25**2))
    - 0.5 * math.log(2.0 * math.pi * 0.7**2)
    - 0.5 * math.log(2.0 * math.pi * 1.0**2)
    - 0.5 * math.log(2.0 * math.pi * 0.35**2)
    - 0.5 * math.log(2.0 * math.pi * 0.04**2)
    - 0.5 * math.log(2.0 * math.pi * 1.2**2)
    - 0.5 * math.log(2.0 * math.pi * 0.20**2)
    + _LOG_BETA_NORM
)


def log_prior_physical_model_b(th: jnp.ndarray) -> jnp.ndarray:
    """Physical-space log-prior for 11-parameter Model B (4 binned gamma_g + 7 population parameters)."""
    g0, g1, g2, g3 = th[0], th[1], th[2], th[3]
    ae0, aes, be, dm, ftr, fbg, ba = th[4], th[5], th[6], th[7], th[8], th[9], th[10]
    lp = _LOG_NORM_MODEL_B
    for gk in (g0, g1, g2, g3):
        lp = lp - 0.5 * ((gk - 1.0) / 0.25) ** 2
    lp = lp - 0.5 * ((ae0 - 1.2) / 0.7) ** 2
    lp = lp - 0.5 * (aes / 1.0) ** 2
    lp = lp - 0.5 * (be / 0.35) ** 2
    lp = lp - 0.5 * (dm / 0.04) ** 2
    ftr_c = jnp.clip(ftr, 1e-12, 1.0 - 1e-12)
    lp = lp + 0.2 * jnp.log(ftr_c) + 5.0 * jnp.log(1.0 - ftr_c)
    lp = lp - 0.5 * ((fbg - 1.5) / 1.2) ** 2
    lp = lp - 0.5 * ((ba - 1.55) / 0.20) ** 2
    return lp


def unconstrained_to_physical_model_b_jax(u: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Smooth bijector `u in R^11 -> (theta_B, log_det_J)` for Model B."""
    vals = []
    ldj = jnp.asarray(0.0, dtype=jnp.float64)
    for j, bnd in enumerate(_BOUNDS_MODEL_B):
        uj = u[j]
        if bnd is None:
            vals.append(uj)
        else:
            lo, hi = bnd
            s = jax.nn.sigmoid(uj)
            vals.append(lo + (hi - lo) * s)
            ldj = ldj + math.log(hi - lo) - jax.nn.softplus(-uj) - jax.nn.softplus(uj)
    return jnp.stack(vals), ldj


def physical_to_unconstrained_model_b_np(th: np.ndarray) -> np.ndarray:
    u = np.zeros(len(_BOUNDS_MODEL_B), dtype=np.float64)
    for j, bnd in enumerate(_BOUNDS_MODEL_B):
        if bnd is None:
            u[j] = float(th[j])
        else:
            lo, hi = bnd
            p = np.clip((float(th[j]) - lo) / (hi - lo), 1e-7, 1.0 - 1e-7)
            u[j] = math.log(p / (1.0 - p))
    return u


_BOUNDS_MOND3D_FIXED = _BOUNDS[1:]
_BOUNDS_MOND3D_FREE_A0 = [None, *_BOUNDS[1:]]

_LOG_NORM_MOND3D_FIXED = TOTAL_PRIOR_LOG_NORM - (-0.5 * math.log(2.0 * math.pi * 1.0**2))
_LOG_NORM_MOND3D_FREE_A0 = _LOG_NORM_MOND3D_FIXED - 0.5 * math.log(2.0 * math.pi * 1.0**2)


def _biject_u_to_phys(u: jnp.ndarray, bounds: list[tuple[float, float] | None]) -> tuple[jnp.ndarray, jnp.ndarray]:
    vals = []
    ldj = jnp.asarray(0.0, dtype=jnp.float64)
    for j, bnd in enumerate(bounds):
        uj = u[j]
        if bnd is None:
            vals.append(uj)
        else:
            lo, hi = bnd
            s = jax.nn.sigmoid(uj)
            vals.append(lo + (hi - lo) * s)
            ldj = ldj + math.log(hi - lo) - jax.nn.softplus(-uj) - jax.nn.softplus(uj)
    return jnp.stack(vals), ldj


def _biject_phys_to_u(th: np.ndarray, bounds: list[tuple[float, float] | None]) -> np.ndarray:
    u = np.zeros(len(bounds), dtype=np.float64)
    for j, bnd in enumerate(bounds):
        if bnd is None:
            u[j] = float(th[j])
        else:
            lo, hi = bnd
            p = np.clip((float(th[j]) - lo) / (hi - lo), 1e-7, 1.0 - 1e-7)
            u[j] = math.log(p / (1.0 - p))
    return u


def log_prior_physical_mond3d_fixed(th: jnp.ndarray) -> jnp.ndarray:
    """7-parameter astrophysical nuisance prior (identical to Model A with fixed gravity theory)."""
    ae0, aes, be, dm, ftr, fbg, ba = th[0], th[1], th[2], th[3], th[4], th[5], th[6]
    lp = _LOG_NORM_MOND3D_FIXED
    lp = lp - 0.5 * ((ae0 - 1.2) / 0.7) ** 2
    lp = lp - 0.5 * (aes / 1.0) ** 2
    lp = lp - 0.5 * (be / 0.35) ** 2
    lp = lp - 0.5 * (dm / 0.04) ** 2
    ftr_c = jnp.clip(ftr, 1e-12, 1.0 - 1e-12)
    lp = lp + 0.2 * jnp.log(ftr_c) + 5.0 * jnp.log(1.0 - ftr_c)
    lp = lp - 0.5 * ((fbg - 1.5) / 1.2) ** 2
    lp = lp - 0.5 * ((ba - 1.55) / 0.20) ** 2
    return lp


def log_prior_physical_mond3d_free_a0(th: jnp.ndarray) -> jnp.ndarray:
    """8-parameter prior: unconstrained `log10(a_0 / a_0_fid) ~ N(-0.3, 1.0)` + 7 astrophysical nuisances."""
    la0 = th[0]
    return (
        log_prior_physical_mond3d_fixed(th[1:])
        - 0.5 * math.log(2.0 * math.pi * 1.0**2)
        - 0.5 * ((la0 + 0.3) / 1.0) ** 2
    )


def unconstrained_to_physical_mond3d_fixed_jax(u: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    return _biject_u_to_phys(u, _BOUNDS_MOND3D_FIXED)


def physical_to_unconstrained_mond3d_fixed_np(th: np.ndarray) -> np.ndarray:
    return _biject_phys_to_u(th, _BOUNDS_MOND3D_FIXED)


def unconstrained_to_physical_mond3d_free_a0_jax(u: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    return _biject_u_to_phys(u, _BOUNDS_MOND3D_FREE_A0)


def physical_to_unconstrained_mond3d_free_a0_np(th: np.ndarray) -> np.ndarray:
    return _biject_phys_to_u(th, _BOUNDS_MOND3D_FREE_A0)


def bijector_for_model_family(model_family: str):
    """Return the `(u -> (theta, log_det_J))` JAX bijector matching `model_family`."""
    if model_family == "model_b_binned_gamma":
        return unconstrained_to_physical_model_b_jax
    if model_family == "mond3d_fixed_theory":
        return unconstrained_to_physical_mond3d_fixed_jax
    if model_family == "mond3d_free_a0":
        return unconstrained_to_physical_mond3d_free_a0_jax
    return unconstrained_to_physical_jax


def build_log_posterior(
    packed: dict[str, Any],
    spec: RunSpec,
) -> tuple[Callable[[jnp.ndarray], jnp.ndarray], Callable[[jnp.ndarray], jnp.ndarray]]:
    """Return `(log_lik_phys_fn, log_post_unconstrained_fn)` strictly configured by `RunSpec`."""
    vp = jnp.asarray(packed["vp_np"], dtype=jnp.float64)
    vt = jnp.asarray(packed["vt_np"], dtype=jnp.float64)
    si = jnp.asarray(packed["si_np"], dtype=jnp.float64)
    sp = jnp.asarray(packed.get("sig_par_np", packed["si_np"]), dtype=jnp.float64)
    st = jnp.asarray(packed.get("sig_perp_np", packed["si_np"]), dtype=jnp.float64)
    an = jnp.asarray(packed["an_np"], dtype=jnp.float64)
    sa = jnp.asarray(packed["sa_np"], dtype=jnp.float64)
    pb = jnp.asarray(packed["pb_np"], dtype=jnp.float64)
    cid = jnp.asarray(packed["cid_np"], dtype=jnp.int32)
    mask = jnp.asarray(packed["mask_np"], dtype=jnp.float64)
    zp5 = jnp.asarray(packed["zp5_np"], dtype=jnp.float64) if "zp5_np" in packed else None
    pt_sym = jnp.asarray(packed["pt_sym_np"], dtype=jnp.float64)
    zt_sym = jnp.asarray(packed["zt_sym_np"], dtype=jnp.float64)
    sfrac = jnp.asarray(packed["surv_frac_np"], dtype=jnp.float64)
    sfrac_mean = jnp.maximum(jnp.mean(sfrac), 1e-4)
    p_bg_const = 4.0 / (math.pi * (spec.vt_max**2))
    log_s_k = jnp.log10(jnp.maximum(sa, 10.0)) - 3.0

    pp6_T = jnp.asarray(packed["pp6_T_np"]) if "pp6_T_np" in packed else None
    p7_3d_T = jnp.asarray(packed["p7_3d_T_np"]) if "p7_3d_T_np" in packed else None
    z6_3d_T = jnp.asarray(packed["z6_3d_T_np"], dtype=jnp.float64) if "z6_3d_T_np" in packed else None
    g_lut_override = jnp.asarray(packed["g_lut_override"], dtype=jnp.float64) if "g_lut_override" in packed else None
    log10_an_lut = jnp.linspace(-15.0, -4.0, 4096, dtype=jnp.float64)
    polar_tab = packed.get("polar_tab")
    tab_4q = packed.get("tab_4q")

    if spec.model_family in ("mond3d_fixed_theory", "mond3d_free_a0"):
        if p7_3d_T is None or z6_3d_T is None:
            raise ValueError("mond3d_* model families require likelihood='mond3d_bspline' tables in packed bundle")
        is_free_a0 = spec.model_family == "mond3d_free_a0"
        is_newton_like = spec.gravity_theory in ("newton", "newton_tides")
        ag_trip_fixed = jnp.asarray(0.0 if is_newton_like else 1.0, dtype=jnp.float64)

        def log_lik_phys_3d(th: jnp.ndarray) -> jnp.ndarray:
            if is_free_a0:
                la0 = th[0]
                ae0, aes = th[1], th[2]
                be = th[3] if spec.fit_beta_e else jnp.asarray(0.0, dtype=jnp.float64)
                dm, ftr, fbg, ba = th[4], th[5], th[6], th[7]
                ag_trip = jnp.clip(10.0**la0, 0.0, 2.0)
            else:
                la0 = jnp.asarray(0.0, dtype=jnp.float64)
                ae0, aes = th[0], th[1]
                be = th[2] if spec.fit_beta_e else jnp.asarray(0.0, dtype=jnp.float64)
                dm, ftr, fbg, ba = th[3], th[4], th[5], th[6]
                ag_trip = ag_trip_fixed

            m_fac = 10.0**dm
            # 3D simulated orbits already include the full 3D non-Keplerian MOND velocity distribution;
            # only `sqrt(m_fac)` rescales observed `v_tilde`, while `a_N = 0.65 * an * m_fac` selects the shell!
            v_scale = jnp.maximum(jnp.sqrt(m_fac), 0.25)
            u_par, u_perp = vp / v_scale, vt / v_scale
            sig_u = jnp.maximum(si / v_scale, 1e-4)
            u_max = jnp.full_like(vp, spec.vt_max / v_scale)
            ae_i = ae0 + aes * log_s_k
            log10_an_over_a0 = jnp.log10(jnp.maximum(0.65 * an * m_fac / A0_MOND, 1e-12)) - la0

            p_u = eval_mond3d_bspline_7d(p7_3d_T, log10_an_over_a0, be, ba, ae_i, sig_u, u_par, u_perp)
            p_pure = jnp.maximum(p_u / (v_scale**2), 1e-12)
            z_pure = eval_z_mond3d_bspline_6d(z6_3d_T, log10_an_over_a0, be, ba, ae_i, sig_u, u_max)

            p_trip = jnp.maximum(eval_sym_triple_2d(pt_sym, ag_trip, ae_i), 1e-12)
            z_trip = jnp.clip(eval_sym_triple_2d(zt_sym, ag_trip, ae_i), 0.05, 1.0)

            f_tr_i = jnp.clip(ftr * (sfrac[cid] / sfrac_mean), 1e-6, 0.85)
            p_bg_i = jnp.clip(pb * fbg, 0.0, 0.60)
            p_wb = ((1.0 - f_tr_i) * p_pure + f_tr_i * p_trip) / jnp.maximum(
                (1.0 - f_tr_i) * z_pure + f_tr_i * z_trip, 1e-6
            )
            p_tot = jnp.maximum((1.0 - p_bg_i) * p_wb + p_bg_i * p_bg_const, 1e-30)
            return jnp.sum(jnp.log(p_tot) * mask)

        if is_free_a0:

            def log_post_u_3d(u: jnp.ndarray) -> jnp.ndarray:
                th, ldj = unconstrained_to_physical_mond3d_free_a0_jax(u)
                return log_lik_phys_3d(th) + log_prior_physical_mond3d_free_a0(th) + ldj
        else:

            def log_post_u_3d(u: jnp.ndarray) -> jnp.ndarray:
                th, ldj = unconstrained_to_physical_mond3d_fixed_jax(u)
                return log_lik_phys_3d(th) + log_prior_physical_mond3d_fixed(th) + ldj

        return log_lik_phys_3d, log_post_u_3d

    if spec.model_family == "model_b_binned_gamma":
        bin_idx = jnp.asarray(
            np.clip(np.digitize(packed["sa_np"], MODEL_B_S_EDGES_AU[1:-1]), 0, 3),
            dtype=jnp.int32,
        )

        def log_lik_phys_b(th: jnp.ndarray) -> jnp.ndarray:
            gammas = th[:4]
            ae0, aes = th[4], th[5]
            be = th[6] if spec.fit_beta_e else jnp.asarray(0.0, dtype=jnp.float64)
            dm, ftr, fbg, ba = th[7], th[8], th[9], th[10]

            m_fac = 10.0**dm
            boost = gammas[bin_idx]
            v_scale = jnp.maximum(boost * jnp.sqrt(m_fac), 0.25)
            u_par, u_perp = vp / v_scale, vt / v_scale
            log_sig_u = jnp.log(jnp.maximum(si / v_scale, 1e-4))
            u_max = spec.vt_max / v_scale
            ae_i = ae0 + aes * log_s_k

            if spec.likelihood == "bspline6d":
                p_u = eval_pure_bspline_6d_inner_T_vjp(pp6_T, u_par, u_perp, log_sig_u, ae_i, ba, be)
                p_pure = jnp.maximum(p_u / (v_scale**2), 1e-12)
            elif spec.likelihood == "polar_harmonic":
                p_u = eval_polar_harmonic_pure(
                    jnp.asarray(polar_tab["c_polar_pad"]),
                    int(polar_tab["n_r"]),
                    int(polar_tab["k_harm"]),
                    float(polar_tab["dr_polar"]),
                    u_par,
                    u_perp,
                    log_sig_u,
                    ae_i,
                    ba,
                    be,
                )
                p_pure = jnp.maximum(p_u / (v_scale**2), 1e-12)
            else:
                raise ValueError("Model B binned gamma_g supports likelihood='bspline6d' or 'polar_harmonic'")

            z_pure = eval_z_pure_bspline_5d(zp5, u_max, log_sig_u, ae_i, ba, be)
            ag_eff = jnp.clip((gammas[3] ** 2 - 1.0) / 0.42, 0.0, 2.0)
            p_trip = jnp.maximum(eval_sym_triple_2d(pt_sym, ag_eff, ae_i), 1e-12)
            z_trip = jnp.clip(eval_sym_triple_2d(zt_sym, ag_eff, ae_i), 0.05, 1.0)

            f_tr_i = jnp.clip(ftr * (sfrac[cid] / sfrac_mean), 1e-6, 0.85)
            p_bg_i = jnp.clip(pb * fbg, 0.0, 0.60)
            p_wb = ((1.0 - f_tr_i) * p_pure + f_tr_i * p_trip) / jnp.maximum(
                (1.0 - f_tr_i) * z_pure + f_tr_i * z_trip, 1e-6
            )
            p_tot = jnp.maximum((1.0 - p_bg_i) * p_wb + p_bg_i * p_bg_const, 1e-30)
            return jnp.sum(jnp.log(p_tot) * mask)

        def log_post_u_b(u: jnp.ndarray) -> jnp.ndarray:
            th, ldj = unconstrained_to_physical_model_b_jax(u)
            return log_lik_phys_b(th) + log_prior_physical_model_b(th) + ldj

        return log_lik_phys_b, log_post_u_b

    def log_lik_phys(th: jnp.ndarray) -> jnp.ndarray:
        ag, ae0, aes = th[0], th[1], th[2]
        be = th[3] if spec.fit_beta_e else jnp.asarray(0.0, dtype=jnp.float64)
        dm, ftr, fbg, ba = th[4], th[5], th[6], th[7]

        m_fac = 10.0**dm
        if g_lut_override is not None:
            log_an_i = jnp.clip(jnp.log10(jnp.maximum(0.65 * an * m_fac, 1e-15)), -15.0, -4.0)
            g_q = jnp.interp(log_an_i, log10_an_lut, g_lut_override)
            boost = jnp.sqrt(jnp.maximum(1.0 + ag * (g_q - 1.0), 0.25))
        else:
            boost = velocity_boost_from_alpha_grav(
                0.65 * an * m_fac, ag, g_ext_over_a0=spec.g_ext_over_a0, interp=spec.gravity_interp
            )
        v_scale = jnp.maximum(boost * jnp.sqrt(m_fac), 0.25)
        u_par, u_perp = vp / v_scale, vt / v_scale
        log_sig_u = jnp.log(jnp.maximum(si / v_scale, 1e-4))
        u_max = spec.vt_max / v_scale
        ae_i = ae0 + aes * log_s_k

        if spec.likelihood == "bspline6d":
            p_u = eval_pure_bspline_6d_inner_T_vjp(pp6_T, u_par, u_perp, log_sig_u, ae_i, ba, be)
            p_pure = jnp.maximum(p_u / (v_scale**2), 1e-12)
        elif spec.likelihood == "polar_harmonic":
            p_u = eval_polar_harmonic_pure(
                jnp.asarray(polar_tab["c_polar_pad"]),
                int(polar_tab["n_r"]),
                int(polar_tab["k_harm"]),
                float(polar_tab["dr_polar"]),
                u_par,
                u_perp,
                log_sig_u,
                ae_i,
                ba,
                be,
            )
            p_pure = jnp.maximum(p_u / (v_scale**2), 1e-12)
        else:
            p_pure = eval_exact_3d_ll(
                tab_4q,
                vp,
                vt,
                sp,
                st,
                an,
                ae_i,
                ag,
                m_fac,
                ba,
                be,
                aniso_mode=spec.aniso_mode,
                g_ext_over_a0=spec.g_ext_over_a0,
                interp=spec.gravity_interp,
            )

        z_pure = eval_z_pure_bspline_5d(zp5, u_max, log_sig_u, ae_i, ba, be)
        p_trip = jnp.maximum(eval_sym_triple_2d(pt_sym, ag, ae_i), 1e-12)
        z_trip = jnp.clip(eval_sym_triple_2d(zt_sym, ag, ae_i), 0.05, 1.0)

        f_tr_i = jnp.clip(ftr * (sfrac[cid] / sfrac_mean), 1e-6, 0.85)
        p_bg_i = jnp.clip(pb * fbg, 0.0, 0.60)
        p_wb = ((1.0 - f_tr_i) * p_pure + f_tr_i * p_trip) / jnp.maximum(
            (1.0 - f_tr_i) * z_pure + f_tr_i * z_trip, 1e-6
        )
        p_tot = jnp.maximum((1.0 - p_bg_i) * p_wb + p_bg_i * p_bg_const, 1e-30)
        return jnp.sum(jnp.log(p_tot) * mask)

    def log_post_u(u: jnp.ndarray) -> jnp.ndarray:
        th, ldj = unconstrained_to_physical_jax(u)
        return log_lik_phys(th) + log_prior_physical(th) + ldj

    return log_lik_phys, log_post_u

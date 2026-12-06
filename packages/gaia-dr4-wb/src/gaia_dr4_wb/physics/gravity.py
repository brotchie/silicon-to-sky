"""Exact QUMOND/EFE gravity kernels (MLS & Simple, 16-pt Gauss-Legendre) + tracer-safe 4096-pt LUT."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from .constants import A0_MOND

jax.config.update("jax_enable_x64", True)

_GL_MU, _GL_W = np.polynomial.legendre.leggauss(16)
GL_MU_J = jnp.asarray(_GL_MU, dtype=jnp.float64)
GL_W_J = jnp.asarray(_GL_W * 0.5, dtype=jnp.float64)

_LOG10_AN_LUT = np.linspace(-15.0, -4.0, 4096, dtype=np.float64)
_LOG10_AN_LUT_J = jnp.asarray(_LOG10_AN_LUT, dtype=jnp.float64)
_QUMOND_LUT_CACHE: dict[tuple[float, str], np.ndarray] = {}


def nu_mls(y: jnp.ndarray) -> jnp.ndarray:
    sy = jnp.sqrt(jnp.maximum(y, 1e-18))
    return 1.0 / (-jnp.expm1(-sy))


def nu_simple(y: jnp.ndarray) -> jnp.ndarray:
    return 0.5 + jnp.sqrt(0.25 + 1.0 / jnp.maximum(y, 1e-18))


def solve_ye_newtonian(g_ext_over_a0: float, interp: str = "mls") -> float:
    """Solve `nu(y_{e,N}) * y_{e,N} = g_{e,obs}/a0` for the Newtonian external field `y_{e,N}`."""
    nu_fn = (
        (lambda y: 1.0 / (-math.expm1(-math.sqrt(y))))
        if interp == "mls"
        else (lambda y: 0.5 + math.sqrt(0.25 + 1.0 / y))
    )
    lo, hi = 1e-6, max(g_ext_over_a0, 1.0) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if nu_fn(mid) * mid < g_ext_over_a0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def qumond_g_ratio_jax(
    a_n: jnp.ndarray,
    g_ext_over_a0: float = 1.8,
    interp: str = "mls",
) -> jnp.ndarray:
    """Angle-averaged QUMOND radial gravity enhancement `<g_int,r / g_N>(a_N)` via 16-pt Gauss-Legendre."""
    y_n = jnp.maximum(a_n / A0_MOND, 1e-12)
    y_en = solve_ye_newtonian(g_ext_over_a0, interp=interp)
    nu_fn = nu_mls if interp == "mls" else nu_simple
    nu_e = nu_fn(jnp.asarray(y_en, dtype=jnp.float64))

    yn_b = y_n[..., None]
    mu_b = GL_MU_J
    y_tot = jnp.sqrt(yn_b * yn_b + y_en * y_en + 2.0 * yn_b * y_en * mu_b)
    nu_tot = nu_fn(y_tot)

    exact_direct = nu_tot + (nu_tot - nu_e) * (y_en / yn_b) * mu_b
    eps = 1e-6 * y_en
    dln_nu = (jnp.log(nu_fn(jnp.asarray(y_en + eps))) - jnp.log(nu_fn(jnp.asarray(y_en - eps)))) / (2.0 * eps / y_en)
    deep_limit = nu_e * (1.0 + dln_nu * (mu_b**2))

    integrand = jnp.where(yn_b > 1e-3 * y_en, exact_direct, deep_limit)
    return jnp.maximum(jnp.sum(integrand * GL_W_J, axis=-1), 1.0)


def get_qumond_lut_np(g_ext_over_a0: float = 1.8, interp: str = "mls") -> np.ndarray:
    """Return cached 4096-point `log10(a_N)` NumPy LUT (`< 1e-6` parity vs 16-pt GL)."""
    key = (round(float(g_ext_over_a0), 6), str(interp))
    if key not in _QUMOND_LUT_CACHE:
        y_n = np.maximum((10.0**_LOG10_AN_LUT) / A0_MOND, 1e-12)
        y_en = solve_ye_newtonian(g_ext_over_a0, interp=interp)
        if interp == "mls":

            def nu_fn(y):
                return 1.0 / (-np.expm1(-np.sqrt(np.maximum(y, 1e-18))))
        else:

            def nu_fn(y):
                return 0.5 + np.sqrt(0.25 + 1.0 / np.maximum(y, 1e-18))

        nu_e = float(nu_fn(y_en))
        yn_b = y_n[:, None]
        mu_b = _GL_MU[None, :]
        y_tot = np.sqrt(yn_b * yn_b + y_en * y_en + 2.0 * yn_b * y_en * mu_b)
        nu_tot = nu_fn(y_tot)
        exact_direct = nu_tot + (nu_tot - nu_e) * (y_en / yn_b) * mu_b
        eps = 1e-6 * y_en
        dln_nu = (math.log(float(nu_fn(y_en + eps))) - math.log(float(nu_fn(y_en - eps)))) / (2.0 * eps / y_en)
        deep_limit = nu_e * (1.0 + dln_nu * (mu_b**2))
        integrand = np.where(yn_b > 1e-3 * y_en, exact_direct, deep_limit)
        _QUMOND_LUT_CACHE[key] = np.maximum(np.sum(integrand * (_GL_W * 0.5)[None, :], axis=-1), 1.0).astype(np.float64)
    return _QUMOND_LUT_CACHE[key]


def velocity_boost_from_alpha_grav(
    a_n: jnp.ndarray,
    alpha_grav: jnp.ndarray,
    g_ext_over_a0: float = 1.8,
    interp: str = "mls",
) -> jnp.ndarray:
    """Smooth tracer-safe velocity rescaling `v_eff / v_N` (`0` = Newton, `1` = QUMOND-EFE)."""
    g_lut = jnp.asarray(get_qumond_lut_np(g_ext_over_a0, interp), dtype=jnp.float64)
    log_an = jnp.clip(jnp.log10(jnp.maximum(a_n, 1e-15)), -15.0, -4.0)
    g_q = jnp.interp(log_an, _LOG10_AN_LUT_J, g_lut)
    g_eff = jnp.maximum(1.0 + alpha_grav * (g_q - 1.0), 0.25)
    return jnp.sqrt(g_eff)


def qumond_velocity_boost(a_n: np.ndarray, g_ext_over_a0: float = 1.8) -> np.ndarray:
    """Fast analytic NumPy approximation for QUMOND/EFE velocity boost `sqrt(g_eff / g_N)`."""
    y_int = np.asarray(a_n, dtype=np.float64) / A0_MOND
    y_tot = np.sqrt(y_int**2 + g_ext_over_a0**2)
    nu_tot = 0.5 + np.sqrt(0.25 + 1.0 / np.maximum(y_tot, 1e-12))
    dln_nu_dln_y = -1.0 / (y_tot * np.sqrt(0.25 + 1.0 / y_tot) * (2.0 * nu_tot))
    g_ratio = nu_tot * (1.0 + (1.0 / 3.0) * dln_nu_dln_y * (g_ext_over_a0**2 / (y_tot**2)))
    return np.sqrt(np.maximum(g_ratio, 1.0))

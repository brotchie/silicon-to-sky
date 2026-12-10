"""Marginal likelihood & Bayes factor (`delta_lnz_qumond_minus_newton`) via Sobol product-Student-t importance sampling."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import meganuts
import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc
from scipy.stats import t as student_t

from ..contracts import RunSpec
from ..likelihood.models import (
    build_log_posterior,
    log_prior_physical,
    physical_to_unconstrained_np,
    unconstrained_to_physical_jax,
)

jax.config.update("jax_enable_x64", True)


def sample_sobol_product_student_t(
    u_center: np.ndarray,
    L_chol: np.ndarray,
    n_draws: int,
    df: float,
    scale_inflate: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Draw scrambled Sobol product-Student-t variates `u = u_center + (scale_inflate * L_chol) @ z` and exact `log q(u)`.

    Because each coordinate `z_j = F_{t_df}^{-1}(u_{qmc,j})` is sampled independently from a 1D
    Student-t distribution with `df` degrees of freedom, the exact joint proposal log-density under
    the affine transform `u = u_center + L_prop z` is:

        log q(u) = sum_{j=1}^D log f_{t_df}(z_j) - log |det(L_prop)|.
    """
    u_c = np.asarray(u_center, dtype=np.float64)
    dim = int(len(u_c))
    L_prop = np.asarray(L_chol, dtype=np.float64) * float(scale_inflate)
    log_det_L = float(np.sum(np.log(np.diag(L_prop))))
    m_pow = max(8, int(round(math.log2(n_draws))))
    n_use = 1 << m_pow
    u_qmc = np.clip(qmc.Sobol(d=dim, scramble=True, rng=seed).random_base2(m=m_pow), 1e-12, 1.0 - 1e-12)
    z_raw = student_t.ppf(u_qmc, df=df)
    u_draws = z_raw @ L_prop.T + u_c
    log_q = np.sum(student_t.logpdf(z_raw, df=df), axis=-1) - log_det_L
    return u_draws, log_q, n_use


def _summarize_is_log_weights(log_w: np.ndarray) -> tuple[float, float, float, float]:
    """Return `(lnz_is, lnz_se_iid_bound, psis_khat, ess_is)` from importance log-weights."""
    n_use = int(len(log_w))
    lw_max = float(np.max(log_w))
    lnz_is = float(np.asarray(logsumexp(log_w)).item()) - math.log(n_use)
    w_scaled = np.exp(log_w - lw_max)
    w_mean = float(np.mean(w_scaled))
    if w_mean > 0.0 and n_use > 1:
        w_var = float(np.var(w_scaled, ddof=1))
        lnz_se = math.sqrt(w_var / (n_use * w_mean * w_mean))
    else:
        lnz_se = float("nan")
    w_norm = w_scaled / max(float(np.sum(w_scaled)), 1e-300)
    ess_is = float(1.0 / max(float(np.sum(w_norm * w_norm)), 1e-300))
    khat = float(meganuts.psis_khat(log_w))
    return lnz_is, lnz_se, khat, ess_is


def _estimate_conditional_lnz(
    log_lik_phys,
    fixed_alpha_grav: float,
    n_draws: int = 2048,
    df: float = 6.0,
    scale_inflate: float = 1.10,
    seed: int = 20261206,
) -> dict[str, float]:
    """Compute marginal log-evidence `ln Z(y | alpha_grav = fixed)` over the 7 nuisance parameters."""
    # Fixed alpha_grav removes the 1D alpha_grav prior term from the joint prior
    ag_prior_term = -0.5 * math.log(2.0 * math.pi * 1.0**2) - 0.5 * ((fixed_alpha_grav - 0.5) / 1.0) ** 2
    u_ag = physical_to_unconstrained_np(np.array([fixed_alpha_grav, 1.15, -0.5, -0.15, 0.0, 0.05, 1.8, 1.65]))[0]
    u_ag_j = jnp.asarray(u_ag, dtype=jnp.float64)

    def lp_nuis(u7: jnp.ndarray) -> jnp.ndarray:
        u8 = jnp.concatenate([u_ag_j[None], u7])
        th8, ldj8 = unconstrained_to_physical_jax(u8)
        # Subtract the fixed alpha_grav Jacobian and prior terms so we integrate strictly over the 7 nuisance dims
        ldj_ag = math.log(2.40 - (-0.45)) - jax.nn.softplus(-u_ag_j) - jax.nn.softplus(u_ag_j)
        ldj7 = ldj8 - ldj_ag
        lp7 = log_prior_physical(th8) - ag_prior_term
        return log_lik_phys(th8) + lp7 + ldj7

    vg = jax.jit(jax.value_and_grad(lp_nuis))
    u7_init = physical_to_unconstrained_np(np.array([fixed_alpha_grav, 1.15, -0.5, -0.15, 0.0, 0.05, 1.8, 1.65]))[1:]

    def _vg_np(u_np: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = vg(jnp.asarray(u_np, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    w = meganuts.compute_map_whitening(_vg_np, u7_init)
    u_map, L_chol = w["u_map"], w["L_chol"]
    lp_map = float(w["logp_map"])
    dim = 7
    lnz_laplace = lp_map + 0.5 * dim * math.log(2.0 * math.pi) + float(np.sum(np.log(np.diag(L_chol))))

    u_draws, log_q, n_use = sample_sobol_product_student_t(
        u_map, L_chol, n_draws=n_draws, df=df, scale_inflate=scale_inflate, seed=seed
    )

    lp_batch = jax.jit(jax.vmap(lp_nuis))
    chunk = 64
    lp_vals = np.concatenate(
        [np.asarray(lp_batch(jnp.asarray(u_draws[i : i + chunk], dtype=jnp.float64))) for i in range(0, n_use, chunk)]
    )
    log_w = lp_vals - log_q
    lnz_is, lnz_se, khat, ess_is = _summarize_is_log_weights(log_w)
    return {
        "lnz_is": round(lnz_is, 4),
        "lnz_se": round(lnz_se, 4),
        "lnz_laplace": round(lnz_laplace, 4),
        "psis_khat": round(khat, 4),
        "ess_is": round(ess_is, 1),
        "n_draws": n_use,
    }


def compute_delta_lnz_qumond_vs_newton(
    packed: dict[str, Any],
    spec: RunSpec,
    n_draws: int = 2048,
    seed: int | None = None,
) -> dict[str, Any]:
    """Compute Bayes factor `ln Z(alpha_grav=1) - ln Z(alpha_grav=0)` over the 7 nuisance parameters."""
    if spec.model_family != "model_a_alpha_grav":
        raise ValueError("Bayes factor QUMOND vs Newton requires model_family='model_a_alpha_grav'")
    s = int(spec.seed if seed is None else seed)
    log_lik_phys, _ = build_log_posterior(packed, spec)
    h0 = _estimate_conditional_lnz(log_lik_phys, fixed_alpha_grav=0.0, n_draws=n_draws, seed=s)
    h1 = _estimate_conditional_lnz(log_lik_phys, fixed_alpha_grav=1.0, n_draws=n_draws, seed=s + 17)
    delta_lnz = round(float(h1["lnz_is"] - h0["lnz_is"]), 4)
    delta_se = round(math.hypot(float(h0["lnz_se"]), float(h1["lnz_se"])), 4)
    return {
        "delta_lnz_qumond_minus_newton": delta_lnz,
        "delta_lnz_se": delta_se,
        "newton_h0": h0,
        "qumond_h1": h1,
        "reliable": bool(
            math.isfinite(h0["psis_khat"])
            and math.isfinite(h1["psis_khat"])
            and h0["psis_khat"] < 0.50
            and h1["psis_khat"] < 0.50
        ),
    }


def compute_marginal_lnz(
    log_post_u,
    u_map: np.ndarray,
    L_chol: np.ndarray,
    n_draws: int = 2048,
    df: float = 4.0,
    scale_inflate: float = 1.35,
    seed: int = 20261207,
) -> dict[str, float]:
    """Compute marginal log-evidence `ln Z` for any whitened unconstrained `log_post_u(u)` via Sobol product-Student-t IS."""
    u_center = np.asarray(u_map, dtype=np.float64)
    dim = int(len(u_center))
    u_draws, log_q, n_use = sample_sobol_product_student_t(
        u_center, L_chol, n_draws=n_draws, df=df, scale_inflate=scale_inflate, seed=seed
    )

    lp_batch = jax.jit(jax.vmap(log_post_u))
    chunk = 8
    lp_vals = np.concatenate(
        [np.asarray(lp_batch(jnp.asarray(u_draws[i : i + chunk], dtype=jnp.float64))) for i in range(0, n_use, chunk)]
    )
    log_w = lp_vals - log_q
    lnz_is, lnz_se, khat, ess_is = _summarize_is_log_weights(log_w)
    lp_map = float(log_post_u(jnp.asarray(u_center, dtype=jnp.float64)))
    lnz_laplace = lp_map + 0.5 * dim * math.log(2.0 * math.pi) + float(np.sum(np.log(np.diag(L_chol))))
    return {
        "lnz_is": round(lnz_is, 4),
        "lnz_se": round(lnz_se, 4),
        "lnz_laplace": round(lnz_laplace, 4),
        "psis_khat": round(khat, 4),
        "ess_is": round(ess_is, 1),
        "n_draws": n_use,
    }


def compute_marginal_lnz_megakernel(
    mk: Any,
    u_map: np.ndarray,
    L_chol: np.ndarray,
    n_draws: int = 2048,
    df: float = 4.0,
    scale_inflate: float = 1.35,
    seed: int = 20261207,
) -> dict[str, float]:
    """Compute marginal log-evidence `ln Z` via `mk.eval_batch` (~15 ms on GPU for 2,048 draws, zero JAX)."""
    u_center = np.asarray(u_map, dtype=np.float64)
    dim = int(len(u_center))
    u_draws, log_q, n_use = sample_sobol_product_student_t(
        u_center, L_chol, n_draws=n_draws, df=df, scale_inflate=scale_inflate, seed=seed
    )

    u_zero = np.zeros(dim, dtype=np.float64)
    eye_d = np.eye(dim, dtype=np.float64)
    all_u = np.vstack([u_draws, u_center[None, :]])
    lp_all, _ = mk.eval_batch(all_u, u_zero, eye_d)
    lp_vals = lp_all[:n_use]
    lp_map = float(lp_all[n_use])

    log_w = lp_vals - log_q
    lnz_is, lnz_se, khat, ess_is = _summarize_is_log_weights(log_w)
    lnz_laplace = lp_map + 0.5 * dim * math.log(2.0 * math.pi) + float(np.sum(np.log(np.diag(L_chol))))
    return {
        "lnz_is": round(lnz_is, 4),
        "lnz_se": round(lnz_se, 4),
        "lnz_laplace": round(lnz_laplace, 4),
        "psis_khat": round(khat, 4),
        "ess_is": round(ess_is, 1),
        "n_draws": n_use,
    }

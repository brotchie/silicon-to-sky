"""Fast end-to-end synthetic inference smoke tests (`local-map`, `psis-is`, `profile_kernels`)."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest
from gaia_dr4_wb.contracts import ConvergenceGate, RunSpec
from gaia_dr4_wb.inference import (
    compute_marginal_lnz,
    generate_synthetic_dataset,
    profile_kernels,
    run_fit_from_spec,
    run_mock_recovery,
)


@pytest.mark.oracle
def test_sobol_product_student_t_marginal_lnz_exact_on_7d_gaussians():
    """Exact analytic normalization check: `ln Z == 0.0` for normalized 7D unit and correlated Gaussians."""
    dim = 7
    log_norm_unit = -0.5 * dim * math.log(2.0 * math.pi)

    def log_unit_gauss(u: jnp.ndarray) -> jnp.ndarray:
        return log_norm_unit - 0.5 * jnp.sum(u * u)

    ev_unit = compute_marginal_lnz(
        log_unit_gauss,
        u_map=np.zeros(dim, dtype=np.float64),
        L_chol=np.eye(dim, dtype=np.float64),
        n_draws=2048,
        df=4.0,
        scale_inflate=1.25,
        seed=42,
    )
    assert abs(ev_unit["lnz_is"]) < 0.025, ev_unit
    assert ev_unit["psis_khat"] < 0.50, ev_unit
    assert 0.0 < ev_unit["lnz_se"] < 0.05, ev_unit

    # Correlated 7D Gaussian with non-trivial off-diagonal Cholesky factor L
    rng = np.random.default_rng(7)
    A = rng.normal(0.0, 0.35, size=(dim, dim))
    cov = A @ A.T + np.eye(dim)
    L = np.linalg.cholesky(cov)
    L_inv = np.linalg.inv(L)
    mu = np.linspace(-0.5, 0.5, dim)
    log_norm_corr = -0.5 * dim * math.log(2.0 * math.pi) - float(np.sum(np.log(np.diag(L))))
    L_inv_j = jnp.asarray(L_inv, dtype=jnp.float64)
    mu_j = jnp.asarray(mu, dtype=jnp.float64)

    def log_corr_gauss(u: jnp.ndarray) -> jnp.ndarray:
        z = L_inv_j @ (u - mu_j)
        return log_norm_corr - 0.5 * jnp.sum(z * z)

    ev_corr = compute_marginal_lnz(
        log_corr_gauss, u_map=mu, L_chol=L, n_draws=2048, df=6.0, scale_inflate=1.15, seed=99
    )
    assert abs(ev_corr["lnz_is"]) < 0.025, ev_corr
    assert ev_corr["psis_khat"] < 0.50, ev_corr


@pytest.mark.contract
def test_convergence_gate_rejects_non_finite_diagnostics():
    g_nan_rhat = ConvergenceGate(converged=True, max_rhat=float("nan"), min_ess_bulk=1000.0)
    assert g_nan_rhat.converged is False and g_nan_rhat.quarantined is True

    g_inf_rhat = ConvergenceGate(converged=True, max_rhat=float("inf"), min_ess_bulk=1000.0)
    assert g_inf_rhat.converged is False and g_inf_rhat.quarantined is True

    g_nan_khat = ConvergenceGate(converged=True, psis_khat=float("nan"), min_ess_bulk=1000.0)
    assert g_nan_khat.converged is False and g_nan_khat.quarantined is True


@pytest.mark.smoke
def test_local_map_synthetic_newton_recovery():
    rep = run_mock_recovery(true_alpha_grav=0.0, n_pairs=350, seed=1001, n_orbits=32_768, n_triple_draws=8_192)
    assert rep["converged"] is True
    assert abs(rep["pull_sigma"]) < 4.0


@pytest.mark.smoke
def test_psis_is_synthetic_smoke():
    df = generate_synthetic_dataset(n_pairs=220, true_alpha_grav=0.0, seed=2026)
    spec = RunSpec(
        name="smoke_psis_is",
        likelihood="polar_harmonic",
        polar_k_harm=6,
        sampler="psis-is",
        is_draws=1024,
        fit_beta_e=False,
        f_dark_wd_raw=0.0,
    )
    res = run_fit_from_spec(df, spec, n_orbits=16_384, n_triple_draws=4_096)
    assert res.n_pairs > 150
    assert res.gate.psis_khat is not None
    assert "alpha_grav" in res.parameters


@pytest.mark.smoke
def test_profile_kernels_returns_valid_latencies():
    prof = profile_kernels(likelihood="polar_harmonic", n_pairs=120, batch_size=2, n_orbits=16_384)
    assert prof["single_eval_ms"] > 0.0
    assert prof["batch_eval_ms"] > 0.0
    assert prof["recommended_tier"] in ("local-cpu-or-cpu-fanout", "modal-gpu-or-psis-is")

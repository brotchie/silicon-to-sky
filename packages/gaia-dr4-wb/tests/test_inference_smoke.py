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


@pytest.mark.oracle
def test_tier_a_disk_normalization_and_validation_harness():
    """Verify Tier A disk-integral normalization (<5e-3 down to sig=0.005), sky-fold CV, NSS recall, and angle-only alpha_e."""
    import pandas as pd
    from gaia_dr4_wb.catalog.null_calibration import calibrate_null_controls
    from gaia_dr4_wb.inference.validation import (
        audit_blinded_known_binary_recall,
        audit_bspline_disk_normalization,
        compute_angle_only_eccentricity_profile,
        compute_posterior_predictive_profile,
        crossfit_null_calibration_by_sky_patch,
        generate_contaminated_3d_synthetic_catalog,
    )
    from gaia_dr4_wb.likelihood.grid_bspline import build_pure_kepler_6d_beta_tables

    # 1. Evaluated 6D B-spline disk-integral normalization check including low-error sig=0.005
    tab6 = build_pure_kepler_6d_beta_tables(n_orbits=32_768, seed=77, e_max=0.999)
    norm_rep = audit_bspline_disk_normalization(tab6=tab6, n_quad=100, test_sigs=(0.005, 0.040), test_aes=(0.0, 1.0))
    assert norm_rep["bspline6d"]["pass"] is True, norm_rep
    assert norm_rep["bspline6d"]["max_abs_err"] < 5e-3

    # 2. Sky-fold cross-fitted null calibration + blinded NSS recall on synthetic controls
    rng = np.random.default_rng(1234)
    n_ctrl = 480
    is_nss = np.zeros(n_ctrl, dtype=bool)
    is_nss[:40] = True
    ctrl = pd.DataFrame(
        {
            "source_id": np.arange(1, n_ctrl + 1, dtype=np.int64),
            "ra": rng.uniform(0.0, 360.0, n_ctrl),
            "dec": rng.uniform(-60.0, 60.0, n_ctrl),
            "phot_g_mean_mag": rng.uniform(9.5, 14.5, n_ctrl),
            "grvs_mag": rng.uniform(9.5, 13.0, n_ctrl),
            "is_clean_single_cal": ~is_nss,
            "in_nss_any": is_nss,
        }
    )
    rv = pd.DataFrame(
        {
            "source_id": ctrl["source_id"],
            "rv_n_good": np.full(n_ctrl, 12),
            "rv_n_good_b0": np.full(n_ctrl, 12),
            "rv_t4_excess": np.where(is_nss, rng.uniform(2.5, 6.0, n_ctrl), rng.uniform(0.05, 0.35, n_ctrl)),
            "rv_t4_excess_b0": np.where(is_nss, rng.uniform(2.5, 6.0, n_ctrl), rng.uniform(0.05, 0.35, n_ctrl)),
            "rv_slope_snr": np.where(is_nss, rng.uniform(4.0, 9.0, n_ctrl), rng.uniform(0.2, 2.0, n_ctrl)),
            "rv_t4_rchi2": np.full(n_ctrl, 1.0),
            "rv_sens_k_100d": np.full(n_ctrl, 0.6),
        }
    )
    ea = pd.DataFrame(
        {
            "source_id": ctrl["source_id"],
            "ea_n_tr": np.full(n_ctrl, 35),
            "ea_t4_excess": np.where(is_nss, rng.uniform(1.0, 3.0, n_ctrl), rng.uniform(0.02, 0.15, n_ctrl)),
            "ea_acc_snr_t4": np.where(is_nss, rng.uniform(4.0, 10.0, n_ctrl), rng.uniform(0.2, 2.0, n_ctrl)),
            "ea_rchi2_form": np.full(n_ctrl, 1.0),
            "ea_rchi2_eff": np.full(n_ctrl, 1.0),
            "ea_wrms_eff_mas": np.full(n_ctrl, 0.05),
            "ea_sens_a_3p0yr_mas": np.full(n_ctrl, 0.01),
        }
    )
    xfold = crossfit_null_calibration_by_sky_patch(ctrl, rv, ea, n_folds=4)
    assert len(xfold["ea_heldout_by_g"]) >= 1
    assert len(xfold["rv_heldout_by_grvs"]) >= 1
    cal = calibrate_null_controls(ctrl, rv, ea)
    nss = audit_blinded_known_binary_recall(ctrl, rv, ea, cal, known_binary_col="in_nss_any")
    assert nss["recall_combined_both_elig"]["rate"] > 0.90
    assert nss["single_star_fpr_ea"]["rate"] < 0.10

    # 3. Contaminated 3D generator preserves Fisher sensitivities -> sens_used_fallback=False, plus angle-only & PPC profiles
    df_syn = generate_contaminated_3d_synthetic_catalog("newton", n_pairs=240, true_f_triple_raw=0.05, seed=88)
    ang = compute_angle_only_eccentricity_profile(df_syn)
    assert len(ang) >= 2 and all(np.isfinite(r["alpha_e_angle_only"]) for r in ang)
    ppc = compute_posterior_predictive_profile(df_syn, theory_names=("newton",), n_orbits_sim=256, seed=88)
    assert len(ppc["bins"]) >= 2

    # 4. FitResult provenance, correlation matrix, and symmetric verdict
    sp = RunSpec(
        name="prov_test", model_family="model_a_alpha_grav", likelihood="bspline6d", sampler="local-map", seed=88
    )
    res = run_fit_from_spec(df_syn, sp, precomputed_tab6=tab6, n_triple_draws=4096)
    assert res.sens_used_fallback is False
    assert len(res.catalog_sha256) == 16
    assert len(res.table_hash) == 12
    assert len(res.param_names) == 8
    assert res.param_corr is not None and len(res.param_corr) == 8
    assert abs(res.param_corr[0][0] - 1.0) < 1e-6

    # Symmetric MOND_TEMPLATE_FAVORED verdict on strong MOND-injected synthetic data (N=1200 -> >3sigma)
    df_mond = generate_synthetic_dataset(n_pairs=1200, true_alpha_grav=1.0, seed=404)
    res_m = run_fit_from_spec(df_mond, sp, precomputed_tab6=tab6, n_triple_draws=4096)
    assert res_m.verdict == "MOND_TEMPLATE_FAVORED", (res_m.verdict, res_m.parameters["alpha_grav"])

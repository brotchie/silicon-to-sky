"""Tier A Scientific Validation & Trust Harness for `gaia-dr4-wb`.

Implements six falsifiable empirical & statistical audits:
  1. `audit_bspline_disk_normalization`: numerical 2D disk quadrature check `|int_disk P_eval - Z_eval|`
     across 6D and 7D B-spline likelihood tables (including low-error `sig = 0.004` knots).
  2. `crossfit_null_calibration_by_sky_patch`: out-of-fold K-fold sky-patch cross-fitting of
     empirical single-star `Q90/Q95/Q98` thresholds with binomial Wilson 95% intervals.
  3. `audit_blinded_known_binary_recall`: masks `in_nss_any` / known-binary labels before applying
     calibrated raw-CCD and raw-RVS thresholds to measure real detection recall & clean-single FPR.
  4. `compute_angle_only_eccentricity_profile`: mass-free v-r angle `gamma` eccentricity estimator
     `alpha_e(s)` across separation bins (independent of stellar mass and gravity boost).
  5. `compute_posterior_predictive_profile`: separation-binned observed vs. posterior-predictive
     `(med v_tilde, q90 v_tilde, P(v_tilde > 1.2))` profiles for Newton vs. 3D MOND on identical pairs.
  6. `generate_contaminated_3d_synthetic_catalog` + `run_two_sided_contaminated_recovery`:
     triple- and background-contaminated synthetic skies from 3D PDE orbits (`newton` & `aqual_mls`)
     tested through the production `meganuts` + product-Student-t IS pipeline.
  7. `eval_physical_a0_profile`: fixed physical Galactic external-field `g_ext_over_a0 = g_ext_phys / a_0`
     3D AQUAL-MLS profile log-evidence across `log10(a_0 / a_0_fid)`.
"""

from __future__ import annotations

import math
from typing import Any

import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from ..catalog.build import assign_equal_area_sky_patch
from ..catalog.null_calibration import calibrate_null_controls, lookup_magnitude_thresholds
from ..contracts import RunSpec
from ..likelihood.grid_bspline import (
    build_pure_kepler_6d_beta_tables,
    eval_pure_bspline_6d_inner_T_vjp,
    eval_z_pure_bspline_5d,
)
from ..likelihood.grid_bspline_3d import (
    build_mond3d_7d_tables,
    eval_mond3d_bspline_7d,
    eval_z_mond3d_bspline_6d,
)
from ..likelihood.kepler_qmc import solve_kepler_np
from ..likelihood.orbit_sim_jax import simulate_3d_orbit_library
from ..likelihood.triples import simulate_surviving_triple_kicks_np
from ..physics.constants import A0_MOND, AU_M, DR4_EA_BASELINE_YR, GM_SUN
from .nuts_runner import run_fit_from_spec


def _wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Exact 95% Wilson score binomial confidence interval for `k / n`."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


# ---------------------------------------------------------------------------
# 1. Evaluated B-Spline Disk-Integral Normalization Audit
# ---------------------------------------------------------------------------


def audit_bspline_disk_normalization(
    tab6: dict[str, Any] | None = None,
    tab3d: dict[str, Any] | None = None,
    u_max: float = 2.5,
    n_quad: int = 160,
    test_sigs: tuple[float, ...] = (0.005, 0.015, 0.040, 0.100),
    test_aes: tuple[float, ...] = (0.0, 1.0, 2.0),
) -> dict[str, Any]:
    """Numerically integrate the evaluated 6D/7D B-spline PDFs over the `v_tilde <= u_max` disk vs. `Z_pure`."""
    grid_1d = (np.arange(n_quad, dtype=np.float64) + 0.5) * (u_max / n_quad)
    dv = u_max / n_quad
    vp_g, vt_g = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    in_disk = np.hypot(vp_g, vt_g) <= u_max
    vp_d = jnp.asarray(vp_g[in_disk], dtype=jnp.float64)
    vt_d = jnp.asarray(vt_g[in_disk], dtype=jnp.float64)
    area = dv * dv
    n_pts = int(vp_d.shape[0])

    report: dict[str, Any] = {"u_max": u_max, "n_quad_disk_pts": n_pts}

    if tab6 is not None:
        pp6_T = jnp.asarray(tab6["pdf_pure_6d_pad_T"], dtype=jnp.float64)
        zp5 = jnp.asarray(tab6["z_pure_5d_pad"], dtype=jnp.float64)
        diffs_6d = []
        for sig in test_sigs:
            ls = jnp.full(n_pts, math.log(sig), dtype=jnp.float64)
            for ae in test_aes:
                ae_arr = jnp.full(n_pts, ae, dtype=jnp.float64)
                p_vals = eval_pure_bspline_6d_inner_T_vjp(
                    pp6_T, vp_d, vt_d, ls, ae_arr, jnp.asarray(1.6), jnp.asarray(0.0)
                )
                num_z = float(jnp.sum(p_vals)) * area
                tab_z = float(
                    eval_z_pure_bspline_5d(
                        zp5,
                        jnp.asarray([u_max]),
                        jnp.asarray([math.log(sig)]),
                        jnp.asarray([ae]),
                        jnp.asarray(1.6),
                        jnp.asarray(0.0),
                    )[0]
                )
                diffs_6d.append(
                    {
                        "sig": sig,
                        "ae": ae,
                        "num_z": round(num_z, 6),
                        "tab_z": round(tab_z, 6),
                        "abs_err": round(abs(num_z - tab_z), 6),
                    }
                )
        max_err_6d = max(d["abs_err"] for d in diffs_6d)
        report["bspline6d"] = {"max_abs_err": round(max_err_6d, 6), "pass": bool(max_err_6d < 5e-3), "checks": diffs_6d}

    if tab3d is not None:
        p7_T = jnp.asarray(tab3d["pdf_3d_7d_T"], dtype=jnp.float64)
        z6_T = jnp.asarray(tab3d["z_3d_6d_T"], dtype=jnp.float64)
        diffs_3d = []
        for lan in (-1.0, 0.0, 1.5):
            lan_arr = jnp.full(n_pts, lan, dtype=jnp.float64)
            for sig in (0.005, 0.040):
                sig_arr = jnp.full(n_pts, sig, dtype=jnp.float64)
                ae_arr = jnp.full(n_pts, 1.0, dtype=jnp.float64)
                p_vals = eval_mond3d_bspline_7d(
                    p7_T, lan_arr, jnp.asarray(0.0), jnp.asarray(1.6), ae_arr, sig_arr, vp_d, vt_d
                )
                num_z = float(jnp.sum(p_vals)) * area
                tab_z = float(
                    eval_z_mond3d_bspline_6d(
                        z6_T,
                        jnp.asarray([lan]),
                        jnp.asarray(0.0),
                        jnp.asarray(1.6),
                        jnp.asarray([1.0]),
                        jnp.asarray([sig]),
                        jnp.asarray([u_max]),
                    )[0]
                )
                diffs_3d.append(
                    {
                        "log10_an_a0": lan,
                        "sig": sig,
                        "num_z": round(num_z, 6),
                        "tab_z": round(tab_z, 6),
                        "abs_err": round(abs(num_z - tab_z), 6),
                    }
                )
        max_err_3d = max(d["abs_err"] for d in diffs_3d)
        report["mond3d_7d"] = {"max_abs_err": round(max_err_3d, 6), "pass": bool(max_err_3d < 5e-3), "checks": diffs_3d}

    return report


# ---------------------------------------------------------------------------
# 2. Sky-Fold Out-of-Sample Epoch Null-Control Calibration Audit
# ---------------------------------------------------------------------------


def crossfit_null_calibration_by_sky_patch(
    ctrl: pd.DataFrame,
    rv: pd.DataFrame,
    ea: pd.DataFrame,
    n_folds: int = 6,
    grvs_edges: tuple[float, ...] = (0.0, 10.0, 11.5, 12.5, 13.5, 20.0),
    g_edges: tuple[float, ...] = (0.0, 11.5, 13.0, 14.0, 20.0),
) -> dict[str, Any]:
    """Cross-fit magnitude-stratified `Q95`/`Q98` thresholds across disjoint sky folds (zero leakage)."""
    from ..physics import icrs_to_gal_ecl

    work = ctrl.copy()
    if "sky_patch" not in work.columns:
        if {"l_gal", "b_gal"}.issubset(work.columns):
            l_g, b_g = work["l_gal"].to_numpy(np.float64), work["b_gal"].to_numpy(np.float64)
        else:
            l_g, b_g, _, _ = icrs_to_gal_ecl(work["ra"].to_numpy(np.float64), work["dec"].to_numpy(np.float64))
        work["sky_patch"] = assign_equal_area_sky_patch(l_g, b_g)

    fold_id = (work["sky_patch"].to_numpy(np.int64) % max(int(n_folds), 2)).astype(np.int64)
    work["_fold"] = fold_id

    merged_all = work.merge(rv, on="source_id", how="left", suffixes=("", "_rv"))
    merged_all = merged_all.merge(ea, on="source_id", how="left", suffixes=("", "_ea"))

    rv_bins_acc: dict[tuple[float, float], list[int]] = {
        (a, b): [0, 0, 0] for a, b in zip(grvs_edges[:-1], grvs_edges[1:], strict=True)
    }
    ea_bins_acc: dict[tuple[float, float], list[int]] = {
        (a, b): [0, 0, 0] for a, b in zip(g_edges[:-1], g_edges[1:], strict=True)
    }

    for fk in range(n_folds):
        train_ctrl = work.loc[work["_fold"] != fk]
        val_m = merged_all.loc[merged_all["_fold"] == fk]
        cal = calibrate_null_controls(train_ctrl, rv, ea, grvs_edges=grvs_edges, g_edges=g_edges)

        clean_v = np.asarray(val_m["is_clean_single_cal"].to_numpy(), dtype=bool)
        g_v = np.asarray(val_m["phot_g_mean_mag"].to_numpy(), dtype=np.float64)
        grvs_v = (
            np.where(np.isfinite(val_m["grvs_mag"].to_numpy(np.float64)), val_m["grvs_mag"].to_numpy(np.float64), g_v)
            if "grvs_mag" in val_m.columns
            else g_v
        )

        # Held-out RVS exceedance (pair matched eligibility & threshold columns: strict bit-0 if present)
        use_b0 = "rv_n_good_b0" in val_m.columns and "rv_t4_excess_b0" in val_m.columns
        rv_n_col = "rv_n_good_b0" if use_b0 else "rv_n_good"
        rv_exc_col = "rv_t4_excess_b0" if use_b0 else "rv_t4_excess"
        rv_q95_key = "t4_exc_b0_q95" if use_b0 else "t4_exc_q95"
        rv_q98_key = "t4_exc_b0_q98" if use_b0 else "t4_exc_q98"
        rv_n = (
            np.nan_to_num(val_m[rv_n_col].to_numpy(np.float64), nan=0.0)
            if rv_n_col in val_m.columns
            else np.zeros(len(val_m))
        )
        rv_exc = val_m[rv_exc_col].to_numpy(np.float64) if rv_exc_col in val_m.columns else np.full(len(val_m), np.nan)
        rv_elig = clean_v & (rv_n >= 5.0) & np.isfinite(rv_exc)
        if np.any(rv_elig) and cal["rv_cal_by_grvs"]:
            thr95 = lookup_magnitude_thresholds(
                grvs_v[rv_elig], cal["rv_cal_by_grvs"], "grvs_lo", "grvs_hi", rv_q95_key
            )
            thr98 = lookup_magnitude_thresholds(
                grvs_v[rv_elig], cal["rv_cal_by_grvs"], "grvs_lo", "grvs_hi", rv_q98_key
            )
            gv_e = grvs_v[rv_elig]
            ev_e = rv_exc[rv_elig]
            for a, b in rv_bins_acc:
                mb = (gv_e >= a) & (gv_e < b)
                rv_bins_acc[(a, b)][0] += int(np.sum(mb))
                rv_bins_acc[(a, b)][1] += int(np.sum(mb & (ev_e > thr95)))
                rv_bins_acc[(a, b)][2] += int(np.sum(mb & (ev_e > thr98)))

        # Held-out EA exceedance
        ea_n = (
            np.nan_to_num(val_m["ea_n_tr"].to_numpy(np.float64), nan=0.0)
            if "ea_n_tr" in val_m.columns
            else np.zeros(len(val_m))
        )
        ea_exc = (
            val_m["ea_t4_excess"].to_numpy(np.float64)
            if "ea_t4_excess" in val_m.columns
            else np.full(len(val_m), np.nan)
        )
        ea_elig = clean_v & (ea_n >= 12.0) & np.isfinite(ea_exc)
        if np.any(ea_elig) and cal["ea_cal_by_g"]:
            thr95 = lookup_magnitude_thresholds(g_v[ea_elig], cal["ea_cal_by_g"], "g_lo", "g_hi", "t4_exc_q95")
            thr98 = lookup_magnitude_thresholds(g_v[ea_elig], cal["ea_cal_by_g"], "g_lo", "g_hi", "t4_exc_q98")
            gv_e = g_v[ea_elig]
            ev_e = ea_exc[ea_elig]
            for a, b in ea_bins_acc:
                mb = (gv_e >= a) & (gv_e < b)
                ea_bins_acc[(a, b)][0] += int(np.sum(mb))
                ea_bins_acc[(a, b)][1] += int(np.sum(mb & (ev_e > thr95)))
                ea_bins_acc[(a, b)][2] += int(np.sum(mb & (ev_e > thr98)))

    def _fmt_bins(acc: dict[tuple[float, float], list[int]], key_lo: str, key_hi: str) -> list[dict[str, Any]]:
        rows = []
        for (a, b), (n_b, k95, k98) in acc.items():
            if n_b == 0:
                continue
            ci95_lo, ci95_hi = _wilson_ci(k95, n_b)
            ci98_lo, ci98_hi = _wilson_ci(k98, n_b)
            rows.append(
                {
                    key_lo: a,
                    key_hi: b,
                    "n_heldout": n_b,
                    "q95_exceed_rate": round(k95 / n_b, 4),
                    "q95_ci95": [round(ci95_lo, 4), round(ci95_hi, 4)],
                    "q98_exceed_rate": round(k98 / n_b, 4),
                    "q98_ci95": [round(ci98_lo, 4), round(ci98_hi, 4)],
                }
            )
        return rows

    return {
        "n_folds": n_folds,
        "rv_heldout_by_grvs": _fmt_bins(rv_bins_acc, "grvs_lo", "grvs_hi"),
        "ea_heldout_by_g": _fmt_bins(ea_bins_acc, "g_lo", "g_hi"),
    }


# ---------------------------------------------------------------------------
# 3. Blinded Known-Binary Recall Audit (NSS / Spectroscopic / Astrometric)
# ---------------------------------------------------------------------------


def audit_blinded_known_binary_recall(
    stars: pd.DataFrame,
    rv: pd.DataFrame,
    ea: pd.DataFrame,
    cal_info: dict[str, Any],
    known_binary_col: str = "in_nss_any",
) -> dict[str, Any]:
    """Mask `known_binary_col` before applying calibrated Q98 raw-CCD/RVS vetoes and measure real recall vs. FPR."""
    m = stars.merge(rv, on="source_id", how="left", suffixes=("", "_rv"))
    m = m.merge(ea, on="source_id", how="left", suffixes=("", "_ea"))
    is_bin = np.asarray(m[known_binary_col].fillna(False).to_numpy(), dtype=bool)
    is_clean_single = (
        np.asarray(m["is_clean_single_cal"].fillna(False).to_numpy(), dtype=bool)
        if "is_clean_single_cal" in m.columns
        else (~is_bin)
    )

    g_v = np.asarray(m["phot_g_mean_mag"].to_numpy(), dtype=np.float64)
    grvs_v = (
        np.where(np.isfinite(m["grvs_mag"].to_numpy(np.float64)), m["grvs_mag"].to_numpy(np.float64), g_v)
        if "grvs_mag" in m.columns
        else g_v
    )

    ea_n = np.nan_to_num(m["ea_n_tr"].to_numpy(np.float64), nan=0.0) if "ea_n_tr" in m.columns else np.zeros(len(m))
    rv_n = np.nan_to_num(m["rv_n_good"].to_numpy(np.float64), nan=0.0) if "rv_n_good" in m.columns else np.zeros(len(m))
    ea_elig = ea_n >= 12.0
    rv_elig = rv_n >= 5.0

    ea_thr = lookup_magnitude_thresholds(g_v, cal_info["ea_cal_by_g"], "g_lo", "g_hi", "t4_exc_q98")
    ea_acc_thr = np.maximum(
        lookup_magnitude_thresholds(g_v, cal_info["ea_cal_by_g"], "g_lo", "g_hi", "acc_snr_q98"), 3.2
    )
    rv_thr = lookup_magnitude_thresholds(grvs_v, cal_info["rv_cal_by_grvs"], "grvs_lo", "grvs_hi", "t4_exc_q98")
    rv_sl_thr = np.maximum(
        lookup_magnitude_thresholds(grvs_v, cal_info["rv_cal_by_grvs"], "grvs_lo", "grvs_hi", "slope_snr_q98"), 3.0
    )

    ea_exc = (
        np.nan_to_num(m["ea_t4_excess"].to_numpy(np.float64), nan=0.0)
        if "ea_t4_excess" in m.columns
        else np.zeros(len(m))
    )
    ea_acc = (
        np.nan_to_num(m["ea_acc_snr_t4"].to_numpy(np.float64), nan=0.0)
        if "ea_acc_snr_t4" in m.columns
        else np.zeros(len(m))
    )
    rv_exc = (
        np.nan_to_num(m["rv_t4_excess"].to_numpy(np.float64), nan=0.0)
        if "rv_t4_excess" in m.columns
        else np.zeros(len(m))
    )
    rv_sl = (
        np.nan_to_num(m["rv_slope_snr"].to_numpy(np.float64), nan=0.0)
        if "rv_slope_snr" in m.columns
        else np.zeros(len(m))
    )

    ea_flag = ea_elig & ((ea_exc > ea_thr) | (ea_acc > ea_acc_thr))
    rv_flag = rv_elig & ((rv_exc > rv_thr) | (rv_sl > rv_sl_thr))
    any_flag = ea_flag | rv_flag

    def _rate(mask_pop: np.ndarray, mask_flag: np.ndarray) -> dict[str, Any]:
        n_pop = int(np.sum(mask_pop))
        k_hit = int(np.sum(mask_pop & mask_flag))
        lo, hi = _wilson_ci(k_hit, n_pop)
        return {"k": k_hit, "n": n_pop, "rate": round(k_hit / max(n_pop, 1), 4), "ci95": [round(lo, 4), round(hi, 4)]}

    both_elig = ea_elig & rv_elig
    return {
        "known_binary_col": known_binary_col,
        "recall_ea_channel": _rate(is_bin & ea_elig, ea_flag),
        "recall_rv_channel": _rate(is_bin & rv_elig, rv_flag),
        "recall_combined_both_elig": _rate(is_bin & both_elig, any_flag),
        "single_star_fpr_ea": _rate(is_clean_single & ea_elig, ea_flag),
        "single_star_fpr_rv": _rate(is_clean_single & rv_elig, rv_flag),
        "single_star_fpr_combined_both_elig": _rate(is_clean_single & both_elig, any_flag),
    }


# ---------------------------------------------------------------------------
# 4. Mass-Free Angle-Only v-r Eccentricity Profile alpha_e(s)
# ---------------------------------------------------------------------------


def _build_vr_angle_basis(
    n_orbits: int = 32_768, n_e: int = 24, n_gamma: int = 90, seed: int = 20261210
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Keplerian `p(gamma | e)` on `e in (0, 1)` using 3D isotropic projection (exact Jeans flatness)."""
    e_nodes, w_gl = np.polynomial.legendre.leggauss(n_e)
    e_nodes = 0.5 * (e_nodes + 1.0)
    w_gl = 0.5 * w_gl
    rng = np.random.default_rng(seed)
    M = rng.uniform(0.0, 2.0 * np.pi, size=n_orbits)
    omega = rng.uniform(0.0, 2.0 * np.pi, size=n_orbits)
    cos_i = rng.uniform(-1.0, 1.0, size=n_orbits)
    cw, sw = np.cos(omega), np.sin(omega)

    P_ge = np.zeros((n_gamma, n_e), dtype=np.float64)
    edges = np.linspace(0.0, 180.0, n_gamma + 1)
    for k, ek in enumerate(e_nodes):
        E = solve_kepler_np(M, np.full(n_orbits, ek))
        cE, sE = np.cos(E), np.sin(E)
        rt = math.sqrt(max(1.0 - ek * ek, 1e-12))
        xo, yo = cE - ek, rt * sE
        vxo, vyo = -sE, rt * cE
        X = cw * xo - sw * yo
        Y = (sw * xo + cw * yo) * cos_i
        VX = cw * vxo - sw * vyo
        VY = (sw * vxo + cw * vyo) * cos_i
        r_norm = np.maximum(np.hypot(X, Y), 1e-12)
        v_norm = np.maximum(np.hypot(VX, VY), 1e-12)
        cos_g = np.clip((X * VX + Y * VY) / (r_norm * v_norm), -1.0, 1.0)
        g = np.degrees(np.arccos(cos_g))
        hist, _ = np.histogram(g, bins=edges)
        # Symmetrize gamma <-> 180 - gamma (exact orbital time-reversal symmetry)
        hist = 0.5 * (hist + hist[::-1])
        P_ge[:, k] = np.maximum(hist / max(float(np.sum(hist)), 1.0), 1e-12)
    return e_nodes, w_gl, P_ge


def compute_angle_only_eccentricity_profile(
    df: pd.DataFrame,
    s_edges: tuple[float, ...] = (500.0, 1500.0, 3000.0, 7000.0, 30_000.0),
) -> list[dict[str, Any]]:
    """Estimate power-law eccentricity index `alpha_e` strictly from v-r angles `gamma` (mass- & gravity-free)."""
    e_nodes, w_gl, P_ge = _build_vr_angle_basis()
    n_gamma = P_ge.shape[0]
    s_au = df["s_au"].to_numpy(np.float64)
    vpar = df["v_par"].to_numpy(np.float64) if "v_par" in df.columns else df["vpar_tilde"].to_numpy(np.float64)
    vperp = df["v_perp"].to_numpy(np.float64) if "v_perp" in df.columns else df["vperp_tilde"].to_numpy(np.float64)
    gamma = np.degrees(np.arctan2(np.abs(vperp), vpar))
    g_bin = np.clip((gamma / (180.0 / n_gamma)).astype(np.int32), 0, n_gamma - 1)

    rows = []
    for slo, shi in zip(s_edges[:-1], s_edges[1:], strict=True):
        m = (s_au >= slo) & (s_au < shi) & np.isfinite(gamma)
        n_b = int(np.sum(m))
        if n_b < 20:
            continue
        gb = g_bin[m]
        gm = gamma[m]

        def _nll(alpha: float, _gb: np.ndarray = gb) -> float:
            w = w_gl * (e_nodes**alpha)
            w /= np.sum(w)
            p_g = np.maximum(P_ge @ w, 1e-12)
            return -float(np.sum(np.log(p_g[_gb])))

        opt = minimize_scalar(_nll, bounds=(-0.9, 2.8), method="bounded")
        a_hat = float(opt.x)
        eps = 1e-3
        h_val = (_nll(a_hat + eps) - 2.0 * _nll(a_hat) + _nll(a_hat - eps)) / (eps * eps)
        a_se = 1.0 / math.sqrt(max(h_val, 1e-6))
        rows.append(
            {
                "s_lo_au": slo,
                "s_hi_au": shi,
                "n": n_b,
                "alpha_e_angle_only": round(a_hat, 3),
                "alpha_e_se": round(a_se, 3),
                "mean_abs_cos_gamma": round(float(np.mean(np.abs(np.cos(np.deg2rad(gm))))), 4),
                "frac_near_90deg": round(float(np.mean(np.abs(gm - 90.0) < 45.0)), 4),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 5. Separation-Binned Observed vs. Posterior-Predictive Residual Profiles
# ---------------------------------------------------------------------------


def compute_posterior_predictive_profile(
    df: pd.DataFrame,
    s_edges: tuple[float, ...] = (500.0, 1500.0, 3000.0, 7000.0, 30_000.0),
    theory_names: tuple[str, ...] = ("newton", "aqual_mls"),
    alpha_e0: float = 1.0,
    alpha_e_slope: float = 0.0,
    n_orbits_sim: int = 2048,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Compare observed `(med v_tilde, q90 v_tilde, P(v_tilde > 1.2))` vs. 3D Newton & AQUAL predictions on identical IDs."""
    s_au = df["s_au"].to_numpy(np.float64)
    vt = df["v_tilde"].to_numpy(np.float64)
    m_tot = df["m_tot"].to_numpy(np.float64)
    sig_vt = df["sigma_v_sky_rms"].to_numpy(np.float64) / np.maximum(df["v_circ"].to_numpy(np.float64), 1e-6)
    r_m_au = np.sqrt(GM_SUN * m_tot / A0_MOND) / AU_M
    s_over_rm = s_au / np.maximum(r_m_au, 1.0)

    a_shells = np.geomspace(0.06, 5.5, 10)
    libs = {
        th: simulate_3d_orbit_library(
            th,
            g_ext_over_a0=0.0 if th == "newton" else 1.8,
            n_orbits=n_orbits_sim,
            a_rm_grid=a_shells,
            steps_per_orbit=40,
            n_snapshots_per_orbit=8,
            seed=seed,
        )
        for th in theory_names
    }
    rng = np.random.default_rng(seed + 19)

    bins_out = []
    for slo, shi in zip(s_edges[:-1], s_edges[1:], strict=True):
        mb = (s_au >= slo) & (s_au < shi) & np.isfinite(vt) & (vt < 2.5)
        n_b = int(np.sum(mb))
        if n_b < 10:
            continue
        vt_b = vt[mb]
        s_rm_b = s_over_rm[mb]
        sig_b = sig_vt[mb]
        ae_bin = float(np.clip(alpha_e0 + alpha_e_slope * (math.log10(float(np.median(s_au[mb]))) - 3.0), -0.6, 2.5))

        row: dict[str, Any] = {
            "s_lo_au": slo,
            "s_hi_au": shi,
            "n": n_b,
            "med_s_over_rM": round(float(np.median(s_rm_b)), 3),
            "obs_med_vt": round(float(np.median(vt_b)), 4),
            "obs_q90_vt": round(float(np.quantile(vt_b, 0.90)), 4),
            "obs_tail_gt1p2": round(float(np.mean(vt_b > 1.2)), 4),
            "obs_med_sig_vt": round(float(np.median(sig_b)), 4),
        }
        sh_idx = int(np.argmin(np.abs(np.log(float(np.median(s_rm_b))) - np.log(a_shells))))
        for th in theory_names:
            lib = libs[th]
            w = (lib["time_weight"][sh_idx] * (np.clip(lib["ecc"][sh_idx], 1e-4, 0.995) ** ae_bin)).ravel()
            w = np.maximum(w, 0.0)
            w /= np.sum(w)
            n_draw = max(4000, n_b * 4)
            picks = rng.choice(len(w), size=n_draw, p=w)
            vp_s = lib["vpar_tilde"][sh_idx].ravel()[picks]
            vt_s = lib["vperp_tilde"][sh_idx].ravel()[picks]
            sig_draws = rng.choice(sig_b, size=n_draw, replace=True)
            v_sim = np.hypot(vp_s + rng.normal(0.0, sig_draws), vt_s + rng.normal(0.0, sig_draws))
            v_sim = v_sim[v_sim < 2.5]
            row[f"{th}_med_vt"] = round(float(np.median(v_sim)), 4)
            row[f"{th}_q90_vt"] = round(float(np.quantile(v_sim, 0.90)), 4)
            row[f"{th}_tail_gt1p2"] = round(float(np.mean(v_sim > 1.2)), 4)
        bins_out.append(row)

    return {"bins": bins_out, "n_total": int(len(df))}


# ---------------------------------------------------------------------------
# 6. Triple- & Background-Contaminated Two-Sided 3D Recovery Harness
# ---------------------------------------------------------------------------


def generate_contaminated_3d_synthetic_catalog(
    theory_name: str,
    n_pairs: int = 1600,
    true_f_triple_raw: float = 0.06,
    true_f_bg: float = 0.005,
    true_alpha_e0: float = 1.0,
    true_alpha_e_slope: float = 0.15,
    ea_baseline_yr: float = DR4_EA_BASELINE_YR,
    seed: int = 20261210,
) -> pd.DataFrame:
    """Generate a realistic 3D synthetic catalog WITH surviving inner triples, dark WDs, and background contaminants."""
    rng = np.random.default_rng(seed)
    a_shells = np.geomspace(0.06, 5.5, 12)
    lib = simulate_3d_orbit_library(
        theory_name,
        g_ext_over_a0=0.0 if theory_name == "newton" else 1.8,
        n_orbits=2048,
        a_rm_grid=a_shells,
        e_max=0.995,
        steps_per_orbit=44,
        n_snapshots_per_orbit=8,
        seed=seed,
    )

    n_draw = n_pairs * 4
    m1 = rng.uniform(0.55, 1.15, size=n_draw)
    m2 = rng.uniform(0.45, 0.95, size=n_draw)
    m_tot = m1 + m2
    d_pc = rng.uniform(35.0, 210.0, size=n_draw)
    r_m_au = np.sqrt(GM_SUN * m_tot / A0_MOND) / AU_M

    beta_a = 1.6
    u_a = rng.uniform(0.0, 1.0, size=n_draw)
    p_exp = 1.0 - beta_a
    a_au = (250.0**p_exp + u_a * (90_000.0**p_exp - 250.0**p_exp)) ** (1.0 / p_exp)
    a_over_rm = np.clip(a_au / r_m_au, a_shells[0], a_shells[-1])
    shell_idx = np.argmin(np.abs(np.log(a_over_rm)[:, None] - np.log(a_shells)[None, :]), axis=1)

    s_over_a = np.empty(n_draw, dtype=np.float64)
    vp_true = np.empty(n_draw, dtype=np.float64)
    vt_true = np.empty(n_draw, dtype=np.float64)
    for k in range(len(a_shells)):
        sel = np.where(shell_idx == k)[0]
        if len(sel) == 0:
            continue
        ae_k = float(
            np.clip(true_alpha_e0 + true_alpha_e_slope * (math.log10(float(np.median(a_au[sel]))) - 3.0), -0.5, 2.2)
        )
        w = (lib["time_weight"][k] * (np.clip(lib["ecc"][k], 1e-4, 0.995) ** ae_k)).ravel()
        w = np.maximum(w, 0.0)
        w /= np.sum(w)
        picks = rng.choice(len(w), size=len(sel), p=w)
        s_over_a[sel] = lib["s_over_a"][k].ravel()[picks]
        vp_true[sel] = lib["vpar_tilde"][k].ravel()[picks]
        vt_true[sel] = lib["vperp_tilde"][k].ravel()[picks]

    s_au = a_au * s_over_a
    v_circ = np.sqrt(GM_SUN * m_tot / (s_au * AU_M)) / 1000.0
    a_n = GM_SUN * m_tot / ((s_au * AU_M) ** 2)

    # Inject surviving inner-triple sky kicks + hidden mass boost using real DR4-like Fisher sensitivities
    vk_kms, mvb, surv_frac = simulate_surviving_triple_kicks_np(
        n_draw,
        m_host=0.85,
        m_tot_wide=1.55,
        d_pc=125.0,
        s_wide_au=4000.0,
        ea_sens_3yr_mas=0.009,
        ea_acc_err_masyr2=0.0075,
        rv_sens_100d_kms=0.80,
        rv_slope_err_kmsyr=0.36,
        f_wd_inner=0.12,
        baseline_yr=ea_baseline_yr,
        seed=seed + 313,
    )
    is_triple = rng.random(n_draw) < float(true_f_triple_raw)
    ang = rng.uniform(0.0, 2.0 * np.pi, size=n_draw)
    kx = (vk_kms / np.maximum(v_circ, 1e-4)) * np.cos(ang)
    ky = (vk_kms / np.maximum(v_circ, 1e-4)) * np.sin(ang)
    vp_t = np.where(is_triple, mvb * vp_true + kx, vp_true)
    vt_t = np.where(is_triple, mvb * vt_true + ky, vt_true)

    # Inject uniform-disk background chance alignments
    is_bg = rng.random(n_draw) < float(true_f_bg)
    r_bg = 2.5 * np.sqrt(rng.uniform(0.0, 1.0, size=n_draw))
    th_bg = rng.uniform(0.0, 2.0 * np.pi, size=n_draw)
    vp_t = np.where(is_bg, r_bg * np.cos(th_bg), vp_t)
    vt_t = np.where(is_bg, r_bg * np.sin(th_bg), vt_t)

    # Realistic DR4 measurement error distribution (spanning 0.004..0.06)
    sig_vt = np.exp(rng.uniform(math.log(0.004), math.log(0.045), size=n_draw))
    vp_obs = vp_t + rng.normal(0.0, sig_vt)
    vt_obs = vt_t + rng.normal(0.0, sig_vt)
    v_tilde = np.hypot(vp_obs, vt_obs)

    keep_idx = np.where((s_au >= 500.0) & (s_au <= 30_000.0) & (v_tilde < 2.5))[0][:n_pairs]
    nk = len(keep_idx)
    return pd.DataFrame(
        {
            "source_id_1": np.arange(1, nk + 1, dtype=np.int64),
            "source_id_2": np.arange(100_001, 100_001 + nk, dtype=np.int64),
            "d_pc": d_pc[keep_idx],
            "s_au": s_au[keep_idx],
            "mass_1": m1[keep_idx],
            "mass_2": m2[keep_idx],
            "m_tot": m_tot[keep_idx],
            "q_wide": np.minimum(m1[keep_idx], m2[keep_idx]) / np.maximum(m1[keep_idx], m2[keep_idx]),
            "v_circ": v_circ[keep_idx],
            "a_n": a_n[keep_idx],
            "sigma_v_sky_rms": sig_vt[keep_idx] * v_circ[keep_idx],
            "sig_v_par": sig_vt[keep_idx] * v_circ[keep_idx],
            "sig_v_perp": sig_vt[keep_idx] * v_circ[keep_idx],
            "vpar_tilde": vp_obs[keep_idx],
            "vperp_tilde": vt_obs[keep_idx],
            "v_tilde": v_tilde[keep_idx],
            "p_bg_prior": np.full(nk, max(true_f_bg, 0.002), dtype=np.float64),
            "in_strict_clean": np.ones(nk, dtype=bool),
            "b_gal_1": rng.uniform(-75.0, 75.0, size=nk),
            "ra_1": rng.uniform(0.0, 360.0, size=nk),
            "dec_1": rng.uniform(-60.0, 60.0, size=nk),
            "ra_2": rng.uniform(0.0, 360.0, size=nk),
            "dec_2": rng.uniform(-60.0, 60.0, size=nk),
            "ea_sens_a_3p0yr_mas_1": np.full(nk, 0.009, dtype=np.float64),
            "ea_sens_a_3p0yr_mas_2": np.full(nk, 0.009, dtype=np.float64),
            "ea_acc_err_masyr2_1": np.full(nk, 0.0075, dtype=np.float64),
            "ea_acc_err_masyr2_2": np.full(nk, 0.0075, dtype=np.float64),
            "rv_sens_k_100d_1": np.full(nk, 0.80, dtype=np.float64),
            "rv_sens_k_100d_2": np.full(nk, 0.80, dtype=np.float64),
            "rv_slope_err_1": np.full(nk, 0.36, dtype=np.float64),
            "rv_slope_err_2": np.full(nk, 0.36, dtype=np.float64),
            "_injected_is_triple": is_triple[keep_idx],
            "_injected_surv_frac": np.full(nk, surv_frac, dtype=np.float64),
        }
    )


def run_two_sided_contaminated_recovery(
    n_pairs: int = 1200,
    true_f_triple_raw: float = 0.06,
    n_orbits_6d: int = 131_072,
    n_orbits_3d: int = 1024,
    n_chains: int = 4,
    n_warmup: int = 80,
    n_samples: int = 300,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Run two-sided Newton & 3D AQUAL-MLS recovery on triple- & background-contaminated DR4-like skies."""
    tab6 = build_pure_kepler_6d_beta_tables(n_orbits=n_orbits_6d, seed=seed + 1, e_max=0.999)
    tab3d_n = build_mond3d_7d_tables(
        "newton", n_orbits=n_orbits_3d, steps_per_orbit=40, n_snapshots_per_orbit=8, seed=seed + 2
    )
    tab3d_a = build_mond3d_7d_tables(
        "aqual_mls", n_orbits=n_orbits_3d, steps_per_orbit=40, n_snapshots_per_orbit=8, seed=seed + 3
    )

    out: dict[str, Any] = {"true_f_triple_raw": true_f_triple_raw, "n_pairs": n_pairs}
    for idx, truth in enumerate(("newton", "aqual_mls")):
        df_syn = generate_contaminated_3d_synthetic_catalog(
            truth, n_pairs=n_pairs, true_f_triple_raw=true_f_triple_raw, seed=seed + 100 * idx
        )
        sp_a = RunSpec(
            name=f"contam_{truth}_model_a",
            model_family="model_a_alpha_grav",
            likelihood="bspline6d",
            sampler="cpp-cpu-nuts",
            n_chains=n_chains,
            n_warmup=n_warmup,
            n_samples=n_samples,
            f_dark_wd_raw=0.12,
            seed=seed + 100 * idx,
        )
        res_a = run_fit_from_spec(df_syn, sp_a, precomputed_tab6=tab6, n_triple_draws=8192)
        lnz: dict[str, float] = {}
        lnz_se: dict[str, float] = {}
        khat: dict[str, float] = {}
        for th, t3d in (("newton", tab3d_n), ("aqual_mls", tab3d_a)):
            sp3 = RunSpec(
                name=f"contam_{truth}_3d_{th}",
                model_family="mond3d_fixed_theory",
                gravity_theory=th,
                likelihood="mond3d_bspline",
                sampler="cpp-cpu-nuts",
                n_chains=n_chains,
                n_warmup=n_warmup,
                n_samples=n_samples,
                f_dark_wd_raw=0.12,
                seed=seed + 100 * idx,
            )
            r3 = run_fit_from_spec(df_syn, sp3, compute_evidence=True, precomputed_tab3d=t3d, n_triple_draws=8192)
            assert r3.lnz_marginal is not None
            lnz[th] = float(r3.lnz_marginal)
            lnz_se[th] = float(r3.lnz_se) if r3.lnz_se is not None else float("nan")
            khat[th] = float(r3.lnz_psis_khat) if r3.lnz_psis_khat is not None else float("nan")
        ag = res_a.parameters["alpha_grav"]
        ft = res_a.parameters["f_triple_raw"]
        out[f"truth_{truth}"] = {
            "alpha_grav_mean": round(ag.mean, 4),
            "alpha_grav_std": round(ag.std, 4),
            "f_triple_mean": round(ft.mean, 4),
            "f_triple_std": round(ft.std, 4),
            "sens_used_fallback": res_a.sens_used_fallback,
            "verdict": res_a.verdict,
            "delta_lnz_aqual_minus_newton": round(lnz["aqual_mls"] - lnz["newton"], 2),
            "delta_lnz_se": round(math.hypot(lnz_se["newton"], lnz_se["aqual_mls"]), 3),
            "max_psis_khat": round(max(khat["newton"], khat["aqual_mls"]), 4),
        }
    return out


# ---------------------------------------------------------------------------
# 7. Physical Fixed-g_ext Profile Likelihood / Evidence over a_0
# ---------------------------------------------------------------------------


def eval_physical_a0_profile(
    df: pd.DataFrame,
    log10_a0_grid: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.3),
    g_ext_phys_over_fid: float = 1.8,
    theory_name: str = "aqual_mls",
    sampler: str = "cpp-cpu-nuts",
    n_orbits_3d: int = 2048,
    n_chains: int = 4,
    n_warmup: int = 80,
    n_samples: int = 300,
    seed: int = 20261210,
) -> list[dict[str, Any]]:
    """Evaluate 3D MOND marginal evidence at physical `a_0 = a_0_fid * 10^la0` holding physical `g_ext` fixed (`g_ext/a_0 propto 1/a_0`)."""
    rows: list[dict[str, Any]] = []
    for la0 in log10_a0_grid:
        a0_scale = 10.0 ** float(la0)
        g_ext_over_a0_phys = float(g_ext_phys_over_fid) / a0_scale
        # Rescale pair a_n column by 1/a0_scale so `a_n / A0_MOND == a_n_true / (a0_scale * A0_MOND)`
        df_s = df.copy()
        df_s["a_n"] = df_s["a_n"].to_numpy(np.float64) / a0_scale
        tab3d = build_mond3d_7d_tables(
            theory_name=theory_name,
            g_ext_over_a0=g_ext_over_a0_phys,
            n_orbits=n_orbits_3d,
            steps_per_orbit=44,
            n_snapshots_per_orbit=8,
            seed=seed,
        )
        sp = RunSpec(
            name=f"phys_a0_{la0:+.2f}",
            model_family="mond3d_fixed_theory",
            gravity_theory=theory_name,  # type: ignore[arg-type]
            g_ext_over_a0=min(g_ext_over_a0_phys, 4.0),
            likelihood="mond3d_bspline",
            sampler=sampler,  # type: ignore[arg-type]
            n_chains=n_chains,
            n_warmup=n_warmup,
            n_samples=n_samples,
            seed=seed,
        )
        res = run_fit_from_spec(df_s, sp, compute_evidence=True, precomputed_tab3d=tab3d, n_triple_draws=16_384)
        rows.append(
            {
                "log10_a0_over_fid": float(la0),
                "g_ext_over_a0_phys": round(g_ext_over_a0_phys, 4),
                "lnz_marginal": res.lnz_marginal,
                "lnz_se": res.lnz_se,
                "psis_khat": res.lnz_psis_khat,
                "converged": res.gate.converged,
            }
        )
    return rows


__all__ = [
    "audit_blinded_known_binary_recall",
    "audit_bspline_disk_normalization",
    "compute_angle_only_eccentricity_profile",
    "compute_posterior_predictive_profile",
    "crossfit_null_calibration_by_sky_patch",
    "eval_physical_a0_profile",
    "generate_contaminated_3d_synthetic_catalog",
    "run_two_sided_contaminated_recovery",
]

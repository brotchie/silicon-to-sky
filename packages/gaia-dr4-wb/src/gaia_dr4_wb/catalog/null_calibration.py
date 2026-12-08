"""Stage 3 empirical DR4 single-star MS ridge calibration, cut ladder, and declarative RunSpec slicing."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from ..contracts import RunSpec


def compute_empirical_ms_ridge(bp_rp: np.ndarray, m_g: np.ndarray, n_bins: int = 30) -> PchipInterpolator:
    """Fit empirical Gaia DR4 single-star main-sequence ridge `M_G(BP-RP)` via binned medians."""
    c = np.asarray(bp_rp, dtype=np.float64)
    mg = np.asarray(m_g, dtype=np.float64)
    ok = np.isfinite(c) & np.isfinite(mg) & (c >= 0.3) & (c <= 3.6) & (mg >= 2.0) & (mg <= 14.0)
    edges = np.linspace(0.35, 3.45, n_bins + 1)
    xs, ys = [], []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        m = ok & (c >= a) & (c < b)
        if np.sum(m) >= 10:
            xs.append(float(np.median(c[m])))
            ys.append(float(np.median(mg[m])))
    return PchipInterpolator(np.array(xs), np.array(ys), extrapolate=True)


def apply_strict_clean_cuts(df: pd.DataFrame, vt_max: float = 2.5) -> pd.DataFrame:
    """Apply the v1.1 strict-clean wide-binary quality cuts."""
    if "in_strict_clean" in df.columns:
        m = df["in_strict_clean"].astype(bool) & (df["v_tilde"] < vt_max)
        return df.loc[m].reset_index(drop=True)
    m = (df["v_tilde"] < vt_max) & (df["s_au"] >= 500.0) & (df["s_au"] <= 30_000.0)
    return df.loc[m].reset_index(drop=True)


def slice_catalog_for_spec(df: pd.DataFrame, spec: RunSpec) -> pd.DataFrame:
    """Apply `RunSpec` hemisphere, Galactic-Center orientation, jackknife patch, and `vt_max` cuts."""
    sub = apply_strict_clean_cuts(df, vt_max=spec.vt_max)
    if spec.sky_hemisphere == "north" and "b_gal_1" in sub.columns:
        sub = sub.loc[sub["b_gal_1"] > 0.0]
    elif spec.sky_hemisphere == "south" and "b_gal_1" in sub.columns:
        sub = sub.loc[sub["b_gal_1"] < 0.0]
    if spec.gc_orientation != "all" and {"ra_1", "dec_1", "ra_2", "dec_2"}.issubset(sub.columns):
        from ..likelihood.grid_bspline_3d import compute_pair_gc_alignment_np

        cgc = compute_pair_gc_alignment_np(
            sub["ra_1"].to_numpy(np.float64),
            sub["dec_1"].to_numpy(np.float64),
            sub["ra_2"].to_numpy(np.float64),
            sub["dec_2"].to_numpy(np.float64),
        )
        if spec.gc_orientation == "parallel":
            sub = sub.loc[cgc > 0.70710678]
        elif spec.gc_orientation == "perpendicular":
            sub = sub.loc[cgc <= 0.70710678]
    if spec.drop_sky_patch is not None and "sky_patch" in sub.columns:
        sub = sub.loc[sub["sky_patch"] != spec.drop_sky_patch]
    return sub.reset_index(drop=True)


def calibrate_null_controls(
    ctrl: pd.DataFrame,
    rv: pd.DataFrame,
    ea: pd.DataFrame,
    grvs_edges: tuple[float, ...] = (0.0, 10.0, 11.5, 12.5, 13.5, 20.0),
    g_edges: tuple[float, ...] = (0.0, 11.5, 13.0, 14.0, 20.0),
    min_bin_count: int = 20,
) -> dict[str, Any]:
    """Calibrate magnitude-stratified Gaia DR4 single-star RVS and AGIS CCD null thresholds.

    Measures:
      - Full-sky 5-parameter raw-CCD WLS parity vs. catalog `(parallax, pmra, pmdec)` and
        raw-RVS median parity vs. catalog `radial_velocity`, plus rejected 64-bit `bit 62` epochs.
      - Faint-end RVS formal error underestimation (`err_inflate`) and empirical `Q90/Q95/Q98`
        Student-t excess & slope SNR thresholds across `G_RVS` bins (both `{0, 512}` and strict `bit 0`).
      - Bright-star CCD gate-noise audit (`rchi2_form_med` vs. scatter-protected `rchi2_eff_med`)
        and empirical `Q90/Q95/Q98` AL wobble & 7-parameter acceleration SNR thresholds across `G` bins.
    """
    m = ctrl.merge(rv, on="source_id", how="left", suffixes=("", "_rv"))
    m = m.merge(ea, on="source_id", how="left", suffixes=("", "_ea"))

    def _col(df: pd.DataFrame, name: str, default: float = float("nan")) -> np.ndarray:
        if name not in df.columns:
            return np.full(len(df), default, dtype=np.float64)
        return np.asarray(df[name].to_numpy(), dtype=np.float64)

    def _med(arr: np.ndarray) -> float:
        fin = arr[np.isfinite(arr)]
        return float(np.median(fin)) if len(fin) > 0 else float("nan")

    def _q(arr: np.ndarray, q: float) -> float:
        fin = arr[np.isfinite(arr)]
        return float(np.quantile(fin, q)) if len(fin) > 0 else float("nan")

    clean_flag = np.asarray(m["is_clean_single_cal"].to_numpy(), dtype=bool)
    rv_n = np.nan_to_num(_col(m, "rv_n_good", 0.0), nan=0.0)
    rv_n_b0 = np.nan_to_num(_col(m, "rv_n_good_b0", 0.0), nan=0.0) if "rv_n_good_b0" in m.columns else rv_n
    ea_n = np.nan_to_num(_col(m, "ea_n_tr", 0.0), nan=0.0)

    cal_rv = m.loc[clean_flag & (rv_n >= 5)].copy()
    cal_rv_b0 = m.loc[clean_flag & (rv_n_b0 >= 5)].copy()
    cal_ea = m.loc[clean_flag & (ea_n >= 12)].copy()

    def _grvs(df: pd.DataFrame) -> np.ndarray:
        g = _col(df, "phot_g_mean_mag")
        if "grvs_mag" not in df.columns:
            return g
        gr = _col(df, "grvs_mag")
        return np.where(np.isfinite(gr), gr, g)

    rv_cal_table: list[dict[str, float | int]] = []
    grvs_rv = _grvs(cal_rv)
    grvs_b0 = _grvs(cal_rv_b0)
    for g0, g1 in zip(grvs_edges[:-1], grvs_edges[1:], strict=True):
        m_sub = (grvs_rv >= g0) & (grvs_rv <= g1)
        m_b0 = (grvs_b0 >= g0) & (grvs_b0 <= g1)
        sub = cal_rv.loc[m_sub] if int(np.sum(m_sub)) >= min_bin_count else cal_rv
        sub_b0 = cal_rv_b0.loc[m_b0] if int(np.sum(m_b0)) >= min_bin_count else cal_rv_b0
        if len(sub) == 0:
            continue
        t4_rv = _col(sub, "rv_t4_excess")
        t4_b0 = _col(sub_b0, "rv_t4_excess_b0") if "rv_t4_excess_b0" in sub_b0.columns else _col(sub_b0, "rv_t4_excess")
        sl_rv = _col(sub, "rv_slope_snr")
        rchi2_rv = _med(_col(sub, "rv_t4_rchi2"))
        rv_cal_table.append(
            {
                "grvs_lo": float(g0),
                "grvs_hi": float(g1),
                "n": int(len(sub)),
                "t4_exc_med": _med(t4_rv),
                "t4_exc_q90": _q(t4_rv, 0.90),
                "t4_exc_q95": _q(t4_rv, 0.95),
                "t4_exc_q98": _q(t4_rv, 0.98),
                "t4_exc_b0_q98": _q(t4_b0, 0.98),
                "slope_snr_q95": _q(sl_rv, 0.95),
                "slope_snr_q98": _q(sl_rv, 0.98),
                "err_inflate": float(math.sqrt(max(rchi2_rv / 0.78, 1.0))) if math.isfinite(rchi2_rv) else float("nan"),
                "med_k100_kms": _med(_col(sub, "rv_sens_k_100d")),
            }
        )

    ea_cal_table: list[dict[str, float | int]] = []
    g_ea = _col(cal_ea, "phot_g_mean_mag")
    for g0, g1 in zip(g_edges[:-1], g_edges[1:], strict=True):
        m_sub = (g_ea >= g0) & (g_ea <= g1)
        sub = cal_ea.loc[m_sub] if int(np.sum(m_sub)) >= min_bin_count else cal_ea
        if len(sub) == 0:
            continue
        rchi2_eff_med = _med(_col(sub, "ea_rchi2_eff"))
        t4_ea = _col(sub, "ea_t4_excess")
        acc_ea = _col(sub, "ea_acc_snr_t4")
        ea_cal_table.append(
            {
                "g_lo": float(g0),
                "g_hi": float(g1),
                "n": int(len(sub)),
                "rchi2_form_med": _med(_col(sub, "ea_rchi2_form")),
                "rchi2_eff_med": rchi2_eff_med,
                "t4_exc_med": _med(t4_ea),
                "t4_exc_q90": _q(t4_ea, 0.90),
                "t4_exc_q95": _q(t4_ea, 0.95),
                "t4_exc_q98": _q(t4_ea, 0.98),
                "acc_snr_med": _med(acc_ea),
                "acc_snr_q95": _q(acc_ea, 0.95),
                "acc_snr_q98": _q(acc_ea, 0.98),
                "wrms_eff_med_mas": _med(_col(sub, "ea_wrms_eff_mas")),
                "med_a3yr_mas": _med(_col(sub, "ea_sens_a_3p0yr_mas")),
                "err_inflate": float(math.sqrt(max(rchi2_eff_med, 1.0)))
                if math.isfinite(rchi2_eff_med)
                else float("nan"),
            }
        )

    def _med_mad(diff: np.ndarray) -> tuple[float, float]:
        arr = diff[np.isfinite(diff)]
        if len(arr) == 0:
            return float("nan"), float("nan")
        med = float(np.median(arr))
        mad = float(1.4826 * np.median(np.abs(arr - med)))
        return med, mad

    plx_med, plx_mad = _med_mad(_col(cal_ea, "ea_plx_fit") - _col(cal_ea, "parallax"))
    pmra_med, pmra_mad = _med_mad(_col(cal_ea, "ea_pmra_fit") - _col(cal_ea, "pmra"))
    pmdec_med, pmdec_mad = _med_mad(_col(cal_ea, "ea_pmdec_fit") - _col(cal_ea, "pmdec"))
    rv_diff = _col(cal_rv, "rv_med") - _col(cal_rv, "radial_velocity")
    rv_fin = rv_diff[np.isfinite(rv_diff)]
    rv_med = float(np.median(rv_fin)) if len(rv_fin) > 0 else float("nan")
    rv_mad = float(1.4826 * np.median(np.abs(rv_fin))) if len(rv_fin) > 0 else float("nan")
    bit62_arr = np.nan_to_num(_col(m, "rv_n_bit62_rej", 0.0), nan=0.0)

    parity = {
        "n_cal_ea": int(len(cal_ea)),
        "plx_diff_med_mas": plx_med,
        "plx_diff_mad_mas": plx_mad,
        "pmra_diff_med_masyr": pmra_med,
        "pmra_diff_mad_masyr": pmra_mad,
        "pmdec_diff_med_masyr": pmdec_med,
        "pmdec_diff_mad_masyr": pmdec_mad,
        "n_cal_rv": int(len(cal_rv)),
        "rv_diff_med_kms": rv_med,
        "rv_diff_mad_kms": rv_mad,
        "n_bit62_epochs_rejected_ctrl": int(np.sum(bit62_arr)),
    }
    return {
        "parity_fullsky": parity,
        "rv_cal_by_grvs": rv_cal_table,
        "ea_cal_by_g": ea_cal_table,
    }


def lookup_magnitude_thresholds(
    vals: np.ndarray,
    table: list[dict[str, Any]],
    lo_key: str,
    hi_key: str,
    col: str,
) -> np.ndarray:
    """Look up magnitude-stratified empirical thresholds (`Q95` / `Q98`) for an array of magnitudes."""
    arr = np.asarray(vals, dtype=np.float64)
    out = np.full(len(arr), float(table[-1][col]), dtype=np.float64)
    for row in table:
        in_b = (arr >= float(row[lo_key])) & (arr < float(row[hi_key]))
        out[in_b] = float(row[col])
    return out


def audit_close_pair_blending(
    pairs: pd.DataFrame,
    theta_edges: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 20.0, 100.0),
) -> list[dict[str, float | int]]:
    """Audit close-pair PSF scan-angle blending and multipeak/blended rates vs. angular separation `theta_arcsec`.

    Expects `theta_arcsec` plus per-component columns (`ea_pa_align_ratio_1/2`, optional
    `ea_mp_frac_1/2`, `ea_bl_frac_1/2`, `ea_scan_harm_r2_1/2`) or single-star columns
    (`ea_pa_align_ratio`, `ea_mp_frac`, `ea_bl_frac`, `ea_scan_harm_r2`).
    """
    theta = pairs["theta_arcsec"].to_numpy(dtype=np.float64)

    def _stack_pair_col(base: str) -> np.ndarray | None:
        if f"{base}_1" in pairs.columns and f"{base}_2" in pairs.columns:
            return np.concatenate(
                [pairs[f"{base}_1"].to_numpy(dtype=np.float64), pairs[f"{base}_2"].to_numpy(dtype=np.float64)]
            )
        if base in pairs.columns:
            return pairs[base].to_numpy(dtype=np.float64)
        return None

    is_pair_cols = "ea_pa_align_ratio_1" in pairs.columns and "ea_pa_align_ratio_2" in pairs.columns
    theta_all = np.concatenate([theta, theta]) if is_pair_cols else theta
    pa_ratio = _stack_pair_col("ea_pa_align_ratio")
    mp_frac = _stack_pair_col("ea_mp_frac")
    bl_frac = _stack_pair_col("ea_bl_frac")
    harm_r2 = _stack_pair_col("ea_scan_harm_r2")

    rows: list[dict[str, float | int]] = []
    for t0, t1 in zip(theta_edges[:-1], theta_edges[1:], strict=True):
        m = (theta_all >= t0) & (theta_all < t1)
        n_comp = int(np.sum(m))
        if n_comp == 0:
            continue
        row: dict[str, float | int] = {
            "theta_lo_arcsec": float(t0),
            "theta_hi_arcsec": float(t1),
            "n_components": n_comp,
        }
        if pa_ratio is not None:
            v = pa_ratio[m]
            v = v[np.isfinite(v)]
            row["pa_align_ratio_med"] = float(np.median(v)) if len(v) > 0 else float("nan")
        if mp_frac is not None:
            v = mp_frac[m]
            v = v[np.isfinite(v)]
            row["multipeak_any_frac"] = float(np.mean(v > 0.0)) if len(v) > 0 else float("nan")
            row["multipeak_mean_frac"] = float(np.mean(v)) if len(v) > 0 else float("nan")
        if bl_frac is not None:
            v = bl_frac[m]
            v = v[np.isfinite(v)]
            row["blended_any_frac"] = float(np.mean(v > 0.0)) if len(v) > 0 else float("nan")
        if harm_r2 is not None:
            v = harm_r2[m]
            v = v[np.isfinite(v)]
            row["scan_harm_r2_med"] = float(np.median(v)) if len(v) > 0 else float("nan")
        rows.append(row)
    return rows

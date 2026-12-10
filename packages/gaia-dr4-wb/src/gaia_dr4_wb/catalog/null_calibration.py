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
    """Apply the v1.1+ strict-clean wide-binary quality cuts (`500 <= s_au <= 30000`, `v_tilde < vt_max`)."""
    base = (df["v_tilde"] < vt_max) & (df["s_au"] >= 500.0) & (df["s_au"] <= 30_000.0)
    if "in_strict_clean" in df.columns:
        m = df["in_strict_clean"].astype(bool) & base
        return df.loc[m].reset_index(drop=True)
    return df.loc[base].reset_index(drop=True)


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
                "t4_exc_b0_med": _med(t4_b0),
                "t4_exc_b0_q95": _q(t4_b0, 0.95),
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


def sample_matched_single_controls(
    stars: pd.DataFrame,
    pairs: pd.DataFrame,
    n_target: int = 20_000,
    nss_ids: set[int] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Draw a 3D-stratified isolated field-star null-control sample matched in `(G, BP-RP, |ecl_lat|)`.

    Excludes all candidate wide-binary component `source_id`s, stratifies on a `10 x 5 x 3`
    `(G, BP-RP, |ecl_lat|)` grid matching the binary component distribution, attaches `in_nss_any`,
    and marks `is_clean_single_cal` (`~in_nss_any`, `RUWE < 1.05`, clean IPD/SB2/RV GOF, MS).
    """
    from ..physics import icrs_to_gal_ecl

    pair_sids = list(set(pairs["source_id_1"].astype(int).tolist()) | set(pairs["source_id_2"].astype(int).tolist()))
    ref = stars.loc[stars["source_id"].isin(pair_sids)].copy()
    pool = stars.loc[~stars["source_id"].isin(pair_sids)].copy()
    if "unreliable_astrometry" in pool.columns:
        pool = pool.loc[~np.asarray(pool["unreliable_astrometry"].to_numpy(), dtype=bool)].copy()
    if len(ref) == 0 or len(pool) == 0:
        return pd.DataFrame()

    def _ensure_coords(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        g = np.asarray(df["phot_g_mean_mag"].to_numpy(), dtype=np.float64)
        c_col = "bp_rp_0" if "bp_rp_0" in df.columns else "bp_rp"
        c = np.asarray(df[c_col].to_numpy(), dtype=np.float64)
        if "ecl_lat" in df.columns:
            eb = np.abs(np.asarray(df["ecl_lat"].to_numpy(), dtype=np.float64))
        else:
            _, _, _, ecl_lat = icrs_to_gal_ecl(
                np.asarray(df["ra"].to_numpy(), dtype=np.float64),
                np.asarray(df["dec"].to_numpy(), dtype=np.float64),
            )
            eb = np.abs(ecl_lat)
        return g, c, eb

    g_bins = np.array([5.0, 8.0, 9.5, 10.5, 11.5, 12.2, 12.8, 13.4, 14.0, 14.7, 16.5])
    c_bins = np.array([0.0, 0.75, 1.05, 1.45, 2.0, 4.5])
    b_bins = np.array([0.0, 20.0, 45.0, 90.1])

    def _cells(df: pd.DataFrame) -> np.ndarray:
        g, c, eb = _ensure_coords(df)
        ig = np.clip(np.digitize(g, g_bins) - 1, 0, len(g_bins) - 2)
        ic = np.clip(np.digitize(c, c_bins) - 1, 0, len(c_bins) - 2)
        ib = np.clip(np.digitize(eb, b_bins) - 1, 0, len(b_bins) - 2)
        return ig * 100 + ic * 10 + ib

    ref_cells = _cells(ref)
    pool_cells = _cells(pool)
    pool["_cell"] = pool_cells
    rng = np.random.default_rng(seed)
    cell_vals, cell_counts = np.unique(ref_cells, return_counts=True)
    desired = np.round((cell_counts / max(float(cell_counts.sum()), 1.0)) * min(n_target, len(pool))).astype(int)

    chosen: list[np.ndarray] = []
    grouped = pool.groupby("_cell").indices
    for cid, k in zip(cell_vals, desired, strict=True):
        if k <= 0 or cid not in grouped:
            continue
        avail = grouped[cid]
        take = min(int(k), len(avail))
        chosen.append(rng.choice(avail, size=take, replace=False))
    if not chosen:
        return pd.DataFrame()

    ctrl = pool.iloc[np.concatenate(chosen)].drop(columns=["_cell"]).reset_index(drop=True)
    nss_set = nss_ids or set()
    ctrl["in_nss_any"] = ctrl["source_id"].astype(int).isin(nss_set)

    def _flag_ok(col: str, op: str, thresh: float) -> np.ndarray:
        if col not in ctrl.columns:
            return np.ones(len(ctrl), dtype=bool)
        arr = np.asarray(ctrl[col].to_numpy(), dtype=np.float64)
        if op == "eq0":
            return np.nan_to_num(arr, nan=0.0) == 0.0
        if op == "lt":
            return np.nan_to_num(arr, nan=0.0) < thresh
        if op == "gt":
            return np.nan_to_num(arr, nan=0.0) > thresh
        return np.ones(len(ctrl), dtype=bool)

    sb2_ok = (
        ~np.asarray(ctrl["rv_assumed_sb2"].fillna(False).to_numpy(), dtype=bool)
        if "rv_assumed_sb2" in ctrl.columns
        else np.ones(len(ctrl), dtype=bool)
    )
    ctrl["is_clean_single_cal"] = (
        (~ctrl["in_nss_any"].to_numpy(dtype=bool))
        & _flag_ok("ruwe", "lt", 1.05)
        & _flag_ok("ipd_frac_multi_peak", "eq0", 0.0)
        & _flag_ok("blended", "eq0", 0.0)
        & sb2_ok
        & _flag_ok("fraction_double_lined", "eq0", 0.0)
        & _flag_ok("rv_renormalised_gof", "lt", 2.0)
        & _flag_ok("cmd_delta_mg", "gt", -0.35)
    )
    return ctrl


def apply_calibrated_cut_ladder(
    pairs: pd.DataFrame,
    cal_info: dict[str, Any] | None = None,
    min_s_au: float = 500.0,
    max_s_au: float = 30_000.0,
    theta_min_arcsec: float = 5.0,
    vt_max: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Apply the cumulative 7-stage Gaia DR4 wide-binary selection & triple-purging ladder.

    Uses empirical magnitude-stratified `Q98` (Primary) and `Q95` (Strict) thresholds from
    `cal_info` (`calibrate_null_controls`) when provided, falling back to conservative fixed
    defaults when `cal_info` is `None`. Columns absent on minimal/mock tables are treated as
    passing so both full ESA DR4 catalogs and synthetic unit tests execute cleanly.

    Returns `(primary_mask, strict_mask, stage_counts)`.
    """
    n = len(pairs)
    if n == 0:
        empty = np.zeros(0, dtype=bool)
        return empty, empty, {}

    def _arr(col: str, absent_default: float, nan_fill: float | None = None) -> np.ndarray:
        """Read numeric column: `absent_default` if column is missing, `nan_fill` (fail-closed) for NaNs in present columns."""
        if col not in pairs.columns:
            return np.full(n, absent_default, dtype=np.float64)
        vals = np.asarray(pairs[col].to_numpy(), dtype=np.float64)
        fill = absent_default if nan_fill is None else nan_fill
        return np.where(np.isfinite(vals), vals, fill)

    def _bool(col: str, default: bool = False) -> np.ndarray:
        if col not in pairs.columns:
            return np.full(n, default, dtype=bool)
        return np.asarray(pairs[col].fillna(default).to_numpy(), dtype=bool)

    s_au = _arr("s_au", 0.0, nan_fill=0.0)
    theta = _arr("theta_arcsec", 999.0, nan_fill=0.0)
    vt = _arr("v_tilde", 999.0, nan_fill=float("inf"))
    sig_vt = _arr("sigma_v_sky_rms", 0.0, nan_fill=float("inf")) / np.maximum(_arr("v_circ", 1.0, nan_fill=1.0), 1e-6)
    plx_sig = _arr("plx_diff_sigma", 0.0, nan_fill=float("inf"))
    drv_raw = _arr("drv_corr", float("nan"), nan_fill=float("nan"))
    drv_err_raw = _arr("drv_err", 0.5, nan_fill=0.5)
    drv_lim = np.maximum(3.0 * np.hypot(drv_err_raw, 0.3), 2.0)
    drv_ok = (~np.isfinite(drv_raw)) | (np.abs(drv_raw) < drv_lim)

    # Stage 1: Base 6D + anti-blending theta_min
    m1 = (
        (s_au >= min_s_au)
        & (s_au <= max_s_au)
        & (theta >= theta_min_arcsec)
        & (plx_sig <= 3.0)
        & (sig_vt < 0.10)
        & drv_ok
        & (vt < vt_max)
    )

    # Stage 2: + DR4 NSS / IPD / SB2 catalog flags
    m2 = (
        m1
        & (~_bool("in_nss_any_1", False))
        & (~_bool("in_nss_any_2", False))
        & (_arr("ipd_mp_1", 0.0) == 0.0)
        & (_arr("ipd_mp_2", 0.0) == 0.0)
        & (_arr("blended_1", 0.0) == 0.0)
        & (_arr("blended_2", 0.0) == 0.0)
        & (~_bool("rv_sb2_1", False))
        & (~_bool("rv_sb2_2", False))
        & (_arr("frac_dl_1", 0.0) == 0.0)
        & (_arr("frac_dl_2", 0.0) == 0.0)
    )

    # Stage 3: + RUWE < 1.25 (fail closed on NaN when column exists)
    ruwe1, ruwe2 = _arr("ruwe_1", 1.0, nan_fill=float("inf")), _arr("ruwe_2", 1.0, nan_fill=float("inf"))
    m3 = m2 & (ruwe1 < 1.25) & (ruwe2 < 1.25)

    # Stage 3b: + Raw-epoch eligibility (only enforced when epoch count columns are populated)
    g1, g2 = _arr("g_1", 12.0, nan_fill=float("inf")), _arr("g_2", 12.0, nan_fill=float("inf"))
    has_ea = "ea_n_tr_1" in pairs.columns and bool(np.any(np.isfinite(pairs["ea_n_tr_1"].to_numpy(dtype=np.float64))))
    has_rv = "rv_n_good_1" in pairs.columns and bool(
        np.any(np.isfinite(pairs["rv_n_good_1"].to_numpy(dtype=np.float64)))
    )
    ea_n1, ea_n2 = _arr("ea_n_tr_1", 0.0, nan_fill=0.0), _arr("ea_n_tr_2", 0.0, nan_fill=0.0)
    rv_n1, rv_n2 = _arr("rv_n_good_1", 0.0, nan_fill=0.0), _arr("rv_n_good_2", 0.0, nan_fill=0.0)
    m3b = m3 & (g1 <= 16.0) & (g2 <= 16.0)
    if has_ea:
        m3b &= (ea_n1 >= 12.0) & (ea_n2 >= 12.0)
    if has_rv:
        m3b &= (rv_n1 >= 5.0) & (rv_n2 >= 5.0)

    def _epoch_flags(lvl: str) -> tuple[np.ndarray, np.ndarray]:
        q_tag = "q98" if lvl == "mod" else "q95"
        rv_sl_floor = 3.0 if lvl == "mod" else 2.5
        ea_ac_floor = 3.2 if lvl == "mod" else 2.7
        rv_def = 0.25 if lvl == "mod" else 0.18
        ea_def = 0.15 if lvl == "mod" else 0.12

        rv_ok_all = np.ones(n, dtype=bool)
        ea_ok_all = np.ones(n, dtype=bool)
        for suf in ("1", "2"):
            g_v = _arr(f"g_{suf}", 12.0)
            grvs_raw = _arr(f"grvs_mag_{suf}", float("nan"), nan_fill=float("nan"))
            grvs_v = np.where(np.isfinite(grvs_raw), grvs_raw, g_v)
            if cal_info is not None and cal_info.get("rv_cal_by_grvs"):
                rv_thr = lookup_magnitude_thresholds(
                    grvs_v, cal_info["rv_cal_by_grvs"], "grvs_lo", "grvs_hi", f"t4_exc_{q_tag}"
                )
                sl_thr = np.maximum(
                    lookup_magnitude_thresholds(
                        grvs_v, cal_info["rv_cal_by_grvs"], "grvs_lo", "grvs_hi", f"slope_snr_{q_tag}"
                    ),
                    rv_sl_floor,
                )
            else:
                rv_thr = np.full(n, rv_def, dtype=np.float64)
                sl_thr = np.full(n, rv_sl_floor, dtype=np.float64)

            if cal_info is not None and cal_info.get("ea_cal_by_g"):
                ea_thr = lookup_magnitude_thresholds(g_v, cal_info["ea_cal_by_g"], "g_lo", "g_hi", f"t4_exc_{q_tag}")
                ac_thr = np.maximum(
                    lookup_magnitude_thresholds(g_v, cal_info["ea_cal_by_g"], "g_lo", "g_hi", f"acc_snr_{q_tag}"),
                    ea_ac_floor,
                )
            else:
                ea_thr = np.full(n, ea_def, dtype=np.float64)
                ac_thr = np.full(n, ea_ac_floor, dtype=np.float64)

            # Fail closed on NaNs in epoch-excess columns when epoch metrics are populated
            rv_nan_fill = float("inf") if has_rv else 0.0
            ea_nan_fill = float("inf") if has_ea else 0.0
            rv_flag = (
                (_arr(f"rv_t4_excess_{suf}", 0.0, nan_fill=rv_nan_fill) > rv_thr)
                | (_arr(f"rv_slope_snr_{suf}", 0.0, nan_fill=rv_nan_fill) > sl_thr)
                | (_arr(f"rv_sb2_frac_{suf}", 0.0) > 0.05)
                | (_arr(f"rv_n_bit62_rej_{suf}", 0.0) >= 2.0)
                | (_arr(f"rv_gof_{suf}", 0.0) >= (3.5 if lvl == "mod" else 2.5))
            )
            ea_flag = (
                (_arr(f"ea_t4_excess_{suf}", 0.0, nan_fill=ea_nan_fill) > ea_thr)
                | (_arr(f"ea_acc_snr_t4_{suf}", 0.0, nan_fill=ea_nan_fill) > ac_thr)
                | (_arr(f"ea_mp_frac_{suf}", 0.0) > 0.05)
                | (_arr(f"ea_bl_frac_{suf}", 0.0) > 0.05)
            )
            rv_ok_all &= ~rv_flag
            ea_ok_all &= ~ea_flag
        return rv_ok_all, ea_ok_all

    rv_mod_ok, ea_mod_ok = _epoch_flags("mod")
    rv_str_ok, ea_str_ok = _epoch_flags("strict")

    m4 = m3b & rv_mod_ok
    m5 = m4 & ea_mod_ok

    # Stage 6: + CMD photometric main-sequence cut (Delta M_G > -0.35; fail closed on NaN when column exists)
    dmg1 = _arr("cmd_delta_mg_dr4_1", 0.0, nan_fill=float("-inf"))
    dmg2 = _arr("cmd_delta_mg_dr4_2", 0.0, nan_fill=float("-inf"))
    m6_primary = m5 & (dmg1 > -0.35) & (dmg2 > -0.35)

    # Stage 7: Strict Q95 + RUWE < 1.15
    m7_strict = m3b & (ruwe1 < 1.15) & (ruwe2 < 1.15) & rv_str_ok & ea_str_ok & (dmg1 > -0.35) & (dmg2 > -0.35)

    counts = {
        "stage1_base_6d": int(np.sum(m1)),
        "stage2_nss_ipd_sb2": int(np.sum(m2)),
        "stage3_ruwe": int(np.sum(m3)),
        "stage3b_epoch_elig": int(np.sum(m3b)),
        "stage4_raw_rvs": int(np.sum(m4)),
        "stage5_raw_ccd": int(np.sum(m5)),
        "stage6_primary_cmd": int(np.sum(m6_primary)),
        "stage7_strict_q95": int(np.sum(m7_strict)),
    }
    return m6_primary, m7_strict, counts

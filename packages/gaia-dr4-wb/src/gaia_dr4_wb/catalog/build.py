"""End-to-end Stage 1 + Stage 2 + Stage 3 -> 63-column wide-binary catalog builder backed by `DR4Store`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from gaia_dr4_epochs import extract_epoch_metrics
from gaia_dr4_io import DR4Store

from ..contracts import OPTIONAL_DIAGNOSTIC_COLUMNS
from .background import compute_shifted_dec_background, estimate_empirical_bg_prior
from .export import REQUIRED_COLUMN_NAMES, export_catalog, validate_catalog_dataframe
from .null_calibration import (
    apply_calibrated_cut_ladder,
    calibrate_null_controls,
    compute_empirical_ms_ridge,
    sample_matched_single_controls,
)
from .pair_finder import find_wide_pairs_3d_dust

DEFAULT_SOURCE_WHERE = (
    "parallax > 4.0 AND parallax_over_error > 15.0 AND phot_g_mean_mag IS NOT NULL AND bp_rp IS NOT NULL"
)

_EA_COLS = (
    "ea_n_tr",
    "ea_t4_excess",
    "ea_acc_snr_t4",
    "ea_mp_frac",
    "ea_bl_frac",
    "ea_pa_align_ratio",
    "ea_scan_harm_r2",
    "ea_sens_a_3p0yr_mas",
    "ea_acc_err_masyr2",
)
_RV_COLS = (
    "rv_n_good",
    "rv_t4_excess",
    "rv_slope_snr",
    "rv_sb2_frac",
    "rv_n_bit62_rej",
    "rv_sens_k_100d",
    "rv_slope_err",
)


def assign_equal_area_sky_patch(l_gal_deg: np.ndarray, b_gal_deg: np.ndarray) -> np.ndarray:
    """Assign each pair to one of 12 equal-area Galactic sky jackknife patches (`0..11`)."""
    l_mod = np.mod(np.asarray(l_gal_deg, dtype=np.float64), 360.0)
    b_arr = np.asarray(b_gal_deg, dtype=np.float64)
    l_bin = np.clip((l_mod // 60.0).astype(np.int64), 0, 5)
    hemi = (b_arr >= 0.0).astype(np.int64)
    return (hemi * 6 + l_bin).astype(np.int64)


def compute_pair_position_angles_deg(pairs: pd.DataFrame) -> dict[int, float]:
    """Compute wide-pair position angle PA [deg East of North, mod 180] per component `source_id`."""
    ra1 = np.deg2rad(np.asarray(pairs["ra_1"].to_numpy(), dtype=np.float64))
    dec1 = np.deg2rad(np.asarray(pairs["dec_1"].to_numpy(), dtype=np.float64))
    ra2 = np.deg2rad(np.asarray(pairs["ra_2"].to_numpy(), dtype=np.float64))
    dec2 = np.deg2rad(np.asarray(pairs["dec_2"].to_numpy(), dtype=np.float64))
    dra = ra2 - ra1
    pa_deg = (
        np.degrees(
            np.arctan2(
                np.sin(dra) * np.cos(dec2),
                np.cos(dec1) * np.sin(dec2) - np.sin(dec1) * np.cos(dec2) * np.cos(dra),
            )
        )
        % 180.0
    )
    pa_map: dict[int, float] = {}
    for sid1, sid2, pa in zip(pairs["source_id_1"].to_numpy(), pairs["source_id_2"].to_numpy(), pa_deg, strict=True):
        pa_map[int(sid1)] = float(pa)
        pa_map[int(sid2)] = float(pa)
    return pa_map


def _join_star_metrics(
    pairs: pd.DataFrame,
    metrics: pd.DataFrame | None,
    cols: tuple[str, ...],
) -> pd.DataFrame:
    out = pairs
    if metrics is None or len(metrics) == 0 or "source_id" not in metrics.columns:
        for col in cols:
            out[f"{col}_1"] = np.nan
            out[f"{col}_2"] = np.nan
        return out

    keep = ["source_id", *[c for c in cols if c in metrics.columns]]
    sub = metrics[keep].drop_duplicates(subset=["source_id"])
    for slot in (1, 2):
        renamed = {c: f"{c}_{slot}" for c in cols if c in sub.columns}
        out = out.merge(
            sub.rename(columns={"source_id": f"source_id_{slot}", **renamed}),
            on=f"source_id_{slot}",
            how="left",
        )
        for col in cols:
            cname = f"{col}_{slot}"
            if cname not in out.columns:
                out[cname] = np.nan
    return out


def build_primary_catalog_from_stars(
    stars: pd.DataFrame,
    ea_metrics: pd.DataFrame | None = None,
    rv_metrics: pd.DataFrame | None = None,
    mass_model: str = "eem2022",
    dust_npz_path: str | None = None,
    max_d_pc: float = 250.0,
    min_s_au: float = 500.0,
    max_s_au: float = 30_000.0,
    theta_min_arcsec: float = 5.0,
    nss_ids: set[int] | None = None,
    cal_info: dict[str, Any] | None = None,
    use_shifted_dec_bg: bool = True,
    return_diagnostics: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]:
    """Assemble the exact 63-column Gaia DR4 wide-binary catalog from `gaia_source` + Stage 2/3 calibration.

    Wires in:
      - Native Lallement+22 3D dust & 3D perspective kinematics (`find_wide_pairs_3d_dust`).
      - Empirical DR4 single-star main-sequence ridge `M_G(BP-RP)` (`compute_empirical_ms_ridge`).
      - DR4 `Non-single_stars` (`nss_ids`), IPD/SB2 flags, and raw-CCD / raw-RVS epoch metrics.
      - Empirical shifted-Declination chance-alignment background `p_bg_prior` (when `use_shifted_dec_bg=True`
        and `len(stars) >= 50`, falling back to smooth analytic scaling on tiny mock inputs).
      - Null-calibrated 7-stage sequential selection ladder (`apply_calibrated_cut_ladder`) setting `in_strict_clean`.
    """
    pairs = find_wide_pairs_3d_dust(
        stars,
        max_s_au=max_s_au,
        min_s_au=min_s_au,
        max_d_pc=max_d_pc,
        mass_model=mass_model,
        dust_npz_path=dust_npz_path,
    )
    if len(pairs) == 0:
        empty = pd.DataFrame(columns=REQUIRED_COLUMN_NAMES)
        return (empty, {"cut_ladder": {}, "used_shifted_dec_bg": False}) if return_diagnostics else empty

    # Join star-level catalog metadata & DR4 binary/blending flags
    star_meta = stars[["source_id"]].copy()
    star_meta["ruwe"] = (
        stars["ruwe"].astype(np.float32) if "ruwe" in stars.columns else np.ones(len(stars), dtype=np.float32)
    )
    star_meta["mh"] = (
        stars["mh_gspphot"].astype(np.float64)
        if "mh_gspphot" in stars.columns
        else np.zeros(len(stars), dtype=np.float64)
    )
    star_meta["_pmra"] = stars["pmra"].astype(np.float64)
    star_meta["_pmdec"] = stars["pmdec"].astype(np.float64)
    opt_star_cols: list[tuple[str, str]] = [
        ("ipd_frac_multi_peak", "ipd_mp"),
        ("blended", "blended"),
        ("rv_assumed_sb2", "rv_sb2"),
        ("fraction_double_lined", "frac_dl"),
        ("rv_renormalised_gof", "rv_gof"),
        ("grvs_mag", "grvs_mag"),
    ]
    present_opt = [(src, dst) for src, dst in opt_star_cols if src in stars.columns]
    for src, dst in present_opt:
        star_meta[dst] = stars[src]
    star_meta = star_meta.drop_duplicates(subset=["source_id"])

    for slot in (1, 2):
        rename_map = {
            "source_id": f"source_id_{slot}",
            "ruwe": f"ruwe_{slot}",
            "mh": f"mh_{slot}",
            **{dst: f"{dst}_{slot}" for _, dst in present_opt},
        }
        cols_slot = ["source_id", "ruwe", "mh", *[dst for _, dst in present_opt]]
        if slot == 1:
            cols_slot.extend(["_pmra", "_pmdec"])
        pairs = pairs.merge(
            star_meta[cols_slot].rename(columns=rename_map),
            on=f"source_id_{slot}",
            how="left",
        )
    if "v_sys_t_kms" not in pairs.columns:
        pairs["v_sys_t_kms"] = 4.74047 * np.hypot(pairs["_pmra"], pairs["_pmdec"]) / np.maximum(pairs["plx_sys"], 1e-4)
    pairs = pairs.drop(columns=["_pmra", "_pmdec"], errors="ignore")

    if nss_ids is not None:
        nss_list = list(nss_ids)
        pairs["in_nss_any_1"] = pairs["source_id_1"].astype(int).isin(nss_list)
        pairs["in_nss_any_2"] = pairs["source_id_2"].astype(int).isin(nss_list)

    # Empirical DR4 single-star MS ridge offset (or simple linear MS fallback on tiny synthetic inputs)
    all_c = np.concatenate([pairs["bp_rp_1"].to_numpy(np.float64), pairs["bp_rp_2"].to_numpy(np.float64)])
    all_mg = np.concatenate([pairs["m_g_1"].to_numpy(np.float64), pairs["m_g_2"].to_numpy(np.float64)])
    try:
        ridge = compute_empirical_ms_ridge(all_c, all_mg, n_bins=min(30, max(5, len(all_c) // 25)))
        pairs["cmd_delta_mg_dr4_1"] = pairs["m_g_1"].to_numpy(np.float64) - ridge(pairs["bp_rp_1"].to_numpy(np.float64))
        pairs["cmd_delta_mg_dr4_2"] = pairs["m_g_2"].to_numpy(np.float64) - ridge(pairs["bp_rp_2"].to_numpy(np.float64))
    except Exception:
        pairs["cmd_delta_mg_dr4_1"] = pairs["m_g_1"].to_numpy(np.float64) - (
            2.0 + 3.4 * pairs["bp_rp_1"].to_numpy(np.float64)
        )
        pairs["cmd_delta_mg_dr4_2"] = pairs["m_g_2"].to_numpy(np.float64) - (
            2.0 + 3.4 * pairs["bp_rp_2"].to_numpy(np.float64)
        )

    # Stage 2 AGIS AL & RVS epoch metrics
    pairs = _join_star_metrics(pairs, ea_metrics, _EA_COLS)
    pairs = _join_star_metrics(pairs, rv_metrics, _RV_COLS)

    # Sky jackknife patches & empirical shifted-Dec chance-alignment prior
    pairs["sky_patch"] = assign_equal_area_sky_patch(
        pairs["l_gal_1"].to_numpy(np.float64), pairs["b_gal_1"].to_numpy(np.float64)
    )
    used_shifted_bg = False
    if use_shifted_dec_bg and len(stars) >= 50:
        bg_df, exposure = compute_shifted_dec_background(
            stars,
            pairs=pairs,
            min_s_au=min_s_au,
            max_s_au=max_s_au,
            max_d_pc=max_d_pc,
            mass_model=mass_model,
        )
        pairs["p_bg_prior"] = estimate_empirical_bg_prior(pairs, bg_df, exposure=exposure)
        used_shifted_bg = len(bg_df) > 0
    else:
        s_10k = pairs["s_au"].to_numpy(np.float64) / 10_000.0
        b_abs = np.abs(pairs["b_gal_1"].to_numpy(np.float64))
        pairs["p_bg_prior"] = np.clip(0.004 * (s_10k**2) * np.exp(-b_abs / 25.0), 1e-4, 0.50)

    # Stage 3 null-calibrated 7-stage sequential selection ladder
    m_primary, m_strict, ladder_counts = apply_calibrated_cut_ladder(
        pairs,
        cal_info=cal_info,
        min_s_au=min_s_au,
        max_s_au=max_s_au,
        theta_min_arcsec=theta_min_arcsec,
    )
    pairs["in_primary_q98"] = m_primary.astype(bool)
    pairs["in_strict_q95"] = m_strict.astype(bool)
    pairs["in_strict_clean"] = m_primary.astype(bool)

    opt_present = [c for c in OPTIONAL_DIAGNOSTIC_COLUMNS if c in pairs.columns and c not in REQUIRED_COLUMN_NAMES]
    out_df = pairs[REQUIRED_COLUMN_NAMES + opt_present].reset_index(drop=True)
    if return_diagnostics:
        diag: dict[str, Any] = {
            "cut_ladder": ladder_counts,
            "n_primary": int(np.sum(m_primary)),
            "n_strict_q95": int(np.sum(m_strict)),
            "used_shifted_dec_bg": used_shifted_bg,
            "used_null_calibration": cal_info is not None,
        }
        return out_df, diag
    return out_df


def build_primary_catalog_from_store(
    store: DR4Store,
    out_path: Path | str,
    sql_where: str = DEFAULT_SOURCE_WHERE,
    limit: int | None = None,
    mass_model: str = "eem2022",
    dust_npz_path: str | None = None,
    extract_epochs: bool = True,
    calibrate_nulls: bool = True,
    n_null_controls: int = 20_000,
    use_shifted_dec_bg: bool = True,
) -> dict[str, Any]:
    """Query `store`, run Stage 1 + NSS + Stage 2 raw-CCD/RVS + Stage 3 null calibration, and write the 63-column catalog."""
    stars_tbl = store.query_sources(sql_where=sql_where, limit=limit)
    stars_df = stars_tbl.to_pandas()
    if len(stars_df) == 0:
        raise ValueError(f"DR4Store query returned 0 stars for WHERE: {sql_where}")

    # First pass pair finding to avoid extracting epochs for unrelated field stars
    prelim = find_wide_pairs_3d_dust(stars_df, mass_model=mass_model, dust_npz_path=dust_npz_path)
    ea_df: pd.DataFrame | None = None
    rv_df: pd.DataFrame | None = None
    nss_ids: set[int] | None = None
    cal_info: dict[str, Any] | None = None

    if len(prelim) > 0:
        pair_pa_map = compute_pair_position_angles_deg(prelim)
        pair_sids = sorted(pair_pa_map.keys())

        # Optional matched isolated single-star null-control sample when field stars exist
        ctrl_df = (
            sample_matched_single_controls(stars_df, prelim, n_target=n_null_controls)
            if calibrate_nulls and len(stars_df) >= len(pair_sids) + 40
            else pd.DataFrame()
        )
        ctrl_sids = ctrl_df["source_id"].astype(int).tolist() if len(ctrl_df) > 0 else []
        all_target_sids = sorted(set(pair_sids) | set(ctrl_sids))

        # Query DR4 Non-single_stars tables when supported by store (e.g. LocalNASStore)
        fetch_nss = getattr(store, "fetch_nss_source_ids", None)
        if callable(fetch_nss):
            nss_map: dict[str, set[int]] = fetch_nss(all_target_sids)
            nss_ids = nss_map.get("nss_any", set())
            if len(ctrl_df) > 0 and nss_ids:
                ctrl_df["in_nss_any"] = ctrl_df["source_id"].astype(int).isin(list(nss_ids))
                ctrl_df["is_clean_single_cal"] = ctrl_df["is_clean_single_cal"] & (~ctrl_df["in_nss_any"])

        if extract_epochs:
            try:
                ea_tbl = extract_epoch_metrics(store, all_target_sids, kind="ea", pair_pa_map=pair_pa_map)
                if ea_tbl.num_rows > 0:
                    ea_df = ea_tbl.to_pandas()
            except FileNotFoundError:
                ea_df = None
            try:
                rv_tbl = extract_epoch_metrics(store, all_target_sids, kind="rv")
                if rv_tbl.num_rows > 0:
                    rv_df = rv_tbl.to_pandas()
            except FileNotFoundError:
                rv_df = None

        if len(ctrl_df) >= 20 and ea_df is not None and rv_df is not None:
            cal_info = calibrate_null_controls(ctrl_df, rv_df, ea_df)

    res = build_primary_catalog_from_stars(
        stars_df,
        ea_metrics=ea_df,
        rv_metrics=rv_df,
        mass_model=mass_model,
        dust_npz_path=dust_npz_path,
        nss_ids=nss_ids,
        cal_info=cal_info,
        use_shifted_dec_bg=use_shifted_dec_bg,
        return_diagnostics=True,
    )
    assert isinstance(res, tuple)
    cat_df, diag = res
    rep = validate_catalog_dataframe(cat_df)
    if not rep["valid"]:
        raise ValueError(f"Built catalog failed 63-column schema validation: {rep['issues']}")
    exp = export_catalog(cat_df, out_path)
    exp["n_strict_clean"] = int(cat_df["in_strict_clean"].sum())
    exp["n_nss_flagged"] = len(nss_ids) if nss_ids is not None else 0
    exp.update(diag)
    return exp

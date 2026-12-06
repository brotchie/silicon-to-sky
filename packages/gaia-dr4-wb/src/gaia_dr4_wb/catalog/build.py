"""End-to-end Stage 1 + Stage 2 -> 63-column v1.1 wide-binary catalog builder backed by `DR4Store`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from gaia_dr4_epochs import extract_epoch_metrics
from gaia_dr4_io import DR4Store

from .export import REQUIRED_COLUMN_NAMES, export_catalog, validate_catalog_dataframe
from .null_calibration import compute_empirical_ms_ridge
from .pair_finder import find_wide_pairs_3d_dust

DEFAULT_SOURCE_WHERE = (
    "parallax > 4.0 AND parallax_over_error > 15.0 AND phot_g_mean_mag IS NOT NULL AND bp_rp IS NOT NULL"
)

_EA_COLS = ("ea_n_tr", "ea_t4_excess", "ea_acc_snr_t4")
_RV_COLS = ("rv_n_good", "rv_t4_excess", "rv_slope_snr")


def assign_equal_area_sky_patch(l_gal_deg: np.ndarray, b_gal_deg: np.ndarray) -> np.ndarray:
    """Assign each pair to one of 12 equal-area Galactic sky jackknife patches (`0..11`)."""
    l_mod = np.mod(np.asarray(l_gal_deg, dtype=np.float64), 360.0)
    b_arr = np.asarray(b_gal_deg, dtype=np.float64)
    l_bin = np.clip((l_mod // 60.0).astype(np.int64), 0, 5)
    hemi = (b_arr >= 0.0).astype(np.int64)
    return (hemi * 6 + l_bin).astype(np.int64)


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
) -> pd.DataFrame:
    """Assemble the exact 63-column v1.1 wide-binary catalog from `gaia_source` + optional Stage 2 metrics."""
    pairs = find_wide_pairs_3d_dust(
        stars,
        max_s_au=max_s_au,
        min_s_au=min_s_au,
        max_d_pc=max_d_pc,
        mass_model=mass_model,
        dust_npz_path=dust_npz_path,
    )
    if len(pairs) == 0:
        return pd.DataFrame(columns=REQUIRED_COLUMN_NAMES)

    # Join star-level metadata (ruwe, mh_gspphot, pmra/pmdec for v_sys_t_kms)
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
    star_meta = star_meta.drop_duplicates(subset=["source_id"])

    for slot in (1, 2):
        rename_map = {
            "source_id": f"source_id_{slot}",
            "ruwe": f"ruwe_{slot}",
            "mh": f"mh_{slot}",
        }
        cols_slot = ["source_id", "ruwe", "mh"]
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

    # Empirical DR4 single-star MS ridge offset (or simple linear MS fallback on tiny synthetic inputs)
    all_c = np.concatenate([pairs["bp_rp_1"].to_numpy(np.float64), pairs["bp_rp_2"].to_numpy(np.float64)])
    all_mg = np.concatenate([pairs["m_g_1"].to_numpy(np.float64), pairs["m_g_2"].to_numpy(np.float64)])
    try:
        ridge = compute_empirical_ms_ridge(all_c, all_mg, n_bins=min(30, max(5, len(all_c) // 25)))
        pairs["cmd_delta_mg_dr4_1"] = pairs["m_g_1"].to_numpy(np.float64) - ridge(pairs["bp_rp_1"].to_numpy(np.float64))
        pairs["cmd_delta_mg_dr4_2"] = pairs["m_g_2"].to_numpy(np.float64) - ridge(pairs["bp_rp_2"].to_numpy(np.float64))
    except Exception:
        # Linear MS approximation M_G ~ 2.0 + 3.4 * (BP - RP) for tiny test tables
        pairs["cmd_delta_mg_dr4_1"] = pairs["m_g_1"].to_numpy(np.float64) - (
            2.0 + 3.4 * pairs["bp_rp_1"].to_numpy(np.float64)
        )
        pairs["cmd_delta_mg_dr4_2"] = pairs["m_g_2"].to_numpy(np.float64) - (
            2.0 + 3.4 * pairs["bp_rp_2"].to_numpy(np.float64)
        )

    # Stage 2 AGIS AL & RVS epoch metrics
    pairs = _join_star_metrics(pairs, ea_metrics, _EA_COLS)
    pairs = _join_star_metrics(pairs, rv_metrics, _RV_COLS)

    # Sky jackknife patches & chance-alignment prior
    pairs["sky_patch"] = assign_equal_area_sky_patch(
        pairs["l_gal_1"].to_numpy(np.float64), pairs["b_gal_1"].to_numpy(np.float64)
    )
    s_10k = pairs["s_au"].to_numpy(np.float64) / 10_000.0
    b_abs = np.abs(pairs["b_gal_1"].to_numpy(np.float64))
    pairs["p_bg_prior"] = np.clip(0.004 * (s_10k**2) * np.exp(-b_abs / 25.0), 1e-4, 0.50)

    # v1.1 strict-clean sample membership flag
    ruwe_ok = (pairs["ruwe_1"].fillna(1.0) < 1.25) & (pairs["ruwe_2"].fillna(1.0) < 1.25)
    ea_ok = (pairs["ea_t4_excess_1"].fillna(0.0) < 0.15) & (pairs["ea_t4_excess_2"].fillna(0.0) < 0.15)
    rv_ok = (pairs["rv_t4_excess_1"].fillna(0.0) < 0.25) & (pairs["rv_t4_excess_2"].fillna(0.0) < 0.25)
    kin_ok = (pairs["s_au"] >= min_s_au) & (pairs["s_au"] <= max_s_au) & (pairs["v_tilde"] < 2.5)
    pairs["in_strict_clean"] = (ruwe_ok & ea_ok & rv_ok & kin_ok).astype(bool)

    return pairs[REQUIRED_COLUMN_NAMES].reset_index(drop=True)


def build_primary_catalog_from_store(
    store: DR4Store,
    out_path: Path | str,
    sql_where: str = DEFAULT_SOURCE_WHERE,
    limit: int | None = None,
    mass_model: str = "eem2022",
    dust_npz_path: str | None = None,
    extract_epochs: bool = True,
) -> dict[str, Any]:
    """Query `store`, run Stage 1 + Stage 2, schema-validate, and atomically write the 63-column catalog."""
    stars_tbl = store.query_sources(sql_where=sql_where, limit=limit)
    stars_df = stars_tbl.to_pandas()
    if len(stars_df) == 0:
        raise ValueError(f"DR4Store query returned 0 stars for WHERE: {sql_where}")

    # First pass pair finding to avoid extracting epochs for non-binary field stars
    prelim = find_wide_pairs_3d_dust(stars_df, mass_model=mass_model, dust_npz_path=dust_npz_path)
    ea_df: pd.DataFrame | None = None
    rv_df: pd.DataFrame | None = None
    if extract_epochs and len(prelim) > 0:
        target_sids = sorted(
            set(prelim["source_id_1"].astype(int).tolist()) | set(prelim["source_id_2"].astype(int).tolist())
        )
        try:
            ea_tbl = extract_epoch_metrics(store, target_sids, kind="ea")
            if ea_tbl.num_rows > 0:
                ea_df = ea_tbl.to_pandas()
        except FileNotFoundError:
            ea_df = None
        try:
            rv_tbl = extract_epoch_metrics(store, target_sids, kind="rv")
            if rv_tbl.num_rows > 0:
                rv_df = rv_tbl.to_pandas()
        except FileNotFoundError:
            rv_df = None

    cat_df = build_primary_catalog_from_stars(
        stars_df,
        ea_metrics=ea_df,
        rv_metrics=rv_df,
        mass_model=mass_model,
        dust_npz_path=dust_npz_path,
    )
    rep = validate_catalog_dataframe(cat_df)
    if not rep["valid"]:
        raise ValueError(f"Built catalog failed 63-column schema validation: {rep['issues']}")
    exp = export_catalog(cat_df, out_path)
    exp["n_strict_clean"] = int(cat_df["in_strict_clean"].sum())
    return exp

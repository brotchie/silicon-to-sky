"""Batch region-pruned, checkpointed epoch metric extractor over any `DR4Store`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from gaia_dr4_io.protocol import DR4Store, EpochKind

from .astrometry_kernels import fit_al_epochs, fit_raw_ccd_epochs
from .rvs_kernels import fit_rv_epochs

# Essential column projections for real ESA Gaia DR4 Parquet tables (plus simplified mock aliases)
EA_EXTRACT_COLS = [
    "source_id",
    "obs_time_tcb",
    "obs_time_bary_corr",
    "t_days",
    "scan_pos_angle",
    "parallax_factor_al",
    "centroid_pos_al",
    "centroid_pos_error_al",
    "sig_eff_al",
    "used_by_agis_al",
    "blended",
    "multipeak",
    "gates",
    "g_class",
    # Pre-extracted bundle pass-through sentinel
    "ea_t4_excess",
]

RV_EXTRACT_COLS = [
    "source_id",
    # Real ESA Gaia DR4 RvsEpochParametersSingle columns
    "obs_time_rv",
    "radial_velocity",
    "radial_velocity_error",
    "rv_invalid_reason",
    "rv_assumed_sb2",
    "rv_outlier_probability",
    "emission_lines",
    "vbroad",
    "vbroad_error",
    "vbroad_invalid_reason",
    # Simplified mock / legacy aliases
    "t_days",
    "invalid_reason",
    "sb2_flag",
    "outlier_prob",
    "emission_flag",
    # Pre-extracted bundle pass-through sentinel
    "rv_t4_excess",
]


def _arrow_col_float(tbl: pa.Table, names: tuple[str, ...], fill: float | None = None) -> np.ndarray:
    for name in names:
        if name in tbl.column_names:
            col = tbl[name]
            if fill is not None:
                col = col.fill_null(fill)
            return col.to_numpy(zero_copy_only=False).astype(np.float64)
    val = np.nan if fill is None else float(fill)
    return np.full(tbl.num_rows, val, dtype=np.float64)


def _arrow_col_int64(tbl: pa.Table, names: tuple[str, ...], fill: int = -1) -> np.ndarray:
    for name in names:
        if name in tbl.column_names:
            return tbl[name].fill_null(fill).to_numpy(zero_copy_only=False).astype(np.int64)
    return np.full(tbl.num_rows, fill, dtype=np.int64)


def _arrow_col_bool_as_float(tbl: pa.Table, names: tuple[str, ...]) -> np.ndarray:
    for name in names:
        if name in tbl.column_names:
            col = tbl[name]
            if pa.types.is_boolean(col.type):
                return col.fill_null(False).to_numpy(zero_copy_only=False).astype(np.float64)
            return col.fill_null(0.0).to_numpy(zero_copy_only=False).astype(np.float64)
    return np.zeros(tbl.num_rows, dtype=np.float64)


def extract_epoch_metrics(
    store: DR4Store,
    source_ids: list[int],
    kind: EpochKind,
    checkpoint_path: Path | None = None,
    batch_size: int = 500,
    pair_pa_map: dict[int, float] | None = None,
    min_ea_transits: int = 10,
) -> pa.Table:
    """Fetch per-transit epoch data from `store` and compute per-star RVS or AL metrics.

    Supports real ESA Gaia DR4 Parquet schemas (`EpochAstrometryGoldenSample` and
    `RvsEpochParametersSingle`) with column projection and Parquet `null` handling,
    pre-extracted Tier-0 bundles (pass-through), and simplified flat mock tables:
      - `kind == "ea"`: auto-detects nested per-CCD list columns (`centroid_pos_al`) and runs
        9-CCD FoV transit combination with bright-star scatter-protected
        `sig_eff = max(sig_form, s_CCD / sqrt(N_CCD))`, single-CCD cosmic-ray clipping, and
        gate/multipeak/blended telemetry via `fit_raw_ccd_epochs`.
      - `kind == "rv"`: reads `obs_time_rv` (or `t_days`), 64-bit `rv_invalid_reason`
        (filling nulls with `-1` so null-reason transits are never treated as clean `0`),
        `rv_assumed_sb2`, `rv_outlier_probability`, `emission_lines`, and `vbroad*`.
    """
    sids = sorted({int(s) for s in source_ids})
    pa_lookup = pair_pa_map or {}
    req_cols = (
        None if getattr(store, "mode", "") == "bundle" else (EA_EXTRACT_COLS if kind == "ea" else RV_EXTRACT_COLS)
    )
    rows: list[dict[str, Any]] = []

    for start in range(0, len(sids), batch_size):
        chunk = sids[start : start + batch_size]
        tbl = store.fetch_epochs(chunk, kind=kind, columns=req_cols)
        if tbl.num_rows == 0:
            continue
        # If Tier-0 bundle already contains pre-extracted metrics, pass through directly
        if kind == "ea" and "ea_t4_excess" in tbl.column_names:
            rows.extend(tbl.to_pylist())
            continue
        if kind == "rv" and "rv_t4_excess" in tbl.column_names:
            rows.extend(tbl.to_pylist())
            continue

        if kind == "rv":
            sid_arr = tbl["source_id"].to_numpy(zero_copy_only=False).astype(np.int64)
            t_arr = _arrow_col_float(tbl, ("obs_time_rv", "t_days"))
            rv_arr = _arrow_col_float(tbl, ("radial_velocity",))
            err_arr = _arrow_col_float(tbl, ("radial_velocity_error",))
            inv_default = -1 if "rv_invalid_reason" in tbl.column_names else 0
            inv_arr = _arrow_col_int64(tbl, ("rv_invalid_reason", "invalid_reason"), fill=inv_default)
            sb2_arr = _arrow_col_bool_as_float(tbl, ("rv_assumed_sb2", "sb2_flag"))
            out_arr = _arrow_col_float(tbl, ("rv_outlier_probability", "outlier_prob"), fill=0.0)
            em_arr = _arrow_col_bool_as_float(tbl, ("emission_lines", "emission_flag"))
            vb_arr = _arrow_col_float(tbl, ("vbroad",))
            vbe_arr = _arrow_col_float(tbl, ("vbroad_error",))
            vbi_default = -1 if "vbroad_invalid_reason" in tbl.column_names else 0
            vbi_arr = _arrow_col_int64(tbl, ("vbroad_invalid_reason",), fill=vbi_default)

            order = np.argsort(sid_arr, kind="mergesort")
            sid_s = sid_arr[order]
            splits = np.flatnonzero(np.diff(sid_s)) + 1
            starts = np.concatenate([[0], splits])
            ends = np.concatenate([splits, [len(sid_s)]])
            for s_idx, e_idx in zip(starts, ends, strict=True):
                sl = order[s_idx:e_idx]
                met: dict[str, Any] = fit_rv_epochs(
                    t_days=t_arr[sl],
                    rv=rv_arr[sl],
                    err=err_arr[sl],
                    inv_reason=inv_arr[sl],
                    sb2_flag=sb2_arr[sl],
                    out_prob=out_arr[sl],
                    em_flag=em_arr[sl],
                    vbroad=vb_arr[sl],
                    vbroad_err=vbe_arr[sl],
                    vbroad_inv=vbi_arr[sl],
                )
                met["source_id"] = int(sid_s[s_idx])
                rows.append(met)
            continue

        is_raw_ccd_ea = False
        if "centroid_pos_al" in tbl.column_names:
            c_type = tbl.schema.field("centroid_pos_al").type
            is_raw_ccd_ea = (
                pa.types.is_list(c_type) or pa.types.is_large_list(c_type) or pa.types.is_fixed_size_list(c_type)
            )

        d = tbl.to_pydict()
        sid_arr = np.asarray(d["source_id"], dtype=np.int64)
        for sid in np.unique(sid_arr):
            sid_int = int(sid)
            m = sid_arr == sid
            if is_raw_ccd_ea:
                idxs = np.flatnonzero(m)
                transits = [{col: d[col][int(idx)] for col in d if col != "source_id"} for idx in idxs]
                met_ea = fit_raw_ccd_epochs(
                    transits,
                    pair_pa_deg=pa_lookup.get(sid_int),
                    min_transits=min_ea_transits,
                )
                if met_ea is None:
                    continue
            else:
                met_ea = fit_al_epochs(
                    t_days=np.asarray(d["t_days"], dtype=np.float64)[m],
                    psi_deg=np.asarray(d["scan_pos_angle"], dtype=np.float64)[m],
                    pf=np.asarray(d["parallax_factor_al"], dtype=np.float64)[m],
                    eta=np.asarray(d["centroid_pos_al"], dtype=np.float64)[m],
                    sig_form=np.asarray(d["centroid_pos_error_al"], dtype=np.float64)[m],
                    sig_eff=np.asarray(d.get("sig_eff_al", d["centroid_pos_error_al"]), dtype=np.float64)[m],
                    pair_pa_deg=pa_lookup.get(sid_int),
                )
            met_ea["source_id"] = sid_int
            rows.append(met_ea)

    out = pa.Table.from_pylist(rows) if rows else pa.table({})
    if checkpoint_path is not None and out.num_rows > 0:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = checkpoint_path.with_suffix(".tmp.parquet")
        pq.write_table(out, tmp)
        tmp.replace(checkpoint_path)
    return out

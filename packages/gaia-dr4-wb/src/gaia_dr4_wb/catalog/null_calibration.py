"""Stage 3 empirical DR4 single-star MS ridge calibration, cut ladder, and declarative RunSpec slicing."""

from __future__ import annotations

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

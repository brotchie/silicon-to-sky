"""Stage 1 native 3D-dust wide-binary pair finder backed by `DR4Store`."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import KDTree

from ..physics import (
    compute_pair_kinematics,
    estimate_ms_mass,
    icrs_to_gal_ecl,
    query_gaia_extinction,
    sky_triad,
)


def find_wide_pairs_3d_dust(
    stars: pd.DataFrame,
    max_s_au: float = 30_000.0,
    min_s_au: float = 500.0,
    max_d_pc: float = 250.0,
    max_dv_sky_kms: float = 4.0,
    mass_model: str = "eem2022",
    dust_npz_path: str | None = None,
) -> pd.DataFrame:
    """Identify comoving wide-binary pairs from a star table with native Lallement+22 3D dust."""
    df = stars.copy()
    plx = df["parallax"].to_numpy(np.float64)
    d_pc = 1000.0 / np.maximum(plx, 1e-3)
    keep = np.isfinite(d_pc) & (d_pc > 1.0) & (d_pc <= max_d_pc)
    df = df.loc[keep].reset_index(drop=True)
    if len(df) < 2:
        return pd.DataFrame()

    r_hat, _, _ = sky_triad(df["ra"].to_numpy(np.float64), df["dec"].to_numpy(np.float64))
    plx_arr = df["parallax"].to_numpy(np.float64)
    plx_err_arr = (
        df["parallax_error"].to_numpy(np.float64)
        if "parallax_error" in df.columns
        else np.full(len(df), 0.05, dtype=np.float64)
    )
    d_arr = 1000.0 / plx_arr
    max_sep_pc = max_s_au / 206_264.806247

    # 2D unit-sphere angular KDTree search in geometric distance shells + parallax consistency filter.
    # Avoids losing distant pairs whose line-of-sight parallax noise exceeds 3D Euclidean `max_sep_pc`.
    full_tree = KDTree(r_hat)
    shell_edges = [1.0, 15.0, 40.0, 80.0, 140.0, max(max_d_pc + 1.0, 251.0)]
    cand_a: list[np.ndarray] = []
    cand_b: list[np.ndarray] = []
    for d_lo, d_hi in zip(shell_edges[:-1], shell_edges[1:], strict=True):
        idx_s = np.flatnonzero((d_arr >= d_lo) & (d_arr < d_hi))
        if len(idx_s) == 0:
            continue
        r_chord = min((max_sep_pc / d_lo) * 1.15, 0.5)
        sub_tree = KDTree(r_hat[idx_s])
        nbrs = sub_tree.query_ball_tree(full_tree, r=r_chord)
        a_list: list[int] = []
        b_list: list[int] = []
        for local_k, hits in enumerate(nbrs):
            gi = int(idx_s[local_k])
            for gj in hits:
                if gj == gi:
                    continue
                if gi < gj:
                    a_list.append(gi)
                    b_list.append(int(gj))
                else:
                    a_list.append(int(gj))
                    b_list.append(gi)
        if a_list:
            cand_a.append(np.asarray(a_list, dtype=np.int64))
            cand_b.append(np.asarray(b_list, dtype=np.int64))

    if not cand_a:
        return pd.DataFrame()

    raw_pairs = np.unique(np.column_stack([np.concatenate(cand_a), np.concatenate(cand_b)]), axis=0)
    i1_raw, i2_raw = raw_pairs[:, 0], raw_pairs[:, 1]
    plx_tol = 3.5 * np.hypot(plx_err_arr[i1_raw], plx_err_arr[i2_raw]) + 0.05
    plx_ok = np.abs(plx_arr[i1_raw] - plx_arr[i2_raw]) <= plx_tol
    pairs = raw_pairs[plx_ok]
    if len(pairs) == 0:
        return pd.DataFrame()

    i1, i2 = pairs[:, 0], pairs[:, 1]
    g1 = df["phot_g_mean_mag"].to_numpy(np.float64)[i1]
    g2 = df["phot_g_mean_mag"].to_numpy(np.float64)[i2]
    # Order primary = brighter G magnitude
    swap = g2 < g1
    p1 = np.where(swap, i2, i1)
    p2 = np.where(swap, i1, i2)

    ra1, dec1 = df["ra"].to_numpy(np.float64)[p1], df["dec"].to_numpy(np.float64)[p1]
    ra2, dec2 = df["ra"].to_numpy(np.float64)[p2], df["dec"].to_numpy(np.float64)[p2]
    l1, b1, _, _ = icrs_to_gal_ecl(ra1, dec1)

    plx1 = df["parallax"].to_numpy(np.float64)[p1]
    plx2 = df["parallax"].to_numpy(np.float64)[p2]
    plx1_e = df["parallax_error"].to_numpy(np.float64)[p1]
    plx2_e = df["parallax_error"].to_numpy(np.float64)[p2]
    w1, w2 = 1.0 / np.maximum(plx1_e, 1e-6) ** 2, 1.0 / np.maximum(plx2_e, 1e-6) ** 2
    d_pair = 1000.0 / ((w1 * plx1 + w2 * plx2) / (w1 + w2))

    bprp_obs1 = df["bp_rp"].to_numpy(np.float64)[p1]
    bprp_obs2 = df["bp_rp"].to_numpy(np.float64)[p2]
    a550, ag1, eb1 = query_gaia_extinction(l1, b1, d_pair, bprp_obs1, npz_path=dust_npz_path)
    _, ag2, eb2 = query_gaia_extinction(l1, b1, d_pair, bprp_obs2, npz_path=dust_npz_path)

    dm = 5.0 * np.log10(np.maximum(d_pair, 1.0)) - 5.0
    mg1 = df["phot_g_mean_mag"].to_numpy(np.float64)[p1] - dm - ag1
    mg2 = df["phot_g_mean_mag"].to_numpy(np.float64)[p2] - dm - ag2
    bprp1 = bprp_obs1 - eb1
    bprp2 = bprp_obs2 - eb2
    m1 = estimate_ms_mass(mg1, bprp1, model=mass_model)
    m2 = estimate_ms_mass(mg2, bprp2, model=mass_model)

    plx_diff_sigma = np.abs(plx1 - plx2) / np.maximum(np.hypot(plx1_e, plx2_e), 1e-6)
    rv_col = (
        df["radial_velocity"].to_numpy(np.float64)
        if "radial_velocity" in df.columns
        else np.full(len(df), np.nan, dtype=np.float64)
    )
    rv_err_col = (
        df["radial_velocity_error"].to_numpy(np.float64)
        if "radial_velocity_error" in df.columns
        else np.full(len(df), np.nan, dtype=np.float64)
    )
    pm_corr_col = (
        np.nan_to_num(df["pmra_pmdec_corr"].to_numpy(np.float64), nan=0.0)
        if "pmra_pmdec_corr" in df.columns
        else np.zeros(len(df), dtype=np.float64)
    )

    kin = compute_pair_kinematics(
        ra1,
        dec1,
        plx1,
        plx1_e,
        df["pmra"].to_numpy(np.float64)[p1],
        df["pmra_error"].to_numpy(np.float64)[p1],
        df["pmdec"].to_numpy(np.float64)[p1],
        df["pmdec_error"].to_numpy(np.float64)[p1],
        pm_corr_col[p1],
        rv_col[p1],
        rv_err_col[p1],
        ra2,
        dec2,
        plx2,
        plx2_e,
        df["pmra"].to_numpy(np.float64)[p2],
        df["pmra_error"].to_numpy(np.float64)[p2],
        df["pmdec"].to_numpy(np.float64)[p2],
        df["pmdec_error"].to_numpy(np.float64)[p2],
        pm_corr_col[p2],
        rv_col[p2],
        rv_err_col[p2],
        m1,
        m2,
    )
    ok = (
        np.isfinite(kin["v_sky"])
        & (kin["s_au"] >= min_s_au)
        & (kin["s_au"] <= max_s_au)
        & (kin["v_sky"] <= max_dv_sky_kms)
    )
    if not np.any(ok):
        return pd.DataFrame()

    return pd.DataFrame(
        {
            "source_id_1": df["source_id"].to_numpy(np.int64)[p1[ok]],
            "source_id_2": df["source_id"].to_numpy(np.int64)[p2[ok]],
            "ra_1": ra1[ok],
            "dec_1": dec1[ok],
            "ra_2": ra2[ok],
            "dec_2": dec2[ok],
            "l_gal_1": l1[ok],
            "b_gal_1": b1[ok],
            "d_pc": kin["d_pc"][ok],
            "plx_sys": kin["plx_sys"][ok],
            "plx_sys_err": kin["plx_sys_err"][ok],
            "theta_arcsec": kin["theta_arcsec"][ok],
            "s_au": kin["s_au"][ok],
            "g_1": df["phot_g_mean_mag"].to_numpy(np.float32)[p1[ok]],
            "g_2": df["phot_g_mean_mag"].to_numpy(np.float32)[p2[ok]],
            "bp_rp_obs_1": bprp_obs1[ok],
            "bp_rp_obs_2": bprp_obs2[ok],
            "bp_rp_1": bprp1[ok],
            "bp_rp_2": bprp2[ok],
            "a550_pair": a550[ok],
            "ag_3d_1": ag1[ok],
            "ag_3d_2": ag2[ok],
            "m_g_1": mg1[ok],
            "m_g_2": mg2[ok],
            "mass_1": m1[ok],
            "mass_2": m2[ok],
            "m_tot": kin["m_tot"][ok],
            "q_wide": np.minimum(m1[ok], m2[ok]) / np.maximum(np.maximum(m1[ok], m2[ok]), 1e-9),
            "v_par": kin["v_par"][ok],
            "v_perp": kin["v_perp"][ok],
            "v_sky": kin["v_sky"][ok],
            "v_circ": kin["v_circ"][ok],
            "sigma_v_sky_rms": kin["sigma_v_sky_rms"][ok],
            "sig_v_par": kin["sig_v_par"][ok],
            "sig_v_perp": kin["sig_v_perp"][ok],
            "vpar_tilde": kin["v_par"][ok] / kin["v_circ"][ok],
            "vperp_tilde": kin["v_perp"][ok] / kin["v_circ"][ok],
            "v_tilde": kin["v_tilde"][ok],
            "a_n": kin["a_n"][ok],
            "drv_corr": kin["drv_corr"][ok],
            "drv_err": kin["drv_err"][ok],
            "plx_diff_sigma": plx_diff_sigma[ok],
        }
    )

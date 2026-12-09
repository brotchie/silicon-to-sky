"""Empirical shifted-Declination chance-alignment background estimator for Gaia DR4 wide binaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import KDTree

from ..physics import compute_pair_kinematics, estimate_ms_mass, icrs_to_gal_ecl, sky_triad
from ..physics.constants import AU_M, PC_M


def compute_shifted_dec_background(
    stars: pd.DataFrame,
    pairs: pd.DataFrame | None = None,
    shifts_deg: tuple[float, ...] = (0.5, -0.5, 1.0, -1.0, 1.5, -1.5),
    min_s_au: float = 200.0,
    max_s_au: float = 30_000.0,
    min_theta_arcsec: float = 2.0,
    max_d_pc: float = 250.0,
    max_v_tilde: float = 5.0,
    max_sig_vt: float = 0.15,
    mass_model: str = "eem2022",
    chunk_size: int = 250_000,
) -> tuple[pd.DataFrame, float]:
    """Generate cluster-free shifted-Declination chance-alignment pairs across uniform-angle shifts.

    Uses directed matching (`i != j`) against a 3D unit-sphere KD-tree of clean nearby stars,
    excluding multi-link cluster/triple stars (`n_links > 1`) when `pairs` is provided.
    Because directed matching (`i != j`) has exactly `2x` the exposure of unordered real pairs
    (`i < j`), per-shift counts MUST be divided by the returned `exposure = 2.0 * len(shifts_deg)`.
    """
    exposure = float(2 * len(shifts_deg))
    if len(stars) < 2 or not shifts_deg:
        return pd.DataFrame(), exposure

    clean = stars.copy()
    if pairs is not None and {"n_links_1", "n_links_2", "source_id_1", "source_id_2"}.issubset(pairs.columns):
        multi_sids = set(pairs.loc[pairs["n_links_1"] > 1, "source_id_1"].tolist()) | set(
            pairs.loc[pairs["n_links_2"] > 1, "source_id_2"].tolist()
        )
        if multi_sids:
            clean = clean.loc[~clean["source_id"].isin(list(multi_sids))]

    if "unreliable_astrometry" in clean.columns:
        clean = clean.loc[~np.asarray(clean["unreliable_astrometry"].to_numpy(), dtype=bool)]

    plx_col = "parallax_corr" if "parallax_corr" in clean.columns else "parallax"
    plx_all = np.asarray(clean[plx_col].to_numpy(), dtype=np.float64)
    d_all = 1000.0 / np.maximum(plx_all, 1e-6)
    keep_star = np.isfinite(plx_all) & (plx_all > 0.0) & (d_all > 1.0) & (d_all <= max_d_pc)
    clean = clean.loc[keep_star].reset_index(drop=True)
    if len(clean) < 2:
        return pd.DataFrame(), exposure

    ra = np.asarray(clean["ra"].to_numpy(), dtype=np.float64)
    dec = np.asarray(clean["dec"].to_numpy(), dtype=np.float64)
    plx = np.asarray(clean[plx_col].to_numpy(), dtype=np.float64)
    plx_err = np.asarray(clean["parallax_error"].to_numpy(), dtype=np.float64)
    pmra = np.asarray(clean["pmra"].to_numpy(), dtype=np.float64)
    pmra_err = np.asarray(clean["pmra_error"].to_numpy(), dtype=np.float64)
    pmdec = np.asarray(clean["pmdec"].to_numpy(), dtype=np.float64)
    pmdec_err = np.asarray(clean["pmdec_error"].to_numpy(), dtype=np.float64)
    pm_corr = (
        np.asarray(clean["pmra_pmdec_corr"].to_numpy(), dtype=np.float64)
        if "pmra_pmdec_corr" in clean.columns
        else np.zeros(len(clean), dtype=np.float64)
    )
    rv = (
        np.asarray(clean["radial_velocity"].to_numpy(), dtype=np.float64)
        if "radial_velocity" in clean.columns
        else np.zeros(len(clean), dtype=np.float64)
    )
    rv_err = (
        np.asarray(clean["radial_velocity_error"].to_numpy(), dtype=np.float64)
        if "radial_velocity_error" in clean.columns
        else np.ones(len(clean), dtype=np.float64)
    )
    d_pc = 1000.0 / plx
    if "mass_msun" in clean.columns:
        mass = np.asarray(clean["mass_msun"].to_numpy(), dtype=np.float64)
    else:
        dm = 5.0 * np.log10(np.maximum(d_pc, 1.0)) - 5.0
        mg = (
            np.asarray(clean["m_g"].to_numpy(), dtype=np.float64)
            if "m_g" in clean.columns
            else np.asarray(clean["phot_g_mean_mag"].to_numpy(), dtype=np.float64) - dm
        )
        bprp = np.asarray(clean["bp_rp"].to_numpy(), dtype=np.float64)
        mass = estimate_ms_mass(mg, bprp, model=mass_model)

    xyz_base, _, _ = sky_triad(ra, dec)
    tree = KDTree(xyz_base)
    s_max_pc = (max_s_au * 1.15) * (AU_M / PC_M)
    r_chord = np.minimum(s_max_pc / d_pc, 0.20)
    sids = np.asarray(clean["source_id"].to_numpy(), dtype=np.int64)
    _, b_gal, _, _ = icrs_to_gal_ecl(ra, dec)

    dfs: list[pd.DataFrame] = []
    n = len(clean)
    for sh in shifts_deg:
        dec_s = dec + sh
        ok_dec = np.abs(dec_s) < 88.0
        xyz_q, _, _ = sky_triad(ra, np.clip(dec_s, -89.9, 89.9))
        i1_l: list[np.ndarray] = []
        i2_l: list[np.ndarray] = []
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            nbrs = tree.query_ball_point(xyz_q[start:end], r=r_chord[start:end])
            counts = np.fromiter((len(x) for x in nbrs), dtype=np.int64, count=end - start)
            if int(np.sum(counts)) == 0:
                continue
            ia = np.repeat(np.arange(start, end, dtype=np.int64), counts)
            ja = np.concatenate([np.asarray(x, dtype=np.int64) for x in nbrs if len(x) > 0])
            ok = (ia != ja) & ok_dec[ia]
            if np.any(ok):
                i1_l.append(ia[ok])
                i2_l.append(ja[ok])
        if not i1_l:
            continue
        i1 = np.concatenate(i1_l)
        i2 = np.concatenate(i2_l)
        dplx = np.abs(plx[i1] - plx[i2])
        sig_plx = np.hypot(plx_err[i1], plx_err[i2])
        keep_p = dplx <= 3.5 * sig_plx + 0.05
        i1, i2 = i1[keep_p], i2[keep_p]
        if len(i1) == 0:
            continue

        kin = compute_pair_kinematics(
            ra[i1],
            dec_s[i1],
            plx[i1],
            plx_err[i1],
            pmra[i1],
            pmra_err[i1],
            pmdec[i1],
            pmdec_err[i1],
            pm_corr[i1],
            rv[i1],
            rv_err[i1],
            ra[i2],
            dec[i2],
            plx[i2],
            plx_err[i2],
            pmra[i2],
            pmra_err[i2],
            pmdec[i2],
            pmdec_err[i2],
            pm_corr[i2],
            rv[i2],
            rv_err[i2],
            mass[i1],
            mass[i2],
        )
        sig_vt = kin["sigma_v_sky_rms"] / np.maximum(kin["v_circ"], 1e-6)
        keep = (
            (kin["s_au"] >= min_s_au)
            & (kin["s_au"] <= max_s_au)
            & (kin["theta_arcsec"] >= min_theta_arcsec)
            & (kin["v_tilde"] < max_v_tilde)
            & (sig_vt < max_sig_vt)
        )
        if not np.any(keep):
            continue

        dfs.append(
            pd.DataFrame(
                {
                    "dec_shift_deg": np.full(int(np.sum(keep)), float(sh), dtype=np.float64),
                    "source_id_1": sids[i1[keep]],
                    "source_id_2": sids[i2[keep]],
                    "b_gal_1": b_gal[i1[keep]],
                    "d_pc": kin["d_pc"][keep],
                    "s_au": kin["s_au"][keep],
                    "theta_arcsec": kin["theta_arcsec"][keep],
                    "a_n": kin["a_n"][keep],
                    "v_tilde": kin["v_tilde"][keep],
                    "v_sky": kin["v_sky"][keep],
                    "v_circ": kin["v_circ"][keep],
                    "sigma_v_sky_rms": kin["sigma_v_sky_rms"][keep],
                    "drv_corr": kin["drv_corr"][keep],
                    "drv_err": kin["drv_err"][keep],
                    "plx_diff_sigma": (dplx / np.maximum(sig_plx, 1e-6))[keep],
                }
            )
        )

    out = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    return out, exposure


def estimate_empirical_bg_prior(
    pairs: pd.DataFrame,
    bg_df: pd.DataFrame,
    exposure: float = 12.0,
    s_edges_au: tuple[float, ...] = (200.0, 1_500.0, 4_000.0, 10_000.0, 35_000.0),
    abs_b_edges_deg: tuple[float, ...] = (0.0, 20.0, 90.1),
    vt_max: float = 2.5,
) -> np.ndarray:
    """Estimate per-pair chance-alignment prior `p_bg_prior` from a shifted-Dec background catalog.

    Computes the empirical ratio `expected_bg / n_real` in `(s_au, |b_gal|)` bins using the
    exact directed-to-unordered `exposure` divisor, with Laplace smoothing and smooth fallback
    to `0.004 * (s/10kAU)^2 * exp(-|b|/25)` when `bg_df` is empty.
    """
    s_pair = np.asarray(pairs["s_au"].to_numpy(), dtype=np.float64)
    b_pair = (
        np.abs(np.asarray(pairs["b_gal_1"].to_numpy(), dtype=np.float64))
        if "b_gal_1" in pairs.columns
        else np.full(len(pairs), 30.0, dtype=np.float64)
    )
    fallback = np.clip(0.004 * ((s_pair / 10_000.0) ** 2) * np.exp(-b_pair / 25.0), 1e-4, 0.50)
    if len(bg_df) == 0 or exposure <= 0.0:
        return fallback

    bg_vt = np.asarray(bg_df["v_tilde"].to_numpy(), dtype=np.float64)
    bg_ok = bg_vt < vt_max
    if not np.any(bg_ok):
        return fallback
    s_bg = np.asarray(bg_df.loc[bg_ok, "s_au"].to_numpy(), dtype=np.float64)
    b_bg = (
        np.abs(np.asarray(bg_df.loc[bg_ok, "b_gal_1"].to_numpy(), dtype=np.float64))
        if "b_gal_1" in bg_df.columns
        else np.full(len(s_bg), 30.0, dtype=np.float64)
    )

    p_bg = fallback.copy()
    for s0, s1 in zip(s_edges_au[:-1], s_edges_au[1:], strict=True):
        for b0, b1 in zip(abs_b_edges_deg[:-1], abs_b_edges_deg[1:], strict=True):
            m_real = (s_pair >= s0) & (s_pair < s1) & (b_pair >= b0) & (b_pair < b1)
            n_real = int(np.sum(m_real))
            if n_real == 0:
                continue
            n_bg_raw = int(np.sum((s_bg >= s0) & (s_bg < s1) & (b_bg >= b0) & (b_bg < b1)))
            exp_bg = (n_bg_raw + 0.5) / exposure
            rate = float(np.clip(exp_bg / max(float(n_real), 1.0), 1e-4, 0.50))
            p_bg[m_real] = rate
    return p_bg

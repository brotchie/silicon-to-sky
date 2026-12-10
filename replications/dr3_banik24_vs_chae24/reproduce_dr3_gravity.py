"""Common-Likelihood Gaia DR3 Cut-Sensitivity Study (Banik+24 vs. Chae 2023/2024)
  - Banik, Pittordis, Sutherland et al. (2024, MNRAS 527, 4573)
  - Chae (2023, ApJ 952, 128) & Chae (2024, ApJ 960, 114; Zenodo 10986733 & 10062232)

Runs the same fail-closed `gaia-dr4-wb` + `<meganuts/meganuts.cuh>` 6D V5.5 (`alpha_grav`) and
7D full 3D non-Keplerian PDE (`newton`, `qumond_mls`, `aqual_mls`) Bayesian hierarchical models
(with Gaia DR3 `2.83 yr` baseline and exact 3D spherical perspective subtraction) across four
harmonized public Gaia DR3 cut subsamples:
  1. `banik24_2_30kau` : `2-30 kAU`, `sig_vt < 0.1 max(1, vt/2)`, `RUWE < 1.4`, `R_chance < 0.01`, `M_G in [4, 14]`, `v_tilde < 2.5`
  2. `banik24_anchor`  : Same cuts extended to `0.5-30 kAU` Newtonian anchor
  3. `chae23_main`     : `0.5-30 kAU`, `RUWE < 1.2`, vector `rel_pm < 0.01`, `rel_d < 0.01`, no `sig_vt` cut
  4. `chae24_purewb`   : Chae (2024) revised Zenodo `10062232` `gaia_dr3_MSMS_purewb_revised.csv` (`0.5-30 kAU`, `v_tilde < 2.5`)

Also includes Tier-0 clean binary-only (`f_triple = 0`) synthetic injection-recovery positive & negative controls:
  - Synthetic Newton (`alpha_grav = 0.0`) -> must favor Newton (`Delta ln Z < 0`, `|alpha_grav| < 0.25`)
  - Synthetic 3D Nonlinear AQUAL-MLS (`simulate_3d_orbit_library('aqual_mls')`) -> must detect AQUAL (`Delta ln Z > +10`)

Usage:
    uv run python replications/dr3_banik24_vs_chae24/reproduce_dr3_gravity.py --mode verify
    uv run python replications/dr3_banik24_vs_chae24/reproduce_dr3_gravity.py --mode real [--samples banik24_2_30kau,chae24_purewb] [--cuda] [--json out.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from gaia_dr4_wb.contracts import FitResult, RunSpec
from gaia_dr4_wb.inference.nuts_runner import run_fit_from_spec
from gaia_dr4_wb.likelihood.grid_bspline import build_pure_kepler_6d_beta_tables, build_pure_kepler_6d_gpu_jax
from gaia_dr4_wb.likelihood.grid_bspline_3d import build_mond3d_7d_tables
from gaia_dr4_wb.likelihood.orbit_sim_jax import simulate_3d_orbit_library
from gaia_dr4_wb.physics.constants import A0_MOND, AU_M, GM_SUN
from gaia_dr4_wb.physics.kinematics import compute_pair_kinematics

CACHE_DIR = Path.home() / ".cache" / "silicon-to-sky" / "dr3_chae24_revised"
DR3_BASELINE_YR = 2.83  # Gaia DR3 34-month astrometric baseline

# Corrected Chae (2024) Zenodo archives with pinned MD5 checksums:
#   - 10986733: RUWE-fixed full d<=200 pc catalog (fixes misassigned RUWE in early Zenodo 8416435)
#   - 10062232: Revised ApJ 960, 114 pure-wide-binary catalog
ZENODO_ASSETS: dict[str, tuple[str, str, int]] = {
    "gaia_dr3_MSMS_d200pc_ruwe.csv": (
        "https://zenodo.org/api/records/10986733/files/gaia_dr3_MSMS_d200pc_ruwe.csv/content",
        "1b6c5063163a4e6c07043d13aeb70f55",
        30_000_000,
    ),
    "gaia_dr3_MSMS_purewb_revised.csv": (
        "https://zenodo.org/api/records/10062232/files/gaia_dr3_MSMS_purewb_revised.csv/content",
        "fbcef1865239f5cbb4e7641e33b4a727",
        1_000_000,
    ),
}

# Published headline numbers for reference (note: cuts & likelihoods differ from our common-likelihood comparison)
PUBLISHED_DR3_BENCHMARKS = {
    "banik24_nominal": {
        "paper": "Banik et al. (2024, MNRAS 527, 4573, Table 3)",
        "n_pub": 8611,
        "alpha_grav": -0.021,
        "alpha_grav_hi": 0.065,
        "alpha_grav_lo": 0.045,
        "verdict": "Newton preferred over QUMOND-MLS at 19 sigma",
    },
    "chae23_main": {
        "paper": "Chae (2023, ApJ 952, 128, Abstract)",
        "n_pub": 26615,
        "gamma_g_wide": 1.43,
        "gamma_g_err": 0.06,
        "verdict": "10 sigma low-acceleration anomaly with self-calibrated f_multi",
    },
    "chae24_purewb": {
        "paper": "Chae (2024, ApJ 960, 114, Abstract & Zenodo 10062232)",
        "n_pub_revised_csv": 2463,
        "gamma_g_wide": 1.49,
        "gamma_g_hi": 0.21,
        "gamma_g_lo": 0.19,
        "verdict": "f_multi = 0 statistically pure binaries",
    },
}


# ---------------------------------------------------------------------------
# 1. Public Zenodo (10986733 & 10062232) Gaia DR3 Downloader & Schema Adapter
# ---------------------------------------------------------------------------


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_chae24_zenodo_files(force: bool = False) -> tuple[Path, Path]:
    """Download & MD5-verify corrected Gaia DR3 CSVs from Zenodo 10986733 & 10062232."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for fname, (url, expected_md5, min_bytes) in ZENODO_ASSETS.items():
        dest = CACHE_DIR / fname
        if not (dest.exists() and not force and dest.stat().st_size > min_bytes and _md5_file(dest) == expected_md5):
            tmp = dest.with_suffix(".csv.tmp")
            urllib.request.urlretrieve(url, tmp)
            got_md5 = _md5_file(tmp)
            if got_md5 != expected_md5:
                tmp.unlink(missing_ok=True)
                raise ValueError(f"MD5 mismatch for {fname}: expected {expected_md5}, got {got_md5}")
            tmp.replace(dest)
        paths[fname] = dest
    return paths["gaia_dr3_MSMS_d200pc_ruwe.csv"], paths["gaia_dr3_MSMS_purewb_revised.csv"]


def adapt_dr3_csv_to_wb_catalog(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Convert Chae (2024) Gaia DR3 Zenodo CSV into the `gaia_dr4_wb` schema with exact 3D perspective subtraction.

    Uses `compute_pair_kinematics` (including Gaia DR3 RVs where available, with graceful NaN fallback)
    and total proper-motion vector relative errors, plus realistic Gaia DR3 (RUWE-only, non-epoch)
    inner-triple sensitivity floors.
    """
    d1 = df_raw["d1[pc]"].to_numpy(dtype=np.float64)
    d2 = df_raw["d2[pc]"].to_numpy(dtype=np.float64)
    ed1 = df_raw["d1_err[pc]"].to_numpy(dtype=np.float64)
    ed2 = df_raw["d2_err[pc]"].to_numpy(dtype=np.float64)
    plx1 = 1000.0 / np.maximum(d1, 1e-6)
    plx2 = 1000.0 / np.maximum(d2, 1e-6)
    plx1_err = 1000.0 * ed1 / np.maximum(d1 * d1, 1e-6)
    plx2_err = 1000.0 * ed2 / np.maximum(d2 * d2, 1e-6)

    ra1 = df_raw["RA1[deg]"].to_numpy(dtype=np.float64)
    dec1 = df_raw["DEC1[deg]"].to_numpy(dtype=np.float64)
    ra2 = df_raw["RA2[deg]"].to_numpy(dtype=np.float64)
    dec2 = df_raw["DEC2[deg]"].to_numpy(dtype=np.float64)

    pmra1 = df_raw["mu1ra[mas/yr]"].to_numpy(dtype=np.float64)
    epmra1 = df_raw["mu1ra_err[mas/yr]"].to_numpy(dtype=np.float64)
    pmde1 = df_raw["mu1dec[mas/yr]"].to_numpy(dtype=np.float64)
    epmde1 = df_raw["mu1dec_err[mas/yr]"].to_numpy(dtype=np.float64)
    pmra2 = df_raw["mu2ra[mas/yr]"].to_numpy(dtype=np.float64)
    epmra2 = df_raw["mu2ra_err[mas/yr]"].to_numpy(dtype=np.float64)
    pmde2 = df_raw["mu2dec[mas/yr]"].to_numpy(dtype=np.float64)
    epmde2 = df_raw["mu2dec_err[mas/yr]"].to_numpy(dtype=np.float64)

    n = len(df_raw)
    zeros = np.zeros(n, dtype=np.float64)
    rv1 = df_raw["RV1[km/s]"].to_numpy(dtype=np.float64) if "RV1[km/s]" in df_raw.columns else np.full(n, np.nan)
    rv1_e = (
        df_raw["RV1_err[km/s]"].to_numpy(dtype=np.float64) if "RV1_err[km/s]" in df_raw.columns else np.full(n, np.nan)
    )
    rv2 = df_raw["RV2[km/s]"].to_numpy(dtype=np.float64) if "RV2[km/s]" in df_raw.columns else np.full(n, np.nan)
    rv2_e = (
        df_raw["RV2_err[km/s]"].to_numpy(dtype=np.float64) if "RV2_err[km/s]" in df_raw.columns else np.full(n, np.nan)
    )

    m1 = df_raw["M1[Msun]"].to_numpy(dtype=np.float64)
    m2 = df_raw["M2[Msun]"].to_numpy(dtype=np.float64)

    kin = compute_pair_kinematics(
        ra1,
        dec1,
        plx1,
        plx1_err,
        pmra1,
        epmra1,
        pmde1,
        epmde1,
        zeros,
        rv1,
        rv1_e,
        ra2,
        dec2,
        plx2,
        plx2_err,
        pmra2,
        epmra2,
        pmde2,
        epmde2,
        zeros,
        rv2,
        rv2_e,
        m1,
        m2,
    )

    # Total proper-motion vector relative error (avoids false rejection when one component crosses 0)
    pm1_tot = np.maximum(np.hypot(pmra1, pmde1), 1e-6)
    pm2_tot = np.maximum(np.hypot(pmra2, pmde2), 1e-6)
    rel_pm_err = np.maximum(np.hypot(epmra1, epmde1) / pm1_tot, np.hypot(epmra2, epmde2) / pm2_tot)
    rel_d_err = np.maximum(ed1 / np.maximum(d1, 1e-6), ed2 / np.maximum(d2, 1e-6))
    d_diff = np.abs(d1 - d2)
    d_diff_lim = np.minimum(4.0 * np.hypot(ed1, ed2), 8.0)

    return pd.DataFrame(
        {
            "source_id_1": df_raw["source_id1"].to_numpy(dtype=np.int64),
            "source_id_2": df_raw["source_id2"].to_numpy(dtype=np.int64),
            "ra_1": ra1,
            "dec_1": dec1,
            "ra_2": ra2,
            "dec_2": dec2,
            "b_gal_1": df_raw["gal_b[deg]"].to_numpy(dtype=np.float64),
            "d_pc": kin["d_pc"],
            "s_au": kin["s_au"],
            "mass_1": m1,
            "mass_2": m2,
            "m_tot": kin["m_tot"],
            "q_wide": np.minimum(m1, m2) / np.maximum(m1, m2),
            "m_g_1": df_raw["MagG1"].to_numpy(dtype=np.float64),
            "m_g_2": df_raw["MagG2"].to_numpy(dtype=np.float64),
            "bp_rp_1": df_raw["bp_rp1"].to_numpy(dtype=np.float64),
            "bp_rp_2": df_raw["bp_rp2"].to_numpy(dtype=np.float64),
            "v_par": kin["v_par"],
            "v_perp": kin["v_perp"],
            "v_sky": kin["v_sky"],
            "v_circ": kin["v_circ"],
            "a_n": kin["a_n"],
            "sigma_v_sky_rms": kin["sigma_v_sky_rms"],
            "sig_v_par": kin["sig_v_par"],
            "sig_v_perp": kin["sig_v_perp"],
            "vpar_tilde": kin["v_par"] / kin["v_circ"],
            "vperp_tilde": kin["v_perp"] / kin["v_circ"],
            "v_tilde": kin["v_tilde"],
            "sig_vt": kin["sigma_v_sky_rms"] / kin["v_circ"],
            "p_bg_prior": np.clip(df_raw["R_chance"].to_numpy(dtype=np.float64), 1e-5, 0.25),
            "R_chance": df_raw["R_chance"].to_numpy(dtype=np.float64),
            "ruwe1": df_raw["ruwe1"].to_numpy(dtype=np.float64),
            "ruwe2": df_raw["ruwe2"].to_numpy(dtype=np.float64),
            "rel_pm_err": rel_pm_err,
            "rel_d_err": rel_d_err,
            "d_diff_ok": d_diff <= d_diff_lim,
            "in_strict_clean": np.ones(n, dtype=bool),
            # Realistic Gaia DR3 RUWE-only inner-triple sensitivity (no DR4 epoch/RVS transit veto)
            "ea_sens_a_3p0yr_mas_1": np.full(n, 0.25, dtype=np.float64),
            "ea_sens_a_3p0yr_mas_2": np.full(n, 0.25, dtype=np.float64),
            "ea_acc_err_masyr2_1": np.full(n, 0.80, dtype=np.float64),
            "ea_acc_err_masyr2_2": np.full(n, 0.80, dtype=np.float64),
            "rv_sens_k_100d_1": np.full(n, 5.0, dtype=np.float64),
            "rv_sens_k_100d_2": np.full(n, 5.0, dtype=np.float64),
            "rv_slope_err_1": np.full(n, 3.0, dtype=np.float64),
            "rv_slope_err_2": np.full(n, 3.0, dtype=np.float64),
        }
    )


def build_dr3_cut_samples() -> dict[str, pd.DataFrame]:
    """Build the four reproducible Banik+24 & Chae (2023/2024) Gaia DR3 samples from Zenodo 10986733 & 10062232."""
    p_all, p_pure = fetch_chae24_zenodo_files()
    df_all = adapt_dr3_csv_to_wb_catalog(pd.read_csv(p_all))
    df_pure = adapt_dr3_csv_to_wb_catalog(pd.read_csv(p_pure))

    valid_all = (
        np.isfinite(df_all["v_tilde"])
        & np.isfinite(df_all["sig_vt"])
        & (df_all["m_tot"] > 0.1)
        & (df_all["m_g_1"].between(4.0, 14.0))
        & (df_all["m_g_2"].between(4.0, 14.0))
    )
    m_banik_base = (
        valid_all
        & (df_all["R_chance"] < 0.01)
        & (df_all["v_tilde"] < 2.5)
        & (df_all["sig_vt"] < 0.1 * np.maximum(1.0, 0.5 * df_all["v_tilde"]))
        & (df_all["ruwe1"] < 1.4)
        & (df_all["ruwe2"] < 1.4)
        & df_all["d_diff_ok"]
    )
    m_chae23 = (
        valid_all
        & (df_all["R_chance"] < 0.01)
        & (df_all["s_au"] >= 500.0)
        & (df_all["s_au"] <= 30000.0)
        & (df_all["v_tilde"] < 2.5)
        & (df_all["rel_pm_err"] < 0.01)
        & (df_all["rel_d_err"] < 0.01)
        & (df_all["ruwe1"] < 1.2)
        & (df_all["ruwe2"] < 1.2)
    )
    m_pure = (
        np.isfinite(df_pure["v_tilde"])
        & np.isfinite(df_pure["sig_vt"])
        & (df_pure["s_au"] >= 500.0)
        & (df_pure["s_au"] <= 30000.0)
        & (df_pure["v_tilde"] < 2.5)
    )

    return {
        "banik24_2_30kau": df_all.loc[
            m_banik_base & (df_all["s_au"] >= 2000.0) & (df_all["s_au"] <= 30000.0)
        ].reset_index(drop=True),
        "banik24_anchor": df_all.loc[
            m_banik_base & (df_all["s_au"] >= 500.0) & (df_all["s_au"] <= 30000.0)
        ].reset_index(drop=True),
        "chae23_main": df_all.loc[m_chae23].reset_index(drop=True),
        "chae24_purewb": df_pure.loc[m_pure].reset_index(drop=True),
    }


def empirical_binned_vtilde_profile(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute Chae-style empirical binned `v_tilde` profile and velocity-error trend."""
    rows = []
    for slo, shi in ((500, 1500), (1500, 3000), (3000, 7000), (7000, 30000)):
        b = df[(df["s_au"] >= slo) & (df["s_au"] < shi)]
        if len(b) == 0:
            continue
        rows.append(
            {
                "s_bin_au": f"[{slo}, {shi}]",
                "n": int(len(b)),
                "med_log10_aN": round(float(np.median(np.log10(np.asarray(b["a_n"], dtype=np.float64)))), 3),
                "med_v_tilde": round(float(np.median(np.asarray(b["v_tilde"], dtype=np.float64))), 4),
                "mean_v_tilde": round(float(np.mean(np.asarray(b["v_tilde"], dtype=np.float64))), 4),
                "med_sig_vt": round(float(np.median(np.asarray(b["sig_vt"], dtype=np.float64))), 4),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 2. Synthetic Positive & Negative Controls (Newton vs. True 3D AQUAL-MLS)
#    Directly satisfies Credibility Checklist Item A2!
# ---------------------------------------------------------------------------


def generate_3d_theory_synthetic_catalog(
    theory_name: str,
    n_pairs: int = 1600,
    seed: int = 20261207,
) -> pd.DataFrame:
    """Generate a clean binary-only (`f_triple = 0`) synthetic wide-binary catalog directly from 3D PDE orbits (`newton` or `aqual_mls`)."""
    rng = np.random.default_rng(seed)
    a_rm_shells = np.geomspace(0.08, 4.5, 12)
    lib = simulate_3d_orbit_library(
        theory_name,
        n_orbits=2048,
        a_rm_grid=a_rm_shells,
        e_max=0.995,
        steps_per_orbit=48,
        n_snapshots_per_orbit=8,
        seed=seed,
    )

    # Draw semi-major axis from physical wide-binary power law p(a) propto a^(-1.6)
    # over wide range [250, 90000] AU so the [500, 30000] AU window has zero edge truncation.
    n_draw = n_pairs * 4
    m1 = rng.uniform(0.55, 1.10, size=n_draw)
    m2 = rng.uniform(0.45, 0.90, size=n_draw)
    m_tot = m1 + m2
    r_m_au = np.sqrt(GM_SUN * m_tot / A0_MOND) / AU_M

    beta_a = 1.6
    a_lo, a_hi = 250.0, 90_000.0
    u_a = rng.uniform(0.0, 1.0, size=n_draw)
    p_exp = 1.0 - beta_a
    a_au = (a_lo**p_exp + u_a * (a_hi**p_exp - a_lo**p_exp)) ** (1.0 / p_exp)
    a_over_rm = np.clip(a_au / r_m_au, a_rm_shells[0], a_rm_shells[-1])

    # Sample snapshots from nearest simulated shell weighted by thermal p(e) = 2e * time_weight
    log_shells = np.log(a_rm_shells)
    shell_idx = np.argmin(np.abs(np.log(a_over_rm)[:, None] - log_shells[None, :]), axis=1)

    s_over_a = np.empty(n_draw, dtype=np.float64)
    vpar_true = np.empty(n_draw, dtype=np.float64)
    vperp_true = np.empty(n_draw, dtype=np.float64)
    for k in range(len(a_rm_shells)):
        sel = np.where(shell_idx == k)[0]
        if len(sel) == 0:
            continue
        w = (lib["time_weight"][k] * lib["ecc"][k]).ravel()
        w = np.maximum(w, 0.0)
        w /= w.sum()
        picks = rng.choice(len(w), size=len(sel), p=w)
        s_over_a[sel] = lib["s_over_a"][k].ravel()[picks]
        vpar_true[sel] = lib["vpar_tilde"][k].ravel()[picks]
        vperp_true[sel] = lib["vperp_tilde"][k].ravel()[picks]

    s_au = a_au * s_over_a
    v_circ = np.sqrt(GM_SUN * m_tot / (s_au * AU_M)) / 1000.0
    a_n = GM_SUN * m_tot / ((s_au * AU_M) ** 2)
    sig_vt = rng.uniform(0.015, 0.045, size=n_draw)
    vp_obs = vpar_true + rng.normal(0.0, sig_vt)
    vt_obs = vperp_true + rng.normal(0.0, sig_vt)
    v_tilde = np.hypot(vp_obs, vt_obs)

    keep_idx = np.where((s_au >= 500.0) & (s_au <= 30000.0) & (v_tilde < 2.5))[0][:n_pairs]
    keep = np.zeros(n_draw, dtype=bool)
    keep[keep_idx] = True
    nk = int(keep.sum())
    return pd.DataFrame(
        {
            "source_id_1": np.arange(1, nk + 1, dtype=np.int64),
            "source_id_2": np.arange(100_001, 100_001 + nk, dtype=np.int64),
            "d_pc": rng.uniform(40.0, 190.0, size=nk),
            "s_au": s_au[keep],
            "mass_1": m1[keep],
            "mass_2": m2[keep],
            "m_tot": m_tot[keep],
            "q_wide": np.minimum(m1[keep], m2[keep]) / np.maximum(m1[keep], m2[keep]),
            "v_circ": v_circ[keep],
            "a_n": a_n[keep],
            "sigma_v_sky_rms": sig_vt[keep] * v_circ[keep],
            "sig_v_par": sig_vt[keep] * v_circ[keep],
            "sig_v_perp": sig_vt[keep] * v_circ[keep],
            "vpar_tilde": vp_obs[keep],
            "vperp_tilde": vt_obs[keep],
            "v_tilde": v_tilde[keep],
            "p_bg_prior": np.full(nk, 0.002, dtype=np.float64),
            "in_strict_clean": np.ones(nk, dtype=bool),
            "b_gal_1": rng.uniform(-75.0, 75.0, size=nk),
            "ra_1": rng.uniform(0.0, 360.0, size=nk),
            "dec_1": rng.uniform(-60.0, 60.0, size=nk),
            "ra_2": rng.uniform(0.0, 360.0, size=nk),
            "dec_2": rng.uniform(-60.0, 60.0, size=nk),
        }
    )


def run_verify_mode() -> dict[str, Any]:
    """Tier-0 offline clean binary-only (`f_triple = 0`) positive & negative control: recover Newton AND 3D AQUAL-MLS."""
    t0 = time.perf_counter()
    tab6 = build_pure_kepler_6d_beta_tables(n_orbits=131_072, seed=20261204, e_max=0.999)
    tab3d_n = build_mond3d_7d_tables("newton", n_orbits=2048, steps_per_orbit=40, n_snapshots_per_orbit=8)
    tab3d_a = build_mond3d_7d_tables("aqual_mls", n_orbits=2048, steps_per_orbit=40, n_snapshots_per_orbit=8)

    out: dict[str, Any] = {}
    for truth, seed in (("newton", 20261207), ("aqual_mls", 20261208)):
        df_syn = generate_3d_theory_synthetic_catalog(truth, n_pairs=1600, seed=seed)

        # 1. Continuous Model A (6D V5.5 meganuts CPU) -> alpha_grav
        spec_a = RunSpec.model_validate(
            {
                "name": f"syn_{truth}_model_a",
                "model_family": "model_a_alpha_grav",
                "mass_model": "eem2022",
                "likelihood": "bspline6d",
                "sampler": "cpp-cpu-nuts",
                "n_chains": 4,
                "n_warmup": 80,
                "n_samples": 400,
                "fit_beta_e": True,
                "f_dark_wd_raw": 0.0,
                "seed": seed,
            }
        )
        res_a = run_fit_from_spec(
            df_syn,
            spec_a,
            compute_evidence=False,
            precomputed_tab6=tab6,
            n_triple_draws=8192,
            ea_baseline_yr=DR3_BASELINE_YR,
        )

        # 2. 3D Model Comparison: mond3d_newton vs mond3d_aqual_mls (ln Z Bayes factor + IS SE + PSIS k_hat!)
        lnz: dict[str, float] = {}
        lnz_se: dict[str, float] = {}
        khat: dict[str, float] = {}
        for theory, t3d in (("newton", tab3d_n), ("aqual_mls", tab3d_a)):
            sp3 = RunSpec.model_validate(
                {
                    "name": f"syn_{truth}_fit_{theory}",
                    "model_family": "mond3d_fixed_theory",
                    "gravity_theory": theory,
                    "mass_model": "eem2022",
                    "likelihood": "mond3d_bspline",
                    "sampler": "cpp-cpu-nuts",
                    "n_chains": 4,
                    "n_warmup": 80,
                    "n_samples": 250,
                    "f_dark_wd_raw": 0.0,
                    "seed": seed,
                }
            )
            r3 = run_fit_from_spec(
                df_syn,
                sp3,
                compute_evidence=True,
                precomputed_tab3d=t3d,
                n_triple_draws=8192,
                ea_baseline_yr=DR3_BASELINE_YR,
            )
            assert r3.lnz_marginal is not None
            lnz[theory] = float(r3.lnz_marginal)
            lnz_se[theory] = float(r3.lnz_se) if r3.lnz_se is not None else float("nan")
            khat[theory] = float(r3.lnz_psis_khat) if r3.lnz_psis_khat is not None else float("nan")

        ag = res_a.parameters["alpha_grav"]
        out[f"truth_{truth}"] = {
            "n_pairs": len(df_syn),
            "alpha_grav_mean": round(float(ag.mean), 4),
            "alpha_grav_std": round(float(ag.std), 4),
            "model_a_div": int(res_a.gate.n_divergences),
            "model_a_rhat": float(res_a.gate.max_rhat or 1.0),
            "lnz_newton": round(lnz["newton"], 2),
            "lnz_aqual_mls": round(lnz["aqual_mls"], 2),
            "delta_lnz_aqual_minus_newton": round(lnz["aqual_mls"] - lnz["newton"], 2),
            "delta_lnz_se": round(math.hypot(lnz_se["newton"], lnz_se["aqual_mls"]), 3),
            "max_psis_khat": round(max(khat["newton"], khat["aqual_mls"]), 4),
        }

    out["verify_sec"] = round(time.perf_counter() - t0, 2)
    return out


# ---------------------------------------------------------------------------
# 3. Full Real Gaia DR3 Side-by-Side Replication (Banik+24 vs. Chae 2023/2024)
# ---------------------------------------------------------------------------


def run_real_dr3_replication(
    use_cuda: bool = False,
    run_numpyro_baseline: bool = True,
    n_chains: int | None = None,
    n_warmup: int | None = None,
    n_samples: int | None = None,
    only_samples: list[str] | None = None,
) -> dict[str, Any]:
    """Run DR3 cut samples through 6D V5.5 `alpha_grav` and 7D 3D `newton/qumond_mls/aqual_mls`."""
    all_samples = build_dr3_cut_samples()
    samples = {k: all_samples[k] for k in only_samples if k in all_samples} if only_samples is not None else all_samples
    sampler = "cuda-megakernel" if use_cuda else "cpp-cpu-nuts"
    nc = n_chains if n_chains is not None else (108 if use_cuda else 8)
    nw = n_warmup if n_warmup is not None else (40 if use_cuda else 100)
    ns = n_samples if n_samples is not None else (200 if use_cuda else 400)

    n_orb_6d = 2_097_152 if use_cuda else 262_144
    n_orb_3d = 8192 if use_cuda else 2048
    n_trip = 131_072 if use_cuda else 16_384

    t_tab = time.perf_counter()
    tab6: dict[str, Any] = (
        build_pure_kepler_6d_gpu_jax(n_orbits=n_orb_6d, seed=20261204, e_max=0.999)
        if use_cuda
        else build_pure_kepler_6d_beta_tables(n_orbits=n_orb_6d, seed=20261204, e_max=0.999)
    )
    tab3d_map = {
        th: build_mond3d_7d_tables(th, n_orbits=n_orb_3d, steps_per_orbit=48, n_snapshots_per_orbit=12)
        for th in ("newton", "qumond_mls", "aqual_mls")
    }
    table_build_sec = round(time.perf_counter() - t_tab, 2)

    results: dict[str, Any] = {
        "backend": sampler,
        "n_chains": nc,
        "n_warmup": nw,
        "n_samples": ns,
        "total_draws": nc * ns,
        "table_build_sec": table_build_sec,
        "published_benchmarks": PUBLISHED_DR3_BENCHMARKS,
        "samples": {},
    }

    for sname, df in samples.items():
        s_out: dict[str, Any] = {
            "n_pairs": int(len(df)),
            "empirical_profile": empirical_binned_vtilde_profile(df),
            "models": {},
        }

        # Model A (6D V5.5 alpha_grav)
        sp_a = RunSpec.model_validate(
            {
                "name": f"dr3_{sname}_model_a",
                "model_family": "model_a_alpha_grav",
                "mass_model": "eem2022",
                "likelihood": "bspline6d",
                "sampler": sampler,
                "n_chains": nc,
                "n_warmup": nw,
                "n_samples": ns,
                "fit_beta_e": True,
                "f_dark_wd_raw": 0.12,
                "seed": 20261207,
            }
        )
        res_a = run_fit_from_spec(
            df,
            sp_a,
            compute_evidence=False,
            precomputed_tab6=tab6,
            n_triple_draws=n_trip,
            ea_baseline_yr=DR3_BASELINE_YR,
        )
        s_out["models"]["model_a_alpha_grav"] = _summarize_fit(res_a)

        # Full 3D Non-Keplerian Models (Newton vs QUMOND-MLS vs 3D AQUAL-MLS)
        lnz_map: dict[str, float] = {}
        for th in ("newton", "qumond_mls", "aqual_mls"):
            sp3 = RunSpec.model_validate(
                {
                    "name": f"dr3_{sname}_mond3d_{th}",
                    "model_family": "mond3d_fixed_theory",
                    "gravity_theory": th,
                    "mass_model": "eem2022",
                    "likelihood": "mond3d_bspline",
                    "sampler": sampler,
                    "n_chains": nc,
                    "n_warmup": nw,
                    "n_samples": ns,
                    "f_dark_wd_raw": 0.12,
                    "seed": 20261207,
                }
            )
            r3 = run_fit_from_spec(
                df,
                sp3,
                compute_evidence=True,
                precomputed_tab3d=tab3d_map[th],
                n_triple_draws=n_trip,
                ea_baseline_yr=DR3_BASELINE_YR,
            )
            s_out["models"][f"mond3d_{th}"] = _summarize_fit(r3)
            if r3.lnz_marginal is not None:
                lnz_map[th] = float(r3.lnz_marginal)

        if "newton" in lnz_map:
            s_out["delta_lnz_qumond_minus_newton"] = round(
                lnz_map.get("qumond_mls", float("nan")) - lnz_map["newton"], 2
            )
            s_out["delta_lnz_aqual_minus_newton"] = round(lnz_map.get("aqual_mls", float("nan")) - lnz_map["newton"], 2)

        # Head-to-head NumPyro GPU baseline on Banik 2-30 kAU & Chae24 purewb
        if run_numpyro_baseline and sname in ("banik24_2_30kau", "chae24_purewb"):
            sp_np = sp_a.model_copy(
                update={
                    "name": f"dr3_{sname}_numpyro_whitened",
                    "sampler": "whitened-nuts",
                    "n_chains": 4,
                    "n_warmup": 200,
                    "n_samples": 600,
                }
            )
            res_np = run_fit_from_spec(
                df,
                sp_np,
                compute_evidence=False,
                precomputed_tab6=tab6,
                n_triple_draws=n_trip,
                ea_baseline_yr=DR3_BASELINE_YR,
            )
            s_out["numpyro_baseline_model_a"] = _summarize_fit(res_np)

        results["samples"][sname] = s_out
        if use_cuda:
            import jax

            jax.clear_caches()

    return results


def _summarize_fit(res: FitResult) -> dict[str, Any]:
    params = {}
    for k, s in res.parameters.items():
        params[k] = {
            "mean": round(float(s.mean), 4),
            "std": round(float(s.std), 4),
            "q16": round(float(s.q16), 4),
            "q50": round(float(s.median), 4),
            "q84": round(float(s.q84), 4),
        }
    ess_b = float(res.gate.min_ess_bulk) if res.gate.min_ess_bulk is not None else 0.0
    rhat = float(res.gate.max_rhat) if res.gate.max_rhat is not None else float("nan")
    return {
        "wall_sec": round(float(res.wall_sec), 3),
        "max_rhat": rhat,
        "min_ess_bulk": ess_b,
        "ess_per_sec": round(ess_b / max(float(res.wall_sec), 1e-6), 1),
        "n_div": int(res.gate.n_divergences),
        "converged": bool(res.gate.converged),
        "failure_reasons": list(res.gate.failure_reasons),
        "log_evidence": round(float(res.lnz_marginal), 3) if res.lnz_marginal is not None else None,
        "log_evidence_se": round(float(res.lnz_se), 4) if res.lnz_se is not None else None,
        "psis_khat": float(res.lnz_psis_khat if res.lnz_psis_khat is not None else res.gate.psis_khat)
        if (res.lnz_psis_khat is not None or res.gate.psis_khat is not None)
        else None,
        "params": params,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Common-likelihood Gaia DR3 wide-binary cut-sensitivity study (Banik+24 vs. Chae 2023/2024)."
    )
    parser.add_argument("--mode", choices=("verify", "real"), default="verify")
    parser.add_argument(
        "--samples", type=str, default=None, help="Comma-separated subset of DR3 samples for --mode real"
    )
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "verify":
        res = run_verify_mode()
        print(json.dumps(res, indent=2))
        tn = res["truth_newton"]
        ta = res["truth_aqual_mls"]
        assert abs(tn["alpha_grav_mean"] - 0.0) < 0.25 and tn["delta_lnz_aqual_minus_newton"] < -5.0, tn
        assert ta["alpha_grav_mean"] > 0.65 and ta["delta_lnz_aqual_minus_newton"] > 10.0, ta
        assert tn["max_psis_khat"] < 0.50 and ta["max_psis_khat"] < 0.50, (tn, ta)
        print("\nALL TIER-0 CLEAN BINARY-ONLY SYNTHETIC NEWTON & 3D AQUAL-MLS GATES PASSED.")
    else:
        only = [s.strip() for s in args.samples.split(",") if s.strip()] if args.samples else None
        res = run_real_dr3_replication(use_cuda=args.cuda, run_numpyro_baseline=not args.no_baseline, only_samples=only)
        if args.json is not None:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"=== Gaia DR3 Banik+24 vs. Chae (2023/2024) Replication ({res['backend']}) ===")
        for sname, s in res["samples"].items():
            ma = s["models"]["model_a_alpha_grav"]
            ag = ma["params"]["alpha_grav"]
            ft = ma["params"]["f_triple_raw"]
            dm = ma["params"]["log10_mass_scale"]
            print(
                f"\n[{sname}] N={s['n_pairs']} | "
                f"alpha_grav={ag['mean']:+.3f} +/- {ag['std']:.3f} | "
                f"f_triple_raw={ft['mean']:.3f} +/- {ft['std']:.3f} | "
                f"log10_mass_scale={dm['mean']:+.3f} | {ma['wall_sec']:.2f}s ({ma['ess_per_sec']:.0f} ESS/s, div={ma['n_div']})"
            )
            print(
                f"  3D Bayes Factors: Delta ln Z(QUMOND-MLS - Newton) = {s['delta_lnz_qumond_minus_newton']:+.2f} | "
                f"Delta ln Z(3D AQUAL-MLS - Newton) = {s['delta_lnz_aqual_minus_newton']:+.2f}"
            )
            if "numpyro_baseline_model_a" in s:
                nb = s["numpyro_baseline_model_a"]
                nb_ag = nb["params"]["alpha_grav"]
                print(
                    f"  NumPyro baseline: alpha_grav={nb_ag['mean']:+.3f} +/- {nb_ag['std']:.3f} | "
                    f"{nb['wall_sec']:.2f}s ({nb['ess_per_sec']:.1f} ESS/s -> {ma['ess_per_sec'] / max(nb['ess_per_sec'], 0.1):.1f}x speedup)"
                )
        return

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

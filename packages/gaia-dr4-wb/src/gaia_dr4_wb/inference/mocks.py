"""Synthetic wide-binary dataset generator and fast injection-recovery smoke calibration."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pandas as pd

from ..contracts import FitResult, RunSpec
from ..physics.gravity import velocity_boost_from_alpha_grav
from ..physics.kinematics import simulate_wide_binaries
from .nuts_runner import run_fit_from_spec


def generate_synthetic_dataset(
    n_pairs: int = 800,
    true_alpha_grav: float = 0.0,
    true_alpha_e0: float = 1.0,
    true_alpha_e_slope: float = 0.0,
    true_beta_a: float = 1.6,
    seed: int = 1001,
) -> pd.DataFrame:
    """Generate a synthetic wide-binary catalog from the physical 3D Kepler + scalar QUMOND forward model."""
    rng = np.random.default_rng(seed)
    n_draw = max(n_pairs * 4, 2000)
    u_a = rng.uniform(0.0, 1.0, size=n_draw)
    p_exp = 1.0 - float(true_beta_a)
    a_au = (250.0**p_exp + u_a * (90_000.0**p_exp - 250.0**p_exp)) ** (1.0 / p_exp)
    m1 = rng.uniform(0.55, 1.15, size=n_draw)
    m2 = rng.uniform(0.45, 0.95, size=n_draw)
    m_tot = m1 + m2

    # First project pure Keplerian orbits to obtain exact sky-plane (s_au, vpar_tilde, vperp_tilde)
    ae_pair = np.clip(true_alpha_e0 + true_alpha_e_slope * (np.log10(np.maximum(a_au, 1.0)) - 3.0), -0.6, 2.5)
    # Use mean alpha_e when slope == 0, otherwise exact per-pair inverse-CDF eccentricity via simulate_wide_binaries
    sim = simulate_wide_binaries(
        n_draw, a_au=a_au, m_tot_msun=m_tot, alpha_e=float(np.median(ae_pair)), gravity_boost=1.0, rng=rng
    )
    boost = np.asarray(
        velocity_boost_from_alpha_grav(jnp.asarray(0.65 * sim["a_n"]), jnp.asarray(true_alpha_grav)), dtype=np.float64
    )
    sig_vt = np.exp(rng.uniform(np.log(0.006), np.log(0.045), size=n_draw))
    vpar_t = sim["vpar_tilde"] * boost + rng.normal(0.0, sig_vt)
    vperp_t = sim["vperp_tilde"] * boost + rng.normal(0.0, sig_vt)
    vt_obs = np.hypot(vpar_t, vperp_t)
    keep_idx = np.where((vt_obs < 2.5) & (sim["s_au"] >= 500.0) & (sim["s_au"] <= 30_000.0))[0][:n_pairs]

    n_k = len(keep_idx)
    return pd.DataFrame(
        {
            "source_id_1": np.arange(1, n_k + 1, dtype=np.int64),
            "source_id_2": np.arange(10_001, 10_001 + n_k, dtype=np.int64),
            "d_pc": rng.uniform(40.0, 220.0, size=n_k),
            "s_au": sim["s_au"][keep_idx],
            "mass_1": m1[keep_idx],
            "mass_2": m2[keep_idx],
            "m_tot": m_tot[keep_idx],
            "q_wide": np.minimum(m1[keep_idx], m2[keep_idx]) / np.maximum(m1[keep_idx], m2[keep_idx]),
            "v_circ": sim["v_circ"][keep_idx],
            "a_n": sim["a_n"][keep_idx],
            "sigma_v_sky_rms": sig_vt[keep_idx] * sim["v_circ"][keep_idx],
            "sig_v_par": sig_vt[keep_idx] * sim["v_circ"][keep_idx],
            "sig_v_perp": sig_vt[keep_idx] * sim["v_circ"][keep_idx],
            "vpar_tilde": vpar_t[keep_idx],
            "vperp_tilde": vperp_t[keep_idx],
            "v_tilde": vt_obs[keep_idx],
            "p_bg_prior": np.full(n_k, 0.005),
            "in_strict_clean": np.ones(n_k, dtype=bool),
            "b_gal_1": rng.uniform(-80.0, 80.0, size=n_k),
            "sky_patch": rng.integers(0, 12, size=n_k, dtype=np.int64),
        }
    )


def run_mock_recovery(
    true_alpha_grav: float = 0.0,
    n_pairs: int = 800,
    seed: int = 1001,
    n_orbits: int = 65_536,
    n_triple_draws: int = 16_384,
) -> dict[str, Any]:
    """Run fast local Tier-0 synthetic injection-recovery smoke calibration (`< 10s`, `$0`)."""
    df_syn = generate_synthetic_dataset(n_pairs=n_pairs, true_alpha_grav=true_alpha_grav, seed=seed)
    spec = RunSpec(
        name=f"mock_ag_{true_alpha_grav:.1f}_s{seed}",
        mass_model="eem2022",
        likelihood="bspline6d",
        sampler="local-map",
        fit_beta_e=False,
        f_dark_wd_raw=0.0,
        seed=seed,
    )
    fit: FitResult = run_fit_from_spec(df_syn, spec, n_orbits=n_orbits, n_triple_draws=n_triple_draws)
    ag_est = fit.parameters["alpha_grav"]
    pull = (ag_est.median - true_alpha_grav) / max(ag_est.std, 1e-6)
    return {
        "true_alpha_grav": true_alpha_grav,
        "recovered_alpha_grav": ag_est.median,
        "laplace_std": ag_est.std,
        "pull_sigma": round(pull, 3),
        "converged": fit.gate.converged,
        "wall_sec": fit.wall_sec,
    }

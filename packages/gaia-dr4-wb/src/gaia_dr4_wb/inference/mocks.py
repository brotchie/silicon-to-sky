"""Synthetic wide-binary dataset generator and fast injection-recovery smoke calibration."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pandas as pd

from ..contracts import FitResult, RunSpec
from ..physics.constants import AU_M, GM_SUN
from ..physics.gravity import velocity_boost_from_alpha_grav
from ..physics.kinematics import simulate_wide_binaries
from .nuts_runner import run_fit_from_spec


def generate_synthetic_dataset(
    n_pairs: int = 800,
    true_alpha_grav: float = 0.0,
    true_alpha_e0: float = 1.2,
    true_alpha_e_slope: float = -0.3,
    seed: int = 1001,
) -> pd.DataFrame:
    """Generate a synthetic wide-binary catalog from the physical 3D Kepler + QUMOND forward model."""
    rng = np.random.default_rng(seed)
    a_au = 10.0 ** rng.uniform(2.7, 4.3, size=n_pairs)
    m1 = rng.uniform(0.55, 1.15, size=n_pairs)
    m2 = rng.uniform(0.45, 0.95, size=n_pairs)
    m_tot = m1 + m2
    s_est = a_au * 0.85
    a_n_est = GM_SUN * m_tot / ((s_est * AU_M) ** 2)
    boost = np.asarray(
        velocity_boost_from_alpha_grav(jnp.asarray(0.65 * a_n_est), jnp.asarray(true_alpha_grav)), dtype=np.float64
    )

    sim = simulate_wide_binaries(
        n_pairs, a_au=a_au, m_tot_msun=m_tot, alpha_e=true_alpha_e0, gravity_boost=boost, rng=rng
    )
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_pairs)
    sig_vt = rng.uniform(0.025, 0.06, size=n_pairs)
    vpar_t = sim["v_tilde"] * np.cos(phi) + rng.normal(0.0, sig_vt)
    vperp_t = sim["v_tilde"] * np.sin(phi) + rng.normal(0.0, sig_vt)
    vt_obs = np.hypot(vpar_t, vperp_t)
    keep = (vt_obs < 2.5) & (sim["s_au"] >= 500.0) & (sim["s_au"] <= 30_000.0)

    n_k = int(np.sum(keep))
    return pd.DataFrame(
        {
            "source_id_1": np.arange(1, n_k + 1, dtype=np.int64),
            "source_id_2": np.arange(10_001, 10_001 + n_k, dtype=np.int64),
            "d_pc": rng.uniform(40.0, 220.0, size=n_k),
            "s_au": sim["s_au"][keep],
            "mass_1": m1[keep],
            "mass_2": m2[keep],
            "m_tot": m_tot[keep],
            "q_wide": np.minimum(m1[keep], m2[keep]) / np.maximum(m1[keep], m2[keep]),
            "v_circ": sim["v_circ"][keep],
            "a_n": sim["a_n"][keep],
            "sigma_v_sky_rms": sig_vt[keep] * sim["v_circ"][keep],
            "sig_v_par": sig_vt[keep] * sim["v_circ"][keep],
            "sig_v_perp": sig_vt[keep] * sim["v_circ"][keep],
            "vpar_tilde": vpar_t[keep],
            "vperp_tilde": vperp_t[keep],
            "v_tilde": vt_obs[keep],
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

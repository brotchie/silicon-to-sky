"""Fast end-to-end synthetic inference smoke tests (`local-map`, `psis-is`, `profile_kernels`)."""

from __future__ import annotations

import pytest
from gaia_dr4_wb.contracts import RunSpec
from gaia_dr4_wb.inference import (
    generate_synthetic_dataset,
    profile_kernels,
    run_fit_from_spec,
    run_mock_recovery,
)


@pytest.mark.smoke
def test_local_map_synthetic_newton_recovery():
    rep = run_mock_recovery(true_alpha_grav=0.0, n_pairs=350, seed=1001, n_orbits=32_768, n_triple_draws=8_192)
    assert rep["converged"] is True
    assert abs(rep["pull_sigma"]) < 4.0


@pytest.mark.smoke
def test_psis_is_synthetic_smoke():
    df = generate_synthetic_dataset(n_pairs=220, true_alpha_grav=0.0, seed=2026)
    spec = RunSpec(
        name="smoke_psis_is",
        likelihood="polar_harmonic",
        polar_k_harm=6,
        sampler="psis-is",
        is_draws=1024,
        fit_beta_e=False,
        f_dark_wd_raw=0.0,
    )
    res = run_fit_from_spec(df, spec, n_orbits=16_384, n_triple_draws=4_096)
    assert res.n_pairs > 150
    assert res.gate.psis_khat is not None
    assert "alpha_grav" in res.parameters


@pytest.mark.smoke
def test_profile_kernels_returns_valid_latencies():
    prof = profile_kernels(likelihood="polar_harmonic", n_pairs=120, batch_size=2, n_orbits=16_384)
    assert prof["single_eval_ms"] > 0.0
    assert prof["batch_eval_ms"] > 0.0
    assert prof["recommended_tier"] in ("local-cpu-or-cpu-fanout", "modal-gpu-or-psis-is")

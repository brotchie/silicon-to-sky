"""Likelihood parity (<1e-12 vs legacy wb_grid_jax), autodiff vs finite-diff, and adversarial junk-padding tests."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gaia_dr4_wb.contracts import RunSpec
from gaia_dr4_wb.inference.mocks import generate_synthetic_dataset
from gaia_dr4_wb.inference.pack import pack_catalog_for_spec
from gaia_dr4_wb.likelihood import (
    build_log_posterior,
    build_pure_kepler_6d_beta_tables,
    build_pure_kepler_6d_gpu_jax,
    eval_pure_bspline_6d_inner_T_vjp,
    physical_to_unconstrained_np,
)

jax.config.update("jax_enable_x64", True)


@pytest.mark.oracle
def test_autodiff_vs_central_fd_and_adversarial_junk_padding():
    """Verify exact gradient parity vs central finite differences AND 0.0 leakage from masked padding rows."""
    df = generate_synthetic_dataset(n_pairs=90, seed=77)
    spec = RunSpec(name="pad_test", likelihood="bspline6d", table_dtype="float64", sampler="local-map")
    packed = pack_catalog_for_spec(df, spec, n_orbits=32_768, n_triple_draws=8_192)
    _, lp_u = build_log_posterior(packed, spec)

    u0 = jnp.asarray(
        physical_to_unconstrained_np(np.array([0.1, 1.2, -0.4, -0.1, 0.01, 0.05, 1.5, 1.6])), dtype=jnp.float64
    )
    val, g_ad = jax.value_and_grad(lp_u)(u0)
    g_fd = np.zeros(8, dtype=np.float64)
    eps = 1e-6
    for j in range(8):
        du = np.zeros(8, dtype=np.float64)
        du[j] = eps
        g_fd[j] = (float(lp_u(u0 + du)) - float(lp_u(u0 - du))) / (2.0 * eps)
    rel_err = np.max(np.abs(np.asarray(g_ad) - g_fd) / np.maximum(np.abs(g_fd), 1.0))
    assert rel_err < 1e-6

    # Adversarial junk-padding test: overwrite all masked rows (n_real..n_pad) with wild finite values
    n_real = packed["n_real"]
    assert packed["n_pad"] > n_real
    packed_junk = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in packed.items()}
    packed_junk["vp_np"][n_real:] = 2.9
    packed_junk["vt_np"][n_real:] = 2.8
    packed_junk["an_np"][n_real:] = 1e-13
    packed_junk["pb_np"][n_real:] = 0.49
    _, lp_junk = build_log_posterior(packed_junk, spec)
    val_j, g_j = jax.value_and_grad(lp_junk)(u0)
    assert abs(float(val) - float(val_j)) == 0.0
    assert float(np.max(np.abs(np.asarray(g_ad) - np.asarray(g_j)))) == 0.0


@pytest.mark.parity
def test_6d_table_and_vjp_parity_with_legacy_wb_grid_jax():
    """Lock exact <1e-12 parity between refactored 6D B-spline custom_vjp and legacy `wb_grid_jax.py`."""
    tab_cpu = build_pure_kepler_6d_beta_tables(n_orbits=16_384, seed=20261204, e_max=0.999)
    tab_jax = build_pure_kepler_6d_gpu_jax(n_orbits=16_384, seed=20261204, e_max=0.999)
    np.testing.assert_allclose(tab_jax["pdf_pure_6d"], tab_cpu["pdf_pure_6d"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(tab_jax["z_pure_5d"], tab_cpu["z_pure_5d"], atol=1e-12, rtol=1e-12)

    repo_root = Path(__file__).resolve().parents[3]
    spike_dir = repo_root / "spikes" / "gaia-dr4-wide-binaries"
    if not (spike_dir / "wb_grid_jax.py").exists():
        pytest.skip("Legacy spike wb_grid_jax.py not present")
    if str(spike_dir) not in sys.path:
        sys.path.insert(0, str(spike_dir))
    import wb_grid_jax as leg_grid

    rng = np.random.default_rng(99)
    up = jnp.asarray(rng.uniform(0.1, 1.8, size=64), dtype=jnp.float64)
    ut = jnp.asarray(rng.uniform(0.1, 1.8, size=64), dtype=jnp.float64)
    ls = jnp.asarray(np.log(rng.uniform(0.025, 0.09, size=64)), dtype=jnp.float64)
    ae = jnp.asarray(rng.uniform(0.0, 1.8, size=64), dtype=jnp.float64)
    ba = jnp.asarray(1.65, dtype=jnp.float64)
    be = jnp.asarray(-0.18, dtype=jnp.float64)
    pp6_T = jnp.asarray(tab_cpu["pdf_pure_6d_pad_T"], dtype=jnp.float64)

    v_new = eval_pure_bspline_6d_inner_T_vjp(pp6_T, up, ut, ls, ae, ba, be)
    v_old = leg_grid._eval_pure_bspline_6d_inner_T_vjp(pp6_T, up, ut, ls, ae, ba, be)
    np.testing.assert_allclose(np.asarray(v_new), np.asarray(v_old), atol=1e-13, rtol=1e-13)

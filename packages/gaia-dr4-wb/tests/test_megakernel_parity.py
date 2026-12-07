"""Gate 1 pointwise parity & CPU NUTS smoke test for `gaia_dr4_wb` ported onto `meganuts`."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import meganuts
import numpy as np
import pytest
from gaia_dr4_wb.contracts import RunSpec
from gaia_dr4_wb.inference.evidence import compute_marginal_lnz, compute_marginal_lnz_megakernel
from gaia_dr4_wb.inference.local_map import compute_map_and_whitening_megakernel
from gaia_dr4_wb.inference.megakernel import (
    WbCpuMegakernel,
    WbMond3DCpuMegakernel,
    compile_cpu_megakernel,
    compile_mond3d_cpu_megakernel,
)
from gaia_dr4_wb.inference.mocks import generate_synthetic_dataset
from gaia_dr4_wb.inference.pack import pack_catalog_for_spec
from gaia_dr4_wb.likelihood.models import _LOG_NORM_MOND3D_FIXED, TOTAL_PRIOR_LOG_NORM, build_log_posterior
from gaia_dr4_wb.physics.gravity import get_qumond_lut_np

jax.config.update("jax_enable_x64", True)


@pytest.mark.parity
def test_wb_meganuts_cpu_mirror_matches_jax_fp64_gate1_and_runs_nuts(tmp_path: Path):
    """Verify `GaiaWbV3Model` (built on `meganuts`) matches JAX FP64 to <1e-5 on logp & all 8 grads."""
    df = generate_synthetic_dataset(n_pairs=64, seed=77)
    spec = RunSpec(name="mk_parity", likelihood="bspline6d", table_dtype="float32", sampler="local-map")
    packed = pack_catalog_for_spec(df, spec, n_orbits=16_384, n_triple_draws=4_096)

    # Exact JAX reference in whitened z-space
    _, lp_u_jax = build_log_posterior(packed, spec)
    u_map = np.array([-1.2, 0.1, -0.4, -0.1, 0.0, -2.5, -0.5, 0.1], dtype=np.float64)
    L_chol = np.eye(8, dtype=np.float64) * 0.15
    um_j, Lc_j = jnp.asarray(u_map), jnp.asarray(L_chol)
    vg_jax = jax.jit(jax.value_and_grad(lambda z: lp_u_jax(um_j + Lc_j @ z)))

    # Compile & run GaiaWbV3Model CPU mirror powered by `meganuts`
    build = compile_cpu_megakernel(out_so=tmp_path / "libwb_v3_cpu.so")
    g_lut = get_qumond_lut_np(1.8, "mls")
    mk = WbCpuMegakernel(build.so_path, packed, g_lut, TOTAL_PRIOR_LOG_NORM)

    rng = np.random.default_rng(20261206)
    z_pts = rng.normal(0.0, 1.0, size=(6, 8))
    lp_c, gz_c = mk.eval_batch(z_pts, u_map, L_chol)

    for k in range(len(z_pts)):
        v_j, g_j = vg_jax(jnp.asarray(z_pts[k]))
        dll = abs(float(lp_c[k]) - float(v_j))
        dg = float(np.max(np.abs(gz_c[k] - np.asarray(g_j)) / np.maximum(np.abs(np.asarray(g_j)), 1.0)))
        assert dll < 1e-5, f"Point {k} Gate 1 |dLL|={dll:.3e}"
        assert dg < 1e-5, f"Point {k} Gate 1 max_rel_dG={dg:.3e}"

    # Verify finite-difference gradient check via `meganuts.check_grad_vs_fd`
    def cand_vg(z: np.ndarray) -> tuple[float, np.ndarray]:
        lp_1, gz_1 = mk.eval_batch(z.reshape(1, 8), u_map, L_chol)
        return float(lp_1[0]), gz_1[0]

    # Central FD with eps=1e-4 (appropriate for float32 pre-contracted scratch_q4)
    fd = meganuts.check_grad_vs_fd(cand_vg, z_pts[:2], eps=1e-4, tol=5e-4)
    assert fd["pass"], fd

    # Multi-threaded CPU NUTS smoke test (2 chains x 8 samples -> finite physical bounds, 0 divergences)
    out = mk.run_nuts(u_map, L_chol, n_chains=2, n_warmup=5, n_samples=8, eps0=0.4, seed=7)
    assert out["chains"].shape == (2, 8, 8)
    assert np.all(np.isfinite(out["chains"]))
    assert out["n_div"] == 0


@pytest.mark.parity
def test_wb_mond3d_meganuts_cpu_mirror_gate0_map_and_nuts(tmp_path: Path):
    """Verify 7D MOND `GaiaWbMond3DModel<false|true>` matches JAX FP64 (<1e-5), MAP, lnZ, and runs CPU NUTS."""
    df = generate_synthetic_dataset(n_pairs=64, seed=91)
    spec_base = RunSpec(
        name="mk3d_parity",
        model_family="mond3d_fixed_theory",
        likelihood="mond3d_bspline",
        gravity_theory="qumond_mls",
        g_ext_over_a0=1.8,
        sampler="cpp-cpu-nuts",
        mond3d_orbits=512,
    )
    packed = pack_catalog_for_spec(df, spec_base, n_orbits=16_384, n_triple_draws=4_096)
    build = compile_mond3d_cpu_megakernel(out_so=tmp_path / "libwb_mond3d_cpu.so")

    for free_a0 in (False, True):
        mf = "mond3d_free_a0" if free_a0 else "mond3d_fixed_theory"
        sp = spec_base.model_copy(update={"model_family": mf})
        _, lp_u_jax = build_log_posterior(packed, sp)
        vg_jax = jax.jit(jax.value_and_grad(lp_u_jax))

        lp_norm = TOTAL_PRIOR_LOG_NORM if free_a0 else _LOG_NORM_MOND3D_FIXED
        mk = WbMond3DCpuMegakernel(build.so_path, packed, lp_norm, free_a0=free_a0, ag_trip_fixed=1.0)
        mi = compute_map_and_whitening_megakernel(mk, model_family=mf)
        u_map, L_chol = mi["u_map"], mi["L_chol"]
        dim = 8 if free_a0 else 7

        rng = np.random.default_rng(20261207 + int(free_a0))
        z_pts = rng.normal(0.0, 1.0, size=(6, dim))
        lp_c, gz_c = mk.eval_batch(z_pts, u_map, L_chol)
        for k in range(len(z_pts)):
            v_j, g_j = vg_jax(jnp.asarray(u_map + L_chol @ z_pts[k], dtype=jnp.float64))
            g_z_j = L_chol.T @ np.asarray(g_j, dtype=np.float64)
            assert abs(float(lp_c[k]) - float(v_j)) < 1e-5
            assert float(np.max(np.abs(gz_c[k] - g_z_j) / np.maximum(np.abs(g_z_j), 1.0))) < 1e-5

        ev_mk = compute_marginal_lnz_megakernel(mk, u_map, L_chol, n_draws=256, seed=13)
        ev_jx = compute_marginal_lnz(lp_u_jax, u_map, L_chol, n_draws=256, seed=13)
        assert abs(ev_mk["lnz_is"] - ev_jx["lnz_is"]) < 1e-3

        out = mk.run_nuts(u_map, L_chol, n_chains=2, n_warmup=5, n_samples=8, eps0=0.4, seed=7)
        assert out["chains"].shape == (2, 8, dim)
        assert np.all(np.isfinite(out["chains"]))
        assert out["n_div"] == 0

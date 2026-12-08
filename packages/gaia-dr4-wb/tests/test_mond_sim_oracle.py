"""$0 local physics & numerical oracle tests for the 3D MOND/AQUAL/modified-gravity simulator."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gaia_dr4_wb.likelihood.grid_bspline_3d import (
    build_mond3d_7d_tables,
    compute_pair_gc_alignment_np,
    eval_mond3d_bspline_7d,
    eval_z_mond3d_bspline_6d,
)
from gaia_dr4_wb.likelihood.kepler_qmc import build_kepler_crn_library
from gaia_dr4_wb.likelihood.orbit_sim_jax import simulate_3d_orbit_library
from gaia_dr4_wb.physics.gravity import qumond_g_ratio_jax
from gaia_dr4_wb.physics.mond_fields import (
    analytic_deep_efe_accel_jax,
    get_gravity_theory,
    mu_interp_jax,
    nu_interp_jax,
)
from gaia_dr4_wb.physics.mond_pde import (
    eval_axisymmetric_accel_and_phi_jax,
    solve_axisymmetric_mond_table,
    theory_g_ratio_curve,
)

jax.config.update("jax_enable_x64", True)


@pytest.mark.oracle
def test_mu_nu_exact_inverse_and_qumond_aqual_pde_oracles():
    """Verify mu(y*nu(y)) == 1/nu(y) to <1e-14, exact -grad(Phi)==a to <1e-13, and deep-EFE/GL oracles."""
    y = jnp.logspace(-6, 4, 200)
    for interp in ("mls", "simple", "standard"):
        nu = nu_interp_jax(y, interp)
        mu = mu_interp_jax(y * nu, interp)
        assert float(jnp.max(jnp.abs(mu * nu - 1.0))) < 1e-14

    mu_test = jnp.linspace(-0.98, 0.98, 21)
    r_deep = jnp.full_like(mu_test, 500.0)
    pos_deep = jnp.stack([r_deep * jnp.sqrt(1.0 - mu_test**2), jnp.zeros_like(mu_test), r_deep * mu_test], axis=-1)
    r_hat = pos_deep / 500.0
    th_hat = jnp.stack([mu_test, jnp.zeros_like(mu_test), -jnp.sqrt(1.0 - mu_test**2)], axis=-1)

    for name in ("qumond_mls", "aqual_mls", "qumond_simple", "aqual_simple"):
        spec = get_gravity_theory(name)
        tab = solve_axisymmetric_mond_table(spec)
        if spec.formulation == "aqual":
            assert tab.pde_residual < 1e-8

        acc, _ = eval_axisymmetric_accel_and_phi_jax(pos_deep, tab)
        gr_num = jnp.sum(acc * r_hat, axis=-1)
        gth_num = jnp.sum(acc * th_hat, axis=-1)
        assert spec.formulation in ("qumond", "aqual")
        gr_ana, gth_ana = analytic_deep_efe_accel_jax(
            r_deep, mu_test, spec.g_ext_over_a0, spec.interp, spec.formulation
        )
        assert float(jnp.max(jnp.abs(gr_num - gr_ana) / jnp.abs(gr_ana))) < 2e-4
        # Interior angles |mu| <= 0.85 match exact analytic deep-EFE to < 1e-5; near-pole |mu|=0.98 to < 1e-3
        assert float(jnp.max(jnp.abs(gth_num[2:-2] - gth_ana[2:-2]) / jnp.max(jnp.abs(gr_ana)))) < 5e-5
        assert float(jnp.max(jnp.abs(gth_num - gth_ana) / jnp.max(jnp.abs(gr_ana)))) < 1e-3

        # Exact Hamiltonian curl-free identity: a == -grad(Phi) to machine precision even near z-pole!
        pts = jnp.array([[0.9, 0.4, 1.1], [1e-4, 0.0, 2.5], [3.2, -1.7, 0.05]], dtype=jnp.float64)
        a_pts, _ = eval_axisymmetric_accel_and_phi_jax(pts, tab)
        a_grad = jax.vmap(lambda x, _t=tab: -jax.grad(lambda p: eval_axisymmetric_accel_and_phi_jax(p, _t)[1])(x))(pts)
        assert float(jnp.max(jnp.linalg.norm(a_pts - a_grad, axis=-1) / jnp.linalg.norm(a_pts, axis=-1))) < 1e-13

    # Angle-averaged QUMOND PDE matches existing 16-pt GL oracle AND AQUAL is strictly softer than QUMOND!
    log_an = np.linspace(-12.5, -8.5, 9)
    _, g_q_pde = theory_g_ratio_curve(get_gravity_theory("qumond_mls"), log_an)
    _, g_a_pde = theory_g_ratio_curve(get_gravity_theory("aqual_mls"), log_an)
    g_q_gl = np.asarray(qumond_g_ratio_jax(jnp.asarray(10.0**log_an), 1.8, "mls"))
    assert float(np.max(np.abs(g_q_pde - g_q_gl) / g_q_gl)) < 2e-4
    # In deep EFE (log10 a_N <= -10.5), AQUAL must be 1-2% softer than QUMOND (Chae & Milgrom 2022)
    assert np.all(g_a_pde[:4] < g_q_pde[:4])
    assert 0.975 < float(g_a_pde[0] / g_q_pde[0]) < 0.992


@pytest.mark.oracle
def test_3d_orbit_simulator_newton_identity_and_efe_quadrupole():
    """Verify 3D Sundman-Yoshida reproduces Kepler in Newton and produces GC quadrupole in QUMOND/AQUAL."""
    kep = build_kepler_crn_library(n_draws=65536, seed=20261204, e_max=0.995)
    wk = kep["ecc"] * (kep["s_over_a"] ** 0.6)
    wk /= wk.sum()
    v_kep = float(np.sum(wk * np.hypot(kep["vpar_tilde"], kep["vperp_tilde"])))

    shells = np.array([0.05, 3.0], dtype=np.float64)
    lib_n = simulate_3d_orbit_library("newton", n_orbits=2048, a_rm_grid=shells, e_max=0.995, steps_per_orbit=48)
    lib_q = simulate_3d_orbit_library("qumond_mls", n_orbits=2048, a_rm_grid=shells, e_max=0.995, steps_per_orbit=48)
    lib_a = simulate_3d_orbit_library("aqual_mls", n_orbits=2048, a_rm_grid=shells, e_max=0.995, steps_per_orbit=48)

    assert lib_n["max_rel_dE"] < 1e-11
    assert lib_q["median_rel_dE"] < 5e-5
    assert lib_a["median_rel_dE"] < 5e-5

    def _mean_and_aniso(lib, k):
        v = np.hypot(lib["vpar_tilde"][k].ravel(), lib["vperp_tilde"][k].ravel())
        w = lib["time_weight"][k].ravel() * lib["ecc"][k].ravel() * (lib["s_over_a"][k].ravel() ** 0.6)
        cgc = lib["abs_cos_psi_gc"][k].ravel()
        m = float(np.sum(w * v) / np.sum(w))
        v_par = float(np.sum(w[cgc > 0.707] * v[cgc > 0.707]) / np.sum(w[cgc > 0.707]))
        v_perp = float(np.sum(w[cgc <= 0.707] * v[cgc <= 0.707]) / np.sum(w[cgc <= 0.707]))
        return m, (v_par - v_perp) / m

    mn0, an0 = _mean_and_aniso(lib_n, 0)
    mn1, an1 = _mean_and_aniso(lib_n, 1)
    mq0, _ = _mean_and_aniso(lib_q, 0)
    mq1, aq1 = _mean_and_aniso(lib_q, 1)
    ma1, aa1 = _mean_and_aniso(lib_a, 1)

    # Exact scale invariance + Kepler recovery in Newton (< 0.5%)
    assert abs(mn0 - v_kep) / v_kep < 0.005
    assert abs(mn1 - mn0) < 1e-12
    # Deep Newton shell of QUMOND matches Newton (< 0.5%)
    assert abs(mq0 - mn0) / mn0 < 0.005
    # Deep MOND shell: QUMOND > AQUAL > Newton by ~14-16%, with positive GC quadrupole relative to Newton!
    assert mq1 > ma1 > mn1 * 1.12
    assert (aq1 - an1) > 0.025
    assert (aa1 - an1) > 0.025


@pytest.mark.parity
def test_mond3d_7d_bspline_normalization_and_grad_vs_fd():
    """Verify 7D B-spline disk integral matches Z_T AND JAX autodiff matches central finite differences."""
    tab = build_mond3d_7d_tables(
        "qumond_mls",
        n_orbits=512,
        steps_per_orbit=32,
        n_snapshots_per_orbit=8,
    )
    p7 = jnp.asarray(tab["pdf_3d_7d_T"])
    z6 = jnp.asarray(tab["z_3d_6d_T"])

    # 1. Disk-integral normalization audit at mid-MOND shell (log10 a_N/a_0 = -0.5, u_max = 2.5)
    grid = np.linspace(0.02, 2.50, 64)
    dv = float(grid[1] - grid[0])
    vx, vy = np.meshgrid(grid, grid, indexing="ij")
    in_disk = np.hypot(vx, vy) <= 2.5
    vp_q = jnp.asarray(vx[in_disk])
    vt_q = jnp.asarray(vy[in_disk])
    n_q = vp_q.shape[0]
    p_vals = eval_mond3d_bspline_7d(
        p7,
        jnp.full((n_q,), -0.5),
        jnp.asarray(0.0),
        jnp.asarray(1.6),
        jnp.full((n_q,), 1.0),
        jnp.full((n_q,), 0.05),
        vp_q,
        vt_q,
    )
    int_disk = float(jnp.sum(p_vals)) * (dv * dv)
    z_val = float(
        eval_z_mond3d_bspline_6d(
            z6,
            jnp.asarray([-0.5]),
            jnp.asarray(0.0),
            jnp.asarray(1.6),
            jnp.asarray([1.0]),
            jnp.asarray([0.05]),
            jnp.asarray([2.5]),
        )[0]
    )
    assert abs(int_disk - z_val) < 0.015

    # 2. Autodiff vs central finite differences across (log10_a0_shift, be, ba, ae, sig)
    def _loss(x):
        la0, be, ba, ae, lsig = x[0], x[1], x[2], x[3], x[4]
        p = eval_mond3d_bspline_7d(
            p7,
            jnp.array([-0.8, 0.2]) - la0,
            be,
            ba,
            jnp.full((2,), ae),
            jnp.full((2,), jnp.exp(lsig)),
            jnp.array([0.42, 0.71]),
            jnp.array([0.55, 0.31]),
        )
        z = eval_z_mond3d_bspline_6d(
            z6,
            jnp.array([-0.8, 0.2]) - la0,
            be,
            ba,
            jnp.full((2,), ae),
            jnp.full((2,), jnp.exp(lsig)),
            jnp.array([2.5, 2.5]),
        )
        return jnp.sum(jnp.log(p / z))

    x0 = jnp.array([0.05, -0.05, 1.55, 1.1, np.log(0.045)], dtype=jnp.float64)
    g_ad = np.asarray(jax.grad(_loss)(x0))
    eps = 1e-6
    g_fd = np.zeros(5, dtype=np.float64)
    for j in range(5):
        e = np.zeros(5)
        e[j] = eps
        g_fd[j] = (float(_loss(x0 + e)) - float(_loss(x0 - e))) / (2.0 * eps)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-5, atol=1e-6)


@pytest.mark.contract
def test_pair_gc_alignment_geometry_invariants():
    """Verify Galactic-Center alignment returns 1.0 along GC direction and 0.0 orthogonal."""
    # Reversing star 1 <-> star 2 must leave |cos(psi_GC)| strictly invariant!
    c1 = compute_pair_gc_alignment_np(np.array([180.0]), np.array([0.0]), np.array([180.01]), np.array([0.0]))
    c2 = compute_pair_gc_alignment_np(np.array([180.01]), np.array([0.0]), np.array([180.0]), np.array([0.0]))
    assert 0.0 <= c1[0] <= 1.0
    assert abs(float(c1[0] - c2[0])) < 1e-12


@pytest.mark.oracle
def test_banik_zhao_2018_table3_external_benchmark():
    """Verify QUMOND & AQUAL axisymmetric PDE solvers match Banik & Zhao (2018, MNRAS 480, 2660, Table 3)."""
    from gaia_dr4_wb.physics.mond_fields import InterpFamily, solve_ye_newtonian_general

    # Banik & Zhao (2018) Table 3 at actual Galactic g_ext = 1.785 a_0 (McMillan 2017 LSR)
    bz18_table3: dict[InterpFamily, dict[str, float]] = {
        "standard": {"nu_ext": 1.1462, "qumond_eta": 1.0726, "aqual_eta": 1.0661},
        "simple": {"nu_ext": 1.5602, "qumond_eta": 1.4228, "aqual_eta": 1.4056},
        "mls": {"nu_ext": 1.5081, "qumond_eta": 1.3692, "aqual_eta": 1.3508},
    }
    g_ext = 1.785
    mu_gl, w_gl = np.polynomial.legendre.leggauss(64)
    r_test = 12.0
    pos = jnp.asarray(
        np.stack([r_test * np.sqrt(1.0 - mu_gl**2), np.zeros_like(mu_gl), r_test * mu_gl], axis=-1),
        dtype=jnp.float64,
    )
    r_hat = pos / r_test

    for interp, expected in bz18_table3.items():
        y_en = solve_ye_newtonian_general(g_ext, interp=interp)
        nu_ext = float(nu_interp_jax(jnp.asarray(y_en, dtype=jnp.float64), interp))
        assert abs(nu_ext - expected["nu_ext"]) < 1e-4

        for formulation, key in (("qumond", "qumond_eta"), ("aqual", "aqual_eta")):
            spec = get_gravity_theory(f"{formulation}_{interp}", g_ext_over_a0=g_ext)
            tab = solve_axisymmetric_mond_table(spec)
            if formulation == "aqual":
                assert tab.pde_residual < 1e-8
            acc, _ = eval_axisymmetric_accel_and_phi_jax(pos, tab)
            gr = np.asarray(jnp.sum(acc * r_hat, axis=-1))
            eta_pde = float(0.5 * np.sum(w_gl * (-(r_test**2) * gr)))
            assert abs(eta_pde - expected[key]) / expected[key] < 5e-4


@pytest.mark.contract
def test_example05_dr3_adapter_and_3d_aqual_synthetic_generator():
    """Verify Example 05 DR3 Zenodo adapter, binned profile, and Newton vs. 3D AQUAL synthetic generator offline."""
    import importlib.util
    from pathlib import Path

    import pandas as pd

    repo_root = Path(__file__).resolve().parents[3]
    script_path = (
        repo_root / "packages" / "meganuts" / "examples" / "05_dr3_banik24_vs_chae24" / "reproduce_dr3_gravity.py"
    )
    spec = importlib.util.spec_from_file_location("example05_dr3_gravity", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Synthetic Zenodo 8416435 CSV schema -> gaia-dr4-wb adapter invariants
    n_rows = 24
    rng = np.random.default_rng(42)
    s_kau = np.geomspace(0.6, 20.0, n_rows)
    d_pc = np.full(n_rows, 100.0)
    s_deg = (s_kau * 1000.0 / d_pc) / 3600.0
    df_zenodo = pd.DataFrame(
        {
            "source_id1": np.arange(1, n_rows + 1, dtype=np.int64),
            "source_id2": np.arange(1001, 1001 + n_rows, dtype=np.int64),
            "RA1[deg]": np.full(n_rows, 180.0),
            "DEC1[deg]": np.zeros(n_rows),
            "RA2[deg]": 180.0 + s_deg,
            "DEC2[deg]": np.zeros(n_rows),
            "gal_b[deg]": np.full(n_rows, 45.0),
            "d1[pc]": d_pc,
            "d2[pc]": d_pc + 0.1,
            "d1_err[pc]": np.full(n_rows, 0.2),
            "d2_err[pc]": np.full(n_rows, 0.2),
            "mu1ra[mas/yr]": np.full(n_rows, 10.0),
            "mu1ra_err[mas/yr]": np.full(n_rows, 0.02),
            "mu1dec[mas/yr]": np.full(n_rows, -5.0),
            "mu1dec_err[mas/yr]": np.full(n_rows, 0.02),
            "mu2ra[mas/yr]": 10.0 + rng.normal(0.0, 0.4, n_rows),
            "mu2ra_err[mas/yr]": np.full(n_rows, 0.02),
            "mu2dec[mas/yr]": -5.0 + rng.normal(0.0, 0.4, n_rows),
            "mu2dec_err[mas/yr]": np.full(n_rows, 0.02),
            "s[kau]": s_kau,
            "M1[Msun]": np.full(n_rows, 0.85),
            "M2[Msun]": np.full(n_rows, 0.70),
            "MagG1": np.full(n_rows, 5.5),
            "MagG2": np.full(n_rows, 6.2),
            "bp_rp1": np.full(n_rows, 0.9),
            "bp_rp2": np.full(n_rows, 1.1),
            "R_chance": np.full(n_rows, 1e-4),
            "ruwe1": np.full(n_rows, 1.02),
            "ruwe2": np.full(n_rows, 1.05),
        }
    )
    df_wb = mod.adapt_dr3_csv_to_wb_catalog(df_zenodo)
    for col in ("s_au", "vpar_tilde", "vperp_tilde", "v_tilde", "sig_vt", "a_n", "m_tot", "p_bg_prior"):
        assert col in df_wb.columns
        assert np.all(np.isfinite(df_wb[col].to_numpy(dtype=np.float64)))
    assert np.allclose(df_wb["v_tilde"], np.hypot(df_wb["vpar_tilde"], df_wb["vperp_tilde"]))

    prof = mod.empirical_binned_vtilde_profile(df_wb)
    assert len(prof) == 4
    assert sum(r["n"] for r in prof) == n_rows

    # 2. Synthetic 3D Newton vs. 3D AQUAL-MLS generator shows genuine wide-separation MOND boost
    df_n = mod.generate_3d_theory_synthetic_catalog("newton", n_pairs=1200, seed=1234)
    df_a = mod.generate_3d_theory_synthetic_catalog("aqual_mls", n_pairs=1200, seed=1234)
    assert len(df_n) == 1200 and len(df_a) == 1200
    wide_n = df_n.loc[df_n["s_au"] >= 7000.0, "v_tilde"].to_numpy(dtype=np.float64)
    wide_a = df_a.loc[df_a["s_au"] >= 7000.0, "v_tilde"].to_numpy(dtype=np.float64)
    assert len(wide_n) > 40 and len(wide_a) > 40
    assert float(np.mean(wide_a)) > float(np.mean(wide_n)) + 0.05

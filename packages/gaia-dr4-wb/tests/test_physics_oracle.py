"""Oracle & <1e-14 legacy parity tests for `gaia_dr4_wb.physics`."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from gaia_dr4_wb.physics import (
    compute_pair_kinematics,
    estimate_ms_mass,
    gaia_extinction_from_a550,
    icrs_to_gal_ecl,
    qumond_g_ratio_jax,
    velocity_boost_from_alpha_grav,
)


@pytest.mark.oracle
def test_3d_perspective_comoving_exact_cancellation():
    """Two stars moving with identical 3D space velocity vector must yield v_sky == 0 to machine precision."""
    ra = np.array([120.0, 120.05])
    dec = np.array([45.0, 45.02])
    d_pc = 100.0
    plx = np.array([10.0, 10.0])
    # Common 3D Cartesian velocity [km/s]
    v3 = np.array([35.0, -22.0, 18.0])
    from gaia_dr4_wb.physics import K_PM_KMS, sky_triad

    r, era, edec = sky_triad(ra, dec)
    rv = r @ v3
    fac = K_PM_KMS * (d_pc / 1000.0)
    pmra = (era @ v3) / fac
    pmdec = (edec @ v3) / fac

    kin = compute_pair_kinematics(
        ra[0:1],
        dec[0:1],
        plx[0:1],
        np.array([0.02]),
        pmra[0:1],
        np.array([0.02]),
        pmdec[0:1],
        np.array([0.02]),
        np.array([0.0]),
        rv[0:1],
        np.array([0.2]),
        ra[1:2],
        dec[1:2],
        plx[1:2],
        np.array([0.02]),
        pmra[1:2],
        np.array([0.02]),
        pmdec[1:2],
        np.array([0.02]),
        np.array([0.0]),
        rv[1:2],
        np.array([0.2]),
        np.array([1.0]),
        np.array([0.8]),
    )
    assert abs(float(kin["v_sky"][0])) < 1e-13
    assert abs(float(kin["drv_corr"][0])) < 1e-13


@pytest.mark.oracle
def test_qumond_lut_vs_16pt_gauss_legendre_oracle():
    an = jnp.asarray(10.0 ** np.linspace(-13.5, -6.5, 40), dtype=jnp.float64)
    g_gl = qumond_g_ratio_jax(an, g_ext_over_a0=1.8, interp="mls")
    boost_lut = velocity_boost_from_alpha_grav(an, jnp.asarray(1.0, dtype=jnp.float64), g_ext_over_a0=1.8, interp="mls")
    np.testing.assert_allclose(np.asarray(boost_lut**2), np.asarray(g_gl), rtol=1e-5, atol=1e-6)
    # Newtonian limit alpha_grav=0 -> boost == 1.0 identically
    b0 = velocity_boost_from_alpha_grav(an, jnp.asarray(0.0, dtype=jnp.float64))
    np.testing.assert_allclose(np.asarray(b0), 1.0, rtol=0.0, atol=1e-15)


@pytest.mark.parity
def test_bit_exact_parity_with_legacy_wb_physics_and_dust():
    repo_root = Path(__file__).resolve().parents[3]
    p_phys = repo_root / "spikes" / "gaia-dr4-wide-binaries" / "wb_physics.py"
    p_dust = repo_root / "spikes" / "gaia-dr4-wide-binaries" / "dust_3d.py"
    if not p_phys.exists() or not p_dust.exists():
        pytest.skip("Legacy spike modules not present")

    sp1 = importlib.util.spec_from_file_location("leg_wb_phys", p_phys)
    leg_phys = importlib.util.module_from_spec(sp1)
    sp1.loader.exec_module(leg_phys)

    sp2 = importlib.util.spec_from_file_location("leg_dust", p_dust)
    leg_dust = importlib.util.module_from_spec(sp2)
    sp2.loader.exec_module(leg_dust)

    mgs = np.linspace(1.5, 13.5, 25)
    np.testing.assert_allclose(estimate_ms_mass(mgs, model="mamajek_v1"), leg_phys.mass_from_mg(mgs), atol=1e-15)
    np.testing.assert_allclose(estimate_ms_mass(mgs, model="eem2022"), leg_phys.mass_from_mg_eem2022(mgs), atol=1e-15)

    ra = np.array([10.0, 185.0, 312.5])
    dec = np.array([-60.0, 22.0, 71.0])
    for a, b in zip(icrs_to_gal_ecl(ra, dec), leg_phys.icrs_to_gal_ecl(ra, dec), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-14)

    a550 = np.array([0.0, 0.05, 0.25, 0.80])
    bprp = np.array([0.4, 0.9, 1.8, 3.0])
    ag_n, eb_n = gaia_extinction_from_a550(a550, bprp)
    ag_o, eb_o = leg_dust.gaia_extinction_from_a550(a550, bprp)
    np.testing.assert_allclose(ag_n, ag_o, atol=1e-15)
    np.testing.assert_allclose(eb_n, eb_o, atol=1e-15)

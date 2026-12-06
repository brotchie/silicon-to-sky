"""Oracle & <1e-14 legacy parity tests for `gaia_dr4_wb.physics`."""

from __future__ import annotations

import json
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
def test_bit_exact_parity_with_frozen_physics_golden():
    fixture_path = Path(__file__).resolve().parent / "fixtures" / "physics_golden.json"
    golden = json.loads(fixture_path.read_text(encoding="utf-8"))

    mgs = np.asarray(golden["mgs"], dtype=np.float64)
    np.testing.assert_allclose(estimate_ms_mass(mgs, model="mamajek_v1"), golden["mass_mamajek_v1"], atol=1e-14)
    np.testing.assert_allclose(estimate_ms_mass(mgs, model="eem2022"), golden["mass_eem2022"], atol=1e-14)

    ra = np.asarray(golden["ra"], dtype=np.float64)
    dec = np.asarray(golden["dec"], dtype=np.float64)
    for a, b in zip(icrs_to_gal_ecl(ra, dec), golden["gal_ecl"], strict=True):
        np.testing.assert_allclose(a, b, atol=1e-13)

    a550 = np.asarray(golden["a550"], dtype=np.float64)
    bprp = np.asarray(golden["bprp"], dtype=np.float64)
    ag_n, eb_n = gaia_extinction_from_a550(a550, bprp)
    np.testing.assert_allclose(ag_n, golden["ag"], atol=1e-14)
    np.testing.assert_allclose(eb_n, golden["ebprp"], atol=1e-14)

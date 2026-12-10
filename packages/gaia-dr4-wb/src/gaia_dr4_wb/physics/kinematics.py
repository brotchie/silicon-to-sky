"""Exact 3D spherical perspective geometry, sky-plane pair-frame kinematics, and Keplerian orbit simulator."""

from __future__ import annotations

import numpy as np

from .constants import AU_M, DEG2RAD, GM_SUN, K_PM_KMS, PC_M

_R_ICRS_TO_GAL = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669],
    ],
    dtype=np.float64,
)

_EPS_RAD = (84381.406 / 3600.0) * DEG2RAD
_R_ICRS_TO_ECL = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, np.cos(_EPS_RAD), np.sin(_EPS_RAD)],
        [0.0, -np.sin(_EPS_RAD), np.cos(_EPS_RAD)],
    ],
    dtype=np.float64,
)


def sky_triad(ra_deg: np.ndarray, dec_deg: np.ndarray):
    """Return orthonormal ICRS sky triad `(r_hat, e_ra, e_dec)`, each shape `(..., 3)`."""
    ra = np.asarray(ra_deg, dtype=np.float64) * DEG2RAD
    dec = np.asarray(dec_deg, dtype=np.float64) * DEG2RAD
    cos_ra, sin_ra = np.cos(ra), np.sin(ra)
    cos_dec, sin_dec = np.cos(dec), np.sin(dec)
    r_hat = np.stack([cos_dec * cos_ra, cos_dec * sin_ra, sin_dec], axis=-1)
    e_ra = np.stack([-sin_ra, cos_ra, np.zeros_like(ra)], axis=-1)
    e_dec = np.stack([-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec], axis=-1)
    return r_hat, e_ra, e_dec


def icrs_to_gal_ecl(ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert ICRS `(ra, dec)` [deg] -> Galactic `(l, b)` and Ecliptic `(lon, lat)` [deg]."""
    ra = np.asarray(ra_deg, dtype=np.float64) * DEG2RAD
    dec = np.asarray(dec_deg, dtype=np.float64) * DEG2RAD
    cd = np.cos(dec)
    xyz = np.vstack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])
    gal = _R_ICRS_TO_GAL @ xyz
    ecl = _R_ICRS_TO_ECL @ xyz
    l_deg = np.degrees(np.arctan2(gal[1], gal[0])) % 360.0
    b_deg = np.degrees(np.arcsin(np.clip(gal[2], -1.0, 1.0)))
    el_deg = np.degrees(np.arctan2(ecl[1], ecl[0])) % 360.0
    eb_deg = np.degrees(np.arcsin(np.clip(ecl[2], -1.0, 1.0)))
    return l_deg, b_deg, el_deg, eb_deg


def compute_pair_kinematics(
    ra1_deg: np.ndarray,
    dec1_deg: np.ndarray,
    plx1_mas: np.ndarray,
    plx1_err: np.ndarray,
    pmra1_masyr: np.ndarray,
    pmra1_err: np.ndarray,
    pmdec1_masyr: np.ndarray,
    pmdec1_err: np.ndarray,
    pm_corr1: np.ndarray,
    rv1_kms: np.ndarray,
    rv1_err: np.ndarray,
    ra2_deg: np.ndarray,
    dec2_deg: np.ndarray,
    plx2_mas: np.ndarray,
    plx2_err: np.ndarray,
    pmra2_masyr: np.ndarray,
    pmra2_err: np.ndarray,
    pmdec2_masyr: np.ndarray,
    pmdec2_err: np.ndarray,
    pm_corr2: np.ndarray,
    rv2_kms: np.ndarray,
    rv2_err: np.ndarray,
    mass1_msun: np.ndarray,
    mass2_msun: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute exact perspective-corrected pair-frame `(v_par, v_perp)`, `drv_corr`, covariance, and `v_tilde`."""
    r1, era1, edec1 = sky_triad(ra1_deg, dec1_deg)
    r2, era2, edec2 = sky_triad(ra2_deg, dec2_deg)

    w_plx1 = 1.0 / np.maximum(plx1_err, 1e-6) ** 2
    w_plx2 = 1.0 / np.maximum(plx2_err, 1e-6) ** 2
    plx_sys = (w_plx1 * plx1_mas + w_plx2 * plx2_mas) / (w_plx1 + w_plx2)
    plx_sys_err = 1.0 / np.sqrt(w_plx1 + w_plx2)
    d_pc = 1000.0 / plx_sys

    chord = np.linalg.norm(r2 - r1, axis=-1)
    sin_half_theta = np.clip(0.5 * chord, 0.0, 1.0)
    theta_rad = 2.0 * np.arcsin(sin_half_theta)
    theta_arcsec = theta_rad * (180.0 * 3600.0 / np.pi)
    s_au = d_pc * (PC_M / AU_M) * chord

    r_sum = r1 + r2
    r_m = r_sum / np.linalg.norm(r_sum, axis=-1, keepdims=True)
    u_par = (r2 - r1) / np.maximum(chord[..., None], 1e-15)
    u_perp = np.cross(r_m, u_par)
    u_perp = u_perp / np.maximum(np.linalg.norm(u_perp, axis=-1, keepdims=True), 1e-15)

    fac = K_PM_KMS * (d_pc / 1000.0)
    rv1 = np.asarray(rv1_kms, dtype=np.float64)
    rv2 = np.asarray(rv2_kms, dtype=np.float64)
    rv1e = np.asarray(rv1_err, dtype=np.float64)
    rv2e = np.asarray(rv2_err, dtype=np.float64)
    ok_rv1 = np.isfinite(rv1) & np.isfinite(rv1e) & (rv1e > 0.0)
    ok_rv2 = np.isfinite(rv2) & np.isfinite(rv2e) & (rv2e > 0.0)
    w_rv1 = np.where(ok_rv1, 1.0 / np.maximum(np.where(ok_rv1, rv1e, 1.0), 1e-4) ** 2, 0.0)
    w_rv2 = np.where(ok_rv2, 1.0 / np.maximum(np.where(ok_rv2, rv2e, 1.0), 1e-4) ** 2, 0.0)
    w_rv_sum = w_rv1 + w_rv2
    has_any_rv = w_rv_sum > 0.0
    rv_sys = np.where(
        has_any_rv,
        (w_rv1 * np.where(ok_rv1, rv1, 0.0) + w_rv2 * np.where(ok_rv2, rv2, 0.0)) / np.where(has_any_rv, w_rv_sum, 1.0),
        0.0,
    )
    # When neither star has a measured RV, propagate a conservative 35 km/s Galactic disk RV prior
    rv_sys_err = np.where(has_any_rv, 1.0 / np.sqrt(np.where(has_any_rv, w_rv_sum, 1.0)), 35.0)

    vtan1 = (fac * pmra1_masyr)[..., None] * era1 + (fac * pmdec1_masyr)[..., None] * edec1
    vtan2 = (fac * pmra2_masyr)[..., None] * era2 + (fac * pmdec2_masyr)[..., None] * edec2

    dpm_ra = pmra2_masyr - pmra1_masyr
    dpm_dec = pmdec2_masyr - pmdec1_masyr
    v_sky_raw = fac * np.hypot(dpm_ra, dpm_dec)

    dv_tan_3d = vtan2 - vtan1
    v_par = np.einsum("...i,...i->...", dv_tan_3d, u_par) + rv_sys * chord
    v_perp = np.einsum("...i,...i->...", dv_tan_3d, u_perp)
    v_sky = np.hypot(v_par, v_perp)

    cos_half_theta = np.sqrt(np.maximum(0.0, 1.0 - sin_half_theta**2))
    both_rv = ok_rv1 & ok_rv2
    drv_corr = np.where(
        both_rv,
        (rv2 - rv1) * cos_half_theta + np.einsum("...i,...i->...", dv_tan_3d, r_m),
        np.nan,
    )
    drv_err = np.where(both_rv, np.hypot(rv1e, rv2e) * cos_half_theta, np.nan)

    def _star_cov_in_uv(era, edec, sig_ra, sig_dec, rho):
        a11 = np.einsum("...i,...i->...", era, u_par) * fac
        a12 = np.einsum("...i,...i->...", edec, u_par) * fac
        a21 = np.einsum("...i,...i->...", era, u_perp) * fac
        a22 = np.einsum("...i,...i->...", edec, u_perp) * fac
        c_rr = sig_ra**2
        c_dd = sig_dec**2
        c_rd = np.clip(rho, -0.999, 0.999) * sig_ra * sig_dec
        v11 = a11 * a11 * c_rr + 2.0 * a11 * a12 * c_rd + a12 * a12 * c_dd
        v22 = a21 * a21 * c_rr + 2.0 * a21 * a22 * c_rd + a22 * a22 * c_dd
        v12 = a11 * a21 * c_rr + (a11 * a22 + a12 * a21) * c_rd + a12 * a22 * c_dd
        return v11, v22, v12

    v11_1, v22_1, v12_1 = _star_cov_in_uv(era1, edec1, pmra1_err, pmdec1_err, pm_corr1)
    v11_2, v22_2, v12_2 = _star_cov_in_uv(era2, edec2, pmra2_err, pmdec2_err, pm_corr2)
    cov_par_par = v11_1 + v11_2 + (rv_sys_err * chord) ** 2
    cov_perp_perp = v22_1 + v22_2
    cov_par_perp = v12_1 + v12_2

    v_sky_safe = np.maximum(v_sky, 1e-12)
    var_along_v = ((v_par**2) * cov_par_par + 2.0 * v_par * v_perp * cov_par_perp + (v_perp**2) * cov_perp_perp) / (
        v_sky_safe**2
    )
    sigma_v_sky = np.sqrt(np.maximum(var_along_v, 0.0))
    sigma_v_sky_rms = np.sqrt(0.5 * np.maximum(cov_par_par + cov_perp_perp, 0.0))

    m_tot = np.asarray(mass1_msun, dtype=np.float64) + np.asarray(mass2_msun, dtype=np.float64)
    s_m = np.maximum(s_au * AU_M, 1.0)
    v_circ = np.sqrt(GM_SUN * m_tot / s_m) / 1000.0
    a_n = GM_SUN * m_tot / (s_m**2)
    v_tilde = v_sky / v_circ
    v_tilde_raw = v_sky_raw / v_circ

    return {
        "d_pc": d_pc,
        "plx_sys": plx_sys,
        "plx_sys_err": plx_sys_err,
        "theta_arcsec": theta_arcsec,
        "s_au": s_au,
        "m_tot": m_tot,
        "v_par": v_par,
        "v_perp": v_perp,
        "v_sky": v_sky,
        "v_sky_raw": v_sky_raw,
        "sigma_v_sky": sigma_v_sky,
        "sigma_v_sky_rms": sigma_v_sky_rms,
        "sig_v_par": np.sqrt(np.maximum(cov_par_par, 0.0)),
        "sig_v_perp": np.sqrt(np.maximum(cov_perp_perp, 0.0)),
        "drv_corr": drv_corr,
        "drv_err": drv_err,
        "v_circ": v_circ,
        "a_n": a_n,
        "v_tilde": v_tilde,
        "v_tilde_raw": v_tilde_raw,
    }


def solve_kepler(mean_anom: np.ndarray, ecc: np.ndarray, n_iter: int = 10) -> np.ndarray:
    """Solve `M = E - e sin(E)` to `< 1e-13` via vectorized Newton-Raphson."""
    M = np.asarray(mean_anom, dtype=np.float64)
    e = np.asarray(ecc, dtype=np.float64)
    E = M + e * np.sin(M) + 0.5 * (e**2) * np.sin(2.0 * M)
    for _ in range(n_iter):
        f = E - e * np.sin(E) - M
        fp = 1.0 - e * np.cos(E)
        dE = f / fp
        E = E - dE
        if np.max(np.abs(dE)) < 1e-13:
            break
    return E


def simulate_wide_binaries(
    n_orbits: int,
    a_au: np.ndarray | float = 5000.0,
    m_tot_msun: np.ndarray | float = 1.5,
    alpha_e: float = 1.0,
    gravity_boost: np.ndarray | float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Generate isotropic 3D Keplerian orbits projected onto the sky plane."""
    if rng is None:
        rng = np.random.default_rng(42)
    a = np.broadcast_to(np.asarray(a_au, dtype=np.float64), (n_orbits,))
    m_tot = np.broadcast_to(np.asarray(m_tot_msun, dtype=np.float64), (n_orbits,))
    boost = np.broadcast_to(np.asarray(gravity_boost, dtype=np.float64), (n_orbits,))

    u_e = rng.uniform(0.0, 1.0, size=n_orbits)
    ecc = 0.995 * (u_e ** (1.0 / (alpha_e + 1.0)))
    M = rng.uniform(0.0, 2.0 * np.pi, size=n_orbits)
    E = solve_kepler(M, ecc)
    cos_E, sin_E = np.cos(E), np.sin(E)
    sqrt_1me2 = np.sqrt(1.0 - ecc**2)

    a_m = a * AU_M
    n_mean = np.sqrt(GM_SUN * m_tot / (a_m**3))
    x_orb = a * (cos_E - ecc)
    y_orb = a * sqrt_1me2 * sin_E
    r_over_a = 1.0 - ecc * cos_E
    v_scale = (n_mean * a_m / 1000.0) / r_over_a
    vx_orb = -v_scale * sin_E * boost
    vy_orb = v_scale * sqrt_1me2 * cos_E * boost

    omega = rng.uniform(0.0, 2.0 * np.pi, size=n_orbits)
    Omega = rng.uniform(0.0, 2.0 * np.pi, size=n_orbits)
    cos_i = rng.uniform(-1.0, 1.0, size=n_orbits)
    sin_i = np.sqrt(1.0 - cos_i**2)
    cw, sw = np.cos(omega), np.sin(omega)
    cO, sO = np.cos(Omega), np.sin(Omega)

    P_x = cO * cw - sO * sw * cos_i
    P_y = sO * cw + cO * sw * cos_i
    P_z = sw * sin_i
    Q_x = -cO * sw - sO * cw * cos_i
    Q_y = -sO * sw + cO * cw * cos_i
    Q_z = cw * sin_i

    X = P_x * x_orb + Q_x * y_orb
    Y = P_y * x_orb + Q_y * y_orb
    Z = P_z * x_orb + Q_z * y_orb
    VX = P_x * vx_orb + Q_x * vy_orb
    VY = P_y * vx_orb + Q_y * vy_orb
    VZ = P_z * vx_orb + Q_z * vy_orb

    s_au = np.hypot(X, Y)
    r_au = np.sqrt(X * X + Y * Y + Z * Z)
    v_sky = np.hypot(VX, VY)
    v_circ = np.sqrt(GM_SUN * m_tot / np.maximum(s_au * AU_M, 1.0)) / 1000.0
    a_n = GM_SUN * m_tot / np.maximum(s_au * AU_M, 1.0) ** 2
    v_tilde = v_sky / v_circ
    s_safe = np.maximum(s_au, 1e-12)
    vpar_tilde = ((X * VX + Y * VY) / s_safe) / v_circ
    vperp_tilde = ((X * VY - Y * VX) / s_safe) / v_circ

    return {
        "s_au": s_au,
        "r_au": r_au,
        "v_sky": v_sky,
        "drv": VZ,
        "v_circ": v_circ,
        "a_n": a_n,
        "v_tilde": v_tilde,
        "vpar_tilde": vpar_tilde,
        "vperp_tilde": vperp_tilde,
        "ecc": ecc,
    }

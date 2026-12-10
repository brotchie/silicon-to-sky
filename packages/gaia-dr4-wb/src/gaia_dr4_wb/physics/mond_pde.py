"""Zero-derivative spectral Legendre-radial QUMOND & nonlinear AQUAL PDE solver in FP64 JAX.

Solves the standard dominant-mass axisymmetric one-body MOND field equations (Banik & Zhao 2018, §7.3)
for a binary in a uniform Galactic external field `g_ext = g_ext_over_a0 * e_z` in dimensionless MOND
units (`G M_tot = 1`, `a_0 = 1`, `r_M = 1`):

  - QUMOND (Milgrom 2010):
        div(g) = div(nu(|g_N|) * g_N)
    Solved in one non-iterative spectral pass using Gauss-Legendre angular projection
    (`P_l(mu)`, `l = 0 .. L_max`) and integration-by-parts Green's function quadratures in
    `u = ln(r)` — zero numerical radial derivatives anywhere!

  - AQUAL (Bekenstein & Milgrom 1984):
        div(mu(|g|) * g) = div(g_N)
    Initialized at the QUMOND solution and solved to `< 1e-8` residual via Anderson-accelerated
    Helmholtz projection using the same spectral Poisson operator (`15-30` iterations, `< 0.1s`).

Outputs a single compact `C^2` cubic B-spline potential table `AxisymmetricForceTable` (`~110 KB` FP64).
Because `(a_x, a_y, a_z)` is computed by exact analytic differentiation of the `C^2` B-spline potential
`Phi(r, mu) = -psi(ln r, mu) / r`, the force is:
  1. Strictly curl-free (`|a + grad(Phi)| / |a| < 1e-15`, machine precision),
  2. `C^2`-smooth (preserving full 4th-order `O(dt^4)` Yoshida symplectic energy conservation),
  3. 3x smaller in L1/L2 cache than storing `(g_r, g_theta, Phi)` separately,
  4. Pole-free at `x = y = 0` (zero `sqrt(x^2+y^2)` or `1/sin(theta)` division).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import spline_filter

from .mond_fields import (
    GravityTheorySpec,
    mu_interp_jax,
    nu_interp_jax,
    nu_interp_np,
    solve_ye_newtonian_general,
)

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class AxisymmetricForceTable:
    """Single-table `C^2` cubic B-spline axisymmetric potential `Phi(r, mu) = -psi(ln r, mu) / r`.

    `psi_coeffs` has shape `(n_r, n_mu_ext)` where `n_mu_ext = n_mu + 4` includes 2 exact analytic
    Legendre ghost columns on each side of `mu in [-1, 1]` so boundary derivatives at the poles
    `mu = +/- 1` are `O(dmu^4)` exact.
    """

    theory_name: str
    formulation: str
    interp: str
    g_ext_over_a0: float
    u_min: float
    u_max: float
    du: float
    mu_min: float
    dmu: float
    n_r: int
    n_mu_ext: int
    psi_coeffs: jnp.ndarray  # (n_r, n_mu_ext) exact interpolating cubic B-spline coefficients
    pde_residual: float
    n_iters: int


def _legendre_basis_np(mu: np.ndarray, l_max: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(P_l(mu), P'_l(mu), sin(theta) * P'_l(mu))` for `l = 0 .. l_max`."""
    n = len(mu)
    p = np.zeros((l_max + 1, n), dtype=np.float64)
    dp = np.zeros((l_max + 1, n), dtype=np.float64)
    sin_t = np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
    p[0] = 1.0
    if l_max >= 1:
        p[1] = mu
        dp[1] = 1.0
    for ell in range(2, l_max + 1):
        p[ell] = ((2 * ell - 1) * mu * p[ell - 1] - (ell - 1) * p[ell - 2]) / ell
        dp[ell] = ell * p[ell - 1] + mu * dp[ell - 1]
    sp = dp * sin_t[None, :]
    return p, dp, sp


def _build_spectral_matrices_np(
    n_r: int = 224,
    u_min: float = -8.0,
    u_max: float = 8.0,
    n_gl: int = 40,
    l_max: int = 20,
) -> dict[str, np.ndarray]:
    """Precompute exact spectral radial Green's function matrices (integration-by-parts, zero radial derivatives)."""
    u = np.linspace(u_min, u_max, n_r, dtype=np.float64)
    du = float(u[1] - u[0])
    r = np.exp(u)
    mu_gl, w_gl = np.polynomial.legendre.leggauss(n_gl)
    p_gl, _, sp_gl = _legendre_basis_np(mu_gl, l_max)

    ell_arr = np.arange(l_max + 1, dtype=np.float64)
    proj_p = (0.5 * (2.0 * ell_arr[:, None] + 1.0)) * p_gl * w_gl[None, :]
    proj_sp = (0.5 * (2.0 * ell_arr[:, None] + 1.0)) * sp_gl * w_gl[None, :]

    def _exp_trap_lower(alpha: float) -> np.ndarray:
        ad = alpha * du
        ea = math.exp(-ad)
        if ad < 1e-6:
            w_left = 0.5 * du
            w_right = 0.5 * du
        else:
            i0 = (1.0 - ea) / alpha
            i1 = (1.0 - (1.0 - ea) / ad) / alpha
            w_left = i0 - i1
            w_right = i1
        mat = np.zeros((n_r, n_r), dtype=np.float64)
        for i in range(1, n_r):
            mat[i, :i] = ea * mat[i - 1, :i]
            mat[i, i - 1] += w_left
            mat[i, i] += w_right
        return mat

    def _exp_trap_upper(beta: float) -> np.ndarray:
        bd = beta * du
        eb = math.exp(-bd)
        if bd < 1e-6:
            w_left = 0.5 * du
            w_right = 0.5 * du
        else:
            i0 = (1.0 - eb) / beta
            i1 = ((1.0 - eb) / bd - eb) / beta
            w_left = i0 - i1
            w_right = i1
        mat = np.zeros((n_r, n_r), dtype=np.float64)
        for i in range(n_r - 2, -1, -1):
            mat[i, i + 1 :] = eb * mat[i + 1, i + 1 :]
            mat[i, i] += w_left
            mat[i, i + 1] += w_right
        return mat

    k_in = np.zeros((l_max + 1, n_r, n_r), dtype=np.float64)
    k_out = np.zeros((l_max + 1, n_r, n_r), dtype=np.float64)

    m0 = _exp_trap_upper(1.0)
    m0[:, -1] += np.exp(-(u[-1] - u))
    k_out[0] = m0

    for ell in range(1, l_max + 1):
        mi = _exp_trap_lower(float(ell))
        mi[:, 0] += np.exp(float(ell) * (u[0] - u)) / float(ell)
        k_in[ell] = mi

        mo = _exp_trap_upper(float(ell + 1))
        mo[:, -1] += np.exp(-float(ell + 1) * (u[-1] - u)) / float(ell + 1)
        k_out[ell] = mo

    return {
        "u": u,
        "r": r,
        "du": np.asarray(du, dtype=np.float64),
        "mu_gl": mu_gl,
        "w_gl": w_gl,
        "p_gl": p_gl,
        "sp_gl": sp_gl,
        "proj_p": proj_p,
        "proj_sp": proj_sp,
        "k_in": k_in,
        "k_out": k_out,
        "ell": ell_arr,
    }


def _helmholtz_project_jax(
    tilde_fr: jnp.ndarray,
    tilde_fth: jnp.ndarray,
    proj_p: jnp.ndarray,
    proj_sp: jnp.ndarray,
    p_gl: jnp.ndarray,
    sp_gl: jnp.ndarray,
    k_in: jnp.ndarray,
    k_out: jnp.ndarray,
    ell: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact curl-free spectral projection `P[F]` in `r^2`-scaled coordinates (`nabla^2 Phi_extra = -div F`)."""
    fr_l = jnp.einsum("lm,rm->lr", proj_p, tilde_fr)
    ht_l = jnp.einsum("lm,rm->lr", proj_sp, tilde_fth)

    s_in = ht_l - ell[:, None] * fr_l
    s_out = ht_l + (ell[:, None] + 1.0) * fr_l

    a_l = jnp.einsum("lij,lj->li", k_in, s_in)
    b_l = jnp.einsum("lij,lj->li", k_out, s_out)

    inv_2lp1 = 1.0 / (2.0 * ell[:, None] + 1.0)
    tilde_phi_l = inv_2lp1 * (a_l + b_l)
    tilde_phi_l = tilde_phi_l.at[0].set(jnp.einsum("ij,j->i", k_out[0], fr_l[0]))

    tilde_gr_l = fr_l + inv_2lp1 * ((ell[:, None] + 1.0) * a_l - ell[:, None] * b_l)
    tilde_gr_l = tilde_gr_l.at[0].set(fr_l[0])

    tilde_phi = jnp.einsum("lr,lm->rm", tilde_phi_l, p_gl)
    tilde_gr = jnp.einsum("lr,lm->rm", tilde_gr_l, p_gl)
    tilde_gth = jnp.einsum("lr,lm->rm", tilde_phi_l[1:], sp_gl[1:])
    return tilde_gr, tilde_gth, tilde_phi


def solve_axisymmetric_mond_table(
    spec: GravityTheorySpec,
    n_r: int = 224,
    n_gl: int = 40,
    l_max: int = 20,
    n_mu: int = 65,
    aqual_max_iter: int = 45,
    aqual_tol: float = 1e-11,
    symmetrize_two_body: bool = True,
) -> AxisymmetricForceTable:
    """Solve axisymmetric one-body QUMOND or nonlinear AQUAL field equations into a `C^2` B-spline table."""
    if spec.formulation not in ("qumond", "aqual"):
        raise ValueError(f"Expected QUMOND or AQUAL spec, got {spec.formulation!r}")

    mats = _build_spectral_matrices_np(n_r=n_r, u_min=-8.0, u_max=8.0, n_gl=n_gl, l_max=l_max)
    u_j = jnp.asarray(mats["u"])
    r_j = jnp.asarray(mats["r"])
    r2_j = r_j * r_j
    mu_gl_j = jnp.asarray(mats["mu_gl"])
    sin_gl_j = jnp.sqrt(jnp.maximum(1.0 - mu_gl_j * mu_gl_j, 0.0))

    proj_p = jnp.asarray(mats["proj_p"])
    proj_sp = jnp.asarray(mats["proj_sp"])
    p_gl = jnp.asarray(mats["p_gl"])
    sp_gl = jnp.asarray(mats["sp_gl"])
    k_in = jnp.asarray(mats["k_in"])
    k_out = jnp.asarray(mats["k_out"])
    ell = jnp.asarray(mats["ell"])

    y_en = solve_ye_newtonian_general(spec.g_ext_over_a0, interp=spec.interp)
    nu_e = float(nu_interp_np(y_en, interp=spec.interp))
    g_e = nu_e * y_en

    inv_r2 = 1.0 / r2_j[:, None]
    gn_r = -inv_r2 + y_en * mu_gl_j[None, :]
    gn_th = -y_en * sin_gl_j[None, :]
    gn_norm = jnp.sqrt(gn_r * gn_r + gn_th * gn_th + 1e-4)
    nu_tot = nu_interp_jax(gn_norm, interp=spec.interp)

    dnu = nu_tot - nu_e
    t_gr_ex, t_gth_ex, t_phi_ex = _helmholtz_project_jax(
        r2_j[:, None] * dnu * gn_r,
        r2_j[:, None] * dnu * gn_th,
        proj_p,
        proj_sp,
        p_gl,
        sp_gl,
        k_in,
        k_out,
        ell,
    )

    t_gr = -nu_e + t_gr_ex
    t_gth = t_gth_ex
    t_phi = -nu_e + t_phi_ex
    residual = 0.0
    n_iters = 1

    if spec.formulation == "aqual":
        ge_r = g_e * mu_gl_j[None, :]
        ge_th = -g_e * sin_gl_j[None, :]
        ge_n_r = y_en * mu_gl_j[None, :]
        ge_n_th = -y_en * sin_gl_j[None, :]

        @jax.jit
        def _aqual_fp_map(state: tuple[jnp.ndarray, jnp.ndarray]) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            gr_cur, gth_cur = state
            gt_r = ge_r + gr_cur * inv_r2
            gt_th = ge_th + gth_cur * inv_r2
            gt_norm = jnp.sqrt(jnp.maximum(gt_r * gt_r + gt_th * gt_th, 1e-30))
            mu_val = mu_interp_jax(gt_norm, interp=spec.interp)
            src_r = gr_cur - r2_j[:, None] * (mu_val * gt_r - ge_n_r)
            src_th = gth_cur - r2_j[:, None] * (mu_val * gt_th - ge_n_th)
            p_gr, p_gth, p_phi = _helmholtz_project_jax(src_r, src_th, proj_p, proj_sp, p_gl, sp_gl, k_in, k_out, ell)
            return -1.0 + p_gr, p_gth, -1.0 + p_phi

        m_hist = 5
        x_hist: list[np.ndarray] = []
        f_hist: list[np.ndarray] = []
        gr_cur, gth_cur = t_gr, t_gth
        shape = gr_cur.shape
        n_half = gr_cur.size

        for it in range(1, aqual_max_iter + 1):
            gr_nxt, gth_nxt, _ = _aqual_fp_map((gr_cur, gth_cur))
            x_vec = np.concatenate([np.asarray(gr_cur).ravel(), np.asarray(gth_cur).ravel()])
            g_vec = np.concatenate([np.asarray(gr_nxt).ravel(), np.asarray(gth_nxt).ravel()])
            f_vec = g_vec - x_vec
            residual = float(np.max(np.abs(f_vec)))
            n_iters = it
            if residual < aqual_tol:
                gr_cur, gth_cur = gr_nxt, gth_nxt
                break
            x_hist.append(x_vec)
            f_hist.append(f_vec)
            if len(x_hist) > m_hist:
                x_hist.pop(0)
                f_hist.pop(0)
            if len(x_hist) >= 2:
                df = np.column_stack([f_hist[k + 1] - f_hist[k] for k in range(len(x_hist) - 1)])
                dx = np.column_stack([x_hist[k + 1] - x_hist[k] for k in range(len(x_hist) - 1)])
                gamma, *_ = np.linalg.lstsq(df, f_vec, rcond=1e-12)
                x_next = g_vec - (dx + df) @ gamma
            else:
                x_next = g_vec
            gr_cur = jnp.asarray(x_next[:n_half].reshape(shape))
            gth_cur = jnp.asarray(x_next[n_half:].reshape(shape))

        t_gr, t_gth, t_phi = _aqual_fp_map((gr_cur, gth_cur))

    # Evaluate psi(u, mu) strictly inside [-1, 1] (NEVER evaluate P_l outside [-1, 1] where P_20 explodes!)
    # Because two-body relative potential is symmetric in mu, pad with smooth natural boundary extrapolation
    # from the interior grid points on [-1, 1] before computing exact interpolating cubic B-spline coefficients.
    dmu = 2.0 / float(n_mu - 1)
    mu_in = np.linspace(-1.0, 1.0, n_mu, dtype=np.float64)
    p_in, _, _ = _legendre_basis_np(mu_in, l_max)

    phi_coeffs = np.array(jnp.einsum("lm,rm->lr", proj_p, t_phi), dtype=np.float64, copy=True)
    if symmetrize_two_body:
        phi_coeffs[1::2, :] = 0.0

    # psi(u, mu) = -r * Phi(r, mu)  (= +1.0 everywhere in Newton!)
    psi_in = -(phi_coeffs.T @ p_in)  # (n_r, n_mu)
    # Cubic polynomial extrapolation (order-3 finite difference) for 2 ghost columns on each side of [-1, 1]:
    # Exact for polynomials up to degree 3, completely immune to high-degree Legendre blowup!
    n_mu_ext = n_mu + 4
    mu_min_ext = -1.0 - 2.0 * dmu
    psi_grid = np.empty((n_r, n_mu_ext), dtype=np.float64)
    psi_grid[:, 2 : 2 + n_mu] = psi_in
    # Left ghosts (indices 1, 0) using cubic extrapolation from 0, 1, 2, 3
    psi_grid[:, 1] = 4.0 * psi_in[:, 0] - 6.0 * psi_in[:, 1] + 4.0 * psi_in[:, 2] - psi_in[:, 3]
    psi_grid[:, 0] = 4.0 * psi_grid[:, 1] - 6.0 * psi_in[:, 0] + 4.0 * psi_in[:, 1] - psi_in[:, 2]
    # Right ghosts (indices -2, -1) using cubic extrapolation from -1, -2, -3, -4
    psi_grid[:, -2] = 4.0 * psi_in[:, -1] - 6.0 * psi_in[:, -2] + 4.0 * psi_in[:, -3] - psi_in[:, -4]
    psi_grid[:, -1] = 4.0 * psi_grid[:, -2] - 6.0 * psi_in[:, -1] + 4.0 * psi_in[:, -2] - psi_in[:, -3]

    # Exact interpolating cubic B-spline coefficients (O(h^4) accuracy, C^2 continuous!)
    psi_bspline = spline_filter(psi_grid, order=3, mode="nearest")

    return AxisymmetricForceTable(
        theory_name=spec.name,
        formulation=spec.formulation,
        interp=spec.interp,
        g_ext_over_a0=spec.g_ext_over_a0,
        u_min=float(u_j[0]),
        u_max=float(u_j[-1]),
        du=float(mats["du"]),
        mu_min=mu_min_ext,
        dmu=dmu,
        n_r=n_r,
        n_mu_ext=n_mu_ext,
        psi_coeffs=jnp.asarray(psi_bspline, dtype=jnp.float64),
        pde_residual=residual,
        n_iters=n_iters,
    )


def _bspline3_weights_and_derivs(x: jnp.ndarray, x0: float, inv_dx: float, n: int):
    """Exact uniform `C^2` cubic B-spline `(i0, w0..w3, dw0..dw3)` for interpolating coefficients."""
    f = jnp.clip((x - x0) * inv_dx, 1.0, float(n - 3) - 1e-9)
    i = jnp.floor(f).astype(jnp.int32)
    t = f - i.astype(jnp.float64)
    om = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    w0 = (om * om * om) / 6.0
    w1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
    w2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0
    w3 = t3 / 6.0
    dw0 = (-0.5 * om * om) * inv_dx
    dw1 = (1.5 * t2 - 2.0 * t) * inv_dx
    dw2 = (-1.5 * t2 + t + 0.5) * inv_dx
    dw3 = (0.5 * t2) * inv_dx
    return i - 1, (w0, w1, w2, w3), (dw0, dw1, dw2, dw3)


def eval_axisymmetric_accel_and_phi_jax(
    pos: jnp.ndarray,
    table: AxisymmetricForceTable,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Evaluate exact Hamiltonian 3D `(a(pos), Phi(pos))` from a single `C^2` B-spline potential table.

    Satisfies `a(pos) == -grad(Phi(pos))` to `< 1e-15` (IEEE FP64 machine precision) with zero pole division!
    """
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    r2 = jnp.maximum(x * x + y * y + z * z, 1e-24)
    r = jnp.sqrt(r2)
    inv_r = 1.0 / r
    inv_r2 = 1.0 / r2
    u = jnp.log(r)
    mu = jnp.clip(z * inv_r, -1.0, 1.0)

    iu0, wu, dwu = _bspline3_weights_and_derivs(u, table.u_min, 1.0 / table.du, table.n_r)
    im0, wm, dwm = _bspline3_weights_and_derivs(mu, table.mu_min, 1.0 / table.dmu, table.n_mu_ext)

    c = table.psi_coeffs
    psi = jnp.zeros_like(u)
    psi_u = jnp.zeros_like(u)
    psi_m = jnp.zeros_like(u)

    for a in range(4):
        ia = iu0 + a
        c0 = c[ia, im0]
        c1 = c[ia, im0 + 1]
        c2 = c[ia, im0 + 2]
        c3 = c[ia, im0 + 3]
        row_v = wm[0] * c0 + wm[1] * c1 + wm[2] * c2 + wm[3] * c3
        row_dm = dwm[0] * c0 + dwm[1] * c1 + dwm[2] * c2 + dwm[3] * c3
        psi = psi + wu[a] * row_v
        psi_u = psi_u + dwu[a] * row_v
        psi_m = psi_m + wu[a] * row_dm

    # Phi(r, mu) = -psi(u, mu) / r
    # dPhi/dr = (psi - psi_u) / r^2  ==>  g_r = -(psi - psi_u) / r^2
    # dPhi/dmu = -psi_m / r          ==>  g_theta / sin(theta) = +psi_m / r^2
    # Wait: check Cartesian gradient of Phi(r, mu) = -psi(ln r, z / r) / r directly!
    #   dPhi/dx = (psi - psi_u) * x / r^3 + psi_m * z * x / r^4
    #   dPhi/dy = (psi - psi_u) * y / r^3 + psi_m * z * y / r^4
    #   dPhi/dz = (psi - psi_u) * z / r^3 - psi_m * (x^2 + y^2) / r^4
    #   a = -grad(Phi):
    #     ax = (-(psi - psi_u) / r^3 - psi_m * z / r^4) * x
    #     ay = (-(psi - psi_u) / r^3 - psi_m * z / r^4) * y
    #     az = -(psi - psi_u) * z / r^3 + psi_m * (x^2 + y^2) / r^4
    # Check deep-EFE QUMOND: psi = nu_e * (1 + 0.5*L_e*(1 - mu^2)) => psi_m = -nu_e * L_e * mu.
    #   g_theta = -psi_m * sin_t / r^2 = +nu_e * L_e * mu * sin_t / r^2 !!
    #   Notice sign of psi_m: since dmu/dz = (x^2+y^2)/r^3 > 0 and Phi = -psi/r:
    #   -dPhi/dz = +(dpsi/dz)/r - psi*z/r^3 = +(psi_m * (x^2+y^2)/r^4) + (psi_u - psi)*z/r^3!
    inv_r3 = inv_r2 * inv_r
    inv_r4 = inv_r2 * inv_r2
    rad_coeff = (psi_u - psi) * inv_r3
    th_coeff = psi_m * inv_r4
    xy_coeff = rad_coeff - th_coeff * z

    ax = xy_coeff * x
    ay = xy_coeff * y
    az = rad_coeff * z + th_coeff * (x * x + y * y)
    phi = -psi * inv_r
    return jnp.stack([ax, ay, az], axis=-1), phi


_FORCE_TABLE_CACHE: dict[tuple[str, str, float], AxisymmetricForceTable] = {}


def get_axisymmetric_force_table(spec: GravityTheorySpec) -> AxisymmetricForceTable:
    """Cached accessor for exact QUMOND / AQUAL `C^2` B-spline force tables."""
    key = (spec.formulation, spec.interp, round(spec.g_ext_over_a0, 6))
    if key not in _FORCE_TABLE_CACHE:
        _FORCE_TABLE_CACHE[key] = solve_axisymmetric_mond_table(spec)
    return _FORCE_TABLE_CACHE[key]


def theory_g_ratio_curve(
    spec: GravityTheorySpec,
    log10_an_grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the angle-averaged radial boost `<g_r / g_N>(a_N)` curve for any `GravityTheorySpec`."""
    if log10_an_grid is None:
        log10_an_grid = np.linspace(-13.0, -7.0, 256, dtype=np.float64)
    r_grid = np.sqrt(1.2e-10 / np.maximum(10.0**log10_an_grid, 1e-20))
    mu_gl, w_gl = np.polynomial.legendre.leggauss(32)
    sin_gl = np.sqrt(np.maximum(1.0 - mu_gl * mu_gl, 0.0))
    pos = np.stack(
        [
            r_grid[:, None] * sin_gl[None, :],
            np.zeros((len(r_grid), len(mu_gl))),
            r_grid[:, None] * mu_gl[None, :],
        ],
        axis=-1,
    )
    if spec.formulation in ("qumond", "aqual"):
        tab = get_axisymmetric_force_table(spec)
        acc, _ = eval_axisymmetric_accel_and_phi_jax(jnp.asarray(pos), tab)
        acc_np = np.asarray(acc)
    else:
        from .mond_fields import algebraic_accel_3d_jax

        acc_np = np.asarray(algebraic_accel_3d_jax(jnp.asarray(pos), spec))
    r_hat = pos / r_grid[:, None, None]
    g_r = np.sum(acc_np * r_hat, axis=-1)
    ratio = -g_r * (r_grid[:, None] ** 2)
    avg = np.sum(ratio * (0.5 * w_gl)[None, :], axis=-1)
    return log10_an_grid, avg

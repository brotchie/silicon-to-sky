"""Pluggable 3D gravity theory registry & analytic/interpolated force evaluators in FP64 JAX.

All internal forces are evaluated in dimensionless MOND units:
    G * M_tot = 1,   a_0 = 1   ==>   r_M = sqrt(G * M_tot / a_0) = 1.

In these units:
    - Physical separation r_phys = r_tilde * r_M
    - Newtonian internal acceleration a_N / a_0 = 1 / r_tilde^2
    - Circular velocity v_circ_tilde = sqrt(1 / r_tilde)
    - Galactic external field g_ext = g_ext_over_a0 * e_z  (along +z)

Supported theories (`GRAVITY_THEORY_REGISTRY`):
    - `newton`: Newtonian gravity control (a = -r_hat / r^2)
    - `newton_tides`: Heuristic static Solar-neighborhood Galactic tidal tensor control (omits rotating-frame Coriolis forces)
    - `qumond_mls` / `qumond_simple` / `qumond_standard`: Axisymmetric one-body QUMOND + EFE PDE (Milgrom 2010; Banik & Zhao 2018 §7.3)
    - `aqual_mls` / `aqual_simple` / `aqual_standard`: Axisymmetric one-body nonlinear AQUAL + EFE PDE (Bekenstein & Milgrom 1984)
    - `isolated_mond`: Full 3D isolated MOND (g_ext = 0, MLS nu)
    - `mi_mond`: Heuristic isotropic algebraic Modified Inertia proxy with EFE (no nonlocal time-history integral)
    - `yukawa_screened`: Yukawa / Chameleon screened gravity (free alpha_Y, lambda_Y / r_M)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from .constants import A0_MOND

jax.config.update("jax_enable_x64", True)

InterpFamily = Literal["mls", "simple", "standard"]
TheoryKind = Literal[
    "newton",
    "newton_tides",
    "qumond_mls",
    "qumond_simple",
    "qumond_standard",
    "aqual_mls",
    "aqual_simple",
    "aqual_standard",
    "isolated_mond",
    "mi_mond",
    "yukawa_screened",
]


# ---------------------------------------------------------------------------
# Interpolation functions nu(y) and exact inverse mu(x) where x = y * nu(y)
# ---------------------------------------------------------------------------


def nu_interp_jax(y: jnp.ndarray, interp: InterpFamily = "mls", delta: float | None = None) -> jnp.ndarray:
    """MOND inverse interpolation function `nu(y)` (`y = g_N / a_0`), FP64 JAX."""
    yc = jnp.maximum(y, 1e-18)
    if delta is not None:
        # Generalized McGaugh/Milgrom family: [1 - exp(-y^(delta/2))]^(-1/delta)
        # delta=1 reproduces exact `mls`.
        d = float(delta)
        return jnp.power(-jnp.expm1(-jnp.power(yc, 0.5 * d)), -1.0 / d)
    if interp == "mls":
        return 1.0 / (-jnp.expm1(-jnp.sqrt(yc)))
    if interp == "simple":
        return 0.5 + jnp.sqrt(0.25 + 1.0 / yc)
    if interp == "standard":
        return jnp.sqrt(0.5 + jnp.sqrt(0.25 + 1.0 / (yc * yc)))
    raise ValueError(f"Unknown MOND interpolation family {interp!r}")


def nu_interp_np(y: np.ndarray | float, interp: InterpFamily = "mls", delta: float | None = None) -> np.ndarray:
    """NumPy mirror of `nu_interp_jax`."""
    yc = np.maximum(np.asarray(y, dtype=np.float64), 1e-18)
    if delta is not None:
        d = float(delta)
        return np.power(-np.expm1(-np.power(yc, 0.5 * d)), -1.0 / d)
    if interp == "mls":
        return 1.0 / (-np.expm1(-np.sqrt(yc)))
    if interp == "simple":
        return 0.5 + np.sqrt(0.25 + 1.0 / yc)
    if interp == "standard":
        return np.sqrt(0.5 + np.sqrt(0.25 + 1.0 / (yc * yc)))
    raise ValueError(f"Unknown MOND interpolation family {interp!r}")


def mu_interp_jax(x: jnp.ndarray, interp: InterpFamily = "mls") -> jnp.ndarray:
    """Exact AQUAL interpolation function `mu(x)` (`x = |g| / a_0`) satisfying `mu(y * nu(y)) = 1 / nu(y)`."""
    xc = jnp.maximum(x, 1e-18)
    if interp == "simple":
        return xc / (1.0 + xc)
    if interp == "standard":
        return xc / jnp.sqrt(1.0 + xc * xc)
    if interp == "mls":
        # Invert x = y / (1 - exp(-sqrt(y))) for s = sqrt(y) via 7 Newton steps in FP64 (< 1e-14 accuracy).
        # Initial guess smoothly bridges deep-MOND (s ~ x) and high-x (s ~ sqrt(x)).
        s = jnp.where(xc < 1.0, xc * (1.0 + 0.5 * xc), jnp.sqrt(xc) * (1.0 - 0.5 * jnp.exp(-jnp.sqrt(xc))))
        s = jnp.maximum(s, 1e-12)

        def _newton_step(_, s_cur):
            em = jnp.exp(-s_cur)
            denom = -jnp.expm1(-s_cur)  # 1 - exp(-s)
            f = s_cur * s_cur - xc * denom
            fp = 2.0 * s_cur - xc * em
            return jnp.maximum(s_cur - f / jnp.maximum(fp, 1e-18), 1e-15)

        s = jax.lax.fori_loop(0, 8, _newton_step, s)
        # mu(x) = 1 / nu(y) = 1 - exp(-s)
        return -jnp.expm1(-s)
    raise ValueError(f"Unknown MOND interpolation family {interp!r}")


def solve_ye_newtonian_general(g_ext_over_a0: float, interp: InterpFamily = "mls") -> float:
    """Solve `nu(y_eN) * y_eN = g_ext_over_a0` for the Newtonian external field `y_eN`."""
    if g_ext_over_a0 <= 0.0:
        return 0.0
    lo, hi = 1e-10, max(g_ext_over_a0, 1.0) + 2.0
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        if float(nu_interp_np(mid, interp=interp)) * mid < g_ext_over_a0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def deep_efe_parameters(g_ext_over_a0: float, interp: InterpFamily = "mls") -> dict[str, float]:
    """Return exact deep-EFE analytic constants `(y_eN, nu_e, L_e, Delta_e)` for Milgrom (2010) / Banik & Zhao (2018).

    In the deep-EFE limit (`r >> r_M`, `a_N << g_ext`):
      - QUMOND potential: Phi(r, theta) = -(nu_e / r) * (1 + (L_e / 2) * sin^2(theta))
      - AQUAL potential:  Phi(r, theta) = -(nu_e / r) / sqrt(1 + Delta_e * sin^2(theta))
    where `L_e = d ln(nu) / d ln(y) < 0` and `Delta_e = d ln(mu) / d ln(x) = -L_e / (1 + L_e) > 0`.
    """
    y_en = solve_ye_newtonian_general(g_ext_over_a0, interp=interp)
    nu_e = float(nu_interp_np(y_en, interp=interp))
    eps = 1e-6 * y_en
    l_e = (math.log(float(nu_interp_np(y_en + eps, interp))) - math.log(float(nu_interp_np(y_en - eps, interp)))) / (
        2.0 * eps / y_en
    )
    delta_e = -l_e / (1.0 + l_e)
    return {"y_eN": y_en, "nu_e": nu_e, "L_e": l_e, "Delta_e": delta_e}


def analytic_deep_efe_accel_jax(
    r: jnp.ndarray,
    mu: jnp.ndarray,
    g_ext_over_a0: float = 1.8,
    interp: InterpFamily = "mls",
    formulation: Literal["qumond", "aqual"] = "qumond",
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact analytic deep-EFE `(g_r, g_theta)` in dimensionless units (`r_M = 1`) for oracle verification."""
    p = deep_efe_parameters(g_ext_over_a0, interp=interp)
    nu_e, l_e, delta_e = p["nu_e"], p["L_e"], p["Delta_e"]
    sin2 = jnp.maximum(1.0 - mu * mu, 0.0)
    sin_t = jnp.sqrt(sin2)
    inv_r2 = 1.0 / jnp.maximum(r * r, 1e-24)
    if formulation == "qumond":
        # Phi = -(nu_e / r) * (1 + 0.5 * L_e * sin^2(theta))
        # g_r = -dPhi/dr = -(nu_e / r^2) * (1 + 0.5 * L_e * sin^2(theta))
        # g_theta = -(1/r) dPhi/dtheta = +(nu_e / r^2) * L_e * sin(theta) * cos(theta)
        g_r = -nu_e * inv_r2 * (1.0 + 0.5 * l_e * sin2)
        g_th = nu_e * inv_r2 * l_e * sin_t * mu
        return g_r, g_th
    if formulation == "aqual":
        # Phi = -(nu_e / r) * (1 + Delta_e * sin^2(theta))^(-1/2)
        # g_r = -(nu_e / r^2) * (1 + Delta_e * sin^2(theta))^(-1/2)
        # g_theta = -(nu_e / r^2) * Delta_e * sin(theta) * cos(theta) * (1 + Delta_e * sin^2(theta))^(-3/2)
        fac = 1.0 + delta_e * sin2
        g_r = -nu_e * inv_r2 * jnp.power(fac, -0.5)
        g_th = -nu_e * inv_r2 * delta_e * sin_t * mu * jnp.power(fac, -1.5)
        return g_r, g_th
    raise ValueError(f"Unknown formulation {formulation!r}")


# ---------------------------------------------------------------------------
# Declarative GravityTheorySpec + Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GravityTheorySpec:
    """Specification of a 3D gravity theory for batched orbital simulation."""

    name: TheoryKind
    formulation: Literal["newton", "newton_tides", "qumond", "aqual", "isolated_mond", "mi_mond", "yukawa"]
    interp: InterpFamily = "mls"
    g_ext_over_a0: float = 1.8
    # Extra optional theory parameters (Galactic tides or Yukawa screening)
    yukawa_alpha: float = 0.25
    yukawa_lambda_rm: float = 1.0
    # Solar-neighborhood Oort tidal parameters in km/s/kpc (static tidal tensor control; Coriolis omitted)
    tide_oort_a_kms_kpc: float = 15.3
    tide_oort_b_kms_kpc: float = -11.9
    tide_nu_z_kms_kpc: float = 74.0  # vertical epicyclic frequency sqrt(4*pi*G*rho_0)


GRAVITY_THEORY_REGISTRY: dict[str, GravityTheorySpec] = {
    "newton": GravityTheorySpec(name="newton", formulation="newton", g_ext_over_a0=0.0),
    "newton_tides": GravityTheorySpec(name="newton_tides", formulation="newton_tides", g_ext_over_a0=1.8),
    "qumond_mls": GravityTheorySpec(name="qumond_mls", formulation="qumond", interp="mls", g_ext_over_a0=1.8),
    "qumond_simple": GravityTheorySpec(name="qumond_simple", formulation="qumond", interp="simple", g_ext_over_a0=1.8),
    "qumond_standard": GravityTheorySpec(
        name="qumond_standard", formulation="qumond", interp="standard", g_ext_over_a0=1.8
    ),
    "aqual_mls": GravityTheorySpec(name="aqual_mls", formulation="aqual", interp="mls", g_ext_over_a0=1.8),
    "aqual_simple": GravityTheorySpec(name="aqual_simple", formulation="aqual", interp="simple", g_ext_over_a0=1.8),
    "aqual_standard": GravityTheorySpec(
        name="aqual_standard", formulation="aqual", interp="standard", g_ext_over_a0=1.8
    ),
    "isolated_mond": GravityTheorySpec(
        name="isolated_mond", formulation="isolated_mond", interp="mls", g_ext_over_a0=0.0
    ),
    "mi_mond": GravityTheorySpec(name="mi_mond", formulation="mi_mond", interp="mls", g_ext_over_a0=1.8),
    "yukawa_screened": GravityTheorySpec(
        name="yukawa_screened",
        formulation="yukawa",
        g_ext_over_a0=0.0,
        yukawa_alpha=0.35,
        yukawa_lambda_rm=1.0,
    ),
}


def get_gravity_theory(
    name: str,
    g_ext_over_a0: float | None = None,
    interp: InterpFamily | None = None,
) -> GravityTheorySpec:
    """Resolve a gravity theory spec by name with optional `g_ext_over_a0` / `interp` overrides."""
    if name not in GRAVITY_THEORY_REGISTRY:
        raise KeyError(f"Unknown gravity theory {name!r}; available: {sorted(GRAVITY_THEORY_REGISTRY)}")
    base = GRAVITY_THEORY_REGISTRY[name]
    return GravityTheorySpec(
        name=base.name,
        formulation=base.formulation,
        interp=interp if interp is not None else base.interp,
        g_ext_over_a0=float(g_ext_over_a0) if g_ext_over_a0 is not None else base.g_ext_over_a0,
        yukawa_alpha=base.yukawa_alpha,
        yukawa_lambda_rm=base.yukawa_lambda_rm,
        tide_oort_a_kms_kpc=base.tide_oort_a_kms_kpc,
        tide_oort_b_kms_kpc=base.tide_oort_b_kms_kpc,
        tide_nu_z_kms_kpc=base.tide_nu_z_kms_kpc,
    )


def galactic_tidal_coeffs_dimless(spec: GravityTheorySpec, m_tot_msun: float = 1.5) -> tuple[float, float]:
    """Return dimensionless `(lambda_x, lambda_z)` Galactic tidal coefficients in MOND units (`G M = 1, a_0 = 1`).

    In the rotating Galactic frame (x toward Galactic Center, y along rotation, z vertical):
        a_tide = (+lambda_x * x, 0, -lambda_z * z)
    where `lambda_x = 4 * A * (A - B) * r_M / a_0` and `lambda_z = nu_z^2 * r_M / a_0`.
    """
    kms_per_kpc_to_s = 1e3 / (3.085677581491367e19)
    a_oort = spec.tide_oort_a_kms_kpc * kms_per_kpc_to_s
    b_oort = spec.tide_oort_b_kms_kpc * kms_per_kpc_to_s
    nu_z = spec.tide_nu_z_kms_kpc * kms_per_kpc_to_s
    # r_M = sqrt(G * M_tot / a_0) in meters
    gm = 1.3271244e20 * m_tot_msun
    r_m = math.sqrt(gm / A0_MOND)
    t_scale_sq = r_m / A0_MOND  # (r_M / a_0) = t_M^2
    lam_x = 4.0 * a_oort * (a_oort - b_oort) * t_scale_sq
    lam_z = (nu_z * nu_z) * t_scale_sq
    return float(lam_x), float(lam_z)


def algebraic_accel_3d_jax(pos: jnp.ndarray, spec: GravityTheorySpec) -> jnp.ndarray:
    """Closed-form 3D dimensionless acceleration `a(pos)` for non-PDE theories (`pos` shape `(..., 3)`)."""
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    r2 = jnp.maximum(x * x + y * y + z * z, 1e-24)
    r = jnp.sqrt(r2)
    inv_r3 = 1.0 / (r2 * r)
    a_newt = -pos * inv_r3[..., None]

    if spec.formulation == "newton":
        return a_newt

    if spec.formulation == "newton_tides":
        lam_x, lam_z = galactic_tidal_coeffs_dimless(spec)
        # Note: external field +z points toward Galactic Center in our convention, so tidal stretch is along z,
        # and vertical Galactic disk compression is along x (orthogonal to GC vector).
        a_tide = jnp.stack([-lam_z * x, jnp.zeros_like(y), lam_x * z], axis=-1)
        return a_newt + a_tide

    if spec.formulation == "isolated_mond":
        # Exact spherical MOND (g_ext = 0): g = nu(g_N / a_0) * g_N, with g_N / a_0 = 1 / r^2
        nu_val = nu_interp_jax(1.0 / r2, interp=spec.interp)
        return a_newt * nu_val[..., None]

    if spec.formulation == "mi_mond":
        # Conservative isotropic Modified Inertia (Milgrom 1994/2022) with Galactic EFE:
        # g(r) = nu(sqrt(g_N^2 + y_eN^2)) * g_N  (isotropic boost, ZERO Galactic-Center quadrupole!)
        y_en = solve_ye_newtonian_general(spec.g_ext_over_a0, interp=spec.interp)
        y_eff = jnp.sqrt((1.0 / (r2 * r2)) + y_en * y_en)
        nu_val = nu_interp_jax(y_eff, interp=spec.interp)
        return a_newt * nu_val[..., None]

    if spec.formulation == "yukawa":
        # Phi(r) = -(1/r) * (1 + alpha * exp(-r / lambda))
        # g(r) = -(r_hat / r^2) * (1 + alpha * (1 + r / lambda) * exp(-r / lambda))
        lam = max(spec.yukawa_lambda_rm, 1e-4)
        u = r / lam
        fac = 1.0 + spec.yukawa_alpha * (1.0 + u) * jnp.exp(-u)
        return a_newt * fac[..., None]

    raise ValueError(f"Theory {spec.name!r} ({spec.formulation}) requires the PDE force table (see mond_pde.py).")

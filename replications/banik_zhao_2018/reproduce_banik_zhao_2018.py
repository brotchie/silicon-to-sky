"""Reproduce external published wide-binary MOND benchmarks (local CPU, $0, ~15s).

Compares `gaia_dr4_wb.physics.mond_pde` (spectral axisymmetric QUMOND & nonlinear AQUAL PDEs)
and `gaia_dr4_wb.likelihood.orbit_sim_jax` (4th-order Sundman-Yoshida 3D orbit integrator)
against primary published benchmarks:
  1. Banik & Zhao (2018, MNRAS 480, 2660, Table 3 & Eqs. 14-16, 32-35) at g_ext = 1.785 a_0
  2. Milgrom (2010, MNRAS 403, 886, Eq. 57) deep-EFE effective mass & quadrupole anisotropy
  3. Banik & Zhao (2018, Fig. 1) radial transition curve eta(r / r_M) for QUMOND & AQUAL
  4. Banik et al. (2024, MNRAS 527, 4573, Table 4) MLS-to-Simple equivalent boost ratio (0.88)
     and 3D orbital Galactic-Center quadrupole anisotropy.

Usage:
    uv run python replications/banik_zhao_2018/reproduce_banik_zhao_2018.py [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
from gaia_dr4_wb.likelihood.orbit_sim_jax import simulate_3d_orbit_library
from gaia_dr4_wb.physics.mond_fields import (
    get_gravity_theory,
    nu_interp_jax,
    solve_ye_newtonian_general,
)
from gaia_dr4_wb.physics.mond_pde import (
    eval_axisymmetric_accel_and_phi_jax,
    get_axisymmetric_force_table,
)

G_EXT_SOLAR = 1.785  # McMillan (2017) LSR: v_c = 232.8 km/s, R_0 = 8.2 kpc (BZ18 Sec 3.6; Banik+24 Sec 2.2)

# Verbatim published Table 3 of Banik & Zhao (2018, MNRAS 480, 2660)
BZ18_TABLE3: dict[str, dict[str, float]] = {
    "standard": {"nu_ext": 1.1462, "eta_qumond": 1.0726, "eta_aqual": 1.0661},
    "simple": {"nu_ext": 1.5602, "eta_qumond": 1.4228, "eta_aqual": 1.4056},
    "mls": {"nu_ext": 1.5081, "eta_qumond": 1.3692, "eta_aqual": 1.3508},
}


def run_all_external_benchmarks(n_orbits: int = 4096, seed: int = 20261207) -> dict[str, Any]:
    gl_mu, gl_w = np.polynomial.legendre.leggauss(32)
    gl_sin = np.sqrt(np.maximum(1.0 - gl_mu**2, 0.0))

    # 1. Banik & Zhao (2018) Table 3 + Milgrom (2010) Eq. 57 + polar/equatorial quadrupole
    table3_rows = []
    for interp in ("standard", "simple", "mls"):
        y_en = solve_ye_newtonian_general(G_EXT_SOLAR, interp=interp)
        nu_ext = float(nu_interp_jax(jnp.asarray(y_en), interp=interp))
        eps = 1e-6 * y_en
        k0 = (
            math.log(float(nu_interp_jax(jnp.asarray(y_en + eps), interp=interp)))
            - math.log(float(nu_interp_jax(jnp.asarray(y_en - eps), interp=interp)))
        ) / (math.log(y_en + eps) - math.log(y_en - eps))
        l0 = -k0 / (1.0 + k0)
        for form in ("qumond", "aqual"):
            spec = get_gravity_theory(f"{form}_{interp}", g_ext_over_a0=G_EXT_SOLAR)
            tab = get_axisymmetric_force_table(spec)
            r_test = 12.0
            pos = jnp.asarray(
                np.stack([r_test * gl_sin, np.zeros_like(gl_mu), r_test * gl_mu], axis=-1), dtype=jnp.float64
            )
            acc, _ = eval_axisymmetric_accel_and_phi_jax(pos, tab)
            g_r = -np.asarray(jnp.sum(acc * (pos / r_test), axis=-1))
            eta_pde = 0.5 * float(np.sum(gl_w * (g_r * (r_test**2))))

            pos_pe = jnp.asarray([[0.0, 0.0, r_test], [r_test, 0.0, 0.0]], dtype=jnp.float64)
            acc_pe, _ = eval_axisymmetric_accel_and_phi_jax(pos_pe, tab)
            aniso_pde = float(-acc_pe[0, 2]) / float(-acc_pe[1, 0])
            aniso_ana = (1.0 / (1.0 + 0.5 * k0)) if form == "qumond" else math.sqrt(1.0 + l0)

            bz_eta = BZ18_TABLE3[interp][f"eta_{form}"]
            bz_nu = BZ18_TABLE3[interp]["nu_ext"]
            table3_rows.append(
                {
                    "interp": interp,
                    "formulation": form,
                    "nu_ext_ours": round(nu_ext, 4),
                    "nu_ext_bz18": bz_nu,
                    "eta_pde": round(eta_pde, 4),
                    "eta_bz18": bz_eta,
                    "rel_err_pct": round(abs(eta_pde - bz_eta) / bz_eta * 100.0, 4),
                    "g_pol_over_g_eq_pde": round(aniso_pde, 4),
                    "g_pol_over_g_eq_analytic": round(aniso_ana, 4),
                    "pde_residual": float(tab.pde_residual),
                }
            )

    # 2. Banik & Zhao (2018) Fig. 1 radial transition curve eta(r / r_M)
    radii = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
    tabs = {
        name: get_axisymmetric_force_table(get_gravity_theory(name, g_ext_over_a0=G_EXT_SOLAR))
        for name in ("qumond_simple", "aqual_simple", "qumond_mls", "aqual_mls")
    }
    fig1_rows = []
    for r in radii:
        pos = jnp.asarray(np.stack([r * gl_sin, np.zeros_like(gl_mu), r * gl_mu], axis=-1), dtype=jnp.float64)
        row: dict[str, Any] = {"r_over_rM": r, "aN_over_a0": round(1.0 / (r * r), 4)}
        for name, tab in tabs.items():
            acc, _ = eval_axisymmetric_accel_and_phi_jax(pos, tab)
            g_r = -np.asarray(jnp.sum(acc * (pos / r), axis=-1))
            row[name] = round(0.5 * float(np.sum(gl_w * (g_r * (r * r)))), 4)
        row["aqual_minus_qumond_mls_pct"] = round((row["aqual_mls"] - row["qumond_mls"]) / row["qumond_mls"] * 100.0, 2)
        fig1_rows.append(row)

    # 3. Full 3D Sundman-Yoshida orbit library transition & Banik+24 MLS/Simple ratio + GC quadrupole
    a_rm_shells = np.array([0.178, 0.562, 1.0, 1.778, 3.162, 5.623], dtype=np.float64)
    libs = {}
    for tname in ("newton", "qumond_simple", "qumond_mls", "aqual_mls", "mi_mond"):
        g_e = 0.0 if tname == "newton" else G_EXT_SOLAR
        libs[tname] = simulate_3d_orbit_library(
            tname, g_ext_over_a0=g_e, n_orbits=n_orbits, a_rm_grid=a_rm_shells, seed=seed
        )

    def _mean_v(lib: dict[str, Any], idx: int, ori: str = "all") -> float:
        vt = np.hypot(lib["vpar_tilde"][idx], lib["vperp_tilde"][idx]).ravel()
        tw = lib["time_weight"][idx].ravel()
        cgc = lib["abs_cos_psi_gc"][idx].ravel()
        if ori == "par":
            m = cgc > 0.70710678
        elif ori == "perp":
            m = cgc <= 0.70710678
        else:
            m = np.ones_like(tw, dtype=bool)
        w = np.where(m & (tw > 0), tw, 0.0)
        return float(np.sum(w * vt) / np.sum(w))

    orbit_rows = []
    for k, arm in enumerate(a_rm_shells):
        vn = _mean_v(libs["newton"], k)
        orbit_rows.append(
            {
                "a_over_rM": round(float(arm), 3),
                "aN_over_a0": round(float(1.0 / arm**2), 3),
                "newton_mean_vtilde": round(vn, 4),
                "qumond_simple_geff": round((_mean_v(libs["qumond_simple"], k) / vn) ** 2, 4),
                "qumond_mls_geff": round((_mean_v(libs["qumond_mls"], k) / vn) ** 2, 4),
                "aqual_mls_geff": round((_mean_v(libs["aqual_mls"], k) / vn) ** 2, 4),
                "mi_mond_geff": round((_mean_v(libs["mi_mond"], k) / vn) ** 2, 4),
            }
        )

    # Banik et al. (2024) Table 4 MLS-to-Simple velocity excess ratio (published: 0.88)
    v_exc_simple_3d = math.sqrt(orbit_rows[-1]["qumond_simple_geff"]) - 1.0
    v_exc_mls_3d = math.sqrt(orbit_rows[-1]["qumond_mls_geff"]) - 1.0
    mls_over_simple_3d = v_exc_mls_3d / v_exc_simple_3d
    eta_q_mls_pde = next(r["eta_pde"] for r in table3_rows if r["interp"] == "mls" and r["formulation"] == "qumond")
    eta_q_sim_pde = next(r["eta_pde"] for r in table3_rows if r["interp"] == "simple" and r["formulation"] == "qumond")
    mls_over_simple_pde = (math.sqrt(eta_q_mls_pde) - 1.0) / (math.sqrt(eta_q_sim_pde) - 1.0)
    mls_over_simple_bz18 = (math.sqrt(BZ18_TABLE3["mls"]["eta_qumond"]) - 1.0) / (
        math.sqrt(BZ18_TABLE3["simple"]["eta_qumond"]) - 1.0
    )

    quad_rows = {}
    for tname in ("newton", "mi_mond", "qumond_mls", "aqual_mls", "qumond_simple"):
        vp = _mean_v(libs[tname], -1, "par")
        vt = _mean_v(libs[tname], -1, "perp")
        quad_rows[tname] = {
            "v_par": round(vp, 4),
            "v_perp": round(vt, 4),
            "quadrupole_pct": round((vp / vt - 1.0) * 100.0, 2),
        }

    return {
        "g_ext_over_a0": G_EXT_SOLAR,
        "banik_zhao_2018_table3": table3_rows,
        "banik_zhao_2018_fig1": fig1_rows,
        "orbit_3d_transition": orbit_rows,
        "banik_2024_mls_over_simple": {
            "published_table4": 0.88,
            "pde_sqrt_eta_ratio": round(mls_over_simple_pde, 4),
            "bz18_table3_analytic_ratio": round(mls_over_simple_bz18, 4),
            "orbit_3d_ratio": round(mls_over_simple_3d, 4),
        },
        "gc_quadrupole_deep_efe": quad_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-orbits", type=int, default=4096)
    ap.add_argument("--json", type=Path, default=None, help="Optional path to save JSON output")
    args = ap.parse_args()

    rep = run_all_external_benchmarks(n_orbits=args.n_orbits)
    print("=== Banik & Zhao (2018) Table 3 Reproduction (g_ext = 1.785 a_0) ===")
    for r in rep["banik_zhao_2018_table3"]:
        print(
            f"  {r['interp']:8s} {r['formulation']:6s}: nu_ext={r['nu_ext_ours']:.4f} (BZ18 {r['nu_ext_bz18']:.4f}) | "
            f"eta={r['eta_pde']:.4f} (BZ18 {r['eta_bz18']:.4f}, err={r['rel_err_pct']:.3f}%) | "
            f"pol/eq={r['g_pol_over_g_eq_pde']:.4f} (ana {r['g_pol_over_g_eq_analytic']:.4f})"
        )
    b24 = rep["banik_2024_mls_over_simple"]
    print(
        f"\n=== Banik+24 Table 4 MLS/Simple ratio: PDE={b24['pde_sqrt_eta_ratio']:.4f}, "
        f"3D-orbits={b24['orbit_3d_ratio']:.4f} (published: {b24['published_table4']:.2f}) ==="
    )
    print("\n=== Deep-EFE Galactic-Center Quadrupole (<v>_par / <v>_perp) ===")
    for k, v in rep["gc_quadrupole_deep_efe"].items():
        print(f"  {k:14s}: {v['quadrupole_pct']:+.2f}%")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()

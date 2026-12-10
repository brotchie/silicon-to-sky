"""Pair packer with static power-of-2 bucket padding (zero XLA recompilation) & table assembly."""

from __future__ import annotations

import hashlib
import time
from typing import Any

import numpy as np
import pandas as pd

from ..catalog.export import recompute_catalog_masses
from ..catalog.null_calibration import slice_catalog_for_spec
from ..contracts import RunSpec
from ..likelihood.exact_3d import build_4node_qr_tables
from ..likelihood.grid_bspline import build_pure_kepler_6d_beta_tables
from ..likelihood.grid_bspline_3d import build_mond3d_7d_tables
from ..likelihood.polar_harmonic import build_polar_harmonic_table
from ..likelihood.triples import (
    assign_triple_cell_np,
    build_pair_triple_tables_sym_alpha_grav,
    build_sens_grid_from_df,
    precompute_pair_sym_triple_table_np,
)
from ..physics.constants import DR4_EA_BASELINE_YR
from ..physics.mond_fields import get_gravity_theory
from ..physics.mond_pde import theory_g_ratio_curve

STATIC_BUCKETS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)


def next_static_bucket(n: int) -> int:
    for b in STATIC_BUCKETS:
        if n <= b:
            return b
    return int(2 ** np.ceil(np.log2(max(n, 1))))


def _pad1d(arr: np.ndarray, n_pad: int, fill: float) -> np.ndarray:
    out = np.full(n_pad, fill, dtype=arr.dtype)
    out[: len(arr)] = arr
    return out


def compute_catalog_sha256(sub: pd.DataFrame) -> str:
    """Compute a deterministic 16-hex content digest over the sliced pair catalog kinematics & IDs."""
    h_cat = hashlib.sha256()
    for col in ("source_id_1", "source_id_2", "s_au", "vpar_tilde", "vperp_tilde", "m_tot"):
        if col in sub.columns:
            h_cat.update(np.ascontiguousarray(sub[col].to_numpy()).tobytes())
    return h_cat.hexdigest()[:16]


def slice_and_recompute_for_spec(df: pd.DataFrame, spec: RunSpec) -> pd.DataFrame:
    """Apply mass-relation recomputation (if non-default) and RunSpec cuts identically across pack & resume."""
    work = df
    if spec.mass_model != "eem2022" and {"m_g_1", "m_g_2", "bp_rp_1", "bp_rp_2", "v_par", "v_perp", "v_sky"}.issubset(
        df.columns
    ):
        work = recompute_catalog_masses(df, mass_model=spec.mass_model, seed=spec.seed)
    return slice_catalog_for_spec(work, spec)


def pack_catalog_for_spec(
    df: pd.DataFrame,
    spec: RunSpec,
    n_orbits: int = 2_097_152,
    n_triple_draws: int = 131_072,
    precomputed_tab6: dict[str, np.ndarray] | None = None,
    precomputed_tab3d: dict[str, Any] | None = None,
    ea_baseline_yr: float = DR4_EA_BASELINE_YR,
) -> dict[str, Any]:
    """Slice catalog per `RunSpec`, build likelihood tables, and pad arrays to static bucket size."""
    t0 = time.perf_counter()
    sub = slice_and_recompute_for_spec(df, spec)
    n_real = len(sub)
    if n_real == 0:
        raise ValueError(f"Zero pairs remain after applying RunSpec cuts for {spec.name!r}")

    n_pad = next_static_bucket(n_real)
    vp = np.abs(sub["vpar_tilde"].to_numpy(np.float64))
    vt = np.abs(sub["vperp_tilde"].to_numpy(np.float64))
    vcirc = np.maximum(sub["v_circ"].to_numpy(np.float64), 1e-4)
    si = np.clip(sub["sigma_v_sky_rms"].to_numpy(np.float64) / vcirc, 0.005, 0.5)
    sp = np.clip(sub["sig_v_par"].to_numpy(np.float64) / vcirc, 0.005, 0.5) if "sig_v_par" in sub else si
    st = np.clip(sub["sig_v_perp"].to_numpy(np.float64) / vcirc, 0.005, 0.5) if "sig_v_perp" in sub else si
    an = sub["a_n"].to_numpy(np.float64)
    sa = sub["s_au"].to_numpy(np.float64)
    pb = np.clip(sub["p_bg_prior"].to_numpy(np.float64), 0.0, 0.5) if "p_bg_prior" in sub else np.full(n_real, 0.01)
    cid = assign_triple_cell_np(sub["d_pc"].to_numpy(np.float64), sa)

    mask_np = np.zeros(n_pad, dtype=np.float64)
    mask_np[:n_real] = 1.0

    sens_grid = build_sens_grid_from_df(sub, np.ones(n_real, dtype=bool))
    sens_used_fallback = any(bool(cell.get("used_fallback", 0.0) > 0.5) for cell in sens_grid)
    catalog_sha256 = compute_catalog_sha256(sub)
    is_mond3d = spec.likelihood == "mond3d_bspline"
    tab6 = (
        None
        if is_mond3d
        else (precomputed_tab6 or build_pure_kepler_6d_beta_tables(n_orbits=n_orbits, seed=20261204, e_max=spec.e_max))
    )
    triple_interp = "simple" if spec.gravity_interp == "simple" else "mls"
    tt_sym = build_pair_triple_tables_sym_alpha_grav(
        sens_grid,
        n_draws_per_cell=n_triple_draws,
        seed=20261205,
        f_wd_inner=spec.f_dark_wd_raw,
        symmetric_qumond=spec.symmetric_qumond_triples,
        g_ext_over_a0=max(spec.g_ext_over_a0, 0.5),
        interp=triple_interp,
        baseline_yr=ea_baseline_yr,
    )
    pt_raw, zt_raw = precompute_pair_sym_triple_table_np(vp, vt, cid, tt_sym, vt_max=spec.vt_max)
    pt_pad = np.pad(pt_raw, ((0, n_pad - n_real), (0, 0), (0, 0)), mode="edge")
    zt_pad = np.pad(zt_raw, ((0, n_pad - n_real), (0, 0), (0, 0)), mode="edge")

    td = np.float32 if spec.table_dtype == "float32" else np.float64
    out: dict[str, Any] = {
        "n_real": n_real,
        "n_pad": n_pad,
        "catalog_sha256": catalog_sha256,
        "sens_used_fallback": sens_used_fallback,
        "vp_np": _pad1d(vp, n_pad, 0.5),
        "vt_np": _pad1d(vt, n_pad, 0.5),
        "si_np": _pad1d(si, n_pad, 0.04),
        "sig_par_np": _pad1d(sp, n_pad, 0.04),
        "sig_perp_np": _pad1d(st, n_pad, 0.04),
        "an_np": _pad1d(an, n_pad, 1e-10),
        "sa_np": _pad1d(sa, n_pad, 2000.0),
        "pb_np": _pad1d(pb, n_pad, 0.01),
        "cid_np": _pad1d(cid, n_pad, 0).astype(np.int32),
        "mask_np": mask_np,
        "pt_sym_np": np.ascontiguousarray(pt_pad, dtype=np.float64),
        "zt_sym_np": np.ascontiguousarray(zt_pad, dtype=np.float64),
        "surv_frac_np": np.ascontiguousarray(tt_sym["surv_frac"], dtype=np.float64),
        "pack_sec": round(time.perf_counter() - t0, 3),
    }
    if tab6 is not None:
        pp6_raw = tab6["pdf_pure_6d_pad_T"]
        out["pp6_T_np"] = (
            pp6_raw if hasattr(pp6_raw, "__cuda_array_interface__") else np.ascontiguousarray(pp6_raw.astype(td))
        )
        out["zp5_np"] = np.ascontiguousarray(tab6["z_pure_5d_pad"].astype(np.float64))
    if spec.gravity_theory != "scalar_qumond" and not is_mond3d:
        # Provide exact 4096-pt 3D-PDE radial boost LUT for V5.5 CUDA megakernel / scalar template overrides!
        log_an_lut = np.linspace(-15.0, -4.0, 4096, dtype=np.float64)
        g_spec = get_gravity_theory(spec.gravity_theory, g_ext_over_a0=spec.g_ext_over_a0, interp=spec.gravity_interp)
        _, g_lut = theory_g_ratio_curve(g_spec, log10_an_grid=log_an_lut)
        out["g_lut_override"] = np.ascontiguousarray(np.maximum(g_lut, 0.25), dtype=np.float64)
    if is_mond3d:
        theory = "qumond_mls" if spec.gravity_theory == "scalar_qumond" else spec.gravity_theory
        tab3d = precomputed_tab3d or build_mond3d_7d_tables(
            theory_name=theory,
            g_ext_over_a0=spec.g_ext_over_a0,
            n_orbits=spec.mond3d_orbits,
            e_max=min(spec.e_max, 0.995),
            gc_orientation=spec.gc_orientation,
            seed=spec.seed,
        )
        p7_raw = tab3d["pdf_3d_7d_T"]
        out["p7_3d_T_np"] = (
            p7_raw if hasattr(p7_raw, "__cuda_array_interface__") else np.ascontiguousarray(p7_raw, dtype=np.float32)
        )
        out["z6_3d_T_np"] = np.ascontiguousarray(tab3d["z_3d_6d_T"], dtype=np.float64)
        out["mond3d_meta"] = {
            "theory_name": tab3d["theory_name"],
            "gc_orientation": tab3d["gc_orientation"],
            "median_rel_dE": tab3d["median_rel_dE"],
            "pde_residual": tab3d["pde_residual"],
        }
    elif spec.likelihood == "polar_harmonic":
        out["polar_tab"] = build_polar_harmonic_table(
            tab6["pdf_pure_6d_pad"], n_r=spec.polar_n_r, k_harm=spec.polar_k_harm, dtype=td
        )
    elif spec.likelihood == "exact3d_qr":
        out["tab_4q"] = build_4node_qr_tables(
            n_orbits=n_orbits, seed=20261204, e_max=spec.e_max, n_r=spec.polar_n_r, k_harm=spec.polar_k_harm
        )
    h_tab = hashlib.sha256()
    h_tab.update(
        f"{spec.likelihood}|{spec.gravity_theory}|{spec.gc_orientation}|{spec.e_max}|{ea_baseline_yr}".encode()
    )
    h_tab.update(np.ascontiguousarray(out["surv_frac_np"]).tobytes())
    out["table_hash"] = h_tab.hexdigest()[:12]
    out["pack_sec"] = round(time.perf_counter() - t0, 3)
    return out

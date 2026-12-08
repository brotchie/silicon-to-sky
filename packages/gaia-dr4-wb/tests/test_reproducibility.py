"""End-to-end DR4 reproducibility tests: `wb catalog build`, Model B, Bayes factor delta_lnZ, `cpp-cpu-nuts`, and `wb ablate --execute`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from gaia_dr4_io import sid_to_region_prefix
from gaia_dr4_wb.cli import app
from gaia_dr4_wb.contracts import CliEnvelope, RunSpec
from gaia_dr4_wb.inference.evidence import compute_delta_lnz_qumond_vs_newton
from gaia_dr4_wb.inference.mocks import generate_synthetic_dataset
from gaia_dr4_wb.inference.nuts_runner import run_fit_from_spec
from gaia_dr4_wb.inference.pack import pack_catalog_for_spec
from typer.testing import CliRunner


@pytest.mark.oracle
def test_catalog_build_from_mock_store_produces_valid_63_column_catalog(tmp_path: Path):
    """Build a 63-column catalog end-to-end from mock `gaia_source` + `epoch_astrometry` + 3D dust grid."""
    # 1. Tiny flat synthetic 3D dust grid covering full sky & 0..300 pc
    dust_path = tmp_path / "lallement22_lbd_300pc.npz"
    l_rad = np.linspace(0.0, 2.0 * np.pi, 8)
    b_rad = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 6)
    d_pc = np.linspace(0.0, 300.0, 6)
    a550_mag = np.full((len(l_rad), len(b_rad), len(d_pc)), 0.03, dtype=np.float64)
    np.savez(dust_path, l_rad=l_rad, b_rad=b_rad, d_pc=d_pc, a550_mag=a550_mag)

    # 2. Mock LocalNASStore with 2 comoving wide binaries (~2,000 AU at 100 pc -> ~20 arcsec)
    nas = tmp_path / "nas"
    (nas / "gaia_source").mkdir(parents=True)
    sid1, sid2 = (100 << 35) | 1, (100 << 35) | 2
    sid3, sid4 = (200 << 35) | 3, (200 << 35) | 4

    stars = pa.table(
        {
            "source_id": pa.array([sid1, sid2, sid3, sid4], type=pa.int64()),
            "ra": pa.array([120.0, 120.0 + 20.0 / 3600.0, 210.0, 210.0 + 25.0 / 3600.0], type=pa.float64()),
            "dec": pa.array([30.0, 30.0, -25.0, -25.0], type=pa.float64()),
            "parallax": pa.array([10.0, 10.01, 8.0, 7.99], type=pa.float64()),
            "parallax_error": pa.array([0.02, 0.02, 0.02, 0.02], type=pa.float64()),
            "parallax_over_error": pa.array([500.0, 500.0, 400.0, 400.0], type=pa.float64()),
            "pmra": pa.array([15.0, 15.2, -10.0, -9.8], type=pa.float64()),
            "pmra_error": pa.array([0.02, 0.02, 0.02, 0.02], type=pa.float64()),
            "pmdec": pa.array([-8.0, -8.1, 12.0, 11.9], type=pa.float64()),
            "pmdec_error": pa.array([0.02, 0.02, 0.02, 0.02], type=pa.float64()),
            "pmra_pmdec_corr": pa.array([0.0, 0.0, 0.0, 0.0], type=pa.float64()),
            "radial_velocity": pa.array([10.0, 10.1, -5.0, -4.9], type=pa.float64()),
            "radial_velocity_error": pa.array([0.3, 0.3, 0.3, 0.3], type=pa.float64()),
            "phot_g_mean_mag": pa.array([10.2, 11.0, 10.5, 11.4], type=pa.float64()),
            "bp_rp": pa.array([0.85, 1.05, 0.90, 1.15], type=pa.float64()),
            "ruwe": pa.array([1.02, 1.01, 1.04, 1.00], type=pa.float32()),
            "mh_gspphot": pa.array([-0.05, -0.05, 0.02, 0.02], type=pa.float64()),
        }
    )
    pq.write_table(stars, nas / "gaia_source" / "part_000.parquet")

    # 3. Mock Stage 2 AGIS AL epochs for sid1
    reg1 = sid_to_region_prefix(sid1)[:3]
    ea_dir = nas / "epoch_astrometry" / f"region={reg1}"
    ea_dir.mkdir(parents=True)
    rng = np.random.default_rng(42)
    n_ep = 24
    ea_tbl = pa.table(
        {
            "source_id": pa.array([sid1] * n_ep, type=pa.int64()),
            "t_days": pa.array(np.sort(rng.uniform(-600.0, 600.0, size=n_ep)), type=pa.float64()),
            "scan_pos_angle": pa.array(rng.uniform(0.0, 180.0, size=n_ep), type=pa.float64()),
            "parallax_factor_al": pa.array(rng.uniform(-0.8, 0.8, size=n_ep), type=pa.float64()),
            "centroid_pos_al": pa.array(rng.normal(0.0, 0.08, size=n_ep), type=pa.float64()),
            "centroid_pos_error_al": pa.array(np.full(n_ep, 0.08), type=pa.float64()),
        }
    )
    pq.write_table(ea_tbl, ea_dir / "part_000.parquet")

    out_cat = tmp_path / "built_catalog.parquet"
    runner = CliRunner()
    r_build = runner.invoke(
        app,
        [
            "catalog",
            "build",
            "--out",
            str(out_cat),
            "--store",
            "local-nas",
            "--nas-root",
            str(nas),
            "--dust-npz",
            str(dust_path),
            "--json",
        ],
    )
    assert r_build.exit_code == 0, r_build.stdout
    env = CliEnvelope.model_validate_json(r_build.stdout)
    assert env.ok is True
    assert env.data["n_rows"] == 2
    assert env.data["n_columns"] == 63

    r_val = runner.invoke(app, ["catalog", "validate", "--path", str(out_cat), "--json"])
    assert r_val.exit_code == 0
    assert json.loads(r_val.stdout)["data"]["valid"] is True


@pytest.mark.smoke
def test_model_b_binned_gamma_and_bayes_factor_delta_lnz():
    """Verify Model B (11D binned gamma_g) MAP convergence and Newtonian Bayes factor sign."""
    df = generate_synthetic_dataset(n_pairs=180, true_alpha_grav=0.0, seed=321)

    spec_b = RunSpec(
        name="model_b_smoke",
        model_family="model_b_binned_gamma",
        likelihood="bspline6d",
        sampler="local-map",
        seed=321,
    )
    res_b = run_fit_from_spec(df, spec_b, n_orbits=16_384, n_triple_draws=4_096)
    assert res_b.gate.converged is True
    assert len(res_b.parameters) == 11
    assert "gamma_g_gt10kau" in res_b.parameters
    assert 0.80 <= res_b.parameters["gamma_g_gt10kau"].median <= 1.20

    spec_a = RunSpec(name="ev_smoke", model_family="model_a_alpha_grav", sampler="local-map", seed=321)
    packed = pack_catalog_for_spec(df, spec_a, n_orbits=16_384, n_triple_draws=4_096)
    ev = compute_delta_lnz_qumond_vs_newton(packed, spec_a, n_draws=512, seed=321)
    assert np.isfinite(ev["delta_lnz_qumond_minus_newton"])
    # On Newtonian (alpha_grav=0) mock data, QUMOND (alpha_grav=1) is disfavored -> delta_lnZ < 0
    assert ev["delta_lnz_qumond_minus_newton"] < 0.0


@pytest.mark.smoke
def test_cpp_cpu_nuts_and_wb_ablate_execute_and_resume(tmp_path: Path):
    """Verify `cpp-cpu-nuts` via `run_fit_from_spec` and `wb ablate --execute` + `--resume`."""
    df = generate_synthetic_dataset(n_pairs=90, true_alpha_grav=0.0, seed=55)

    # 1. meganuts C++17 CPU backend directly through run_fit_from_spec
    spec_cpu = RunSpec(
        name="cpp_nuts_smoke",
        sampler="cpp-cpu-nuts",
        n_chains=4,
        n_warmup=10,
        n_samples=20,
        seed=55,
    )
    res_cpu = run_fit_from_spec(df, spec_cpu, n_orbits=16_384, n_triple_draws=4_096)
    assert res_cpu.gate.n_divergences == 0
    assert "meganuts C++17" in res_cpu.hardware

    # 2. wb ablate --execute + --resume with tiny 2-spec suite
    cat_path = tmp_path / "mock.parquet"
    df.to_parquet(cat_path, index=False)
    suite_path = tmp_path / "suite.json"
    suite_path.write_text(
        json.dumps(
            {
                "suite": "mini_ablation",
                "specs": [
                    {"name": "s1", "fit_beta_e": True, "sampler": "local-map"},
                    {"name": "s2", "fit_beta_e": False, "sampler": "local-map"},
                ],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "abl_out"
    runner = CliRunner()
    r1 = runner.invoke(
        app,
        [
            "ablate",
            "--suite",
            str(suite_path),
            "--catalog",
            str(cat_path),
            "--backend",
            "local-map",
            "--execute",
            "--out-dir",
            str(out_dir),
            "--json",
        ],
    )
    assert r1.exit_code == 0, r1.stdout
    d1 = json.loads(r1.stdout)["data"]
    assert d1["completed"] == ["s1", "s2"] and d1["resumed"] == []

    # Second run with --resume skips both already-converged checkpoints instantly
    r2 = runner.invoke(
        app,
        [
            "ablate",
            "--suite",
            str(suite_path),
            "--catalog",
            str(cat_path),
            "--backend",
            "local-map",
            "--execute",
            "--resume",
            "--out-dir",
            str(out_dir),
            "--json",
        ],
    )
    assert r2.exit_code == 0, r2.stdout
    d2 = json.loads(r2.stdout)["data"]
    assert d2["completed"] == [] and d2["resumed"] == ["s1", "s2"]


@pytest.mark.oracle
def test_null_control_calibration_and_close_pair_blending_audit():
    """Verify Gaia DR4 null-control calibration (bright gate noise, faint RVS) and close-pair blending audit."""
    import pandas as pd
    from gaia_dr4_wb.catalog import (
        audit_close_pair_blending,
        calibrate_null_controls,
        lookup_magnitude_thresholds,
    )

    rng = np.random.default_rng(2026)
    n_cal = 120
    sids = np.arange(1, n_cal + 1, dtype=np.int64)
    g_mag = np.concatenate([rng.uniform(9.0, 11.4, 60), rng.uniform(13.6, 15.5, 60)])
    is_bright = g_mag < 11.5

    ctrl = pd.DataFrame(
        {
            "source_id": sids,
            "is_clean_single_cal": np.ones(n_cal, dtype=bool),
            "phot_g_mean_mag": g_mag,
            "grvs_mag": g_mag,
            "parallax": np.full(n_cal, 10.0),
            "pmra": np.full(n_cal, 20.0),
            "pmdec": np.full(n_cal, -15.0),
            "radial_velocity": np.full(n_cal, 5.0),
        }
    )
    rv = pd.DataFrame(
        {
            "source_id": sids,
            "rv_n_good": np.full(n_cal, 15),
            "rv_n_good_b0": np.full(n_cal, 14),
            "rv_t4_excess": np.where(is_bright, rng.uniform(0.10, 0.30, n_cal), rng.uniform(0.40, 0.90, n_cal)),
            "rv_t4_excess_b0": np.where(is_bright, rng.uniform(0.10, 0.30, n_cal), rng.uniform(0.40, 0.90, n_cal)),
            "rv_slope_snr": rng.uniform(0.2, 2.5, n_cal),
            "rv_t4_rchi2": np.where(is_bright, 0.80, 2.40),
            "rv_sens_k_100d": np.full(n_cal, 0.5),
            "rv_med": 5.0 + rng.normal(0.0, 0.05, n_cal),
            "rv_n_bit62_rej": np.where(sids <= 5, 1, 0),
        }
    )
    ea = pd.DataFrame(
        {
            "source_id": sids,
            "ea_n_tr": np.full(n_cal, 40),
            "ea_rchi2_form": np.where(is_bright, 1.45, 1.01),
            "ea_rchi2_eff": np.full(n_cal, 0.995),
            "ea_t4_excess": rng.uniform(0.15, 0.40, n_cal),
            "ea_acc_snr_t4": rng.uniform(0.3, 2.6, n_cal),
            "ea_wrms_eff_mas": np.full(n_cal, 0.06),
            "ea_sens_a_3p0yr_mas": np.full(n_cal, 0.012),
            "ea_plx_fit": 10.0 + rng.normal(0.0, 0.01, n_cal),
            "ea_pmra_fit": 20.0 + rng.normal(0.0, 0.01, n_cal),
            "ea_pmdec_fit": -15.0 + rng.normal(0.0, 0.01, n_cal),
        }
    )

    cal = calibrate_null_controls(ctrl, rv, ea, min_bin_count=20)
    assert cal["parity_fullsky"]["n_cal_ea"] == n_cal
    assert cal["parity_fullsky"]["n_bit62_epochs_rejected_ctrl"] == 5
    assert cal["parity_fullsky"]["plx_diff_mad_mas"] < 0.03

    # Bright bin captures formal chi2_form inflation (1.45) restored by sig_eff (0.995)
    ea_bright = cal["ea_cal_by_g"][0]
    assert ea_bright["rchi2_form_med"] > 1.4 and abs(ea_bright["rchi2_eff_med"] - 0.995) < 1e-6
    # Faint RVS bin captures error underestimation > 1.6x
    rv_faint = cal["rv_cal_by_grvs"][-1]
    assert rv_faint["err_inflate"] > 1.6

    # Magnitude threshold lookup returns higher Q98 threshold for faint RVS stars than bright stars
    th = lookup_magnitude_thresholds(
        np.array([10.5, 14.5]), cal["rv_cal_by_grvs"], lo_key="grvs_lo", hi_key="grvs_hi", col="t4_exc_q98"
    )
    assert th[1] > th[0] + 0.3

    # Close-pair blending audit detects anisotropy + multipeak excess at theta < 5" vs isotropic plateau >= 5"
    pairs = pd.DataFrame(
        {
            "theta_arcsec": np.concatenate([np.full(30, 2.5), np.full(30, 8.0)]),
            "ea_pa_align_ratio_1": np.concatenate([np.full(30, 0.87), np.full(30, 1.00)]),
            "ea_pa_align_ratio_2": np.concatenate([np.full(30, 0.88), np.full(30, 0.998)]),
            "ea_mp_frac_1": np.concatenate([np.full(30, 0.25), np.zeros(30)]),
            "ea_mp_frac_2": np.concatenate([np.full(30, 0.15), np.zeros(30)]),
            "ea_bl_frac_1": np.concatenate([np.full(30, 0.10), np.zeros(30)]),
            "ea_bl_frac_2": np.zeros(60),
            "ea_scan_harm_r2_1": np.concatenate([np.full(30, 0.22), np.full(30, 0.04)]),
            "ea_scan_harm_r2_2": np.concatenate([np.full(30, 0.20), np.full(30, 0.04)]),
        }
    )
    audit = audit_close_pair_blending(pairs)
    assert len(audit) == 2
    assert audit[0]["theta_lo_arcsec"] == 2.0 and audit[0]["pa_align_ratio_med"] < 0.90
    assert audit[0]["multipeak_any_frac"] == 1.0
    assert audit[1]["theta_lo_arcsec"] == 7.0 and abs(float(audit[1]["pa_align_ratio_med"]) - 1.0) < 0.01
    assert audit[1]["multipeak_any_frac"] == 0.0

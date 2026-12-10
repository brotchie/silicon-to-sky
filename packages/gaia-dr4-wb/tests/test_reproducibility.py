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
    assert env.data["n_columns"] >= 63
    built_cols = set(pq.read_schema(out_cat).names)
    assert {"in_primary_q98", "in_strict_q95", "ea_sens_a_3p0yr_mas_1", "ea_acc_err_masyr2_1"}.issubset(built_cols)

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


@pytest.mark.oracle
def test_shifted_dec_background_matched_controls_nss_and_7stage_ladder(tmp_path: Path):
    """Verify shifted-Dec background, matched single controls, NSS semi-join, and 7-stage cut ladder."""
    import pandas as pd
    from gaia_dr4_io import LocalNASStore
    from gaia_dr4_wb.catalog import (
        apply_calibrated_cut_ladder,
        compute_pair_position_angles_deg,
        compute_shifted_dec_background,
        estimate_empirical_bg_prior,
        sample_matched_single_controls,
    )

    rng = np.random.default_rng(77)

    # 1. Mock LocalNASStore.fetch_nss_source_ids across 2 NSS subdirectories
    nas = tmp_path / "nas_nss"
    (nas / "Non-single_stars" / "NssTwoBodyOrbit" / "data" / "region=000").mkdir(parents=True)
    (nas / "Non-single_stars" / "NssAccelerationAstro" / "data" / "region=000").mkdir(parents=True)
    pq.write_table(
        pa.table({"source_id": pa.array([101, 202], type=pa.int64())}),
        nas / "Non-single_stars" / "NssTwoBodyOrbit" / "data" / "region=000" / "part.parquet",
    )
    pq.write_table(
        pa.table({"source_id": pa.array([303], type=pa.int64())}),
        nas / "Non-single_stars" / "NssAccelerationAstro" / "data" / "region=000" / "part.parquet",
    )
    store = LocalNASStore(nas)
    assert "non_single_stars" in store.status().tiers_present
    nss = store.fetch_nss_source_ids([101, 303, 999])
    assert nss["nss_2b"] == {101}
    assert nss["nss_acc"] == {303}
    assert nss["nss_any"] == {101, 303}

    # 2. Shifted-Dec background: place two stars separated by exactly +0.5 deg in Dec with same plx/pm
    #    so the +0.5 deg Dec shift matches them as a synthetic chance alignment!
    n_field = 80
    ra = np.concatenate([[150.0, 150.0 + 0.008], rng.uniform(10.0, 350.0, n_field)])
    dec = np.concatenate([[10.0, 10.5], rng.uniform(-60.0, 60.0, n_field)])
    stars = pd.DataFrame(
        {
            "source_id": np.arange(1, len(ra) + 1, dtype=np.int64),
            "ra": ra,
            "dec": dec,
            "parallax": np.full(len(ra), 10.0),
            "parallax_error": np.full(len(ra), 0.02),
            "pmra": np.full(len(ra), 15.0),
            "pmra_error": np.full(len(ra), 0.02),
            "pmdec": np.full(len(ra), -5.0),
            "pmdec_error": np.full(len(ra), 0.02),
            "phot_g_mean_mag": rng.uniform(9.5, 14.5, len(ra)),
            "bp_rp": rng.uniform(0.7, 1.8, len(ra)),
            "ruwe": np.full(len(ra), 1.01),
        }
    )
    bg_df, exposure = compute_shifted_dec_background(stars, shifts_deg=(0.5, -0.5))
    assert exposure == 4.0
    assert len(bg_df) >= 2  # directed +0.5 and -0.5 match on the injected pair

    # 3. Matched single-star control sampling + pair PA calculation
    mock_pairs = pd.DataFrame(
        {
            "source_id_1": [1, 3, 5, 7, 9, 11, 13, 15, 17],
            "source_id_2": [2, 4, 6, 8, 10, 12, 14, 16, 18],
            "ra_1": np.full(9, 150.0),
            "dec_1": np.full(9, 10.0),
            "ra_2": np.full(9, 150.01),
            "dec_2": np.full(9, 10.0),
            "b_gal_1": np.full(9, 30.0),
            "s_au": np.full(9, 3000.0),
            # Row 0: clean primary & strict
            # Row 1: theta < 5" (fails Stage 1)
            # Row 2: NSS flagged (fails Stage 2)
            # Row 3: RUWE = 1.35 (fails Stage 3)
            # Row 4: bit-62 >= 2 (fails Stage 4)
            # Row 5: ea_mp_frac > 0.05 (fails Stage 5)
            # Row 6: cmd_delta_mg_dr4 <= -0.35 (fails Stage 6)
            # Row 7: RUWE = 1.20 (passes Primary Stage 6, fails Strict Stage 7!)
            # Row 8: ea_t4_excess = 0.22 (fails Stage 5 under default Q98 = 0.15)
            "theta_arcsec": [15.0, 3.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0],
            "v_tilde": np.full(9, 0.7),
            "sigma_v_sky_rms": np.full(9, 0.01),
            "v_circ": np.full(9, 0.5),
            "in_nss_any_1": [False, False, True, False, False, False, False, False, False],
            "ruwe_1": [1.02, 1.02, 1.02, 1.35, 1.02, 1.02, 1.02, 1.20, 1.02],
            "ruwe_2": np.full(9, 1.01),
            "ea_n_tr_1": np.full(9, 30.0),
            "ea_n_tr_2": np.full(9, 30.0),
            "rv_n_good_1": np.full(9, 12.0),
            "rv_n_good_2": np.full(9, 12.0),
            "rv_n_bit62_rej_1": [0, 0, 0, 0, 2, 0, 0, 0, 0],
            "ea_mp_frac_1": [0.0, 0.0, 0.0, 0.0, 0.0, 0.10, 0.0, 0.0, 0.0],
            "ea_t4_excess_1": [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.22],
            "cmd_delta_mg_dr4_1": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.50, 0.0, 0.0],
            "cmd_delta_mg_dr4_2": np.zeros(9),
        }
    )
    pa_map = compute_pair_position_angles_deg(mock_pairs)
    assert abs(pa_map[1] - 90.0) < 0.2  # due East -> PA = 90 deg

    p_bg = estimate_empirical_bg_prior(mock_pairs, bg_df, exposure=exposure)
    assert p_bg.shape == (9,) and np.all((p_bg >= 1e-4) & (p_bg <= 0.50))

    ctrl = sample_matched_single_controls(stars, mock_pairs, n_target=40, nss_ids={25, 26})
    assert len(ctrl) > 0
    assert not bool(ctrl["source_id"].isin(range(1, 19)).any())

    m_prim, m_strict, counts = apply_calibrated_cut_ladder(mock_pairs)
    assert counts["stage1_base_6d"] == 8
    assert counts["stage2_nss_ipd_sb2"] == 7
    assert counts["stage3_ruwe"] == 6
    assert counts["stage4_raw_rvs"] == 5
    assert counts["stage5_raw_ccd"] == 3
    assert counts["stage6_primary_cmd"] == 2  # rows 0 and 7
    assert counts["stage7_strict_q95"] == 1  # row 0 only
    assert list(np.flatnonzero(m_prim)) == [0, 7]
    assert list(np.flatnonzero(m_strict)) == [0]

    # 4. Fail-closed NaN test on present quality columns
    nan_pairs = mock_pairs.iloc[[0, 0, 0, 0]].copy().reset_index(drop=True)
    nan_pairs.loc[1, "ruwe_1"] = np.nan
    nan_pairs.loc[2, "ea_t4_excess_1"] = np.nan
    nan_pairs.loc[3, "cmd_delta_mg_dr4_1"] = np.nan
    m_nan_p, m_nan_s, _ = apply_calibrated_cut_ladder(nan_pairs)
    assert list(np.flatnonzero(m_nan_p)) == [0]
    assert list(np.flatnonzero(m_nan_s)) == [0]


@pytest.mark.oracle
def test_angular_pair_finder_survives_parallax_noise_and_nan_rv():
    """Verify 2D angular KDTree recovers a 150 pc pair with 2.5 pc LOS parallax scatter and NaN radial_velocity."""
    import pandas as pd
    from gaia_dr4_wb.catalog.pair_finder import find_wide_pairs_3d_dust
    from gaia_dr4_wb.likelihood.triples import (
        build_pair_triple_tables_sym_alpha_grav,
        build_sens_grid_from_df,
        precompute_pair_sym_triple_table_np,
    )

    # True pair at ~150 pc (plx ~ 6.67 mas), separated by 20" (s ~ 3,000 AU),
    # with 0.12 mas parallax difference (~2.7 pc LOS offset, >> 0.22 pc 3D ball!) within 2-sigma of 0.05 mas errors.
    stars = pd.DataFrame(
        {
            "source_id": [1001, 1002],
            "ra": [180.0, 180.0 + 20.0 / 3600.0],
            "dec": [0.0, 0.0],
            "parallax": [6.73, 6.61],
            "parallax_error": [0.05, 0.05],
            "pmra": [12.0, 12.1],
            "pmra_error": [0.04, 0.04],
            "pmdec": [-8.0, -8.05],
            "pmdec_error": [0.04, 0.04],
            "pmra_pmdec_corr": [0.0, 0.0],
            "radial_velocity": [np.nan, np.nan],
            "radial_velocity_error": [np.nan, np.nan],
            "phot_g_mean_mag": [11.0, 11.8],
            "bp_rp": [0.95, 1.15],
            "ruwe": [1.01, 1.02],
        }
    )
    pairs = find_wide_pairs_3d_dust(stars, max_s_au=30_000.0, min_s_au=500.0, max_d_pc=250.0)
    assert len(pairs) == 1
    assert np.isfinite(pairs["v_sky"].iloc[0])
    assert 2500.0 < pairs["s_au"].iloc[0] < 3500.0
    assert np.isnan(pairs["drv_corr"].iloc[0])

    # Also check triple normalizer Z_trip(vt_max) scales smoothly for intermediate vt_max values
    sens = build_sens_grid_from_df(pairs, np.ones(1, dtype=bool))
    tt = build_pair_triple_tables_sym_alpha_grav(sens, n_draws_per_cell=4096, seed=123, symmetric_qumond=False)
    _, z15 = precompute_pair_sym_triple_table_np(np.array([0.5]), np.array([0.5]), np.array([0]), tt, vt_max=1.5)
    _, z25 = precompute_pair_sym_triple_table_np(np.array([0.5]), np.array([0.5]), np.array([0]), tt, vt_max=2.5)
    _, z32 = precompute_pair_sym_triple_table_np(np.array([0.5]), np.array([0.5]), np.array([0]), tt, vt_max=3.2)
    _, z40 = precompute_pair_sym_triple_table_np(np.array([0.5]), np.array([0.5]), np.array([0]), tt, vt_max=4.0)
    assert float(z15.mean()) < float(z25.mean()) < float(z32.mean()) < float(z40.mean())

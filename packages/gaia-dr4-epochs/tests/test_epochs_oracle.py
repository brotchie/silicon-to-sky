"""Oracle synthetic orbital injection-recovery & legacy parity tests for `gaia-dr4-epochs`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from gaia_dr4_epochs import (
    NS_PER_DAY,
    REF_EPOCH_DAY,
    combine_fov_ccd_transit,
    extract_epoch_metrics,
    fit_al_epochs,
    fit_raw_ccd_epochs,
    fit_rv_epochs,
)
from gaia_dr4_io import LocalNASStore, sid_to_region_prefix


@pytest.mark.oracle
def test_rv_kernel_null_vs_injected_binary_and_slope():
    rng = np.random.default_rng(123)
    n = 45
    t_days = REF_EPOCH_DAY + np.sort(rng.uniform(-900.0, 900.0, size=n))
    err = np.full(n, 0.35, dtype=np.float64)
    zeros = np.zeros(n, dtype=np.int64)
    zf = np.zeros(n, dtype=np.float64)
    vb = np.full(n, 8.0)
    vbe = np.full(n, 1.0)

    # 1. Pure single star (white noise)
    rv_null = 12.5 + rng.normal(0.0, err)
    m_null = fit_rv_epochs(t_days, rv_null, err, zeros, zf, zf, zf, vb, vbe, zeros)
    assert m_null["rv_n_good"] == n
    assert m_null["rv_t4_excess"] < 0.45
    assert m_null["rv_slope_snr"] < 3.0
    assert m_null["rv_sens_k_100d"] < 0.20

    # 2. Injected 120-day binary (K = 6.0 km/s)
    rv_bin = rv_null + 6.0 * np.sin(2.0 * np.pi * (t_days - REF_EPOCH_DAY) / 120.0)
    m_bin = fit_rv_epochs(t_days, rv_bin, err, zeros, zf, zf, zf, vb, vbe, zeros)
    assert m_bin["rv_t4_excess"] > 2.0
    assert m_bin["rv_jitter_kms"] > 3.0

    # 3. Injected long-period linear slope (2.5 km/s/yr)
    rv_slope = rv_null + 2.5 * ((t_days - REF_EPOCH_DAY) / 365.25)
    m_sl = fit_rv_epochs(t_days, rv_slope, err, zeros, zf, zf, zf, vb, vbe, zeros)
    assert abs(m_sl["rv_slope_kmsyr"] - 2.5) < 0.25
    assert m_sl["rv_slope_snr"] > 15.0


@pytest.mark.oracle
def test_al_kernel_5p_recovery_and_7p_acceleration_injection():
    rng = np.random.default_rng(456)
    n = 90
    t_days = np.sort(rng.uniform(-900.0, 900.0, size=n))
    dt = t_days / 365.25
    psi_deg = rng.uniform(0.0, 180.0, size=n)
    psi = np.deg2rad(psi_deg)
    pf = rng.uniform(-0.9, 0.9, size=n)
    sig = np.full(n, 0.08, dtype=np.float64)

    # True 5p star: plx=10.0 mas, pmra=25.0 mas/yr, pmdec=-15.0 mas/yr
    eta_true = 10.0 * pf + 25.0 * dt * np.sin(psi) - 15.0 * dt * np.cos(psi)
    eta_null = eta_true + rng.normal(0.0, sig)
    m_null = fit_al_epochs(t_days, psi_deg, pf, eta_null, sig, sig, pair_pa_deg=45.0)
    assert abs(m_null["ea_plx_fit"] - 10.0) < 0.08
    assert abs(m_null["ea_pmra_fit"] - 25.0) < 0.05
    assert m_null["ea_t4_excess"] < 0.45
    assert m_null["ea_acc_snr_t4"] < 3.5

    # Inject 0.8 mas/yr^2 acceleration along RA
    eta_acc = eta_null + 0.5 * (dt**2) * 0.8 * np.sin(psi)
    m_acc = fit_al_epochs(t_days, psi_deg, pf, eta_acc, sig, sig, pair_pa_deg=45.0)
    assert abs(m_acc["ea_acc_amp_masyr2"] - 0.8) < 0.12
    assert m_acc["ea_acc_snr_t4"] > 10.0
    assert m_acc["ea_dchi2_acc_t4"] > 50.0


@pytest.mark.parity
def test_exact_parity_with_frozen_stage2_golden():
    fixture_path = Path(__file__).resolve().parent / "fixtures" / "stage2_golden.json"
    golden = json.loads(fixture_path.read_text(encoding="utf-8"))

    rng = np.random.default_rng(golden["seed"])
    n = int(golden["n"])
    t_days = np.sort(rng.uniform(-800.0, 800.0, size=n))
    psi_deg = rng.uniform(0.0, 180.0, size=n)
    pf = rng.uniform(-0.8, 0.8, size=n)
    sig = rng.uniform(0.05, 0.15, size=n)
    eta = rng.normal(0.0, sig)

    a_new = fit_al_epochs(t_days, psi_deg, pf, eta, sig, sig, pair_pa_deg=float(golden["pair_pa_deg"]))
    a_old = {k: (np.nan if v is None else float(v)) for k, v in golden["al_metrics"].items()}
    assert set(a_new.keys()) == set(a_old.keys())
    for k in a_new:
        np.testing.assert_allclose(a_new[k], a_old[k], rtol=1e-11, atol=1e-12, equal_nan=True)


@pytest.mark.oracle
def test_extract_epoch_metrics_over_mock_nas_store(tmp_path: Path):
    sid = (42 << 35) | 77
    reg = sid_to_region_prefix(sid)[:3]
    d = tmp_path / "epoch_astrometry" / f"region={reg}"
    d.mkdir(parents=True)
    rng = np.random.default_rng(11)
    n = 30
    tbl = pa.table(
        {
            "source_id": pa.array([sid] * n, type=pa.int64()),
            "t_days": pa.array(np.sort(rng.uniform(-700.0, 700.0, size=n)), type=pa.float64()),
            "scan_pos_angle": pa.array(rng.uniform(0.0, 180.0, size=n), type=pa.float64()),
            "parallax_factor_al": pa.array(rng.uniform(-0.8, 0.8, size=n), type=pa.float64()),
            "centroid_pos_al": pa.array(rng.normal(0.0, 0.1, size=n), type=pa.float64()),
            "centroid_pos_error_al": pa.array(np.full(n, 0.1), type=pa.float64()),
        }
    )
    pq.write_table(tbl, d / "part_000.parquet")

    store = LocalNASStore(tmp_path)
    ckpt = tmp_path / "out_ea.parquet"
    res = extract_epoch_metrics(store, [sid], kind="ea", checkpoint_path=ckpt)
    assert res.num_rows == 1
    assert ckpt.exists()
    assert res["source_id"][0].as_py() == sid
    assert res["ea_n_tr"][0].as_py() == n


@pytest.mark.oracle
def test_raw_9ccd_fov_combiner_bright_gate_noise_and_cr_clipping(tmp_path: Path):
    """Verify 9-CCD FoV transit combination protects against bright-star gate noise, clips CRs, and tracks flags."""
    rng = np.random.default_rng(789)
    n_tr = 36
    sid = (77 << 35) | 123
    reg = sid_to_region_prefix(sid)[:3]

    # Single-transit unit check: 9 CCDs with 1 cosmic-ray outlier (25 mas) + 1 AGIS-rejected CCD
    al_9 = [0.02, -0.01, 0.03, -0.02, 25.0, 0.01, -0.03, 0.00, 99.0]
    err_9 = [0.02] * 9
    t_9 = [(REF_EPOCH_DAY + 10.0 + 0.0001 * k) * NS_PER_DAY for k in range(9)]
    psi_9 = [35.0] * 9
    used_9 = [True, True, True, True, True, True, True, True, False]
    c0 = combine_fov_ccd_transit(
        al_9,
        err_9,
        t_9,
        psi_9,
        used_9,
        parallax_factor_al=0.4,
        obs_time_bary_corr_ns=0.0,
        blended=[False] * 9,
        multipeak=[False, True] + [False] * 7,
        gates=[0, 4] + [0] * 7,
        g_class=[1] * 9,
    )
    assert c0 is not None
    # Rejected CCD (index 8) + 25 mas CR (index 4) excluded -> 7 clean CCDs remain, eta near 0!
    assert c0["n_ccd"] == 7
    assert abs(float(c0["eta"])) < 0.03
    assert c0["multipeak"] == 1 and c0["blended"] == 0 and c0["gate"] == 4 and c0["g_class"] == 1

    # Full-star raw nested-list EpochAstrometryGoldenSample simulation with bright-star gate noise:
    # formal per-CCD error = 0.02 mas, true intra-transit CCD scatter = 0.09 mas (4.5x underestimated!).
    # Under sig_form, reduced chi2 >> 2; under sig_eff = max(sig_form, s_ccd/sqrt(N_ccd)), chi2_eff ~ 1!
    t_rel_days = np.sort(rng.uniform(-750.0, 750.0, size=n_tr))
    dt = t_rel_days / 365.25
    psi_deg = rng.uniform(0.0, 180.0, size=n_tr)
    pf = rng.uniform(-0.85, 0.85, size=n_tr)
    eta_true = 12.0 * pf + 18.0 * dt * np.sin(np.deg2rad(psi_deg)) - 9.0 * dt * np.cos(np.deg2rad(psi_deg))

    transits = []
    for i in range(n_tr):
        # 9 CCD measurements with 4.5x bright-star gate scatter around true AL position
        ccd_vals = eta_true[i] + rng.normal(0.0, 0.09, size=9)
        if i % 9 == 0:
            ccd_vals[3] += 18.0  # inject single-CCD cosmic ray
        transits.append(
            {
                "obs_time_tcb": [float((REF_EPOCH_DAY + t_rel_days[i]) * NS_PER_DAY)] * 9,
                "obs_time_bary_corr": 0.0,
                "scan_pos_angle": [float(psi_deg[i])] * 9,
                "parallax_factor_al": float(pf[i]),
                "centroid_pos_al": ccd_vals.tolist(),
                "centroid_pos_error_al": [0.02] * 9,
                "used_by_agis_al": [True] * 9,
                "blended": [i < 2] + [False] * 8,
                "multipeak": [i < 3] + [False] * 8,
                "gates": [4 if i % 2 == 0 else 7] + [0] * 8,
                "g_class": [0] * 9,
            }
        )
    # Add 2 fully AGIS-rejected transits (including null parallax_factor_al like real DR4!) to verify ea_agis_reject_frac
    for _ in range(2):
        transits.append(
            {
                "obs_time_tcb": [float(REF_EPOCH_DAY * NS_PER_DAY)] * 9,
                "obs_time_bary_corr": 0.0,
                "scan_pos_angle": [45.0] * 9,
                "parallax_factor_al": None,
                "centroid_pos_al": [0.0] * 9,
                "centroid_pos_error_al": [0.02] * 9,
                "used_by_agis_al": [False] * 9,
                "blended": [False] * 9,
                "multipeak": [False] * 9,
                "gates": [0] * 9,
                "g_class": [0] * 9,
            }
        )

    fit = fit_raw_ccd_epochs(transits, pair_pa_deg=60.0)
    assert fit is not None
    assert fit["ea_n_tr"] == n_tr
    assert fit["ea_n_tot_tr"] == n_tr + 2
    assert abs(fit["ea_agis_reject_frac"] - (2.0 / (n_tr + 2))) < 1e-12
    assert abs(fit["ea_plx_fit"] - 12.0) < 0.08
    # Gate-noise protection check: formal rchi2 inflated >> 2, effective rchi2 restored near 1!
    assert fit["ea_rchi2_form"] > 5.0
    assert 0.4 < fit["ea_rchi2_eff"] < 2.2
    assert abs(fit["ea_bl_frac"] - (2.0 / n_tr)) < 1e-12
    assert abs(fit["ea_mp_frac"] - (3.0 / n_tr)) < 1e-12
    assert fit["ea_n_unique_gates"] == 2 and fit["ea_max_gate"] == 7
    assert np.isfinite(fit["ea_pa_align_ratio"])

    # Verify auto-detection inside extract_epoch_metrics over a nested-list raw DR4 mock NAS store
    d = tmp_path / "epoch_astrometry" / f"region={reg}"
    d.mkdir(parents=True)
    tbl = pa.table(
        {
            "source_id": pa.array([sid] * len(transits), type=pa.int64()),
            "obs_time_tcb": pa.array([tr["obs_time_tcb"] for tr in transits], type=pa.list_(pa.float64())),
            "obs_time_bary_corr": pa.array([tr["obs_time_bary_corr"] for tr in transits], type=pa.float64()),
            "scan_pos_angle": pa.array([tr["scan_pos_angle"] for tr in transits], type=pa.list_(pa.float64())),
            "parallax_factor_al": pa.array([tr["parallax_factor_al"] for tr in transits], type=pa.float64()),
            "centroid_pos_al": pa.array([tr["centroid_pos_al"] for tr in transits], type=pa.list_(pa.float64())),
            "centroid_pos_error_al": pa.array(
                [tr["centroid_pos_error_al"] for tr in transits], type=pa.list_(pa.float64())
            ),
            "used_by_agis_al": pa.array([tr["used_by_agis_al"] for tr in transits], type=pa.list_(pa.bool_())),
            "blended": pa.array([tr["blended"] for tr in transits], type=pa.list_(pa.bool_())),
            "multipeak": pa.array([tr["multipeak"] for tr in transits], type=pa.list_(pa.bool_())),
            "gates": pa.array([tr["gates"] for tr in transits], type=pa.list_(pa.int32())),
            "g_class": pa.array([tr["g_class"] for tr in transits], type=pa.list_(pa.int32())),
        }
    )
    pq.write_table(tbl, d / "part_raw.parquet")
    store = LocalNASStore(tmp_path)
    out_tbl = extract_epoch_metrics(store, [sid], kind="ea", pair_pa_map={sid: 60.0})
    assert out_tbl.num_rows == 1
    assert out_tbl["ea_n_tr"][0].as_py() == n_tr
    assert out_tbl["ea_max_gate"][0].as_py() == 7
    assert np.isclose(out_tbl["ea_rchi2_eff"][0].as_py(), fit["ea_rchi2_eff"], rtol=1e-12)

    # Also verify real ESA DR4 RvsEpochParametersSingle schema (obs_time_rv, nullable 64-bit rv_invalid_reason, bit 62)
    rv_dir = tmp_path / "Spectroscopy" / "RvsEpochParametersSingle" / "data" / f"region={reg}"
    rv_dir.mkdir(parents=True)
    n_rv = 20
    t_rv = REF_EPOCH_DAY + np.linspace(-600.0, 600.0, n_rv)
    inv_rv: list[int | None] = [0] * 16 + [512, 1 << 62, None, 0]
    rv_vals = 15.0 + rng.normal(0.0, 0.3, size=n_rv)
    rv_tbl = pa.table(
        {
            "source_id": pa.array([sid] * n_rv, type=pa.int64()),
            "obs_time_rv": pa.array(t_rv, type=pa.float64()),
            "radial_velocity": pa.array(rv_vals, type=pa.float32()),
            "radial_velocity_error": pa.array(np.full(n_rv, 0.3), type=pa.float32()),
            "rv_invalid_reason": pa.array(inv_rv, type=pa.int64()),
            "rv_assumed_sb2": pa.array([False] * 18 + [None, False], type=pa.bool_()),
            "rv_outlier_probability": pa.array([0.01] * 18 + [None, 0.01], type=pa.float32()),
            "emission_lines": pa.array([False] * 18 + [None, False], type=pa.bool_()),
            "vbroad": pa.array(np.full(n_rv, 7.5), type=pa.float32()),
            "vbroad_error": pa.array(np.full(n_rv, 0.8), type=pa.float32()),
            "vbroad_invalid_reason": pa.array([0] * 18 + [None, 0], type=pa.int32()),
            "unused_extra_col": pa.array(np.zeros(n_rv), type=pa.float64()),
        }
    )
    pq.write_table(rv_tbl, rv_dir / "part_rv.parquet")
    out_rv = extract_epoch_metrics(store, [sid], kind="rv")
    assert out_rv.num_rows == 1
    # Strict default rejects bit-9 (512 = outlier prob), bit-62, and null: 17 good bit-0 transits
    assert out_rv["rv_n_good"][0].as_py() == 17
    assert out_rv["rv_n_good_b0"][0].as_py() == 17
    assert out_rv["rv_n_inv512"][0].as_py() == 1
    assert out_rv["rv_n_bit62_rej"][0].as_py() == 1
    assert abs(float(out_rv["rv_med"][0].as_py()) - 15.0) < 0.3

    # Opt-in diagnostic mode `allow_bit9_outlier=True` includes the 512 transit
    inv_arr = np.array([x if x is not None else -1 for x in inv_rv], dtype=np.int64)
    zf = np.zeros(n_rv, dtype=np.float64)
    m_opt = fit_rv_epochs(
        t_rv,
        rv_vals,
        np.full(n_rv, 0.3),
        inv_arr,
        zf,
        zf,
        zf,
        np.full(n_rv, 7.5),
        np.full(n_rv, 0.8),
        np.zeros(n_rv, dtype=np.int64),
        allow_bit9_outlier=True,
    )
    assert m_opt["rv_n_good"] == 18
    assert m_opt["rv_n_good_b0"] == 17
    assert m_opt["rv_n_inv512"] == 1

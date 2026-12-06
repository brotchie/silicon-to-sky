"""Oracle synthetic orbital injection-recovery & legacy parity tests for `gaia-dr4-epochs`."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from gaia_dr4_epochs import REF_EPOCH_DAY, extract_epoch_metrics, fit_al_epochs, fit_rv_epochs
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
def test_exact_parity_with_legacy_stage2_kernels():
    repo_root = Path(__file__).resolve().parents[3]
    legacy_path = repo_root / "spikes" / "gaia-dr4-wide-binaries" / "stage2_kernels.py"
    if not legacy_path.exists():
        pytest.skip("Legacy spike not present")
    spec = importlib.util.spec_from_file_location("legacy_stage2_kernels", legacy_path)
    assert spec and spec.loader
    leg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(leg)

    rng = np.random.default_rng(789)
    n = 50
    t_days = np.sort(rng.uniform(-800.0, 800.0, size=n))
    psi_deg = rng.uniform(0.0, 180.0, size=n)
    pf = rng.uniform(-0.8, 0.8, size=n)
    sig = rng.uniform(0.05, 0.15, size=n)
    eta = rng.normal(0.0, sig)

    a_new = fit_al_epochs(t_days, psi_deg, pf, eta, sig, sig, pair_pa_deg=30.0)
    a_old = leg.fit_al_epochs(t_days, psi_deg, pf, eta, sig, sig, pair_pa_deg=30.0)
    assert set(a_new.keys()) == set(a_old.keys())
    for k in a_new:
        np.testing.assert_allclose(a_new[k], a_old[k], rtol=0.0, atol=1e-14, equal_nan=True)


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

"""Offline ($0) contract, parity, CPU-mirror NUTS, Morton, ptxas-parser & CLI tests for `meganuts`."""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
from pathlib import Path

import meganuts
import numpy as np
import pytest
from scipy.special import expit

PKG_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = PKG_ROOT / "examples"


def _ptr_f64(a: np.ndarray):
    return np.ascontiguousarray(a, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(a: np.ndarray):
    return np.ascontiguousarray(a, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


@pytest.mark.contract
def test_include_dir_and_cli_info_and_init(tmp_path: Path):
    inc = meganuts.include_dir()
    assert (inc / "meganuts" / "meganuts.cuh").exists()
    assert (inc / "meganuts" / "nuts_fsm.cuh").exists()
    assert (inc / "meganuts" / "tiles.cuh").exists()

    p1 = subprocess.run(
        [sys.executable, "-m", "meganuts.cli", "info", "--json"], capture_output=True, text=True, check=True
    )
    info = json.loads(p1.stdout)
    assert info["package"] == "meganuts"
    assert Path(info["include_dir"]).exists()

    scaf = tmp_path / "demo_model"
    p2 = subprocess.run(
        [sys.executable, "-m", "meganuts.cli", "init", str(scaf), "--dim", "7", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(p2.stdout)
    assert out["dim"] == 7
    assert "ModelDefaults<7," in (scaf / "model.cuh").read_text(encoding="utf-8")
    # Verify scaffolded model.cuh compiles cleanly on host C++17
    tu = scaf / "check_tu.cpp"
    tu.write_text('#include "model.cuh"\nextern "C" int smoke_dim() { return CustomModel::DIM; }\n', encoding="utf-8")
    built = meganuts.compile_cpu(tu, out_so=scaf / "libsmoke.so", extra_include_dirs=[scaf])
    assert ctypes.CDLL(str(built.so_path)).smoke_dim() == 7


@pytest.mark.contract
def test_ptxas_log_parser_real_a100_output():
    sample_log = """
ptxas info    : Compiling entry function '_Z21nuts_v3_scalar_kernel' for 'sm_80'
ptxas info    : Function properties for _Z21nuts_v3_scalar_kernel
    176 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads
ptxas info    : Used 255 registers, 176 bytes cumulative stack size, 17368 bytes smem, 576 bytes cmem[0], 776 bytes cmem[2]
ptxas info    : Function properties for block_eval_v3_scalar
    0 bytes stack frame, 16 bytes spill stores, 24 bytes spill loads
ptxas info    : Compiling entry function '_Z21nuts_v3_128r' for 'sm_80'
ptxas info    : Used 128 registers, 480 bytes cumulative stack size, 17368 bytes smem, 576 bytes cmem[0]
    0 bytes stack frame, 492 bytes spill stores, 600 bytes spill loads
"""
    ks = meganuts.parse_ptxas_log(sample_log)
    assert len(ks) == 2
    assert ks[0].arch == "sm_80"
    assert ks[0].registers == 255
    assert ks[0].spill_stores_bytes == 32
    assert ks[0].spill_loads_bytes == 40
    assert ks[0].smem_bytes == 17368
    assert ks[0].max_blocks_per_sm(256) == 1
    assert ks[1].registers == 128
    assert ks[1].max_blocks_per_sm(256) == 2


@pytest.mark.oracle
def test_morton_sort_preserves_locality_and_is_bijection():
    rng = np.random.default_rng(7)
    coords = rng.uniform(0.0, 1.0, size=(512, 4))
    perm = meganuts.morton_sort_nd(coords, bits=10)
    assert len(perm) == 512
    assert np.array_equal(np.sort(perm), np.arange(512))
    # Morton-sorted adjacent points must be much closer on average than unsorted
    d_raw = np.mean(np.linalg.norm(np.diff(coords, axis=0), axis=1))
    d_morton = np.mean(np.linalg.norm(np.diff(coords[perm], axis=0), axis=1))
    assert d_morton < 0.45 * d_raw

    ia = rng.integers(0, 10, 256)
    isg = rng.integers(0, 5, 256)
    ip = rng.integers(0, 64, 256)
    it = rng.integers(0, 64, 256)
    p4 = meganuts.cell_morton_perm(ia, isg, ip, it)
    assert np.array_equal(np.sort(p4), np.arange(256))


@pytest.mark.parity
def test_eight_schools_cpu_mirror_gate1_and_nuts_smoke(tmp_path: Path):
    """Compile Example 01 (DIM=10), verify Gate 1 < 1e-12 vs exact Python oracle, and run CPU NUTS."""
    res = meganuts.compile_cpu(EXAMPLES_DIR / "01_eight_schools" / "cpu_entry.cpp", out_so=tmp_path / "lib8s.so")
    lib = ctypes.CDLL(str(res.so_path))
    dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32)
    lib.eight_schools_eval_cpu.argtypes = [ctypes.c_int, dp, dp, dp, dp, dp, dp, dp]
    lib.eight_schools_nuts_cpu.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_uint64,
        dp,
        dp,
        dp,
        dp,
        dp,
        ip,
        ip,
    ]

    y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], dtype=np.float64)
    sigma = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0], dtype=np.float64)

    def ref_vg_u(u: np.ndarray) -> tuple[float, np.ndarray]:
        mu, log_tau, eta = u[0], u[1], u[2:]
        tau = np.exp(log_tau)
        resid = y - (mu + tau * eta)
        inv_s2 = 1.0 / (sigma**2)
        ll = -0.5 * float(np.sum((resid**2) * inv_s2))
        r2 = (tau / 5.0) ** 2
        lp = -0.5 * (mu / 5.0) ** 2 - np.log(1.0 + r2) + log_tau - 0.5 * float(np.sum(eta**2))
        g = np.zeros(10, dtype=np.float64)
        d_th = resid * inv_s2
        g[0] = float(np.sum(d_th)) - mu / 25.0
        g[1] = float(np.sum(d_th * tau * eta)) - (2.0 * r2) / (1.0 + r2) + 1.0
        g[2:] = d_th * tau - eta
        return ll + lp, g

    w = meganuts.compute_map_whitening(ref_vg_u, np.zeros(10))
    u_map, L_chol = w["u_map"], w["L_chol"]

    def ref_vg_z(z: np.ndarray) -> tuple[float, np.ndarray]:
        lp, gu = ref_vg_u(u_map + L_chol @ z)
        return lp, L_chol.T @ gu

    def cand_vg_z(z: np.ndarray) -> tuple[float, np.ndarray]:
        z2 = np.ascontiguousarray(z.reshape(1, 10), dtype=np.float64)
        lp = np.zeros(1, dtype=np.float64)
        gz = np.zeros((1, 10), dtype=np.float64)
        lib.eight_schools_eval_cpu(
            1, _ptr_f64(z2), _ptr_f64(u_map), _ptr_f64(L_chol), _ptr_f64(y), _ptr_f64(sigma), _ptr_f64(lp), _ptr_f64(gz)
        )
        return float(lp[0]), gz[0]

    rng = np.random.default_rng(123)
    z_pts = rng.normal(0.0, 1.5, size=(12, 10))
    fd = meganuts.check_grad_vs_fd(cand_vg_z, z_pts[:4])
    assert fd["pass"], fd
    g1 = meganuts.check_gate1_pointwise(cand_vg_z, ref_vg_z, z_pts, tol_ll=1e-11, tol_grad=1e-11)
    assert g1["pass"], g1

    # Run 8 chains x 400 samples on local CPU (< 0.2s!)
    n_ch, n_w, n_s = 8, 80, 400
    out = np.zeros((n_ch, n_s, 10), dtype=np.float64)
    ndiv = np.zeros(n_ch, dtype=np.int32)
    nlf = np.zeros(n_ch, dtype=np.int32)
    lib.eight_schools_nuts_cpu(
        n_ch,
        n_w,
        n_s,
        0.45,
        20261206,
        _ptr_f64(u_map),
        _ptr_f64(L_chol),
        _ptr_f64(y),
        _ptr_f64(sigma),
        _ptr_f64(out),
        _ptr_i32(ndiv),
        _ptr_i32(nlf),
    )
    st = meganuts.split_rhat_ess_bulk_tail(out)
    assert st["max_rhat"] <= 1.02, st
    assert st["min_ess_bulk"] >= 500.0, st
    # Standard Rubin Eight Schools posterior mean of mu is ~4.4 +- 3.2
    mu_mean = float(np.mean(out[:, :, 0]))
    assert 2.0 < mu_mean < 7.0, f"Unexpected Eight Schools mu_mean={mu_mean}"


@pytest.mark.smoke
def test_logistic_regression_odd_dim_cpu_mirror_and_5gate(tmp_path: Path):
    """Compile Example 02 (odd DIM=5!), verify Gate 1 + exact 5-Gate self-consistency & parameter recovery."""
    res = meganuts.compile_cpu(EXAMPLES_DIR / "02_logistic_regression" / "cpu_entry.cpp", out_so=tmp_path / "liblog.so")
    lib = ctypes.CDLL(str(res.so_path))
    dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32)
    lib.logistic_eval_cpu.argtypes = [ctypes.c_int, ctypes.c_int, dp, dp, dp, dp, dp, ctypes.c_double, dp, dp]
    lib.logistic_nuts_cpu.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_uint64,
        dp,
        dp,
        dp,
        dp,
        ctypes.c_double,
        dp,
        ip,
        ip,
    ]

    rng = np.random.default_rng(2026)
    n_data, dim = 600, 5
    beta_true = np.array([0.6, -1.1, 0.4, 0.9, -0.5], dtype=np.float64)
    X = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(n_data, dim)), dtype=np.float64)
    y = np.ascontiguousarray((rng.uniform(size=n_data) < expit(X @ beta_true)).astype(np.float64))
    prior_inv_var = 0.25

    def ref_vg_u(u: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X @ u
        ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
        lp = -0.5 * prior_inv_var * float(np.sum(u**2))
        g = X.T @ (y - expit(eta)) - prior_inv_var * u
        return ll + lp, g

    w = meganuts.compute_map_whitening(ref_vg_u, np.zeros(dim))
    u_map, L_chol = w["u_map"], w["L_chol"]
    assert w["converged"]

    def ref_vg_z(z: np.ndarray) -> tuple[float, np.ndarray]:
        lp, gu = ref_vg_u(u_map + L_chol @ z)
        return lp, L_chol.T @ gu

    def cand_vg_z(z: np.ndarray) -> tuple[float, np.ndarray]:
        z2 = np.ascontiguousarray(z.reshape(1, dim), dtype=np.float64)
        lp = np.zeros(1, dtype=np.float64)
        gz = np.zeros((1, dim), dtype=np.float64)
        lib.logistic_eval_cpu(
            n_data,
            1,
            _ptr_f64(z2),
            _ptr_f64(u_map),
            _ptr_f64(L_chol),
            _ptr_f64(X),
            _ptr_f64(y),
            prior_inv_var,
            _ptr_f64(lp),
            _ptr_f64(gz),
        )
        return float(lp[0]), gz[0]

    z_pts = rng.normal(0.0, 1.5, size=(12, dim))
    g1 = meganuts.check_gate1_pointwise(cand_vg_z, ref_vg_z, z_pts, tol_ll=1e-11, tol_grad=1e-11)
    assert g1["pass"], g1

    # Run large reference (32ch x 1500 = 48k) vs independent candidate (16ch x 2500 = 40k, ~1.5s C++ MT) -> ALL 5 GATES PASS!
    def run_seed(seed: int, n_ch: int, n_s: int) -> tuple[np.ndarray, int]:
        out = np.zeros((n_ch, n_s, dim), dtype=np.float64)
        ndiv = np.zeros(n_ch, dtype=np.int32)
        nlf = np.zeros(n_ch, dtype=np.int32)
        lib.logistic_nuts_cpu(
            n_data,
            n_ch,
            40,
            n_s,
            0.50,
            seed,
            _ptr_f64(u_map),
            _ptr_f64(L_chol),
            _ptr_f64(X),
            _ptr_f64(y),
            prior_inv_var,
            _ptr_f64(out),
            _ptr_i32(ndiv),
            _ptr_i32(nlf),
        )
        return out, int(np.sum(ndiv))

    ch_ref, div_ref = run_seed(101, 32, 1500)
    ch_cand, div_cand = run_seed(202, 16, 2500)
    assert div_ref == 0 and div_cand == 0

    ev = meganuts.evaluate_5gate_equivalence(
        ch_ref.reshape(-1, dim),
        cand_chains_3d=ch_cand,
        n_divergences=div_cand,
        gate1_result=g1,
    )
    assert ev["all_5_gates_pass"], ev
    # Posterior mean should recover beta_true within ~3 posterior sigma
    post_mu = np.mean(ch_cand.reshape(-1, dim), axis=0)
    post_sd = np.std(ch_cand.reshape(-1, dim), axis=0)
    assert np.all(np.abs(post_mu - beta_true) < 3.5 * post_sd)


@pytest.mark.contract
def test_ncu_details_and_sass_parser_and_profile_cli(tmp_path: Path):
    """Verify `parse_ncu_details`, `parse_sass_instruction_mix`, and `meganuts profile` CLI on real A100 output."""
    sample_ncu = """[266] python3@127.0.0.1
  void meganuts::nuts_megakernel<gaia_dr4_wb::GaiaWbV3Model>(T1, int) (108, 1, 1)x(256, 1, 1), Context 1, Stream 7, Device 0, CC 8.0
    Section: GPU Speed Of Light Throughput
    ----------------------- ------------- ------------
    Metric Name               Metric Unit Metric Value
    ----------------------- ------------- ------------
    Memory Throughput                   %        30.57
    DRAM Throughput                     %        29.46
    Duration                      msecond        42.92
    L1/TEX Cache Throughput             %        44.30
    L2 Cache Throughput                 %        33.83
    Compute (SM) Throughput             %        15.83
    ----------------------- ------------- ------------

    Section: Compute Workload Analysis
    -------------------- ----------- ------------
    Metric Name          Metric Unit Metric Value
    -------------------- ----------- ------------
    Executed Ipc Active   inst/cycle         0.61
    SM Busy                        %        22.94
    -------------------- ----------- ------------

    Section: Memory Workload Analysis
    --------------------------- ------------ ------------
    Metric Name                  Metric Unit Metric Value
    --------------------------- ------------ ------------
    Memory Throughput           Gbyte/second       600.68
    L1/TEX Hit Rate                        %        52.95
    L2 Hit Rate                            %        66.23
    --------------------------- ------------ ------------

    Section: Memory Workload Analysis Tables
    OPT   Est. Speedup: 32.39%
          The memory access pattern for local stores to L2 might not be optimal. On average, only 1.0 of the 32 bytes
          transmitted per sector are utilized by each thread. This applies to the 98.9% of sectors missed in L1TEX.

    Section: Scheduler Statistics
    ---------------------------- ----------- ------------
    Metric Name                  Metric Unit Metric Value
    ---------------------------- ----------- ------------
    No Eligible                            %        84.81
    Active Warps Per Scheduler          warp         2.00
    Eligible Warps Per Scheduler        warp         0.17
    ---------------------------- ----------- ------------

    OPT   Est. Local Speedup: 69.43%
          Out of the maximum of 16 warps per scheduler, this kernel allocates an average of 2.00 active warps.

    Section: Warp State Statistics
    ---------------------------------------- ----------- ------------
    Metric Name                              Metric Unit Metric Value
    ---------------------------------------- ----------- ------------
    Warp Cycles Per Issued Instruction             cycle        13.17
    ---------------------------------------- ----------- ------------

    OPT   Est. Speedup: 49.19%
          On average, each warp of this kernel spends 6.5 cycles being stalled waiting for a scoreboard dependency.

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Registers Per Thread             register/thread             255
    Static Shared Memory Per Block       Kbyte/block           17.44
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Theoretical Occupancy                     %        12.50
    Achieved Occupancy                        %        12.46
    ------------------------------- ----------- ------------

    Section: Source Counters
    ------------------------- ----------- ------------
    Metric Name               Metric Unit Metric Value
    ------------------------- ----------- ------------
    Branch Efficiency                   %        83.20
    ------------------------- ----------- ------------

    OPT   Est. Speedup: 40.48%
          This kernel has uncoalesced global accesses resulting in a total of 1304002120 excessive sectors.
"""
    profs = meganuts.parse_ncu_details(sample_ncu)
    assert len(profs) == 1
    k = profs[0]
    assert "nuts_megakernel" in k.kernel_name
    assert k.grid_size == "108, 1, 1"
    assert k.duration_ms == pytest.approx(42.92)
    assert k.memory_throughput_pct == pytest.approx(30.57)
    assert k.dram_throughput_pct == pytest.approx(29.46)
    assert k.memory_bandwidth_gbps == pytest.approx(600.68)
    assert k.l1_hit_rate_pct == pytest.approx(52.95)
    assert k.l2_hit_rate_pct == pytest.approx(66.23)
    assert k.compute_sm_throughput_pct == pytest.approx(15.83)
    assert k.executed_ipc_active == pytest.approx(0.61)
    assert k.registers_per_thread == 255
    assert k.static_smem_kb == pytest.approx(17.44)
    assert k.achieved_occupancy_pct == pytest.approx(12.46)
    assert k.active_warps_per_scheduler == pytest.approx(2.00)
    assert k.no_eligible_warp_pct == pytest.approx(84.81)
    assert k.warp_cycles_per_issued_inst == pytest.approx(13.17)
    assert len(k.advisories) == 4
    # Advisories must be sorted highest estimated speedup first
    assert [a.est_speedup_pct for a in k.advisories] == [69.43, 49.19, 40.48, 32.39]
    assert k.advisories[0].is_local_estimate is True
    assert k.advisories[1].is_local_estimate is False

    sample_sass = """
        /*01a0*/                   LDG.E.SYS R8, [R2] ;
        /*01b0*/                   DMMA.884 R64, R64, R70, R64 ;
        /*01c0*/                   DFMA R10, R12, R14, R10 ;
        /*01d0*/              @P0  STL [R1+0x10], R20 ;
        /*01e0*/                   LDL R20, [R1+0x10] ;
    """
    mix = meganuts.parse_sass_instruction_mix(sample_sass)
    assert mix["total_instructions"] == 5
    assert mix["highlights"]["dmma_tensor_core"] == 1
    assert mix["highlights"]["dfma_fp64"] == 1
    assert mix["highlights"]["ldg_global_load"] == 1
    assert mix["highlights"]["stl_local_spill_store"] == 1
    assert mix["highlights"]["ldl_local_spill_load"] == 1

    # CLI offline parse + usage exit-code check
    log_p = tmp_path / "ncu_details.txt"
    log_p.write_text(sample_ncu, encoding="utf-8")
    p_ok = subprocess.run(
        [sys.executable, "-m", "meganuts.cli", "profile", "--parse-ncu-log", str(log_p), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed_cli = json.loads(p_ok.stdout)
    assert parsed_cli["status"] == "ok"
    assert parsed_cli["kernels"][0]["memory_bandwidth_gbps"] == pytest.approx(600.68)

    p_err = subprocess.run(
        [sys.executable, "-m", "meganuts.cli", "profile", "--json"],
        capture_output=True,
        text=True,
    )
    assert p_err.returncode == 2


@pytest.mark.oracle
def test_hwang22_wide_binary_eccentricity_cpu_mirror_and_oracles(tmp_path: Path):
    """Compile Example 04 (Hwang+22 Gaia wide binaries), verify Jeans flatness, SVD oracle, Gate-1, and synthetic recovery."""
    import importlib.util

    mod_path = EXAMPLES_DIR / "04_hwang22_wide_binary_eccentricity" / "reproduce_hwang22.py"
    spec = importlib.util.spec_from_file_location("reproduce_hwang22_test", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mod.CACHE_DIR = tmp_path / "cache"  # type: ignore[attr-defined]
    mod.BUILD_DIR = tmp_path / "build"  # type: ignore[attr-defined]
    res = mod.run_verify_mode()  # type: ignore[attr-defined]

    assert res["jeans_thermal_flatness_max_err"] < 1e-3
    assert res["svd_rank16_max_rel_err"] < 1e-9
    assert res["svd_vs_gl64_ll_abs_diff"] < 1e-9
    assert res["gate1_binned"]["pass"] and res["fd_binned"]["pass"]
    assert res["gate1_continuous"]["pass"] and res["fd_continuous"]["pass"]
    assert res["gate1_twin"]["pass"] and res["fd_twin"]["pass"]
    assert res["synthetic_binned"]["n_divergences"] == 0
    assert res["synthetic_twin"]["n_divergences"] == 0


@pytest.mark.contract
def test_5gate_verifier_fails_closed_on_frozen_chains_scale_mismatch_and_missing_gate1():
    """Verify frozen chains, differing chain scales (folded R-hat), missing Gate 1, and ref divergences all FAIL."""
    rng = np.random.default_rng(2026)

    # 1. Frozen / constant chains must return infinite R-hat and zero ESS (never R-hat=1.0!)
    frozen = np.ones((4, 512, 3), dtype=np.float64) * 3.14
    st_frozen = meganuts.split_rhat_ess_bulk_tail(frozen)
    assert not np.isfinite(st_frozen["max_rhat"]), st_frozen
    assert st_frozen["min_ess_bulk"] == 0.0, st_frozen
    assert st_frozen["min_ess_tail"] == 0.0, st_frozen

    # 2. Folded rank-R-hat must catch chains with identical mean=0 but different variances (sd=1 vs sd=3)
    same_mean_diff_var = np.stack(
        [
            rng.normal(0.0, 1.0, size=(512, 2)),
            rng.normal(0.0, 1.0, size=(512, 2)),
            rng.normal(0.0, 3.0, size=(512, 2)),
            rng.normal(0.0, 3.0, size=(512, 2)),
        ],
        axis=0,
    )
    st_scale = meganuts.split_rhat_ess_bulk_tail(same_mean_diff_var)
    assert st_scale["max_rhat"] > 1.10, st_scale

    # 3. Missing Gate 1 must FAIL CLOSED by default (`require_gate1=True`)
    ref_draws = rng.normal(0.0, 1.0, size=(20_000, 3))
    cand_chains = rng.normal(0.0, 1.0, size=(8, 2500, 3))
    ev_no_g1 = meganuts.evaluate_5gate_equivalence(ref_draws, cand_chains_3d=cand_chains, n_divergences=0)
    assert ev_no_g1["gate1_pointwise"]["pass"] is False
    assert ev_no_g1["all_5_gates_pass"] is False

    # 4. Reference divergences must fail Gate 5 when passed
    ev_ref_div = meganuts.evaluate_5gate_equivalence(
        ref_draws,
        cand_chains_3d=cand_chains,
        n_divergences=0,
        ref_n_divergences=5,
        gate1_result={"pass": True},
    )
    assert ev_ref_div["gate5_health"]["pass"] is False
    assert ev_ref_div["all_5_gates_pass"] is False

    # 5. Frozen candidate chains must fail Gate 5 even with Gate 1 passed
    ev_frozen = meganuts.evaluate_5gate_equivalence(
        ref_draws,
        cand_chains_3d=frozen,
        n_divergences=0,
        gate1_result={"pass": True},
    )
    assert ev_frozen["gate5_health"]["pass"] is False
    assert ev_frozen["all_5_gates_pass"] is False

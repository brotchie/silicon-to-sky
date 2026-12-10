"""Python wrappers for the Gaia DR4 Wide-Binary V5.5 Megakernel powered by `meganuts`.

Provides:
  - `morton_sort_wb_bundle(bundle)` — 4D Cell-Morton pair sort via `meganuts.cell_morton_perm` (< 1 ms)
  - `compile_cpu_megakernel()` / `compile_cuda_megakernel()` — thin wrappers around `meganuts.compiler`
  - `WbCpuMegakernel` — multi-threaded C++17 CPU mirror ($0 local Gate 0/1 verification & CPU fan-out)
  - `WbCudaMegakernel` — persistent GPU context running V5.5 Tile-Major 2-Tile Pipelined FP64 Tensor-Core NUTS
"""

from __future__ import annotations

import ctypes
import time
from pathlib import Path
from typing import Any

import meganuts
import numpy as np

HERE = Path(__file__).resolve().parent


def _ptr_f64(a: np.ndarray):
    return np.ascontiguousarray(a, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_f32(a: np.ndarray):
    return np.ascontiguousarray(a, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _ptr_i32(a: np.ndarray):
    return np.ascontiguousarray(a, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _ptr_u64(a: np.ndarray):
    return np.ascontiguousarray(a, dtype=np.uint64).ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


def _cuda_device_float_ptr(arr: Any) -> tuple[Any, int] | None:
    """Return `(device_float_ptr, n_elems)` if `arr` exposes a contiguous float32 `__cuda_array_interface__`."""
    cai = getattr(arr, "__cuda_array_interface__", None)
    if not isinstance(cai, dict):
        return None
    if cai.get("typestr") not in ("<f4", "|f4"):
        return None
    if cai.get("strides") is not None:
        return None
    data = cai.get("data")
    if not data or not data[0]:
        return None
    shape = cai.get("shape", ())
    n_elems = 1
    for s in shape:
        n_elems *= int(s)
    return ctypes.cast(int(data[0]), ctypes.POINTER(ctypes.c_float)), n_elems


def morton_sort_wb_bundle(bundle: dict[str, Any], pad_pp6_to_12: bool = True) -> dict[str, Any]:
    """Return a Morton-sorted copy of a wide-binary inference bundle (optionally skipping `P_BA=12` host padding)."""
    n_real = int(bundle["n_real"])
    vp = np.asarray(bundle["vp_np"][:n_real], dtype=np.float64)
    vt = np.asarray(bundle["vt_np"][:n_real], dtype=np.float64)
    si = np.asarray(bundle["si_np"][:n_real], dtype=np.float64)
    sa = np.asarray(bundle["sa_np"][:n_real], dtype=np.float64)

    from ...likelihood.grid_bspline import LOG_SIG_KNOTS_PURE

    lsig = np.log(np.maximum(si, 1e-4))
    lsig0 = float(LOG_SIG_KNOTS_PURE[0])
    dlsig = float(LOG_SIG_KNOTS_PURE[1] - LOG_SIG_KNOTS_PURE[0])
    ae_approx = 1.18 - 0.52 * (np.log10(np.maximum(sa, 10.0)) - 3.0)
    ia = np.clip(np.floor((ae_approx - (-0.7)) / 0.30).astype(np.int64), 0, 12) + 2
    isg = np.clip(np.floor((lsig - lsig0) / dlsig).astype(np.int64), 0, 4) + 2
    ip = np.clip(np.floor((vp - 0.016) / 0.032).astype(np.int64), 0, 99) + 2
    it = np.clip(np.floor((vt - 0.016) / 0.032).astype(np.int64), 0, 99) + 2

    perm = meganuts.cell_morton_perm(ia, isg, ip, it, inner_bits=8)

    pp6_raw = bundle["pp6_T_np"]
    pp6_pad12 = None
    if pad_pp6_to_12:
        pp6_T = np.asarray(pp6_raw, dtype=np.float32)
        if pp6_T.shape[-1] == 9:
            pp6_pad12 = np.ascontiguousarray(
                np.pad(pp6_T, ((0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 3)), mode="constant").astype(np.float32)
            )
        elif pp6_T.shape[-1] == 12:
            pp6_pad12 = np.ascontiguousarray(pp6_T, dtype=np.float32)
        else:
            raise ValueError(f"Expected pp6_T last axis 9 or 12, got shape {pp6_T.shape}")

    zp5 = np.asarray(bundle["zp5_np"], dtype=np.float64)
    zp5_T = np.ascontiguousarray(np.transpose(zp5, (2, 3, 4, 0, 1)) if zp5.shape[0] == 11 else zp5, dtype=np.float64)

    an_sorted = np.ascontiguousarray(np.asarray(bundle["an_np"][:n_real], dtype=np.float64)[perm])
    sa_sorted = np.ascontiguousarray(sa[perm], dtype=np.float64)
    log10_065_an = np.ascontiguousarray(np.log10(np.maximum(0.65 * an_sorted, 1e-30)), dtype=np.float64)
    log_s_k = np.ascontiguousarray(np.log10(np.maximum(sa_sorted, 10.0)) - 3.0, dtype=np.float64)

    return {
        "n_real": n_real,
        "perm": perm,
        "vp": np.ascontiguousarray(vp[perm], dtype=np.float64),
        "vt": np.ascontiguousarray(vt[perm], dtype=np.float64),
        "si": np.ascontiguousarray(si[perm], dtype=np.float64),
        "an": an_sorted,
        "sa": sa_sorted,
        "log10_065_an": log10_065_an,
        "log_s_k": log_s_k,
        "pb": np.ascontiguousarray(np.asarray(bundle["pb_np"][:n_real], dtype=np.float64)[perm]),
        "cid": np.ascontiguousarray(np.asarray(bundle["cid_np"][:n_real], dtype=np.int32)[perm]),
        "pp6_raw": pp6_raw,
        "pp6_pad12": pp6_pad12,
        "zp5_T": zp5_T,
        "pt_sym": np.ascontiguousarray(np.asarray(bundle["pt_sym_np"][:n_real], dtype=np.float64)[perm]),
        "zt_sym": np.ascontiguousarray(np.asarray(bundle["zt_sym_np"][:n_real], dtype=np.float64)[perm]),
        "surv_frac": np.ascontiguousarray(bundle["surv_frac_np"], dtype=np.float64),
    }


def compile_cpu_megakernel(out_so: Path | str | None = None) -> meganuts.BuildResult:
    """Compile `wb_cpu.cpp` against `meganuts` headers using the host C++17 compiler."""
    return meganuts.compile_cpu(HERE / "wb_cpu.cpp", out_so=out_so, extra_include_dirs=[HERE])


def compile_cuda_megakernel(
    out_so: Path | str | None = None,
    gencodes: tuple[str, ...] = ("sm_80", "sm_89", "sm_90"),
    maxrregcount: int | None = None,
) -> meganuts.BuildResult:
    """Compile `wb_cuda.cu` against `meganuts` headers with `nvcc` and parse `ptxas` telemetry."""
    return meganuts.compile_cuda(
        HERE / "wb_cuda.cu",
        out_so=out_so,
        gencodes=gencodes,
        maxrregcount=maxrregcount,
        extra_include_dirs=[HERE],
    )


class WbCpuMegakernel:
    """Multi-threaded C++17 CPU mirror of `GaiaWbV3Model` ($0 local verification & CPU fan-out)."""

    dim: int = 8

    def __init__(
        self,
        so_path: Path | str,
        bundle: dict[str, Any],
        g_lut: np.ndarray,
        total_prior_log_norm: float,
    ) -> None:
        self.lib = ctypes.CDLL(str(so_path))
        self._bind_signatures()
        self.prep = morton_sort_wb_bundle(bundle)
        self.g_lut = np.ascontiguousarray(g_lut, dtype=np.float64)
        self.total_prior_log_norm = float(total_prior_log_norm)
        self.sfrac_mean = float(np.mean(self.prep["surv_frac"]))

    def _bind_signatures(self) -> None:
        dp = ctypes.POINTER(ctypes.c_double)
        fp = ctypes.POINTER(ctypes.c_float)
        ip = ctypes.POINTER(ctypes.c_int32)
        self.lib.wb_v3_eval_batch_cpu.restype = None
        self.lib.wb_v3_eval_batch_cpu.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            ip,
            fp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
        ]
        self.lib.wb_v3_run_nuts_cpu.restype = None
        self.lib.wb_v3_run_nuts_cpu.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            ip,
            fp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            ip,
            ip,
        ]

    def eval_batch(self, z_batch: np.ndarray, u_map: np.ndarray, L_chol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        zb = np.ascontiguousarray(np.atleast_2d(z_batch), dtype=np.float64)
        n_pts = zb.shape[0]
        lp = np.zeros(n_pts, dtype=np.float64)
        gz = np.zeros((n_pts, 8), dtype=np.float64)
        p = self.prep
        self.lib.wb_v3_eval_batch_cpu(
            p["n_real"],
            n_pts,
            self.total_prior_log_norm,
            self.sfrac_mean,
            _ptr_f64(zb),
            _ptr_f64(u_map),
            _ptr_f64(L_chol),
            _ptr_f64(p["vp"]),
            _ptr_f64(p["vt"]),
            _ptr_f64(p["si"]),
            _ptr_f64(p["log10_065_an"]),
            _ptr_f64(p["log_s_k"]),
            _ptr_f64(p["pb"]),
            _ptr_i32(p["cid"]),
            _ptr_f32(p["pp6_pad12"]),
            _ptr_f64(p["zp5_T"]),
            _ptr_f64(p["pt_sym"]),
            _ptr_f64(p["zt_sym"]),
            _ptr_f64(p["surv_frac"]),
            _ptr_f64(self.g_lut),
            _ptr_f64(lp),
            _ptr_f64(gz),
        )
        return lp, gz

    def run_nuts(
        self,
        u_map: np.ndarray,
        L_chol: np.ndarray,
        n_chains: int = 8,
        n_warmup: int = 40,
        n_samples: int = 100,
        eps0: float = 0.45,
        seed: int = 20261206,
        n_threads: int = 0,
    ) -> dict[str, Any]:
        samples = np.zeros((n_chains, n_samples, 8), dtype=np.float64)
        n_div = np.zeros(n_chains, dtype=np.int32)
        n_lf = np.zeros(n_chains, dtype=np.int32)
        p = self.prep
        t0 = time.perf_counter()
        self.lib.wb_v3_run_nuts_cpu(
            p["n_real"],
            n_chains,
            n_warmup,
            n_samples,
            float(eps0),
            int(seed),
            int(n_threads),
            self.total_prior_log_norm,
            self.sfrac_mean,
            _ptr_f64(u_map),
            _ptr_f64(L_chol),
            _ptr_f64(p["vp"]),
            _ptr_f64(p["vt"]),
            _ptr_f64(p["si"]),
            _ptr_f64(p["log10_065_an"]),
            _ptr_f64(p["log_s_k"]),
            _ptr_f64(p["pb"]),
            _ptr_i32(p["cid"]),
            _ptr_f32(p["pp6_pad12"]),
            _ptr_f64(p["zp5_T"]),
            _ptr_f64(p["pt_sym"]),
            _ptr_f64(p["zt_sym"]),
            _ptr_f64(p["surv_frac"]),
            _ptr_f64(self.g_lut),
            _ptr_f64(samples),
            _ptr_i32(n_div),
            _ptr_i32(n_lf),
        )
        wall_sec = time.perf_counter() - t0
        return {
            "chains": samples,
            "n_div": int(np.sum(n_div)),
            "mean_leapfrogs": float(np.mean(n_lf) / max(n_samples, 1)),
            "host_wall_sec": wall_sec,
        }


class WbCudaMegakernel:
    """Persistent GPU context for V5.5 Tile-Major 2-Tile Pipelined FP64 Tensor-Core CUDA NUTS Megakernel (`wb_cuda.cu`)."""

    dim: int = 8

    def __init__(
        self,
        so_path: Path | str,
        bundle: dict[str, Any],
        g_lut: np.ndarray,
        total_prior_log_norm: float,
        max_scratch_blocks: int = 216,
    ) -> None:
        self.lib = ctypes.CDLL(str(so_path))
        self._bind_signatures()
        has_ex = hasattr(self.lib, "wb_v3_cuda_ctx_create_ex")
        p = morton_sort_wb_bundle(bundle, pad_pp6_to_12=not has_ex)
        gl = np.ascontiguousarray(g_lut, dtype=np.float64)
        sfrac_mean = float(np.mean(p["surv_frac"]))

        t0 = time.perf_counter()
        if has_ex:
            pp6_raw = p["pp6_raw"]
            ba_stride = int(pp6_raw.shape[-1])
            dev_info = _cuda_device_float_ptr(pp6_raw)
            if dev_info is not None:
                pp6_ptr, pp6_n = dev_info
                is_dev = 1
                self._keep_dev_ref = pp6_raw
            else:
                pp6_host = np.ascontiguousarray(pp6_raw, dtype=np.float32)
                pp6_ptr = _ptr_f32(pp6_host)
                pp6_n = pp6_host.size
                is_dev = 0
                self._keep_dev_ref = None
            self._ctx = self.lib.wb_v3_cuda_ctx_create_ex(
                p["n_real"],
                float(total_prior_log_norm),
                sfrac_mean,
                _ptr_f64(p["vp"]),
                _ptr_f64(p["vt"]),
                _ptr_f64(p["si"]),
                _ptr_f64(p["log10_065_an"]),
                _ptr_f64(p["log_s_k"]),
                _ptr_f64(p["pb"]),
                _ptr_i32(p["cid"]),
                pp6_ptr,
                pp6_n,
                ba_stride,
                is_dev,
                _ptr_f64(p["zp5_T"]),
                p["zp5_T"].size,
                _ptr_f64(p["pt_sym"]),
                p["pt_sym"].size,
                _ptr_f64(p["zt_sym"]),
                _ptr_f64(p["surv_frac"]),
                _ptr_f64(gl),
                int(max_scratch_blocks),
            )
            self._keep_dev_ref = None
        else:
            self._ctx = self.lib.wb_v3_cuda_ctx_create(
                p["n_real"],
                float(total_prior_log_norm),
                sfrac_mean,
                _ptr_f64(p["vp"]),
                _ptr_f64(p["vt"]),
                _ptr_f64(p["si"]),
                _ptr_f64(p["log10_065_an"]),
                _ptr_f64(p["log_s_k"]),
                _ptr_f64(p["pb"]),
                _ptr_i32(p["cid"]),
                _ptr_f32(p["pp6_pad12"]),
                p["pp6_pad12"].size,
                _ptr_f64(p["zp5_T"]),
                p["zp5_T"].size,
                _ptr_f64(p["pt_sym"]),
                p["pt_sym"].size,
                _ptr_f64(p["zt_sym"]),
                _ptr_f64(p["surv_frac"]),
                _ptr_f64(gl),
                int(max_scratch_blocks),
            )
        self.upload_sec = time.perf_counter() - t0
        if not self._ctx:
            raise RuntimeError("wb_v3_cuda_ctx_create returned NULL (check GPU VRAM for max_scratch_blocks)")

    def update_data(self, bundle: dict[str, Any], g_lut: np.ndarray, total_prior_log_norm: float) -> float:
        """Swap per-star arrays & gravity LUT on an existing GPU context without re-uploading `pp6_tiled` (< 1 ms)."""
        t0 = time.perf_counter()
        p = morton_sort_wb_bundle(bundle, pad_pp6_to_12=False)
        gl = np.ascontiguousarray(g_lut, dtype=np.float64)
        sfrac_mean = float(np.mean(p["surv_frac"]))
        rc = self.lib.wb_v3_cuda_ctx_update_data(
            self._ctx,
            p["n_real"],
            float(total_prior_log_norm),
            sfrac_mean,
            _ptr_f64(p["vp"]),
            _ptr_f64(p["vt"]),
            _ptr_f64(p["si"]),
            _ptr_f64(p["log10_065_an"]),
            _ptr_f64(p["log_s_k"]),
            _ptr_f64(p["pb"]),
            _ptr_i32(p["cid"]),
            _ptr_f64(p["pt_sym"]),
            p["pt_sym"].size,
            _ptr_f64(p["zt_sym"]),
            _ptr_f64(p["surv_frac"]),
            _ptr_f64(gl),
        )
        if rc != 0:
            raise RuntimeError(f"wb_v3_cuda_ctx_update_data failed with code {rc}")
        return time.perf_counter() - t0

    def _bind_signatures(self) -> None:
        vp = ctypes.c_void_p
        dp = ctypes.POINTER(ctypes.c_double)
        fp = ctypes.POINTER(ctypes.c_float)
        ip = ctypes.POINTER(ctypes.c_int32)
        u64p = ctypes.POINTER(ctypes.c_uint64)
        sz = ctypes.c_size_t

        if hasattr(self.lib, "wb_v3_cuda_ctx_create_ex"):
            self.lib.wb_v3_cuda_ctx_create_ex.restype = vp
            self.lib.wb_v3_cuda_ctx_create_ex.argtypes = [
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_double,
                dp,
                dp,
                dp,
                dp,
                dp,
                dp,
                ip,
                fp,
                sz,
                ctypes.c_int,
                ctypes.c_int,
                dp,
                sz,
                dp,
                sz,
                dp,
                dp,
                dp,
                ctypes.c_int,
            ]
        if hasattr(self.lib, "wb_v3_cuda_ctx_update_data"):
            self.lib.wb_v3_cuda_ctx_update_data.restype = ctypes.c_int
            self.lib.wb_v3_cuda_ctx_update_data.argtypes = [
                vp,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_double,
                dp,
                dp,
                dp,
                dp,
                dp,
                dp,
                ip,
                dp,
                sz,
                dp,
                dp,
                dp,
            ]
        self.lib.wb_v3_cuda_ctx_create.restype = vp
        self.lib.wb_v3_cuda_ctx_create.argtypes = [
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            ip,
            fp,
            sz,
            dp,
            sz,
            dp,
            sz,
            dp,
            dp,
            dp,
            ctypes.c_int,
        ]
        self.lib.wb_v3_cuda_eval_batch.restype = ctypes.c_int
        self.lib.wb_v3_cuda_eval_batch.argtypes = [vp, ctypes.c_int, dp, dp, dp, dp, dp]
        self.lib.wb_v3_cuda_run_nuts.restype = ctypes.c_int
        self.lib.wb_v3_cuda_run_nuts.argtypes = [
            vp,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_uint64,
            dp,
            dp,
            dp,
            ip,
            ip,
            u64p,
            dp,
        ]
        if hasattr(self.lib, "wb_v3_cuda_run_nuts_ex"):
            self.lib.wb_v3_cuda_run_nuts_ex.restype = ctypes.c_int
            self.lib.wb_v3_cuda_run_nuts_ex.argtypes = [
                vp,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_uint64,
                dp,
                dp,
                dp,
                ip,
                ip,
                u64p,
                dp,
            ]
        self.lib.wb_v3_cuda_ctx_destroy.restype = None
        self.lib.wb_v3_cuda_ctx_destroy.argtypes = [vp]

    def eval_batch(self, z_batch: np.ndarray, u_map: np.ndarray, L_chol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        zb = np.ascontiguousarray(np.atleast_2d(z_batch), dtype=np.float64)
        n_pts = zb.shape[0]
        lp = np.zeros(n_pts, dtype=np.float64)
        gz = np.zeros((n_pts, 8), dtype=np.float64)
        rc = self.lib.wb_v3_cuda_eval_batch(
            self._ctx, n_pts, _ptr_f64(zb), _ptr_f64(u_map), _ptr_f64(L_chol), _ptr_f64(lp), _ptr_f64(gz)
        )
        if rc != 0:
            raise RuntimeError(f"wb_v3_cuda_eval_batch failed with code {rc}")
        return lp, gz

    def run_nuts(
        self,
        u_map: np.ndarray,
        L_chol: np.ndarray,
        n_chains: int = 108,
        n_warmup: int = 25,
        n_samples: int = 200,
        eps0: float = 0.45,
        seed: int = 20261206,
        worksteal_blocks: int = 0,
        target_accept: float = 0.80,
        init_scale: float = 1.5,
        da_mu_mult: float = 2.0,
    ) -> dict[str, Any]:
        use_ws = 1 if worksteal_blocks > 0 else 0
        grid = worksteal_blocks if use_ws else n_chains
        samples = np.zeros((n_chains, n_samples, 8), dtype=np.float64)
        n_div = np.zeros(n_chains, dtype=np.int32)
        n_lf = np.zeros(n_chains, dtype=np.int32)
        cycles = np.zeros(grid, dtype=np.uint64)
        kms = ctypes.c_double(0.0)

        t0 = time.perf_counter()
        if hasattr(self.lib, "wb_v3_cuda_run_nuts_ex"):
            rc = self.lib.wb_v3_cuda_run_nuts_ex(
                self._ctx,
                use_ws,
                grid,
                n_chains,
                n_warmup,
                n_samples,
                float(eps0),
                float(target_accept),
                float(init_scale),
                float(da_mu_mult),
                int(seed),
                _ptr_f64(u_map),
                _ptr_f64(L_chol),
                _ptr_f64(samples),
                _ptr_i32(n_div),
                _ptr_i32(n_lf),
                _ptr_u64(cycles),
                ctypes.byref(kms),
            )
        else:
            rc = self.lib.wb_v3_cuda_run_nuts(
                self._ctx,
                use_ws,
                grid,
                n_chains,
                n_warmup,
                n_samples,
                float(eps0),
                int(seed),
                _ptr_f64(u_map),
                _ptr_f64(L_chol),
                _ptr_f64(samples),
                _ptr_i32(n_div),
                _ptr_i32(n_lf),
                _ptr_u64(cycles),
                ctypes.byref(kms),
            )
        t_host = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f"wb_v3_cuda_run_nuts failed with code {rc}")
        return {
            "chains": samples,
            "n_div": int(np.sum(n_div)),
            "mean_leapfrogs": float(np.mean(n_lf) / max(n_samples, 1)),
            "kernel_sec": kms.value / 1000.0,
            "host_wall_sec": t_host,
            "straggler_ratio": float(np.max(cycles) / max(float(np.mean(cycles)), 1.0)),
        }

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self.lib.wb_v3_cuda_ctx_destroy(self._ctx)
            self._ctx = None

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 7D MOND / AQUAL / Modified-Inertia Megakernel (`GaiaWbMond3DModel<false|true>`)
# ---------------------------------------------------------------------------


def morton_sort_wb_mond3d_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """Return a 5D Cell-Morton sorted copy of a `mond3d_bspline` bundle (shell-coherent `(an, ae, sig, vp, vt)`)."""
    from ...physics.constants import A0_MOND

    n_real = int(bundle["n_real"])
    vp = np.asarray(bundle["vp_np"][:n_real], dtype=np.float64)
    vt = np.asarray(bundle["vt_np"][:n_real], dtype=np.float64)
    si = np.asarray(bundle["si_np"][:n_real], dtype=np.float64)
    an = np.asarray(bundle["an_np"][:n_real], dtype=np.float64)
    sa = np.asarray(bundle["sa_np"][:n_real], dtype=np.float64)

    from ...likelihood.grid_bspline import LOG_SIG_KNOTS_PURE
    from ...likelihood.grid_bspline_3d import LOG10_AN_OVER_A0_KNOTS

    lan_raw = np.log10(np.maximum(0.65 * an / A0_MOND, 1e-30))
    ian = np.clip(
        np.floor((lan_raw - float(LOG10_AN_OVER_A0_KNOTS[0])) / 0.5).astype(np.int64),
        0,
        len(LOG10_AN_OVER_A0_KNOTS) - 1,
    )
    lsig = np.log(np.maximum(si, 1e-4))
    lsig0 = float(LOG_SIG_KNOTS_PURE[0])
    dlsig = float(LOG_SIG_KNOTS_PURE[1] - LOG_SIG_KNOTS_PURE[0])
    ae_approx = 1.18 - 0.52 * (np.log10(np.maximum(sa, 10.0)) - 3.0)
    ia = np.clip(np.floor((ae_approx - (-0.7)) / 0.30).astype(np.int64), 0, 12)
    isg = np.clip(np.floor((lsig - lsig0) / dlsig).astype(np.int64), 0, 4)
    ip = np.clip(np.floor((vp - 0.02) / 0.04).astype(np.int64), 0, 79) + 2
    it = np.clip(np.floor((vt - 0.02) / 0.04).astype(np.int64), 0, 79) + 2

    # Pack `(ian, ia)` into the primary coarse cell and `isg` into the secondary coarse cell; `(ip, it)` inner Morton!
    coarse_a = ian * 16 + ia
    perm = meganuts.cell_morton_perm(coarse_a, isg, ip, it, inner_bits=8)

    an_sorted = np.ascontiguousarray(an[perm], dtype=np.float64)
    sa_sorted = np.ascontiguousarray(sa[perm], dtype=np.float64)
    log10_065_an_over_a0 = np.ascontiguousarray(
        np.log10(np.maximum(0.65 * an_sorted / A0_MOND, 1e-30)), dtype=np.float64
    )
    log_s_k = np.ascontiguousarray(np.log10(np.maximum(sa_sorted, 10.0)) - 3.0, dtype=np.float64)

    return {
        "n_real": n_real,
        "perm": perm,
        "vp": np.ascontiguousarray(vp[perm], dtype=np.float64),
        "vt": np.ascontiguousarray(vt[perm], dtype=np.float64),
        "si": np.ascontiguousarray(si[perm], dtype=np.float64),
        "log10_065_an_over_a0": log10_065_an_over_a0,
        "log_s_k": log_s_k,
        "pb": np.ascontiguousarray(np.asarray(bundle["pb_np"][:n_real], dtype=np.float64)[perm]),
        "cid": np.ascontiguousarray(np.asarray(bundle["cid_np"][:n_real], dtype=np.int32)[perm]),
        "p7_raw": bundle["p7_3d_T_np"],
        "z6_T": np.ascontiguousarray(bundle["z6_3d_T_np"], dtype=np.float64),
        "pt_sym": np.ascontiguousarray(np.asarray(bundle["pt_sym_np"][:n_real], dtype=np.float64)[perm]),
        "zt_sym": np.ascontiguousarray(np.asarray(bundle["zt_sym_np"][:n_real], dtype=np.float64)[perm]),
        "surv_frac": np.ascontiguousarray(bundle["surv_frac_np"], dtype=np.float64),
    }


def compile_mond3d_cpu_megakernel(out_so: Path | str | None = None) -> meganuts.BuildResult:
    """Compile `wb_mond3d_cpu.cpp` against `meganuts` headers using the host C++17 compiler."""
    return meganuts.compile_cpu(HERE / "wb_mond3d_cpu.cpp", out_so=out_so, extra_include_dirs=[HERE])


def compile_mond3d_cuda_megakernel(
    out_so: Path | str | None = None,
    gencodes: tuple[str, ...] = ("sm_80", "sm_89", "sm_90"),
    maxrregcount: int | None = None,
) -> meganuts.BuildResult:
    """Compile `wb_mond3d_cuda.cu` against `meganuts` headers with `nvcc` and parse `ptxas` telemetry."""
    return meganuts.compile_cuda(
        HERE / "wb_mond3d_cuda.cu",
        out_so=out_so,
        gencodes=gencodes,
        maxrregcount=maxrregcount,
        extra_include_dirs=[HERE],
    )


class WbMond3DCpuMegakernel:
    """Multi-threaded C++17 CPU mirror of 7D MOND `GaiaWbMond3DModel<false|true>` ($0 local Gate 0/1)."""

    def __init__(
        self,
        so_path: Path | str,
        bundle: dict[str, Any],
        total_prior_log_norm: float,
        free_a0: bool = False,
        ag_trip_fixed: float = 1.0,
    ) -> None:
        self.lib = ctypes.CDLL(str(so_path))
        self._bind_signatures()
        self.prep = morton_sort_wb_mond3d_bundle(bundle)
        self.p7_host = np.ascontiguousarray(self.prep["p7_raw"], dtype=np.float32)
        self.total_prior_log_norm = float(total_prior_log_norm)
        self.free_a0 = bool(free_a0)
        self.ag_trip_fixed = float(ag_trip_fixed)
        self.dim = 8 if self.free_a0 else 7
        self.sfrac_mean = float(np.mean(self.prep["surv_frac"]))

    def _bind_signatures(self) -> None:
        dp = ctypes.POINTER(ctypes.c_double)
        fp = ctypes.POINTER(ctypes.c_float)
        ip = ctypes.POINTER(ctypes.c_int32)
        self.lib.wb_mond3d_eval_batch_cpu.restype = None
        self.lib.wb_mond3d_eval_batch_cpu.argtypes = [
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            ip,
            fp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
        ]
        self.lib.wb_mond3d_run_nuts_cpu.restype = None
        self.lib.wb_mond3d_run_nuts_cpu.argtypes = [
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            ip,
            fp,
            dp,
            dp,
            dp,
            dp,
            dp,
            ip,
            ip,
        ]

    def eval_batch(self, z_batch: np.ndarray, u_map: np.ndarray, L_chol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        zb = np.ascontiguousarray(np.atleast_2d(z_batch), dtype=np.float64)
        n_pts = zb.shape[0]
        lp = np.zeros(n_pts, dtype=np.float64)
        gz = np.zeros((n_pts, self.dim), dtype=np.float64)
        p = self.prep
        self.lib.wb_mond3d_eval_batch_cpu(
            int(self.free_a0),
            self.ag_trip_fixed,
            p["n_real"],
            n_pts,
            self.total_prior_log_norm,
            self.sfrac_mean,
            _ptr_f64(zb),
            _ptr_f64(u_map),
            _ptr_f64(L_chol),
            _ptr_f64(p["vp"]),
            _ptr_f64(p["vt"]),
            _ptr_f64(p["si"]),
            _ptr_f64(p["log10_065_an_over_a0"]),
            _ptr_f64(p["log_s_k"]),
            _ptr_f64(p["pb"]),
            _ptr_i32(p["cid"]),
            _ptr_f32(self.p7_host),
            _ptr_f64(p["z6_T"]),
            _ptr_f64(p["pt_sym"]),
            _ptr_f64(p["zt_sym"]),
            _ptr_f64(p["surv_frac"]),
            _ptr_f64(lp),
            _ptr_f64(gz),
        )
        return lp, gz

    def run_nuts(
        self,
        u_map: np.ndarray,
        L_chol: np.ndarray,
        n_chains: int = 8,
        n_warmup: int = 40,
        n_samples: int = 100,
        eps0: float = 0.45,
        target_accept: float = 0.85,
        init_scale: float = 1.0,
        seed: int = 20261207,
        n_threads: int = 0,
    ) -> dict[str, Any]:
        samples = np.zeros((n_chains, n_samples, self.dim), dtype=np.float64)
        n_div = np.zeros(n_chains, dtype=np.int32)
        n_lf = np.zeros(n_chains, dtype=np.int32)
        p = self.prep
        t0 = time.perf_counter()
        self.lib.wb_mond3d_run_nuts_cpu(
            int(self.free_a0),
            self.ag_trip_fixed,
            p["n_real"],
            n_chains,
            n_warmup,
            n_samples,
            float(eps0),
            float(target_accept),
            float(init_scale),
            int(seed),
            int(n_threads),
            self.total_prior_log_norm,
            self.sfrac_mean,
            _ptr_f64(u_map),
            _ptr_f64(L_chol),
            _ptr_f64(p["vp"]),
            _ptr_f64(p["vt"]),
            _ptr_f64(p["si"]),
            _ptr_f64(p["log10_065_an_over_a0"]),
            _ptr_f64(p["log_s_k"]),
            _ptr_f64(p["pb"]),
            _ptr_i32(p["cid"]),
            _ptr_f32(self.p7_host),
            _ptr_f64(p["z6_T"]),
            _ptr_f64(p["pt_sym"]),
            _ptr_f64(p["zt_sym"]),
            _ptr_f64(p["surv_frac"]),
            _ptr_f64(samples),
            _ptr_i32(n_div),
            _ptr_i32(n_lf),
        )
        wall_sec = time.perf_counter() - t0
        return {
            "chains": samples,
            "n_div": int(np.sum(n_div)),
            "mean_leapfrogs": float(np.mean(n_lf) / max(n_samples, 1)),
            "host_wall_sec": wall_sec,
        }


class WbMond3DCudaMegakernel:
    """Persistent GPU context for 7D MOND Tile-Major FP64 Tensor-Core + All-SMEM Z_pure CUDA Megakernel."""

    def __init__(
        self,
        so_path: Path | str,
        bundle: dict[str, Any],
        total_prior_log_norm_fixed: float,
        total_prior_log_norm_free: float,
        free_a0: bool = False,
        ag_trip_fixed: float = 1.0,
        max_scratch_blocks: int = 108,
    ) -> None:
        self.lib = ctypes.CDLL(str(so_path))
        self._bind_signatures()
        self.free_a0 = bool(free_a0)
        self.dim = 8 if self.free_a0 else 7
        p = morton_sort_wb_mond3d_bundle(bundle)
        sfrac_mean = float(np.mean(p["surv_frac"]))

        p7_raw = p["p7_raw"]
        dev_info = _cuda_device_float_ptr(p7_raw)
        if dev_info is not None:
            p7_ptr, p7_n = dev_info
            is_dev = 1
            keep_ref = p7_raw
        else:
            p7_host = np.ascontiguousarray(p7_raw, dtype=np.float32)
            p7_ptr = _ptr_f32(p7_host)
            p7_n = p7_host.size
            is_dev = 0
            keep_ref = p7_host

        t0 = time.perf_counter()
        self._ctx = self.lib.wb_mond3d_cuda_ctx_create(
            float(ag_trip_fixed),
            p["n_real"],
            float(total_prior_log_norm_fixed),
            float(total_prior_log_norm_free),
            sfrac_mean,
            _ptr_f64(p["vp"]),
            _ptr_f64(p["vt"]),
            _ptr_f64(p["si"]),
            _ptr_f64(p["log10_065_an_over_a0"]),
            _ptr_f64(p["log_s_k"]),
            _ptr_f64(p["pb"]),
            _ptr_i32(p["cid"]),
            p7_ptr,
            p7_n,
            is_dev,
            _ptr_f64(p["z6_T"]),
            p["z6_T"].size,
            _ptr_f64(p["pt_sym"]),
            _ptr_f64(p["zt_sym"]),
            _ptr_f64(p["surv_frac"]),
            int(max_scratch_blocks),
        )
        del keep_ref
        self.upload_sec = time.perf_counter() - t0
        if not self._ctx:
            raise RuntimeError("wb_mond3d_cuda_ctx_create returned NULL (check GPU VRAM for max_scratch_blocks)")

    def set_mode(self, free_a0: bool) -> None:
        """Switch between `mond3d_fixed_theory` (`DIM=7`) and `mond3d_free_a0` (`DIM=8`) on the same GPU context."""
        self.free_a0 = bool(free_a0)
        self.dim = 8 if self.free_a0 else 7

    def update_data(
        self,
        bundle: dict[str, Any],
        total_prior_log_norm_fixed: float,
        total_prior_log_norm_free: float,
        ag_trip_fixed: float = 1.0,
    ) -> float:
        t0 = time.perf_counter()
        p = morton_sort_wb_mond3d_bundle(bundle)
        sfrac_mean = float(np.mean(p["surv_frac"]))
        rc = self.lib.wb_mond3d_cuda_ctx_update_data(
            self._ctx,
            float(ag_trip_fixed),
            p["n_real"],
            float(total_prior_log_norm_fixed),
            float(total_prior_log_norm_free),
            sfrac_mean,
            _ptr_f64(p["vp"]),
            _ptr_f64(p["vt"]),
            _ptr_f64(p["si"]),
            _ptr_f64(p["log10_065_an_over_a0"]),
            _ptr_f64(p["log_s_k"]),
            _ptr_f64(p["pb"]),
            _ptr_i32(p["cid"]),
            _ptr_f64(p["pt_sym"]),
            _ptr_f64(p["zt_sym"]),
            _ptr_f64(p["surv_frac"]),
        )
        if rc != 0:
            raise RuntimeError(f"wb_mond3d_cuda_ctx_update_data failed with code {rc}")
        return time.perf_counter() - t0

    def _bind_signatures(self) -> None:
        vp = ctypes.c_void_p
        dp = ctypes.POINTER(ctypes.c_double)
        fp = ctypes.POINTER(ctypes.c_float)
        ip = ctypes.POINTER(ctypes.c_int32)
        u64p = ctypes.POINTER(ctypes.c_uint64)
        sz = ctypes.c_size_t

        self.lib.wb_mond3d_cuda_ctx_create.restype = vp
        self.lib.wb_mond3d_cuda_ctx_create.argtypes = [
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            ip,
            fp,
            sz,
            ctypes.c_int,
            dp,
            sz,
            dp,
            dp,
            dp,
            ctypes.c_int,
        ]
        self.lib.wb_mond3d_cuda_ctx_update_data.restype = ctypes.c_int
        self.lib.wb_mond3d_cuda_ctx_update_data.argtypes = [
            vp,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            ip,
            dp,
            dp,
            dp,
        ]
        self.lib.wb_mond3d_cuda_eval_batch.restype = ctypes.c_int
        self.lib.wb_mond3d_cuda_eval_batch.argtypes = [vp, ctypes.c_int, ctypes.c_int, dp, dp, dp, dp, dp]
        self.lib.wb_mond3d_cuda_run_nuts_ex.restype = ctypes.c_int
        self.lib.wb_mond3d_cuda_run_nuts_ex.argtypes = [
            vp,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint64,
            dp,
            dp,
            dp,
            ip,
            ip,
            u64p,
            dp,
        ]
        self.lib.wb_mond3d_cuda_ctx_destroy.restype = None
        self.lib.wb_mond3d_cuda_ctx_destroy.argtypes = [vp]

    def eval_batch(self, z_batch: np.ndarray, u_map: np.ndarray, L_chol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        zb = np.ascontiguousarray(np.atleast_2d(z_batch), dtype=np.float64)
        n_pts = zb.shape[0]
        lp = np.zeros(n_pts, dtype=np.float64)
        gz = np.zeros((n_pts, self.dim), dtype=np.float64)
        rc = self.lib.wb_mond3d_cuda_eval_batch(
            self._ctx,
            int(self.free_a0),
            n_pts,
            _ptr_f64(zb),
            _ptr_f64(u_map),
            _ptr_f64(L_chol),
            _ptr_f64(lp),
            _ptr_f64(gz),
        )
        if rc != 0:
            raise RuntimeError(f"wb_mond3d_cuda_eval_batch failed with code {rc}")
        return lp, gz

    def run_nuts(
        self,
        u_map: np.ndarray,
        L_chol: np.ndarray,
        n_chains: int = 108,
        n_warmup: int = 30,
        n_samples: int = 200,
        eps0: float = 0.45,
        seed: int = 20261207,
        worksteal_blocks: int = 0,
        target_accept: float = 0.85,
        init_scale: float = 1.5,
        da_mu_mult: float = 2.0,
    ) -> dict[str, Any]:
        use_ws = 1 if worksteal_blocks > 0 else 0
        grid = worksteal_blocks if use_ws else n_chains
        samples = np.zeros((n_chains, n_samples, self.dim), dtype=np.float64)
        n_div = np.zeros(n_chains, dtype=np.int32)
        n_lf = np.zeros(n_chains, dtype=np.int32)
        cycles = np.zeros(grid, dtype=np.uint64)
        kms = ctypes.c_double(0.0)

        t0 = time.perf_counter()
        rc = self.lib.wb_mond3d_cuda_run_nuts_ex(
            self._ctx,
            int(self.free_a0),
            use_ws,
            grid,
            n_chains,
            n_warmup,
            n_samples,
            float(eps0),
            float(target_accept),
            float(init_scale),
            float(da_mu_mult),
            int(seed),
            _ptr_f64(u_map),
            _ptr_f64(L_chol),
            _ptr_f64(samples),
            _ptr_i32(n_div),
            _ptr_i32(n_lf),
            _ptr_u64(cycles),
            ctypes.byref(kms),
        )
        t_host = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f"wb_mond3d_cuda_run_nuts_ex failed with code {rc}")
        return {
            "chains": samples,
            "n_div": int(np.sum(n_div)),
            "mean_leapfrogs": float(np.mean(n_lf) / max(n_samples, 1)),
            "kernel_sec": kms.value / 1000.0,
            "host_wall_sec": t_host,
            "straggler_ratio": float(np.max(cycles) / max(float(np.mean(cycles)), 1.0)),
        }

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self.lib.wb_mond3d_cuda_ctx_destroy(self._ctx)
            self._ctx = None

    def __del__(self) -> None:
        self.close()

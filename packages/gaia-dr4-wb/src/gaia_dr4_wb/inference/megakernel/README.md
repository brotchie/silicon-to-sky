# Gaia DR4 Wide-Binary V4 Megakernel (Powered by `meganuts`)

Single-launch persistent CUDA NUTS megakernel ([`wb_cuda.cu`](wb_cuda.cu)) and bit-exact multi-threaded C++17 CPU mirror ([`wb_cpu.cpp`](wb_cpu.cpp)) built directly on the domain-agnostic [`meganuts`](../../../../../meganuts/README.md) header-only engine (`<meganuts/meganuts.cuh>`).

## Files
- `wb_model.cuh`: Pure Gaia DR4 wide-binary physics + V4 Active-Tile + Pure-Register IEEE FP64 Tensor-Core (`mma.sync.aligned.m8n8k4.row.col.f64`, `MLP = 8x` hoisted loads on `sm_80`/`sm_90`, scalar FP64 fallback on `sm_89`/CPU) + Host-Precomputed SoA `log10`.
- `wb_cpu.cpp`: Multi-threaded C++17 CPU mirror (`meganuts::eval_batch_cpu`, `meganuts::run_nuts_cpu`).
- `wb_cuda.cu`: Persistent GPU context (`meganuts::DeviceBuffer`, `meganuts::eval_batch_kernel`, `meganuts::nuts_megakernel` with optional SM work-stealing).
- `wrapper.py`: Python wrappers (`WbCpuMegakernel`, `WbCudaMegakernel`, `compile_cpu_megakernel`, `compile_cuda_megakernel`) automatically applying `meganuts.cell_morton_perm` and `P_BA=12` `float4` padding.

## Verified A100-80GB Benchmark (`D = 8`, Exact 6D B-Spline, 100% IEEE FP64)

| Configuration | Wall (s) | `ESS_bulk / s` | Speedup vs NumPyro `B0` | 5-Gate Audit |
|---|---:|---:|---:|---|
| **V4 `255r`, `108ch × 200` (`21.6k` draws, `N=4,518`)** | **`3.125s`** | **`6,911.6`** | **`171.1×`** (`1.44×` vs V3) | **PASS (G1–G5)** (`dLL=2.73e-6`, `R̂=1.0000`, `0` div, `dR=0.0226`, `AUC=0.5009`) |
| **V4 `255r`, `108ch × 300` (`32.4k` draws, `N=4,518`)** | **`4.340s`** | **`7,465.7`** | **`184.8×`** | **PASS (G1–G5)** (`dLL=2.73e-6`, `R̂=1.0000`, `0` div, `dR=0.0179`, `AUC=0.5020`) |
| **V4 `128r`, `216ch × 100` (`21.6k` draws, `N=4,518`)** | **`3.720s`** | **`5,806.5`** | **`143.7×`** (`1.21×` vs V3) | `G1, G2, G3, G4, G5` (`dLL=2.73e-6`, `R̂=1.0000`, `0` div, `AUC=0.5099`) |
| V3-Scalar Baseline (`128r`, `216ch × 100`, `N=4,518` / `6,061`) | `4.514s` / `5.74s` | `4,785.0` / `3,765.8` | `118.4×` / `93.3×` | **PASS (G1–G5)** (`dLL=2.74e-6`, `R̂=1.0000`, `0` div) |

## Python Quickstart

```python
from gaia_dr4_wb.inference.megakernel import (
    WbCpuMegakernel,
    WbCudaMegakernel,
    compile_cpu_megakernel,
    compile_cuda_megakernel,
)

# $0 local C++17 CPU mirror (macOS / Linux)
cpu_build = compile_cpu_megakernel()
cpu_mk = WbCpuMegakernel(cpu_build.so_path, bundle, g_lut, total_prior_log_norm)
lp, gz = cpu_mk.eval_batch(z_pts, u_map, L_chol)

# NVIDIA GPU (A100 sm_80 / L4 sm_89 / H100 sm_90) with automatic ptxas telemetry
gpu_build = compile_cuda_megakernel(gencodes=("sm_80", "sm_89", "sm_90"), maxrregcount=None)
gpu_mk = WbCudaMegakernel(gpu_build.so_path, bundle, g_lut, total_prior_log_norm, max_scratch_blocks=108)
res = gpu_mk.run_nuts(u_map, L_chol, n_chains=108, n_warmup=40, n_samples=200)
```

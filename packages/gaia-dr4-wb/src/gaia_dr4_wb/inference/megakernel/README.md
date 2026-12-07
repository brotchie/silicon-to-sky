# Gaia DR4 Wide-Binary V5 Megakernel (Powered by `meganuts`)

Single-launch persistent CUDA NUTS megakernel ([`wb_cuda.cu`](wb_cuda.cu)) and bit-exact multi-threaded C++17 CPU mirror ([`wb_cpu.cpp`](wb_cpu.cpp)) built directly on the domain-agnostic [`meganuts`](../../../../../meganuts/README.md) header-only engine (`<meganuts/meganuts.cuh>`).

## Files
- `wb_model.cuh`: Pure Gaia DR4 wide-binary physics + V5 NCU-Guided Active-Tile + Pure-Register IEEE FP64 Tensor-Core (`mma.sync.aligned.m8n8k4.row.col.f64`, `MLP = 8x` hoisted loads on `sm_80`/`sm_90`, scalar FP64 fallback on `sm_89`/CPU), zero-spill `bspline_pick4` Pass-2 stencil (`0 B` spills, `MLP = 16`), `Vec4f` `Z_pure` scratch (`< 1e-13` `ΔLL`), `double2` interleaved 2D Triple, and 4-lane `32 B` coalesced Pass-1b contraction.
- `wb_cpu.cpp`: Multi-threaded C++17 CPU mirror (`meganuts::eval_batch_cpu`, `meganuts::run_nuts_cpu`).
- `wb_cuda.cu`: Persistent GPU context (`meganuts::DeviceBuffer`, `meganuts::eval_batch_kernel`, `meganuts::nuts_megakernel` with automatic `64 KB` SMEM carveout for `>= 216`-block launches).
- `wrapper.py`: Python wrappers (`WbCpuMegakernel`, `WbCudaMegakernel`, `compile_cpu_megakernel`, `compile_cuda_megakernel`) automatically applying `meganuts.cell_morton_perm` and `P_BA=12` `float4` padding.

## Verified A100-80GB Benchmark (`D = 8`, Exact 6D B-Spline, 100% IEEE FP64)

| Configuration | Wall (s) | `ESS_bulk / s` | Speedup vs NumPyro `B0` | 5-Gate Audit |
|---|---:|---:|---:|---|
| **V5 `246r` Zero-Spill, `108ch × 200` (`21.6k` draws, `N=4,518`)** | **`3.077s`** | **`7,019.6`** | **`173.8×`** (`1.47×` vs V3) | **PASS (G1–G5)** (`dLL=2.67e-6`, `R̂=1.0000`, `0` div, `dR=0.0249`, `AUC=0.4905`) |
| **V5 `246r` Zero-Spill, `108ch × 300` (`32.4k` draws, `N=4,518`)** | **`4.26s–4.45s`** | **`7,280–7,600`** | **`180.2×–188×`** | **PASS (G1–G5)** (`dLL=2.74e-6`, `R̂=1.0000`, `0` div, `dR=0.0136`, `AUC=0.5072`) |
| **V5 `128r` `64 KB` SMEM Carveout, `216ch × 100` (`21.6k` draws)** | **`3.593s`** | **`6,012.3`** | **`148.8×`** (`1.26×` vs V3) | **PASS (G1–G5)** (`dLL=2.81e-6`, `R̂=1.0000`, `0` div, `dR=0.0233`, `AUC=0.5137`) |
| V4 Tensor-Core (`255r`, `96 B` spill, `108ch × 200`, `N=4,518`) | `3.125s–3.151s` | `6,855–6,912` | `169.7×–171.1×` | **PASS (G1–G5)** (`dLL=2.73e-6`, `R̂=1.0000`, `0` div) |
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

# Gaia DR4 Wide-Binary V3 Megakernel (Powered by `meganuts`)

Single-launch persistent CUDA NUTS megakernel ([`wb_cuda.cu`](wb_cuda.cu)) and bit-exact multi-threaded C++17 CPU mirror ([`wb_cpu.cpp`](wb_cpu.cpp)) built directly on the domain-agnostic [`meganuts`](../../../../../meganuts/README.md) header-only engine (`<meganuts/meganuts.cuh>`).

## Files
- `wb_model.cuh`: Pure Gaia DR4 wide-binary physics + V3 Active-Tile Pre-Contraction (`GaiaWbV3Model : meganuts::ModelDefaults<8, 256, 8>`).
- `wb_cpu.cpp`: Multi-threaded C++17 CPU mirror (`meganuts::eval_batch_cpu`, `meganuts::run_nuts_cpu`).
- `wb_cuda.cu`: Persistent GPU context (`meganuts::DeviceBuffer`, `meganuts::eval_batch_kernel`, `meganuts::nuts_megakernel` with optional SM work-stealing).
- `wrapper.py`: Python wrappers (`WbCpuMegakernel`, `WbCudaMegakernel`, `compile_cpu_megakernel`, `compile_cuda_megakernel`) automatically applying `meganuts.cell_morton_perm` and `P_BA=12` `float4` padding.

## Verified A100-80GB Benchmark (`N = 6,061`, `D = 8`, Exact 6D B-Spline)

| Configuration | Wall (s) | `ESS_bulk / s` | Speedup vs NumPyro `B0` | 5-Gate Audit | `$/65 Fits` |
|---|---:|---:|---:|---|---:|
| `128r`, `216ch × 100` (`21.6k` draws) | **`5.74s`** | **`3,765.8`** | **`93.3×`** | **PASS (G1–G5)** (`dLL=6.65e-6`, `R̂=1.0000`, `0` div, `AUC=0.5072`) | **`$0.305`** |
| `255r`, `108ch × 250` (`27.0k` draws) | **`7.07s`** | **`3,818.1`** | **`94.6×`** | **PASS (G1–G5)** (`dLL=6.65e-6`, `R̂=1.0000`, `0` div, `AUC=0.5123`) | `$0.376` |
| `255r` + Work-Steal (`108blk → 216ch × 150`, `32.4k`) | **`9.26s`** | **`3,499.6`** | **`86.7×`** | **PASS (G1–G5)** (`dR=0.0185`, `AUC=0.4937`, `strag=1.061×`) | `$0.492` |
| Live 65-Fit Suite (`108ch × 100`, 20 live) | **`3.67s/fit`** | **`2,981.4`** | **`73.9×`** | `G1, G2, G4, G5 PASS` (`R̂=1.0000`, `0` div) | **`$0.195`** |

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

# NVIDIA GPU (A100 / L4) with automatic ptxas telemetry
gpu_build = compile_cuda_megakernel(gencodes=("sm_80",), maxrregcount=128)
gpu_mk = WbCudaMegakernel(gpu_build.so_path, bundle, g_lut, total_prior_log_norm, max_scratch_blocks=216)
res = gpu_mk.run_nuts(u_map, L_chol, n_chains=216, n_warmup=40, n_samples=100)
```

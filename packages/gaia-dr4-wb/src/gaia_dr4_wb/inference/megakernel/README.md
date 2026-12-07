# Gaia DR4 Wide-Binary V5.5 Megakernel (Powered by `meganuts`)

Single-launch persistent CUDA NUTS megakernel ([`wb_cuda.cu`](wb_cuda.cu)) and bit-exact multi-threaded C++17 CPU mirror ([`wb_cpu.cpp`](wb_cpu.cpp)) built directly on the domain-agnostic [`meganuts`](../../../../../meganuts/README.md) header-only engine (`<meganuts/meganuts.cuh>`).

## Files
- `wb_model.cuh`: Pure Gaia DR4 wide-binary physics + **V5.5** (`384` threads/block, `168` regs, `3.0` warps/sched, `1.06` executed IPC): tile-major `pp6_tiled[TOTAL_TILES, 11, 9, 16]` (`625 MiB`, `128 B` coalesced loads + `__shfl_sync` transpose), 2-tile software-pipelined pure-register IEEE FP64 Tensor Cores (`mma.sync.aligned.m8n8k4.row.col.f64` on `sm_80`/`sm_90`, scalar FP64 fallback on `sm_89`/CPU), active-row-only `Vec4f` `Z_pure`, zero-spill `bspline_pick4` Pass-2 stencil (`MLP = 16`), and coalesced `[11, 9, N]` SoA exact FP64 `double2` 2D Triple.
- `wb_cpu.cpp`: Multi-threaded C++17 CPU mirror (`meganuts::eval_batch_cpu`, `meganuts::run_nuts_cpu`, `0.000e+00` bit-exact Gate 0 parity).
- `wb_cuda.cu`: Persistent GPU context uploading `pp6_tiled` and `[11, 9, N]` SoA `double2` triples once per context, launching `meganuts::nuts_megakernel<GaiaWbV3Model>` with Stan defaults (`target_accept=0.80`, `init_scale=1.5`, `da_mu_mult=2.0`, `n_warmup=25`).
- `wrapper.py`: Python wrappers (`WbCpuMegakernel`, `WbCudaMegakernel`, `compile_cpu_megakernel`, `compile_cuda_megakernel`) automatically applying `meganuts.cell_morton_perm`.

## Verified A100-80GB Benchmark (`N = 4,518`, `D = 8`, Same-VM Baselines, 100% IEEE FP64)

| Configuration | Wall (s) | `ESS_bulk / s` | Speedup vs. `B0` (`25.65`) | Speedup vs. `B1` (`99.18`) | 5-Gate Audit |
|---|---:|---:|---:|---:|---|
| **V5.5 Prod (`384t`, `108ch × (25+200)`, `21.6k`, `init=1.5`, `ta=0.80`)** | **`2.012s`** | **`10,735`** | **`418.5×`** | **`108.2×`** | **PASS (G1–G5)** (`dLL=0.000e+00` CPU, `R̂=1.0000`, `0` div, `dR=0.0163`, `AUC=0.4905`) |
| **V5.5 Peak (`384t`, `108ch × (25+300)`, `32.4k`, `init=1.5`, `ta=0.80`)** | **`2.852s`** | **`11,359`** | **`442.8×`** | **`114.5×`** | **PASS (G1–G5)** (`R̂=1.0000`, `0` div, `dR=0.0174`, `AUC=0.5068`) |
| **V5.5 Gold Ref (`384t`, `216ch × (25+440)`, `95.0k`, `init=1.5`, `ta=0.80`)** | **`8.261s`** | **`11,505`** | **`448.5×`** | **`116.0×`** | `0` divergences |
| V5 Zero-Spill (`256t`, `108ch × (40+200)`, `21.6k`) | `3.091s` | `6,988` | `272.4×` | `70.5×` | **PASS (G1–G5)** |
| V3-Scalar (`128r`, `216ch × (40+100)`, `21.6k`) | `4.514s` | `4,785` | `186.5×` | `48.2×` | **PASS (G1–G5)** |
| Whitened NumPyro `B1` (`8ch × (40+250)`, `2.0k`, pre-JIT) | `20.17s` | `99.18` | `3.87×` | `1.00×` | `R̂=1.0009`, `0` div |
| Un-Whitened NumPyro `B0` (`4ch × (500+500)`, `2.0k`, pre-JIT) | `77.98s` | `25.65` | `1.00×` | — | `R̂=1.0000`, `0` div |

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
res = gpu_mk.run_nuts(
    u_map,
    L_chol,
    n_chains=108,
    n_warmup=25,
    n_samples=200,
    target_accept=0.80,
    init_scale=1.5,
    da_mu_mult=2.0,
)
```

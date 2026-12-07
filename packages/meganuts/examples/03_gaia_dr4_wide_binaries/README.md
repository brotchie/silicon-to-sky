# Flagship Example 03: Gaia DR4 Wide-Binary 6D B-Spline Megakernel (`174×–188×` on A100)

This flagship astrophysics model (`N = 6,061` Gaia DR4 wide binaries, `D = 8` parameters, `655 MB` 6D cubic B-spline likelihood + `5D` selection normalization `Z_pure` + `2D` symmetric triple mixture) is the real-world workload that motivated `meganuts`.

## Exact Silicon-Measured Waterfall (NVIDIA A100-80GB)

| Stage | Technique | Config (`ESS_bulk`) | Wall (s) | `ESS/s` | Step | Cumulative |
|---|---|---|---:|---:|---:|---:|
| **0. NumPyro Baseline (`B0`)** | Dense-mass NUTS (`700` warm) | `4ch × 1200` (`4.8k`) | `118.92s` | `40.4` | `1.00×` | `1.0×` |
| **1. + MAP & Hessian Whitening** | `meganuts.compute_map_whitening` | `8ch × 1000` (`8.0k`) | `61.64s` | `129.8` | `3.22×` | `3.2×` |
| **2. + Flat-Scan FSM-NUTS** | Iterative zero-stack NUTS | `16ch × 550` (`8.8k`) | `35.69s` | `246.6` | `1.90×` | `6.1×` |
| **3. + Persistent CUDA Megakernel** | `meganuts::nuts_megakernel` (`V0`) | `216ch × 100` (`21.6k`) | `46.13s` | `468.2` | `1.90×` | `11.6×` |
| **4. + 4D Cell-Morton Pair Sort** | `meganuts.cell_morton_perm` (`1 ms`) | `216ch × 100` (`21.6k`) | `34.57s` | `624.8` | `1.33×` | `15.5×` |
| **5. + Active-Tile 6D & FP64 `Z` Pre-Contract** | `meganuts::ActiveTileBitmap<103428>` (`5.4%` active → `1.44 MB` L1/L2, `16 B` spill) | `108ch × 200` (`21.6k`) | `5.94s` | `3,636.7` | **`5.82×`** | **`90.1×`** |
| **6. + 2 blk/SM Occupancy Tuning (`V3`)** | `-maxrregcount=128` (`16` warps/SM, `N=6,061`) | `216ch × 100` (`21.6k`) | `5.74s` (`4.51s` strict-clean) | `3,765.8` (`4,785.0`) | `1.04×` | `93.3×` (`118.4×`) |
| **7. + Pure-Register FP64 Tensor Cores (`V4`)** | Hoisted-8 `mma.sync.m8n8k4.f64` + SoA Host `log10` + `255r` | `108ch × 200` (`21.6k`) | `3.125s` | `6,911.6` | `1.44×` | `171.1×` |
| **8. + NCU PMU Zero-Spill & Sector Diet (`V5`)** | `bspline_pick4` (`0 B` spill, `246r`) + `__forceinline__` worker / `__noinline__` FSM + `Vec4f` `Z_pure` + `double2` Triple (`-25.6%` excessive sectors) | `108ch × 200` (`21.6k`) | **`3.077s`** | **`7,019.6`** | **`1.02×`** | **`173.8×`** |

- **Peak throughput:** **`7,280–7,600 ESS/s` (`180×–188×` vs. NumPyro)** at `108ch × 300` (`4.26–4.45s`, `32,400` exact draws, `5/5` gates PASS; `7,725+ ESS/s` / `191×+` at `95,040` draws).
- **Equivalence audit (`V5` vs. JAX FP64 & `95k` Gold Ref):** Gate 1 `max|ΔLL| = 2.67e-6 < 1e-5`, `max_rel_dG = 1.04e-6`, `max_rhat = 1.0000`, `0` divergences, `max|ΔR_ij| = 0.0136 < 0.025`, `C2ST AUC = 0.5072`.
- **Full production kernel source:** See [`packages/gaia-dr4-wb/src/gaia_dr4_wb/inference/megakernel/wb_model.cuh`](../../../gaia-dr4-wb/src/gaia_dr4_wb/inference/megakernel/wb_model.cuh) and [`wb_cuda.cu`](../../../gaia-dr4-wb/src/gaia_dr4_wb/inference/megakernel/wb_cuda.cu).

## How the 3-Pass Active-Tile Pattern Maps onto `meganuts`

1. **Host setup (`< 1 ms`):** Sort all `6,061` binary pairs with `meganuts.cell_morton_perm(ia, isg, ip, it)` and pad the innermost `(ba)` axis from `9 → 12` floats (`3 × float4`) for 16-byte aligned `meganuts::load_4_aligned_ro`.
2. **`prepare_step` (Pass 0 + Pass 1):**
   - Clear `meganuts::ActiveTileBitmap<103428>` (`12.9 KB` in `Model::Shared`).
   - Pass 0 marks only the `~5,624` (`5.44%`) active `4×4` `(vp, vt)` tiles touched by the real catalog.
   - Pass 1b pre-contracts all `10,404` cells of `5D Z_pure` into `332 KB` FP64 `double4` (`16×` fewer `Z` loads).
   - Pass 1a sweeps marked tiles via `bitmap.for_each_active_tile(sub_id, NUM_SUBS, ...)` and contracts `(be, ba)` once into `1.44 MB` L1/L2-resident `float4(q0, q_ba, q_be, 0)`.
3. **`eval_datum` (Pass 2):** 1 thread per Morton-sorted pair evaluates a sleek 4D loop reading 1 coherent `float4` per cell (`132×` fewer register spills: `2,124 B → 16 B`).

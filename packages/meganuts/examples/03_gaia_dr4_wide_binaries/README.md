# Flagship Example 03: Gaia DR4 Wide-Binary 6D B-Spline Megakernel (`93.3×` on A100)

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
| **6. + 2 blk/SM Occupancy Tuning** | `-maxrregcount=128` (`16` warps/SM) | `216ch × 100` (`21.6k`) | **`5.74s`** | **`3,765.8`** | `1.04×` | **`93.3×`** |

- **Peak throughput:** `3,818.1 ESS/s` (**`94.6×`**) at `108ch × 250` (`7.07s`, `27,000` exact draws, `5/5` gates PASS).
- **Live 65-fit paper suite:** `3.67s/fit` (**`3.97 min` total, `$0.195`** vs. `$6.32` baseline).
- **Equivalence audit:** Gate 1 `|ΔLL| = 6.65e-6 < 1e-5` vs. JAX FP64, `max_rhat = 1.00000`, `0` divergences, `C2ST AUC = 0.5072`.
- **Full production kernel source:** See [`packages/gaia-dr4-wb/src/gaia_dr4_wb/inference/megakernel/wb_model.cuh`](../../../gaia-dr4-wb/src/gaia_dr4_wb/inference/megakernel/wb_model.cuh) and [`wb_cuda.cu`](../../../gaia-dr4-wb/src/gaia_dr4_wb/inference/megakernel/wb_cuda.cu).

## How the 3-Pass Active-Tile Pattern Maps onto `meganuts`

1. **Host setup (`< 1 ms`):** Sort all `6,061` binary pairs with `meganuts.cell_morton_perm(ia, isg, ip, it)` and pad the innermost `(ba)` axis from `9 → 12` floats (`3 × float4`) for 16-byte aligned `meganuts::load_4_aligned_ro`.
2. **`prepare_step` (Pass 0 + Pass 1):**
   - Clear `meganuts::ActiveTileBitmap<103428>` (`12.9 KB` in `Model::Shared`).
   - Pass 0 marks only the `~5,624` (`5.44%`) active `4×4` `(vp, vt)` tiles touched by the real catalog.
   - Pass 1b pre-contracts all `10,404` cells of `5D Z_pure` into `332 KB` FP64 `double4` (`16×` fewer `Z` loads).
   - Pass 1a sweeps marked tiles via `bitmap.for_each_active_tile(sub_id, NUM_SUBS, ...)` and contracts `(be, ba)` once into `1.44 MB` L1/L2-resident `float4(q0, q_ba, q_be, 0)`.
3. **`eval_datum` (Pass 2):** 1 thread per Morton-sorted pair evaluates a sleek 4D loop reading 1 coherent `float4` per cell (`132×` fewer register spills: `2,124 B → 16 B`).

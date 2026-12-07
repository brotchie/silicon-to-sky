# Flagship Example 03: Gaia DR4 Wide-Binary 6D B-Spline Megakernel (`418×–443×` on A100)

This flagship astrophysics model (`N = 4,518` strict-clean Gaia DR4 wide binaries, `D = 8` parameters, `625 MiB` tile-major 6D cubic B-spline likelihood + `5D` selection normalization `Z_pure` + `2D` symmetric triple mixture) is the real-world workload that drove `meganuts` from `V0` through production **`V5.5`**.

## Exact Silicon-Measured Waterfall (NVIDIA A100-80GB, Same-VM Baselines)

All baselines (`B0`, `B1`) and controlled `V5 → V5.5` silicon rungs were measured live on the same `A100-80GB` VM with **zero approximations**, **over-dispersed `init_scale = 1.5`**, **Stan default `target_accept = 0.80`**, and **5/5 equivalence gates PASS**:

| Stage | Technique | Config (`ESS_bulk`) | Wall (s) | `ESS/s` | Step | Cumulative vs. `B0` |
|---|---|---|---:|---:|---:|---:|
| **0. Un-Whitened NumPyro (`B0`)** | Dense-mass NUTS (`500` warm, pre-JIT) | `4ch × 500` (`2.0k`) | `77.98s` | `25.65` | `1.00×` | `1.0×` |
| **1. + MAP & Hessian Whitening (`B1`)** | `meganuts.compute_map_whitening` (`40` warm, pre-JIT) | `8ch × 250` (`2.0k`) | `20.17s` | `99.18` | `3.87×` | `3.9×` |
| **2. + Persistent CUDA Megakernel (`V0`)** | `meganuts::nuts_megakernel` (`FlatNutsMachine`) | `216ch × 100` (`21.6k`) | — | `~357` | `~3.6×` | `~14×` |
| **3. + 4D Cell-Morton Pair Sort (`V1`)** | `meganuts.cell_morton_perm` (`< 1 ms` CPU) | `216ch × 100` (`21.6k`) | — | `~475` | `1.33×` | `~18.5×` |
| **4. + Active-Tile Pre-Contract (`V2/V3`)** | `meganuts::ActiveTileBitmap<103428>` (`~5%` active, `132×` spill collapse) | `216ch × 100` (`21.6k`) | `4.51s` | `4,785` | `~10.1×` | `187×` |
| **5. + FP64 Tensor Cores & NCU Diet (`V4/V5`)** | Hoisted-8 `mma.sync.m8n8k4.f64` + `bspline_pick4` (`0 B` spill) + `Vec4f` `Z_pure` | `108ch × 200` (`21.6k`) | `3.091s` | `6,988` | `1.46×` | `272×` |
| **6. + Tile-Major `pp6_tiled` (`V5.5a`)** | `[TOTAL_TILES, 11, 9, 16]` (`625 MiB`, `128 B` coalesced + `__shfl_sync`, `3×` fewer sectors) | `108ch × 200` (`21.6k`) | `2.805s` | `7,701` | `1.10×` | `300×` |
| **7. + 2-Tile Software Pipeline (`V5.5b`)** | Overlaps tile `k+1` DRAM loads behind tile `k` `mma.sync` (`MLP: 8 → 16`) | `108ch × 200` (`21.6k`) | `2.517s` | `8,582` | `1.11×` | `335×` |
| **8. + SoA Triple + Active `Z` (`V5.5c`)** | `[11, 9, N]` SoA exact FP64 `double2` + active-row `Z_pure` (`4.7×` less Pass-1b) | `108ch × 200` (`21.6k`) | `2.324s` | `9,294` | `1.08×` | `362×` |
| **9. + `384` Threads/Block (`V5.5d`)** | `3.0` warps/sched @ `168` regs (`+50%` occupancy, active IPC `0.67 → 1.06`) | `108ch × 200` (`21.6k`) | `2.164s` | `9,981` | `1.07×` | `389×` |
| **10. + Stan `ta=0.80` + Whitened `DualAvg` (`V5.5`)** | Over-dispersed `init_scale=1.5`, `ta=0.80`, `warm=25`, `mu=log(2·eps0)` | **`108ch × 200` (`21.6k`)** | **`2.012s`** | **`10,735`** | **`1.08×`** | **`418.5×`** |
| **11. V5.5 Production Peak (`32.4k` draws)** | Same exact kernel (`init_scale=1.5`, `ta=0.80`, `warm=25`) | **`108ch × 300` (`32.4k`)** | **`2.852s`** | **`11,359`** | **`1.06×`** | **`442.8×`** |

- **End-to-end single-fit speedup (incl. one-time `3.34s` MAP + Hessian):** **`157×–204×`** vs. pre-JIT `B0` (**`108.2×–114.5×`** sampling / **`47.4×–61.5×`** end-to-end vs. whitened NumPyro `B1`). `95,040` gold-ref draws (`216 × 440`) run in **`8.261s`**.
- **Equivalence audit (`V5.5` vs. CPU mirror & `95k` Gold Ref):** Gate 0 `max|ΔLL| = 0.000e+00` (bit-identical), Gate 1 `max|ΔLL| = 2.67e-6 < 1e-5`, `max_rhat = 1.0000`, `0` divergences, `max|ΔR_ij| = 0.0163–0.0174 < 0.025`, `C2ST AUC = 0.4905–0.5068`.
- **Full production kernel source:** See [`packages/gaia-dr4-wb/src/gaia_dr4_wb/inference/megakernel/wb_model.cuh`](../../../gaia-dr4-wb/src/gaia_dr4_wb/inference/megakernel/wb_model.cuh) and [`wb_cuda.cu`](../../../gaia-dr4-wb/src/gaia_dr4_wb/inference/megakernel/wb_cuda.cu).

## How the V5.5 Active-Tile Pipeline Maps onto `meganuts`

1. **Host setup (`< 1 ms`):** Sort all binary pairs with `meganuts.cell_morton_perm(ia, isg, ip, it)`, transpose the 6D table into tile-major `pp6_tiled[TOTAL_TILES, 11, 9, 16]` (`625 MiB`, `64 B`-aligned tile rows), and pack the 2D triple table as `[11, 9, N]` SoA exact FP64 `double2`.
2. **`prepare_step` (Pass 0 + Pass 1a + Pass 1b, `384` threads/block):**
   - **Pass 0:** Clear `meganuts::ActiveTileBitmap<103428>` (`12.9 KB` SMEM), mark active `4×4` `(vp, vt)` tiles, and compute the active `(a_min..a_max, s_min..s_max)` bounding box.
   - **Pass 1a:** Sweep only marked tiles with **2-tile software-pipelined** coalesced `128 B` warp reads, pure-register `__shfl_sync` transposes, and IEEE FP64 Tensor-Core `mma.sync.aligned.m8n8k4.row.col.f64` (`0 B` SMEM staging), writing `float4(q0, q_ba, q_be, 0)` to L1/L2-hot scratch.
   - **Pass 1b:** Pre-contract only active `(a, s)` rows of `5D Z_pure` (`~2,200` vs. `10,404` cells) via 4-lane `32 B` coalesced reads into `float4` (`< 1e-13` `ΔLL`).
3. **`eval_datum` (Pass 2):** 1 thread per Morton-sorted pair runs a branchless `meganuts::bspline_pick4` 4D stencil (`MLP = 16`, `0 B` array spills) + coalesced `[11, 9, N]` SoA `double2` triple accumulation (`1.06` executed IPC, `62.1%` L1 / `71.4%` L2 hit rates).

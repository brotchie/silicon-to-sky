# Silicon Optimization Playbook for `meganuts`

A concrete, silicon-verified field guide distilled from optimizing an `N = 6,061`, `D = 8`, `655 MB` 6D B-spline NUTS likelihood from **`40.4 ESS/s` → `3,766–3,818 ESS/s` (`93.3–94.6×`)** on an NVIDIA A100-80GB with **5/5 posterior equivalence gates passing**.

---

## 1. The Multiplicative Speedup Hierarchy

Order your engineering work by **ROI × certainty**, testing each lever in isolation:

1. **MAP + Hessian Cholesky Whitening (`~3.2×`, `$0`, 5 minutes):**
   - Eliminate slow dense-mass adaptation (`700` warmup steps → `40` identity-mass steps).
   - Always optimize MAP in unconstrained space (`u`) with `meganuts.compute_map_whitening`, and check `condition_number` (`< 1e4` healthy).
2. **Persistent Block-per-Chain CUDA Megakernel (`~3.6×` over whitened NumPyro):**
   - Run 1 chain per thread block (`108` or `216` blocks on A100's `108` SMs).
   - Keep `FlatNutsMachine<DIM>` in `__shared__` memory (`~3–6 KB`), executed only by `tid == 0` between block-parallel `eval_datum` passes → zero host launches, zero cross-chain `while_loop` barriers.
3. **Morton / Z-Order Sorting of Input Data (`~1.33×` free win, `< 1 ms` CPU):**
   - Whenever `eval_datum(i)` indexes a spatial or multi-D lookup table, sort the `N` rows once on CPU with `meganuts.cell_morton_perm` or `meganuts.morton_sort_nd`.
   - Effect on Gaia DR4 (`N = 6,061`): unique 4D B-spline centers per 32-thread warp dropped **`31.6 → 12.9` (`2.5×`)**, turning random HBM reads into hot L1/L2 cache hits with **zero math change**.
4. **Runtime Active-Tile Pre-Contraction (`~5.82×` — the monster lever!):**
   - **When it applies:** Your likelihood reads a large lookup table `T[per_datum_axes..., global_axes...]` where `global_axes` depend ONLY on parameters `u` (identical for all `N` data points at a leapfrog step).
   - **Step A (Measure sparsity locally for `$0`):** Compute what fraction of `4×4` tiles in `per_datum_axes` your real dataset actually touches. On Gaia DR4, all `6,061` binaries touched only **`5,624 / 103,428 = 5.44%`** of the `655 MB` table (`89,984` cells).
   - **Step B (3-Pass dance inside `prepare_step` + `eval_datum`):**
     - **Pass 0:** Sweep all `N` items in parallel and mark touched tiles in `meganuts::ActiveTileBitmap<NUM_TILES>` (`12.9 KB` SMEM). Use test-and-set (`if (!(words[w] & bit)) atomicOr(...)`) to skip `>95%` of SMEM atomics.
     - **Pass 1:** Sweep ONLY marked tiles with coalesced half-warps (`bitmap.for_each_active_tile`), contract the global axes once using 16-byte aligned `float4` loads (`P_BA` padded `9 → 12`), and write `(val, d/dg1, d/dg2, 0)` into a compact `float4` scratchpad (`655 MB → 1.44 MB`!). For small normalization tables (`<= 500 KB`, like `5D Z_pure` `10,404` cells = `332 KB`), pre-contract ALL cells in exact FP64 `double4`!
     - **Pass 2:** Run a sleek 1-thread-per-datum loop over the Morton-sorted catalog reading **one single coherent `float4`** per cell.
   - **Dual payoff:** Cuts table contractions **`17.2×`**, shrinks the working set into **L1/L2**, AND deletes the innermost nested loops from Pass 2 so register spills collapse **`132×`** (`2,124 B → 16 B`)!
5. **Occupancy & Warmup Tuning (`+19%` raw step throughput):**
   - Compile with both default (`255` regs → `1 blk/SM`, `~0` spills) and `-maxrregcount=128` (`2 blk/SM` = `16` warps/SM at `256` threads/block).
   - On memory-bound kernels where concurrent blocks × active scratch exceeds L2 (`108 × 1.44 MB = 155 MB > 40 MB` A100 L2), **`2 blk/SM` (`128r`) beats `1 blk/SM` (`255r`) by `+19%`** because 16 warps/SM hide HBM/L2 miss latency cleanly.
   - Keep `n_samples >= 100` per chain! Doubling chains while halving samples (`432ch × 50` vs `108ch × 200`) inflates warmup share from `16.7%` to `44.4%` (`1.5×` wasted compute).
6. **Persistent SM Work-Stealing (`atomicAdd`):**
   - When `n_chains > n_blocks` (e.g., `216` chains on `108` SMs), pass `d_next_chain` so fast blocks immediately steal remaining chains. Cut straggler ratio `max(cycles)/mean(cycles)` from `1.138×` → `1.061×`.

---

## 2. Proven Anti-Patterns (Measured on A100 Silicon)

| Anti-Pattern | Measured Impact | Root Cause & Fix |
|---|---|---|
| **Sub-Warp 16 cooperative pair eval** | **`0.52×` regression** (`34.6s → 66.8s`) | All 16 lanes redundantly ran `log10`, `sqrt`, LUT evals, and B-spline weights (`16×` transcendental waste) + `15/16` idle during chain rule. Use **1 thread per datum** in Pass 2 + **Morton sorting** instead. |
| **`__ldg(scratch + idx)` on same-kernel writes** | Silent stale reads / Gate 1 failure | `__ldg()` reads through the non-coherent texture cache. Use plain global loads `scratch[idx]` after `__syncthreads()`. |
| **`__shfl_xor_sync(0xffffffffU, ...)` in half-warp loops** | Deadlock on Volta/Ampere/Ada when `N % num_halfwarps` is odd | Sibling half-warps exit on different iterations. Always pass `meganuts::half_warp_mask(tid)`. |
| **Unpadded odd inner axis (`P_BA = 9`)** | `4×` extra load instructions | Pad `9 → 12` floats (`3 × float4`) to unlock 128-bit `LDG.E.128` loads (`meganuts::load_4_aligned_ro`). |
| **Too many short chains (`432ch × 50`)** | `1.5×` slower wall time | `432 × 40 = 17,280` wasted warmup steps vs `108 × 40 = 4,320`. Match chains to `1–2×` SM count and take `100–250` samples/chain. |

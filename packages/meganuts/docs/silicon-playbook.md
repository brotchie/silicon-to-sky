# Silicon Optimization Playbook for `meganuts`

A concrete, silicon-verified field guide distilled from optimizing a `655 MB` 6D B-spline NUTS likelihood from **`25.65 ESS/s` (un-whitened dense-mass NumPyro `B0`) / `99.18 ESS/s` (whitened NumPyro `B1`) → `9,980–11,400 ESS/s` (`388×–444×` vs. `B0`, `100×–115×` vs. `B1`, `1.93–2.17s` for `21,600` draws)** on an NVIDIA A100-80GB with **5/5 posterior equivalence gates passing** at over-dispersed `init_scale = 1.5–2.0` and zero mathematical approximations.

---

## 1. The Multiplicative Speedup Hierarchy

Order your engineering work by **ROI × certainty**, testing each lever in isolation:

1. **MAP + Hessian Cholesky Whitening (`~3.9×`, `$0`, 5 minutes):**
   - Eliminate slow dense-mass adaptation (`500–700` warmup steps → `25–40` identity-mass steps).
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
5. **Pure-Register IEEE FP64 Tensor Cores (`mma.sync.aligned.m8n8k4.row.col.f64`) + Load Hoisting (`~1.44×` additional gain over V3-Scalar):**
   - `clock64()` per-pass telemetry revealed Pass 1a (`~5,700` active tiles × `16` cells) accounted for **`46.2%`** of step wall time (`Pass 2` = `47.2%`, `Pass 0` = `4.0%`, `Pass 1b` = `2.1%`).
   - Instead of `nvcuda::wmma` (which stages fragments through `__shared__` memory and regressed performance), use inline PTX `mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64` (`sm_80` / `sm_90`) directly in registers (`0 B` extra SMEM, `0` `__syncwarp()` barriers, bit-identical rounding to scalar FP64).
   - **Crucial MLP rule:** Because `asm volatile("mma.sync...")` is a compiler instruction-scheduling barrier, **hoist all 8 `__ldg` float loads (`half = 0` and `half = 1`, `ks = 0..3`) BEFORE the first `mma.sync`** so all 8 global sector requests overlap in flight (`MLP = 8×`).
   - Pair with uncapped registers (`maxrregcount=None`, `108ch × 200` on `108` A100 SMs): eliminating `936 B/thread` of register spills stops `479 KB/SM` of local-memory stack traffic from thrashing the `128 KB/SM` L1 cache and halves duplicate 40-step warmups (`4.514s → 3.125s`, `6,912 ESS/s`).
6. **Nsight Compute (`ncu --set full`) PMU-Guided Zero-Spill & Memory-Sector Diet (`V5`, `3.15s → 3.08s`, `-13.7%` Global Sectors, `-25.6%` Excessive Sectors, `+9.8%` Active IPC):**
   - **Never index local arrays by non-unrolled loop variables (`wa[oa]`):** Even with `255` registers available, indexing `double w[4]` by a runtime loop variable `o` forces `nvcc` SROA to abort and spill `w[4]` to local stack memory (`STL`/`LDL` → `98.9%` L1 miss rate & `32×` L2 sector amplification at `1.0 / 32 B` per sector!). Use `meganuts::bspline_pick4(o, w)` (`SEL` predication on constant indices `0..3`) + non-overlapping lexical scopes `{ ... }` → **`0 B` spill stores, `0 B` spill loads** (`246` regs).
   - **`__forceinline__` hot worker loops, `__noinline__` thread-0 FSM:** Marking a block-wide `block_eval_model` `__noinline__` forces all `256` threads to execute a CUDA ABI `CAL` instruction and spill callee-saved registers every leapfrog step. Keep `block_eval_model` `__forceinline__` and isolate `if (tid == 0) thread0_fsm_advance` as `__noinline__` (`0` `STL`/`LDL` on worker threads `1..255`).
   - **Sector-aligned vector packing + SMEM carveout awareness:** Store smooth `[0, 1]` normalization scratch (`Z_pure`) in `16 B` `float4` (contracted & accumulated in IEEE FP64, `< 1e-13` `ΔLL` vs `double4`), interleave paired 2D tables `(pt_sym, zt_sym)` into `16 B` `double2` (`1` `LDG.E.128` instead of `2` strided `8 B` loads), and use 4-lane `32 B` coalesced reads (`grp4_mask = 0xfU << (tid & 28)`) on 5D contractions. When targeting `>= 2 blocks/SM` with `> 16 KB` static SMEM on A100, call `meganuts::configure_megakernel_smem_carveout<Model>(35)` (`64 KB` SMEM) to lift the hidden `32.77 KB` `CachePreferNone` cap (`4.51s → 3.59s` at `216 × 100`, `829 GB/s` DRAM).
7. **Tile-Major `pp6_tiled` + 2-Tile Pipelined `DMMA` + SoA Triple + `384t` Occupancy (`V5.5`, `3.09s → 2.16s` pure silicon, `1.93–1.98s` at Stan `ta=0.80/0.75, init_scale=1.5`):**
   - **Tile-Major `pp6_tiled[TOTAL_TILES, P_BE, P_BA, 16]` (`1.10×`, `3.09s → 2.81s`, `0.000e+00` `ΔLL`):** Storing the 16 cells of each `4×4` tile contiguously (`64 B` = 2 aligned sectors, eliminating `9→12` padding) shrinks the table `25%` (`874 → 625 MiB`) and turns Pass-1a loads into `100%`-coalesced `128 B` warp reads (`32` vs. `96` sectors/tile), transposed into `mma.sync` registers via pure-register `__shfl_sync` (`0 B` SMEM).
   - **2-Tile Software Pipelining (`1.11×`, `2.81s → 2.52s`, `0.000e+00` `ΔLL`):** Issue tile `k+1`'s 8 coalesced `128 B` loads *before* running tile `k`'s `SHFL` + `8 × mma.sync` + `2 × STG.128` (`MLP: 8 → 16`), slashing L1TEX scoreboard stalls (`6.0 → 4.8` cycles/inst).
   - **Transposed `[11, 9, N]` SoA 2D Triple + Active-Row `Z_pure` (`1.08×`, `2.52s → 2.32s`, `0.000e+00` `ΔLL`):** Putting `N` innermost coalesces the 2D triple across warp lanes sharing `ia_t` (`95%` of warp), and contracting only active `(a, s)` rows of `Z_pure` (`~2,200` vs `10,404` cells) drops 1 block barrier per leapfrog step. Together, excessive global sectors drop **`3.6×`** (`970M → 270M`, `39% → 15%`), global load efficiency jumps `15.6 → 21.7 / 32 B`, and L1 hit rate climbs `46.7% → 62.1%`.
   - **`384` Threads/Block (`3.0` Warps/Scheduler at `168` Regs, `1.07×`, `2.32s → 2.16s`):** Adding `__launch_bounds__(384, 1)` lifts active occupancy `+50%` (`2.0 → 3.0` warps/scheduler) at `108` chains without doubling chain warmups, pushing active IPC from **`0.67 → 1.06` inst/cycle (`+58%`)** even with mild spills (and beating `#pragma unroll 1/2` because full `MLP = 16` in Pass 2 outweighs `~260 B` spills).
   - **Over-Dispersed Initialization (`init_scale = 1.5–2.0`) + Stan `target_accept = 0.80` + Whitened `DualAvg` (`mu = log(2 * eps0)`, `warm = 20–25`):** Reaches **`1.93–1.98s` (`10,885–11,196 ESS/s`, `424×–437×` vs. live un-whitened NumPyro `B0`, `110×–113×` vs. live whitened NumPyro `B1`)** and **`2.85s` for `32,400` draws (`11,351–11,399 ESS/s`, `443×–444×` `B0`)** with **`5/5` Gates PASS** (`R̂ = 1.0000`, `0` divergences, `max|ΔR| = 0.013–0.017`, `AUC = 0.50–0.51`).
8. **Persistent SM Work-Stealing (`atomicAdd`) & Host SoA Precomputation:**
   - Precompute parameter-independent transcendentals (such as `log10(0.65 * a_N)` and `log10(s_AU) - 3`) once on the host in **pure Structure-of-Arrays (SoA)** (`100%` 8-byte warp coalescing, `0` runtime `log10` calls).
   - When `n_chains` must exceed `n_blocks`, pass `d_next_chain` so fast blocks immediately steal remaining chains; when `n_chains == n_blocks == 108` (`1 block/SM`), avoid oversubscribing chains (`216ch × 100` pays `2×` the 40-step warmup budget of `108ch × 200`).

---

## 2. Proven Anti-Patterns (Measured on A100 Silicon)

| Anti-Pattern | Measured Impact | Root Cause & Fix |
|---|---|---|
| **Sub-Warp 16 cooperative pair eval** | **`0.52×` regression** (`34.6s → 66.8s`) | All 16 lanes redundantly ran `log10`, `sqrt`, LUT evals, and B-spline weights (`16×` transcendental waste) + `15/16` idle during chain rule. Use **1 thread per datum** in Pass 2 + **Morton sorting** instead. |
| **`__ldg(scratch + idx)` on same-kernel writes** | Silent stale reads / Gate 1 failure | `__ldg()` reads through the non-coherent texture cache. Use plain global loads `scratch[idx]` after `__syncthreads()`. |
| **`__shfl_xor_sync(0xffffffffU, ...)` in half-warp loops** | Deadlock on Volta/Ampere/Ada when `N % num_halfwarps` is odd | Sibling half-warps exit on different iterations. Always pass `meganuts::half_warp_mask(tid)`. |
| **Unpadded odd inner axis (`P_BA = 9`)** | `4×` extra load instructions | Pad `9 → 12` floats (`3 × float4`) to unlock 128-bit `LDG.E.128` loads (`meganuts::load_4_aligned_ro`). |
| **Too many short chains (`432ch × 50`)** | `1.5×` slower wall time | `432 × 40 = 17,280` wasted warmup steps vs `108 × 40 = 4,320`. Match chains to `1×` SM count (`108ch × 200`) when register spills drop to `~0`. |
| **`nvcuda::wmma` SMEM staging or un-hoisted `asm volatile` loads** | `0.74×` regression (`4.51s → 6.12s`) | `wmma` forces SMEM round-trips + `__syncwarp()`; placing `__ldg` inside an `asm volatile("mma.sync...")` loop serializes DRAM latency (`MLP = 1`). Use pure-register PTX `mma.sync` and hoist all 8 loads ahead of the inline PTX block. |
| **Cross-SM multi-block cooperative chain crews (`K = 4..24`)** | `0.50–0.74×` regression (`4.51s → 6.12–8.93s`) | Even with GPU-scope `acquire/release` L1 coherence and `2.2 MB` L2-pinned scratch, `~15,000–34,000` sequential cross-SM barriers + `max-of-K` Morton-chunk cache-miss stragglers cost more than zero-barrier `1 block = 1 chain`. |
| **Static `30 MB` `cudaLimitPersistingL2CacheSize` carveout on `108–216` blocks** | `0.76×` regression (`3.75s → 4.93s`) | Carving `30 MB` out of A100's `40 MB` L2 for a static table prefix starves the remaining dynamic L2 pool across `108–216` concurrent chains. Leave dynamic L2 uncarved. |
| **Forcing FP32 Pass-2 FMAs or `#pragma unroll 1` on `GA100` (A100)** | `0.89×` (FP32) / `0.72×` (`unroll 1`) | On `GA100`, unrolled IEEE `FP64` `DFMA` dual-issues on the dedicated FP64 pipe in the shadow of FP32/INT32 address arithmetic (`3.75s` FP64 vs `4.21s` FP32) with `100×` tighter `ΔLL`; `#pragma unroll 1` on inner stencil axes slashes load `MLP`. |
| **Array-of-Structures (`double4` AoS) for per-datum inputs** | `0.94×` regression (`4.51s → 4.80s`) | Striding `32 B` per thread splits 32-lane warp loads across `1,024 B` of cache sectors and fetches unused fields in Pass 0. Keep per-datum arrays in pure Structure-of-Arrays (SoA). |
| **Sub-Warp 4 (`64 B` sector) stencil vs. 1-thread `MLP = 16`** | `0.93×` regression (`3.08s → 3.30s`) | Assigning 4 lanes to `ot = 0..3` coalesces `64 B` row loads and cuts `DFMA`s `28%`, but drops per-thread load `MLP` `16 → 4`, duplicates per-star headers `4×`, and adds `36` `__shfl_xor_sync` barriers per star. Keep 1 thread/datum with `#pragma unroll` `MLP = 16`. |
| **Runtime-indexed local arrays (`wa[oa]`) & `__noinline__` worker calls** | `96 B` spills → `32×` L2 sector amplification | Indexing `double w[4]` by non-unrolled `oa` aborts SROA and spills to local memory (`1.0 / 32 B` sector utilization). Use `meganuts::bspline_pick4(oa, wa)` (`0 B` spills) and keep `block_eval_model` `__forceinline__`. |
| **`float4` (`LDS.128`) gathers in Shared Memory** | `0.85×` regression (`3.27s → 3.83s`, `4.9-way` bank conflict) | Shared Memory has only `32 × 4 B = 128 B/cycle` total bank bandwidth per warp. Gathered `LDS.128` (`16 B` = 4 banks/lane) requests `128` banks/warp (`>= 4` wavefronts guaranteed!). Use planar `float` (`LDS.32`, `2.0-way`) or `float2 + float` (`LDS.64 + LDS.32`, `2.1-way`, `0 B` wasted `.w`). |
| **Atomic counting-sort scatter (`atomicAdd(&cursor[b], 1)`)** | Scrambles 4D Morton order → `7.9%` L1 hit rate | Concurrent `atomicAdd` across 8 warps randomizes datum order inside buckets, turning per-datum SoA reads into 32-way random gathers. Partition `[0..N)` into 8 contiguous warp slices and rank intra-warp via `__match_any_sync` (`0` atomics, `100%` Morton-monotonic order). |

---

## 3. Dataflow-Inverted Bucket-in-SMEM (`Table-to-Datum` vs. `Datum-to-Tile`) Crossover Law

When global active-tile scratch across `108` blocks exceeds L2 (`108 × 1.6 MB = 173 MB > 40 MB` L2), you can invert dataflow so each SM sorts its `N` items into 4D macro-buckets (`5 × 5 × 20 × 20` = `120.0 KB` dynamic SMEM), contracts each bucket's `4×4` subtiles via `mma.sync` directly into SMEM (`0 B` global `scratch_q4`!), and evaluates the `256`-knot stencil from `19 TB/s` Shared Memory (`V6.2`).

### Measured A100-80GB Head-to-Head (`N = 4,518`, `108 × 200`, `5/5` Gates Passing, `max|ΔLL| = 4.5e-13`)

| Metric (`ncu --set full` + `clock64()`) | V5 (`Table-to-Datum`, `256t`) | **V5.5 Promoted (`384t` Tile-Major)** | V6.2 (`Datum-to-Tile`, `132 KB` SMEM) |
|---|---:|---:|---:|
| **Global Scratch VRAM (`108` blocks)** | `2,860 MB` (`26.5 MB/block`) | `2,860 MB` (`26.5 MB/block`) | **`18.5 MB` (`175.6 KB/block`, `154×` smaller!)** |
| **HBM2e DRAM Bandwidth (`% SOL`)** | `524.0 GB/s` (`25.7%`) | `460–510 GB/s` (`~23%`) | **`148.5–173.4 GB/s` (`7.7–9.0%`, `3.0–3.5×` lower!)** |
| **L1 / L2 Cache Hit Rate** | `46.7%` / `66.5%` | **`62.1%` / `71.4%`** | `~55%` / **`81.0–81.6%`** |
| **Executed Active IPC** | `0.67` IPC | **`1.06` IPC (`+58%`)** | `0.83` IPC (`+23.9%`) |
| **Wall Time (`21.6k` / `32.4k` draws)** | `3.09s` / `4.30s` | **`2.01s` / `2.85s` (`10.7k–11.4k ESS/s`)** | `3.27s` / `4.68s` |

### The Exact Crossover Rule
Let $W_{\text{active}}$ be the single-step deduplicated active stencil footprint (`3,621` `4×4` tiles = **`695 KB`** on Gaia DR4) and $S_{\text{SM}}$ be per-block Shared Memory (`132 KB` with `60 KB` L1 carveout on A100):
- **Use V5 (`Table-to-Datum` global active-tile scratch)** on HBM GPUs whenever $W_{\text{active}} > 1.5 \, S_{\text{SM}}$ and VRAM permits: partitioning `695 KB` across `120 KB` SMEM slabs evaluates `97.4%` of stars' 256-knot stencils in just **`0.80s` (`24.4%`)**, bit-exact, **but** `+3`-knot cubic B-spline boundary halos force `+21%` extra `DMMA` tile contractions (`4,378` vs. `3,621` tiles/step = `+0.18s`) plus `+0.20s` (`6.0%`) per-step counting sort, roughly canceling the DRAM savings on `2 TB/s` HBM2e.
- **Use V6.2 (`Datum-to-Tile` Bucket-in-SMEM)** whenever:
  1. **VRAM or chain count is constrained** (`1,000+` concurrent blocks or `< 4 GB` scratch budget → **`154×` smaller VRAM footprint**),
  2. **DRAM bandwidth is constrained** (`< 600 GB/s` PCIe/consumer GPUs where V5 saturates DRAM while V6.2 needs only `148–173 GB/s`), or
  3. **$W_{\text{active}} \le S_{\text{cluster}}$ on Hopper (`sm_90` H100 Distributed SMEM):** A 4-SM Thread Block Cluster (`__cluster_dims__(4)`) exposes **`4 × 228 KB = 912 KB > 695 KB`** of hardware Distributed Shared Memory (`DSMEM`), holding **100% of all `3,621` unique active tiles on-chip with zero halo re-contraction and zero outlier passes**.
- **Always unlock the `132 KB SMEM / 60 KB L1` tier (`cudaFuncAttributePreferredSharedMemoryCarveout = 68`, `dyn_bytes <= 134,144 B`)** via disjoint-lifetime `union`s (`Stage0SortScratch` unioned inside the `120 KB` stencil slab): expanding L1 from `24 KB → 60 KB` keeps auxiliary tables (`37 KB` active `Z_pure`) L1-resident (`+100–121 ms` measured speedup on A100).

---
name: meganuts
description: Port any differentiable Bayesian likelihood (JAX/NumPyro/PyMC/Stan) into a 10–440x faster single-launch persistent CUDA & C++17 NUTS megakernel using `meganuts`, verified with fail-closed 5-gate posterior equivalence.
---

# Skill: Porting & Optimizing a Likelihood with `meganuts`

Activate this skill whenever you need to accelerate a NUTS/HMC Bayesian inference workload beyond what JAX/XLA, PyMC, or NumPyro can achieve on GPU or CPU, without introducing approximations.

## When to Use This Approach (Decision Gate)
Use `meganuts` when **all three** hold:
1. Low-to-moderate parameter dimension (`D <= 64`, sweet spot `D = 2–32`) so `FlatNutsMachine<DIM>` fits comfortably in `__shared__` memory (`< 24 KB`).
2. Likelihood is a sum over `N` data points (`N = 100` to `10M+`) or structured lookup tables (B-splines, gridded physics emulators, hierarchical mixtures, GLMs) where XLA hits memory-bandwidth or `while_loop` sync ceilings.
3. You need **exact** posterior equivalence (`5/5` gates), not variational or Laplace approximations.

Skip this approach if `D > 128` (where `L_chol` and NUTS tree frames exceed SMEM) or if your likelihood is a giant matrix-multiply neural net (where Tensor Cores / XLA already saturate silicon).

---

## Mandatory 5-Step Execution Playbook

### Step 1 — Freeze the Reference Oracle & Compute Whitening (`$0`, Local)
1. Start from the working reference implementation (`JAX`, `PyTorch`, or `SciPy`).
2. Compute unconstrained MAP + Hessian Cholesky whitening once:
   ```python
   import meganuts

   w = meganuts.compute_map_whitening(logp_and_grad_u, u0)
   u_map, L_chol = w["u_map"], w["L_chol"]
   ```
   *Why:* Transforming `u = u_map + L_chol @ z` turns correlated posteriors into near-unit Gaussians in `z`-space, cutting NUTS warmup from `500–700+` dense-mass steps down to **`25–40` identity-mass steps** (`~3.9×` speedup before writing a line of CUDA!).
3. Generate `20` random draws `z_pts ~ Normal(0, 1.5)` clipped to `[-4, 4]` and cache exact reference `(ref_lp, ref_gz)` in FP64.
4. For production certification, freeze ONE gold-standard reference posterior (`ref_32k.npz`, `>= 20,000` independent draws, `max_rhat < 1.001`, `0` divergences).

### Step 2 — Implement `Model` in a Dual `.cuh` Header
Scaffold with `meganuts init <dir> --dim <D>` and implement `MyModel` against `#include <meganuts/meganuts.cuh>`:
- Keep `prepare_step`, `eval_datum`, `log_prior`, and `write_sample` marked `MEGANUTS_HD`.
- Use `meganuts::biject_box` / `meganuts::biject_exp` for constrained parameters, remembering to fold `log|det J|` into `log_prior` and `dth_du` / `dlj_du` into the chain rule.
- Use `MEGANUTS_LDG(ptr)` **only** for read-only input/table pointers—**never** for scratch buffers written inside `prepare_step`!

### Step 3 — Verify Gate 1 Bitwise Parity on Local CPU (`$0`)
Before touching any GPU:
1. Compile `cpu_entry.cpp` with `meganuts.compile_cpu(...)`.
2. Check analytic gradients against central finite differences (`meganuts.check_grad_vs_fd`) **and** against your frozen reference (`meganuts.check_gate1_pointwise`):
   - **Required pass threshold:** `max|ΔLL| < 1e-5` (`< 1e-10` for FP64 tables) AND `max_rel_grad_err < 1e-5`.
3. Run a 2-second multi-threaded C++17 CPU NUTS smoke test (`run_nuts_cpu`) to confirm `0` divergences and sensible posterior recovery.

### Step 4 — 15-Second GPU Probe (`ptxas` + Gate 1) & Controlled Ablation
1. Run a tiny `< 20s` GPU probe (`meganuts.compile_cuda(..., maxrregcount=None)` and `maxrregcount=128`) that:
   - Prints `res.kernels` (`registers`, `spill_stores_bytes`, `spill_loads_bytes`, `smem_bytes`, `max_blocks_per_sm()`).
   - Verifies Gate 1 parity on the GPU against `ref_lp, ref_gz`.
2. **Apply silicon optimizations ONE AT A TIME and measure every rung:**
   - **Morton / Z-Order Sorting (`meganuts.morton_sort_nd` / `cell_morton_perm`):** Sort your `N` data points once on CPU (`< 1 ms`) by their lookup/spatial coordinates. Always test first—zero math change, typically `1.2–2×` L1/L2 coalescing win.
   - **Runtime Active-Tile Pre-Contraction (`meganuts::ActiveTileBitmap<N_TILES>`):** If your likelihood indexes a large multi-D table with **global** (parameter-only) axes and **per-datum** axes:
     - First measure active-tile sparsity locally on real data (`%` of tiles touched).
     - If sparsity `< 25%`, use `prepare_step` to mark active tiles in SMEM, pre-contract the global axes ONCE into a compact `float4` (`double4` for small `Z` tables) scratchpad, and read coherent `scratch[idx]` in `eval_datum` (`3–6×` speedup + massive spill collapse!).
   - **Pure-Register IEEE FP64 Tensor Cores (`mma.sync.aligned.m8n8k4.row.col.f64`) + Tile-Major 2-Tile Pipelining (`sm_80` / `sm_90`):** Use `meganuts profile --ncu --sass` (Nsight Compute PMU + SASS audit) to locate sector amplification and L1TEX scoreboard stalls. Store `4×4` tile cells contiguously (`pp6_tiled[..., 16]`) for `100%`-coalesced `128 B` warp reads, transpose via pure-register `__shfl_sync`, and software-pipeline tile `k+1`'s loads ahead of tile `k`'s `mma.sync` (`MLP = 16`). Guard with `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)` so `sm_89` (L4) and CPU fall back cleanly to scalar FP64.
   - **Zero-Spill Stencils & `384`-Thread Occupancy:** Never index small local arrays by runtime loop variables (`wa[oa]`) — use `meganuts::bspline_pick4(oa, wa)`. Keep `block_eval_model` `__forceinline__` and thread-0 FSM `__noinline__`. Test `384` threads/block (`__launch_bounds__(384, 1)` → `3.0` warps/sched @ `168` regs, `+50%` occupancy without doubling chain warmups): on Gaia DR4 this lifted active IPC from `0.67 → 1.06` (`3.09s → 2.01s`, `10,735–11,359 ESS/s`, `418×–443×` vs. un-whitened NumPyro `B0`).
   - **Over-Dispersed Initialization & Whitened Dual Averaging:** Always test and certify at over-dispersed `init_scale = 1.5` (Stan `target_accept = 0.80`, `n_warmup = 25`, `da_mu_mult = 2.0`) so warmup robustness isn't over-fit to tight MAP starts.
   - **Persistent SM Work-Stealing (`d_next_chain != nullptr`):** Enable when `n_chains > n_blocks` (e.g., `216` chains on `108` A100 SMs) and monitor `max(block_cycles) / mean(block_cycles)` (target `< 1.08×`).

### Step 5 — Fail-Closed 5-Gate Certification
Run `meganuts.evaluate_5gate_equivalence(ref_flat, cand_chains_3d=chains, n_divergences=n_div, gate1_result=g1)` (or `meganuts verify`):
- **Gate 1:** `max|ΔLL| < 1e-5`, `max_rel_grad < 1e-5`
- **Gate 2:** All `D` dims `|Δμ|/σ < 0.03`, `|σ/σ_ref - 1| < 0.03`, `|Δq_{16,50,84}|/σ < 0.04`
- **Gate 3:** Full `D×D` correlation matrix `max|ΔR_ij| < 0.025` *(note: requires `>= 20,000` independent draws so finite-sample MC noise on `R_ij` stays `< 0.02`)*
- **Gate 4:** Max 1D Wasserstein-1 `< 0.04σ` AND 5-fold quadratic C2ST AUC `< 0.52`
- **Gate 5:** `max_rhat <= 1.01`, `min_ess_bulk >= 4,000`, `min_ess_tail >= 2,000`, `n_divergences == 0`

---

## Critical CUDA Pitfalls (Do Not Repeat!)
1. **NEVER `__ldg()` a scratch buffer written earlier in the same kernel launch:** `__ldg()` routes through the read-only texture cache, which is NOT coherent with global writes inside the same kernel. Always use plain global loads `scratch[idx]` after `__syncthreads()`!
2. **Half-warp shuffle deadlock hazard:** Never pass `0xffffffffU` to `__shfl_xor_sync` inside a loop where sibling half-warps can exit on different iterations (`n_data % (BLOCK_THREADS / 16) != 0`). Always use `meganuts::half_warp_mask(tid)`.
3. **Sub-warp cooperation can REGRESS performance:** Assigning 16 lanes per datum duplicates per-datum transcendentals (`log`, `sqrt`, `exp`, B-spline weights) `16×` and leaves `15/16` lanes idle during scalar chain rules. Prefer **1 thread per datum** + **Morton sorting** + **active-tile pre-contraction** unless each datum has zero transcendental setup.
4. **Never share a single Python process between `JAX[cuda12]` and custom `nvcc` `.so` if CUDA runtime versions differ:** Compute `u_map`, `L_chol`, and Gate 1 references cleanly in a separate process/stage and run the CUDA megakernel in a clean CUDA-only runtime.

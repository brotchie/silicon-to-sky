# `meganuts` Architecture & Execution Walkthrough

This document explains how `meganuts` turns a ~35-line C++/CUDA `Model` struct into a single-launch persistent GPU NUTS megakernel and a bit-exact multi-threaded CPU mirror.

---

## 1. Module Map

```text
include/meganuts/
├── meganuts.cuh       # Umbrella header (include this in .cuh, .cpp, or .cu)
├── model_base.cuh     # ModelDefaults<Dim, BlockThreads, MaxTreeDepth> base struct
├── macros.cuh         # MEGANUTS_HD, MEGANUTS_LDG, bijectors, cubic B-spline, aligned float4
├── rng.cuh            # Counter-based Philox4x32-10 PRNG (identical on CPU & GPU)
├── whitening.cuh      # z <-> u = u_map + L_chol @ z transforms
├── reductions.cuh     # Warp & half-warp-safe FP64 reductions
├── tiles.cuh          # ActiveTileBitmap<N_TILES> on-chip SMEM sparsity helper
├── nuts_fsm.cuh       # Zero-recursion FlatNutsMachine<DIM, MAX_TREE_DEPTH>
├── megakernel.cuh     # Persistent CUDA block-per-chain NUTS & batch eval kernels
├── cuda_runner.cuh    # RAII DeviceBuffer<T> + host wrappers (eval_batch_cuda, run_nuts_cuda)
└── cpu_runner.hpp     # std::thread C++17 CPU mirror (eval_batch_cpu, run_nuts_cpu)
```

---

## 2. Three Coordinate Spaces (`z` ↔ `u` ↔ `θ`)

```mermaid
flowchart LR
    Z["Whitened Space z ∈ R^D<br/>(NUTS state, p ~ N(0, I))"] -- "u = u_map + L_chol · z" --> U["Unconstrained Space u ∈ R^D<br/>(Model::eval_datum & log_prior)"]
    U -- "optional bijector" --> TH["Physical Space θ<br/>(Model::write_sample)"]
    U -- "g_z = L_chol^T · g_u" --> Z
```

1. **Whitened space (`z`):** `FlatNutsMachine` integrates Hamiltonian trajectories strictly in `z`-space with an **identity mass matrix** (`p ~ Normal(0, I)`). Because `L_chol` is constant across the run, `log |det L_chol|` cancels out of every Hamiltonian difference `ΔH` and has zero gradient.
2. **Unconstrained space (`u`):** Before calling user code, `meganuts` computes `u = u_map + L_chol @ z`. Your `Model::eval_datum` and `Model::log_prior` accumulate `(ll, g_u)` in `u`-space, and `meganuts` pulls the gradient back via `g_z = L_chol^T @ g_u`.
3. **Physical space (`θ`):** If your model has bounded or positive parameters, map `u -> θ` inside `Model` using `meganuts::biject_box` or `meganuts::biject_exp` (adding `log |det J|` inside `log_prior`), and optionally override `write_sample(u, dst)` so saved posterior draws are already in physical units.

---

## 3. Inside One Persistent CUDA Thread Block

Standard GPU MCMC frameworks launch thousands of tiny kernels from Python/XLA and synchronize all chains at `while_loop` boundaries. In `meganuts`, **one CUDA thread block (`BLOCK_THREADS`, e.g. `256` threads = `8` warps) runs an entire MCMC chain from warmup draw `0` to final sample `N` inside a single kernel launch**:

```mermaid
flowchart TD
    A["Thread 0: Claim chain_id<br/>(blockIdx.x or atomicAdd work-stealing)<br/>fsm.init(seed, chain_id) -> z_eval"] --> B["Thread 0: Whiten z_eval -> u_cur"]
    B --> C["All BLOCK_THREADS:<br/>model.prepare_step(u_cur, shared, scratch)<br/>(Optional: ActiveTileBitmap + sparse pre-contract)"]
    C --> D["All BLOCK_THREADS:<br/>Strided loop i = tid, tid + B, ...<br/>model.eval_datum(i, u_cur) -> (ll_loc, g_loc)"]
    D --> E["Warp shuffles + SMEM reduction<br/>-> Thread 0 adds model.log_prior<br/>& pulls back g_z = L_chol^T · g_u"]
    E --> F["Thread 0: fsm.on_eval_done(lp, g_z)<br/>Complete Verlet step, dyadic U-turn stack,<br/>multinomial/progressive proposal update"]
    F --> G{"fsm.finished?"}
    G -- No --> B
    G -- Yes --> H{"Work-stealing<br/>enabled?"}
    H -- Yes --> A
    H -- No --> I["Write divergences, leapfrogs & clock64()"]
```

### Why `FlatNutsMachine` Needs Zero Recursion
A recursive `BuildTree(z, p, dir, depth)` function allocates `O(depth)` stack frames per thread in slow GPU local memory. Instead, `FlatNutsMachine` steps linearly through the `2^depth` leaves of each doubling (`leaf_idx = 0 .. 2^depth - 1`) and uses a small `9`-entry **dyadic stack** (`stack_p_start`, `stack_rho_sum` in `__shared__` memory):
- Whenever the binary representation of `leaf_idx` ends in `k` trailing `1`s, that leaf just completed the right half of `k` nested power-of-two subtrees (`2^1, 2^2, ..., 2^k`).
- Thread 0 pops those `k` frames bottom-up, merges their cumulative momentum sums `ρ`, and tests Betancourt's generalized U-turn condition on each merged sub-block—reproducing recursive NUTS **bit-for-bit** in `~3.5 KB` of shared memory.

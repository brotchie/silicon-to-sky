# meganuts

> **A header-only persistent CUDA & C++17 megakernel NUTS engine — built for humans and coding agents chasing `10–185×` exact Bayesian sampling speedups.**

**PyPI:** `meganuts` · **Import:** `import meganuts` · **CLI:** `meganuts`

---

## Why `meganuts`?

Autodiff probabilistic programming libraries (`NumPyro`, `BlackJAX`, `PyMC`) make prototyping effortless, but they leave an order of magnitude—or two—of GPU performance on the table:

- **Cross-chain sync stalls:** Vectorized GPU `while_loop` samplers force every chain in a batch to wait on whichever chain builds the deepest NUTS tree.
- **Launch & memory bottlenecks:** General-purpose compilers like XLA cannot fuse an entire MCMC trajectory into one persistent kernel launch, nor give you direct control over spatial cache locality, on-chip shared memory, or runtime data sparsity.
- **CPU-only alternatives:** Fast compiled samplers (`nutpie`, `Stan`) squeeze great performance out of CPUs, but don't run persistent megakernels on GPUs.

Meanwhile, writing a 50–150 line analytic likelihood and gradient functor in C++/CUDA is now straightforward—especially with coding agents. The hard, error-prone part is everything *around* it: iterative NUTS trees, U-turn checks, step-size adaptation, warp reductions, persistent GPU scheduling, and proving your hand-derived gradients match the exact target posterior.

**`meganuts` handles all of that for you.** You write one tiny, dual CPU/CUDA `Model` struct; `meganuts` turns it into a single-launch persistent CUDA megakernel (and a bit-exact multi-threaded C++17 CPU mirror) backed by fail-closed mathematical verification.

---

## What You Get

- **Header-only CUDA & C++17 NUTS core (`<meganuts/meganuts.cuh>`):**
  - Zero-recursion, `__shared__`-resident iterative NUTS state machine (`FlatNutsMachine<DIM, MAX_TREE_DEPTH>`) for any dimension `DIM >= 1` (odd or even).
  - Bit-exact counter-based `Philox4x32-10` RNG, Betancourt generalized U-turn checks, multinomial subtree sampling, progressive merging, and Hoffman–Gelman dual averaging.
  - Built-in **MAP + Hessian Cholesky whitening** (`u = u_map + L_chol @ z`, `g_z = L_chol^T @ g_u`) so NUTS samples an isotropic target with ~40 warmup steps.
  - Optional **persistent SM work-stealing** (`atomicAdd`), `clock64()` straggler telemetry, spatial **Morton / Z-order sorting**, and reusable **shared-memory tile bitmaps** for runtime sparse table pre-contraction.
- **Bit-exact `$0` CPU mirror (`cpu_runner.hpp`):** Compile and debug the exact same `Model` header on macOS/Linux CPUs with `g++`/`clang++` before touching a GPU.
- **Fail-closed 5-Gate Equivalence Verifier (`meganuts.verify`):** Pointwise log-prob & gradient parity vs. JAX/PyTorch/finite differences (Gate 1), marginals (Gate 2), full `D×D` correlation matrix (Gate 3), Wasserstein-1 + 5-fold quadratic C2ST AUC (Gate 4), and rank-normalized split-`R̂`, bulk/tail ESS, and zero divergences (Gate 5).
- **Compiler, Nsight Compute (`ncu`) & SASS Telemetry (`meganuts.compiler`, `meganuts.profiler`):** On-demand `c++`/`nvcc` compilation (`ptxas` register/spill/SMEM parsing), `cuobjdump` SASS opcode mix, and live `meganuts profile --ncu` hardware PMU Roofline/stall/coalescing analysis (`--clock-control none` cloud-container ready).
- **Agent-Native Playbooks:** Drop-in [`skills/meganuts/SKILL.md`](skills/meganuts/SKILL.md), [`AGENTS.md`](AGENTS.md), and [`docs/silicon-playbook.md`](docs/silicon-playbook.md) codifying the full port-profile-verify loop.

---

## Quickstart

```bash
# Inspect bundled header path and local C++/CUDA toolchains
meganuts info --json

# Scaffold a dual CPU/CUDA model
meganuts init ./my_model --dim 6

# Compile & inspect ptxas register/spill/occupancy report (with -lineinfo for Nsight Compute)
meganuts build ./my_model/cpu_entry.cpp --target cpu --json
meganuts build ./my_model/cuda_entry.cu --target cuda --arch sm_80,sm_89 --lineinfo --json

# Run NVIDIA Nsight Compute (ncu) hardware PMU + cuobjdump SASS audit (bare-metal or Modal GPU)
meganuts profile --ncu --sass ./my_model/cuda_entry.so --json -- python3 run_short_bench.py

# Certify posterior equivalence against a frozen reference (fail-closed)
meganuts verify samples.npz --ref ref_posterior.npz --json
```

### Plug-In Model Interface (`model.cuh`)

Write your likelihood + analytic gradient once; run it identically on multi-core CPU and NVIDIA GPUs:

```cpp
#include <meganuts/meganuts.cuh>

struct LogisticModel : meganuts::ModelDefaults</*Dim=*/5, /*BlockThreads=*/256> {
    int n_data;
    const double* X;
    const double* y;
    double prior_inv_var;

    // Accumulate datum i's log-likelihood and gradient wrt unconstrained u
    MEGANUTS_HD void eval_datum(
        int i, const double u[DIM], const Shared&, const Scratch*,
        double& ll_acc, double g_u_acc[DIM]
    ) const {
        const double* xi = X + static_cast<size_t>(i) * DIM;
        double eta = 0.0;
        for (int j = 0; j < DIM; ++j) eta += MEGANUTS_LDG(xi + j) * u[j];
        double yi = MEGANUTS_LDG(y + i);
        ll_acc += yi * eta - meganuts::softplus_d(eta);
        double d_eta = yi - 1.0 / (1.0 + exp(-eta));
        for (int j = 0; j < DIM; ++j) g_u_acc[j] += d_eta * MEGANUTS_LDG(xi + j);
    }

    // Add prior log-density and gradient in unconstrained u-space
    MEGANUTS_HD void log_prior(const double u[DIM], double& lp, double g_u[DIM]) const {
        lp = 0.0;
        for (int j = 0; j < DIM; ++j) {
            lp += -0.5 * prior_inv_var * u[j] * u[j];
            g_u[j] = -prior_inv_var * u[j];
        }
    }
};
```

---

## Real-World Proof Point: `171×–185×` Exact Speedup on A100

On a real astrophysics hierarchical inference problem (Gaia DR4 wide-binary gravity test: `D = 8` parameters, 6D cubic B-spline + 5D selection + 2D mixture likelihood, **zero approximations**, **5/5 equivalence gates PASS**):

| Waterfall Stage | Config (`ESS_bulk`) | Wall (s) | `ESS/s` | Step | Cumulative |
|---|---|---:|---:|---:|---:|
| 0. Out-of-the-Box NumPyro (`B0`) | `4ch × 1200` (`4.8k`) | `118.92s` | `40.4` | `1.00×` | `1.0×` |
| 1. + MAP & Hessian Whitening | `8ch × 1000` (`8.0k`) | `61.64s` | `129.8` | `3.22×` | `3.2×` |
| 2. + Flat-Scan FSM-NUTS | `16ch × 550` (`8.8k`) | `35.69s` | `246.6` | `1.90×` | `6.1×` |
| 3. + Persistent CUDA Megakernel (`V0`) | `216ch × 100` (`21.6k`) | `46.13s` | `468.2` | `1.90×` | `11.6×` |
| 4. + 4D Cell-Morton Pair Sort | `216ch × 100` (`21.6k`) | `34.57s` | `624.8` | `1.33×` | `15.5×` |
| 5. + Active-Tile Pre-Contraction (`V3`) | `216ch × 100` (`21.6k`) | `5.74s` (`4.51s`) | `3,765.8` (`4,785.0`) | **`6.03×`** | **`93.3×` (`118.4×`)** |
| 6. + Pure-Register FP64 Tensor Cores (`V4`) | `108ch × 200` (`21.6k`) | **`3.125s`** | **`6,911.6`** | **`1.44×`** | **`171.1×`** |

*Peak throughput: **`7,466 ESS/s` (`184.8×`)** at `108ch × 300` (`4.34s`, `32.4k` draws, `5/5` gates PASS).*

---

## Examples & Guides

- **Hello World:** [`examples/01_eight_schools/`](examples/01_eight_schools/) (`DIM = 10` hierarchical model, dual CPU + CUDA)
- **Data-Parallel GLM:** [`examples/02_logistic_regression/`](examples/02_logistic_regression/) (odd `DIM = 5`, full 5-Gate CPU test)
- **Flagship Case Study:** [`examples/03_gaia_dr4_wide_binaries/`](examples/03_gaia_dr4_wide_binaries/) (`93.3×` exact A100 waterfall)
- **Architecture & Guides:** [`docs/architecture.md`](docs/architecture.md) · [`docs/silicon-playbook.md`](docs/silicon-playbook.md) · [`AGENTS.md`](AGENTS.md) · [`skills/meganuts/SKILL.md`](skills/meganuts/SKILL.md)

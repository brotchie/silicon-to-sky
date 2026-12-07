# meganuts

> **A header-only persistent CUDA & C++17 megakernel NUTS engine — built for humans and coding agents chasing `10–443×` exact Bayesian sampling speedups.**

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
  - Built-in **MAP + Hessian Cholesky whitening** (`u = u_map + L_chol @ z`, `g_z = L_chol^T @ g_u`) so NUTS samples an isotropic target with `25–40` warmup steps.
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

## Real-World Proof Point: `418×–443×` Exact Speedup on A100

On a real astrophysics hierarchical inference problem (Gaia DR4 wide-binary gravity test: `N = 4,518` pairs, `D = 8` parameters, 6D cubic B-spline + 5D selection + 2D mixture likelihood, **zero approximations**, **over-dispersed `init_scale = 1.5`**, **Stan `target_accept = 0.80`**, **5/5 equivalence gates PASS**, all baselines measured live on the same A100-80GB VM):

| Waterfall Stage | Config (`ESS_bulk`) | Wall (s) | `ESS/s` | Step | Cumulative vs. `B0` |
|---|---|---:|---:|---:|---:|
| 0. Un-Whitened NumPyro (`B0`, pre-JIT) | `4ch × (500+500)` (`2.0k`) | `77.98s` | `25.65` | `1.00×` | `1.0×` |
| 1. + MAP & Hessian Whitening (`B1`, pre-JIT) | `8ch × (40+250)` (`2.0k`) | `20.17s` | `99.18` | `3.87×` | `3.9×` |
| 2. + Persistent CUDA Megakernel (`V0`) | `216ch × 100` (`21.6k`) | — | `~357` | `~3.6×` | `~14×` |
| 3. + 4D Cell-Morton Pair Sort (`V1`) | `216ch × 100` (`21.6k`) | — | `~475` | `1.33×` | `~18.5×` |
| 4. + Active-Tile Pre-Contraction (`V2/V3`) | `216ch × 100` (`21.6k`) | `4.51s` | `4,785` | `~10.1×` | `187×` |
| 5. + Pure-Register FP64 Tensor Cores (`V4/V5`) | `108ch × 200` (`21.6k`) | `3.09s` | `6,988` | `1.46×` | `272×` |
| 6. + Tile-Major `pp6` + 2-Tile Pipeline + SoA + `384t` (`V5.5`) | `108ch × (25+200)` (`21.6k`) | **`2.012s`** | **`10,735`** | **`1.54×`** | **`418.5×`** |
| 7. **V5.5 Production Peak (`32.4k` draws)** | **`108ch × (25+300)` (`32.4k`)** | **`2.852s`** | **`11,359`** | **`1.06×`** | **`442.8×`** |

*End-to-end single-fit speedup including the one-time `3.34s` MAP + Hessian whitening: **`157×–204×`** vs. pre-JIT `B0` (**`108×–115×`** sampling / **`47×–62×`** end-to-end vs. whitened NumPyro `B1`), with `0.000e+00` CPU parity, `R̂ = 1.0000`, `0` divergences, `max|ΔR| = 0.016`, and `C2ST AUC = 0.49–0.51`.*

---

## Examples & Guides

- **Hello World:** [`examples/01_eight_schools/`](examples/01_eight_schools/) (`DIM = 10` hierarchical model, dual CPU + CUDA)
- **Data-Parallel GLM:** [`examples/02_logistic_regression/`](examples/02_logistic_regression/) (odd `DIM = 5`, full 5-Gate CPU test)
- **Flagship Case Study:** [`examples/03_gaia_dr4_wide_binaries/`](examples/03_gaia_dr4_wide_binaries/) (`418×–443×` exact A100 waterfall)
- **Architecture & Guides:** [`docs/architecture.md`](docs/architecture.md) · [`docs/silicon-playbook.md`](docs/silicon-playbook.md) · [`AGENTS.md`](AGENTS.md) · [`skills/meganuts/SKILL.md`](skills/meganuts/SKILL.md)

# `packages/meganuts` — Agent Contract

This package provides a header-only persistent CUDA & C++17 megakernel NUTS engine designed for **coding agents** porting slow autodiff likelihoods (`JAX`/`NumPyro`/`PyMC`/`Stan`) onto bare-metal GPU silicon with fail-closed mathematical equivalence.

## Non-Negotiable Porting Rules for Agents

1. **Always freeze a reference oracle first (`$0`):**
   - Extract `u_map`, `L_chol` via `meganuts.compute_map_whitening(...)` and evaluate `(logp, grad_z)` on 20 random draws in `±4σ` using the original autodiff model (`JAX`/`PyTorch`) or central finite differences (`meganuts.check_grad_vs_fd`).
2. **Debug on the `$0` C++17 CPU mirror BEFORE touching any GPU:**
   - Implement your `Model` struct in a single dual header (`model.cuh`), compile via `meganuts.compile_cpu(...)`, and require **Gate 1 PASS** (`|ΔLL| < 1e-5`, `max_rel_grad < 1e-5`; `< 1e-10` in FP64) locally before launching any cloud GPU job.
3. **Never ship a CUDA optimization without `ptxas` + controlled ablation:**
   - Parse `meganuts.compile_cuda(...).kernels` to inspect register count, spill bytes, and SMEM.
   - Measure each optimization rung in isolation (`V0 -> V1 Morton -> V2/V3 Pre-Contract -> 128r vs 255r`) and **prune any trick that regresses** (e.g., Sub-Warp 16 regressed `0.52×` on Gaia DR4 due to redundant transcendentals).
4. **Enforce all 5 Equivalence Gates (`meganuts.evaluate_5gate_equivalence`):**
   - Never claim a speedup unless `all_5_gates_pass == True` (`G1` pointwise, `G2` marginals, `G3` `D×D` correlations, `G4` Wasserstein-1 + C2ST AUC `< 0.52`, `G5` `R̂ <= 1.01`, `0` divergences).
5. **Zero compiled binaries in git:** Never commit `.so`, `.o`, `.ptx`, `.cubin`, or `.npz` caches. Compile on demand into `tmp_path` or a gitignored cache directory.

## Full Guides
- Drop-in Agent Skill: [`skills/meganuts/SKILL.md`](skills/meganuts/SKILL.md)
- GPU Silicon Optimization Playbook & CUDA Hazards: [`docs/silicon-playbook.md`](docs/silicon-playbook.md)
- Examples: [`examples/01_eight_schools/`](examples/01_eight_schools/), [`examples/02_logistic_regression/`](examples/02_logistic_regression/), [`examples/03_gaia_dr4_wide_binaries/`](examples/03_gaia_dr4_wide_binaries/)

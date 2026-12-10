# Changelog

All notable changes to `silicon-to-sky` and its workspace packages are documented here.

## [0.4.2] — Tier A Scientific Trust, Numerical Grid Hardening & Validation Harness (2026-12-10)

### Likelihood Grid, Catalog Provenance & Inference Hardening
- **Widened Measurement-Error & 3D Acceleration Grids (`grid_bspline.py`, `grid_bspline_3d.py`, `wb_model.cuh`, `wb_mond3d_model.cuh`, `wrapper.py`):**
  - Widened `LOG_SIG_KNOTS_PURE` from `[0.020, 0.120]` → **`[0.004, 0.160]`** (`5` log-spaced knots, bringing `>81%` of Gaia DR4 pairs and `>99%` of wide pairs off the lower clamp) and matched `Z_pure`/`Z_3d` smoothing width to the B-spline grid kernel (`sqrt(max(sig^2, sig_bs_sq))`).
  - Extended 3D non-Keplerian acceleration shells `LOG10_AN_OVER_A0_KNOTS` from `7` knots `[-1.5, +1.5]` → **`9` knots `[-1.5, +2.5]`** (`a_N/a_0 ∈ [0.032, 316.2]`, reducing tight-end clamping from `19.4%` to `0.5%` while keeping CUDA static SMEM at `41.6 KB < 48 KB`).
  - Upgraded `specs/mond_theories_v1p3.json` Galactic-Center orientation splits from 6D scalar templates to orientation-conditioned 7D `mond3d_bspline` specs (`mond3d_{aqual,newton}_gc_{parallel,perp}`).
- **Preserved Per-Pair Fisher Sensitivities, Strict `s_au >= 500 AU`, & Full Provenance (`contracts.py`, `catalog/{build,export,null_calibration}.py`, `likelihood/triples.py`, `inference/{pack,nuts_runner}.py`, `cli/cmd_fit.py`):**
  - Preserved `OPTIONAL_DIAGNOSTIC_COLUMNS` (`in_primary_q98`, `in_strict_q95`, 8 empirical EA/RVS Fisher sensitivity columns, PA alignment, multipeak/blended/SB2/bit-62 flags) on catalog export after the 63 required columns.
  - Enforced `500 <= s_au <= 30,000` unconditionally in `apply_strict_clean_cuts` (removing 60 sub-500-AU rows from legacy caches → `N = 4,458`).
  - Added `git_sha`, `catalog_sha256`, `table_hash`, multi-file `code_hash`, `sens_used_fallback`, `param_names`, `param_corr`, and symmetric `"MOND_TEMPLATE_FAVORED"` verdict to `FitResult`; bound `wb ablate --resume` to both `code_hash` and `catalog_sha256`.
  - Fixed `mocks.py` + `physics/kinematics.py` (`generate_synthetic_dataset`) to preserve physical projected `(vpar_tilde, vperp_tilde)` and power-law `beta_a = 1.6` instead of randomized sky-plane velocity angles.

### Tier A Empirical & Statistical Validation Harness (`gaia_dr4_wb.inference.validation`)
- **Evaluated B-Spline Disk-Integral Normalization (`audit_bspline_disk_normalization`):** `max |ΔZ| = 9.6e-5` (6D) and `6.7e-4` (7D MOND) across `σ ∈ [0.005, 0.100]` (`< 5e-3` gate).
- **$K = 6$ Disjoint Sky-Fold Null Calibration (`crossfit_null_calibration_by_sky_patch`):** On `20,001` real DR4 control stars, all 9 magnitude bins (4 CCD `G` + 5 strict `bit-0` `G_RVS`) hit exact `5.0%` (`Q95`) and `2.0%` (`Q98`) exceedance inside their 95% Wilson CIs.
- **Blinded Known-Binary Recall (`audit_blinded_known_binary_recall`):** Masking ESA `in_nss_any`, calibrated `Q98` raw-epoch vetoes recover **`92.01%`** (EA, `1,232/1,339`), **`54.65%`** (RVS, `1,281/2,344`), and **`93.94%`** combined (`1,225/1,304`) at `6.46%` clean-single FPR.
- **Mass-Free Angle-Only `α_e(s)` (`compute_angle_only_eccentricity_profile`):** On real DR4 (`N = 4,458`), `v–r` angles alone give `α_e = 2.053 ± 0.247` (`500–1,500 AU`) relaxing to `1.000 ± 0.202` (`7–30 kAU`), independently confirming the negative `α_e_slope` (`-0.637 ± 0.127`) without using stellar masses or gravity.
- **Contaminated Two-Sided 3D Recovery (`run_two_sided_contaminated_recovery`, `true_f_triple_raw = 0.06`, `true_f_bg = 0.005`, `N = 1,200`, `sens_used_fallback = false`):**
  - 3D Newton truth → `α_grav = +0.077 ± 0.180`, `Δln Z(AQUAL − Newton) = +0.46 ± 0.078` (`k̂ = 0.041`).
  - 3D AQUAL-MLS truth → `α_grav = +1.024 ± 0.252`, `Δln Z(AQUAL − Newton) = +17.65 ± 0.065` (`k̂ = -0.056`, `MOND_TEMPLATE_FAVORED`).
- **Post-Tier-A Real DR4 Refit (`N = 4,458`, real per-pair Fisher sensitivities, `[0.004, 0.160]` error grid, 9-shell 3D grid, `cpp-cpu-nuts`, `0` div, `R̂ ≤ 1.0070`, `ESS = 2,000`):**
  - Model A: **`α_grav = -0.005 ± 0.093`**, `f_triple_raw = 0.0431 ± 0.0064`, `corr(α_grav, log10_mass_scale) = -0.550`.
  - 3D Marginal Evidence (`g_ext = 1.8 a_0`, exact product-Student-$t$ IS): **`Δln Z(3D AQUAL-MLS − 3D Newton) = -9.362 ± 0.060`** (`ln Z_N = 1048.66 ± 0.04`, `ln Z_A = 1039.30 ± 0.04`, `k̂ = -0.18 / -0.20`), down from the pre-fix `-21.22` after unclamping `σ`, extending to 9 shells, joining real Fisher sensitivities, enforcing `s >= 500 AU`, and fixing the IS proposal density.

## [0.4.1] — Pre-Release Scientific Audit & Correctness Remediation (2026-12-09)

### Statistical, Numerical & Fail-Closed Fixes
- **Importance-Sampling Proposal Density Fix (`gaia_dr4_wb/inference/evidence.py`, `samplers.py`, `nuts_runner.py`):** Replaced mismatched radial multivariate-$t$ log-density with the exact product-of-univariate-$t$ log-density matching scrambled Sobol `student_t.ppf` draws (`sample_sobol_product_student_t`), eliminating a `-0.386` bias on normalized 7D Gaussians (`|ln Z - 0| < 0.025` oracle gated), adding Monte Carlo `lnz_se`, and propagating `lnz_psis_khat` into `FitResult` & `ConvergenceGate` (with `NaN`/`inf` fail-closed guards).
- **Fail-Closed 5-Gate Verifier (`meganuts/verify.py`, `meganuts/cli.py`):** Fixed `evaluate_5gate_equivalence` so omitted Gate 1 fails closed by default (`require_gate1=True`), added Vehtari et al. (2021) folded rank-normalized split-$\hat{R}$, rejected frozen/zero-variance chains (`rhat = inf, ess = 0`), and added optional `ref_n_divergences` gating.
- **Gaia DR4 RVS `bit 9` (`512`) Hygiene (`gaia_dr4_epochs/constants.py`, `rvs_kernels.py`, `docs/gaia-dr4-epoch-systematics.md`):** Renamed `RV_BIT_SOLAR_LIKE_OK` → `RV_BIT_OUTLIER_PROB = 512` (ESA DR4 outlier-probability invalidation flag) and defaulted `fit_rv_epochs` to strict `rv_invalid_reason == 0`.
- **Catalog Pipeline, TAP I/O, Triples & Checksums (`gaia_dr4_wb`, `gaia_dr4_io`):** Replaced 3D Euclidean pair search in `pair_finder.py` with distance-shelled 2D unit-sphere angular KDTree + parallax-consistency filtering; added NaN-safe RV handling in `compute_pair_kinematics`; expanded `CDNRangeStore.query_sources` default TAP columns; made NaNs inside present quality columns fail closed in `apply_calibrated_cut_ladder`; made empty `checksums.sha256` fail closed in `wb catalog fetch-bundle`; generalized triple `Z_trip(vt_max)` and parameterized `ea_baseline_yr`.
- **Replications & Honest Framing (`replications/`, `examples/04_hwang22_*`, `README.md`):** Normalized Gauss–Legendre power-law weights in `reproduce_hwang22.py` (fixing `alpha -> -1` quadrature integration) and wired real Gate 1 checks; switched DR3 cut-sensitivity study to MD5-verified corrected Zenodo archives (`10986733` RUWE-fixed + `10062232` revised purewb) with exact 3D perspective subtraction, vector `rel_pm_err`, Gaia DR3 `2.83 yr` baseline, and `--samples` CLI flag; removed a misattributed citation title and framed preliminary DR4 results transparently.

## [0.4.0] — `gaia-dr4-wb 1.4.0` (2026-12-07)

### Highlights — 7D MOND CUDA/C++17 Megakernel + Zero-Overhead GPU Startup Path
- **7D MOND / AQUAL / Modified-Inertia Megakernel (`wb_mond3d_model.cuh`, `wb_mond3d_cpu.cpp`, `wb_mond3d_cuda.cu`):**
  - Header-only `GaiaWbMond3DModel<bool FREE_A0>` on `<meganuts/meganuts.cuh>` covering both 7D fixed-theory (`FREE_A0=false`, host-precontracted 1D `[9, N]` triples) and 8D continuous `log10(a_0/a_0_fid)` (`FREE_A0=true`, 2-stage empirical whitening) with exact $C^2$ smooth `tanh` clamping matching JAX FP64 (`max |Δlogp| = 3.2e-7–4.5e-6`, `max |Δgrad_z| = 3.0e-7–1.1e-6`).
  - **All-SMEM 6D `Z_pure` (`7.1 KB` SMEM, `0 B` VRAM)** via global-scalar `u_max` contraction + V5.5 2-tile pipelined FP64 Tensor Cores (`mma.sync.aligned.m8n8k4`) over GPU-transposed `p7_tiled[200655, 9, 7, 16]` + 5D Cell-Morton pair sorting (`morton_sort_wb_mond3d_bundle`).
  - Scalar-state B-spline refactor cut `eval_datum` register pressure (`spill_st: 504 → 372 B`), achieving **`1,660–2,680 ESS/s`** (`21,600` exact draws in `~8–11s` on A100, `~80×` faster ESS/s than 4-chain JAX A100 NUTS, `~100×` faster on CPU).
- **GPU-Lifted Pre-NUTS Startup Elimination (6D V5.5 & 7D MOND):**
  - **GPU HBM2e Tile-Transpose + Zero-Copy `__cuda_array_interface__` Handoff:** Eliminated single-threaded host tile transpose (`~1.5s → 72 ms` for 6D V5.5; **`16.4 ms`** zero-copy from GPU-resident JAX `p7_T` for 7D MOND) + context reuse via `update_data` (`7.7 ms`).
  - **Zero-JAX-JIT GPU `eval_batch` MAP + Parallel `2D`-Block FD Hessian + Marginal $\ln Z$:** `compute_map_and_whitening_megakernel` (`~2.5s → 139 ms` on 6D V5.5) and `compute_marginal_lnz_megakernel` (`2,048` draws in **`80–92 ms`** on GPU vs. `~10s` in JAX, `0.0000` parity).
- **Preliminary Author-Reported 12-Spec Gaia DR4 Megakernel Run (`specs/mond_theories_v1p3.json`):**
  - Switched all 10 `mond3d_*` specs to `cuda-megakernel` (`108 × 200 = 21,600` draws/theory = `259,200` total draws), achieving `12/12` CONVERGED (`0` divergences, `R̂ <= 1.0070`, `ESS = 10,517–21,600`) in a single Modal A100 run (`$0.29` total incl. cold-start `nvcc` compilation + all 9 3D orbit simulations). *(Note: DR4 marginal evidence `Δln Z` values below from v0.3.0/v0.4.0 predated the v0.4.1 `evidence.py` proposal-density fix and are pending recomputation alongside the hosted DR4 bundle.)*

## [0.3.0] — `gaia-dr4-wb 1.3.0` (2026-12-07)

### Highlights — Full 3D Non-Keplerian MOND / AQUAL / Modified-Inertia Simulator (Resolves `SCOPE-001`)
- **11-Theory 3D Gravity Registry (`physics/mond_fields.py`):** Pluggable `GravityTheorySpec` covering `newton`, `newton_tides` (Solar-neighborhood Galactic tidal tensor), `qumond_{mls,simple,standard}`, nonlinear `aqual_{mls,simple,standard}`, conservative `mi_mond`, `isolated_mond`, and `yukawa_screened`, with FP64 exact `nu`/`mu` inversion (`max |mu * nu - 1| = 4.44e-16`) and Milgrom (2010) / Banik & Zhao (2018) analytic deep-EFE oracles.
- **Spectral Axisymmetric QUMOND & Nonlinear AQUAL PDE Solver (`physics/mond_pde.py`):** Single-pass Legendre-radial Green's function for QUMOND (`12.8 ms` CPU) + Anderson-accelerated (`m = 5`) Helmholtz fixed-point solver for nonlinear AQUAL (`125 ms` CPU, `< 1.5e-9` residual), stored in ONE compact `110 KB` $C^2$ cubic B-spline potential $\psi(\ln r, \mu)$ achieving machine-precision energy conservation (`|a + \nabla\Phi|/|a| < 8.5e-15`).
- **Batched 4th-Order Log-Hamiltonian Sundman–Yoshida 3D Orbit Integrator (`likelihood/orbit_sim_jax.py`):** Fixed-length warp-coherent `jax.lax.scan` integrating eccentricities up to `e = 0.995` with exact turning-point initialization, 7D Sobol QMC randomized burn-in phase, and fused sky-plane + Galactic-Center alignment (`|cos psi_GC|`) projection (`< 0.1%` Kepler `<v_tilde>` oracle match; `median rel_dE ~ 1.2e-6` on QUMOND/AQUAL).
- **Profiled 7D Non-Scale-Invariant $C^2$ Cubic B-Spline Likelihood (`likelihood/grid_bspline_3d.py`):**
  - Optimized from naive prototype (`4.70 GB` RAM, `21.8s` build, `140.3 ms/eval` CPU) → **`449.5 MB` zero-bloat `(be, ba)`-innermost table (`10.5×` smaller)**, **single-JIT shell builder (`18.6×` faster hist/convolve)**, **exact `C^2` smooth `tanh` boundary clamping** (eliminating `C^0` clamp kinks), and **custom FP64 GEMM VJP (`16.55 ms/eval` CPU = `8.5×` faster; `7–11s` full 8,192-orbit AQUAL build on A100)**.
- **Declarative 12-Spec Multi-Theory Suite (`specs/mond_theories_v1p3.json` & `--suite mond3d`):**
  - Preliminary author-reported run (`12/12` CONVERGED, `0` divergences, `max R̂ <= 1.0055`) on internal Gaia DR4 (`N = 4,518`, `~$0.60` total on Modal A100; evidence `Δln Z` values predate v0.4.1 `evidence.py` fix and await recomputation with the hosted DR4 bundle):
    - `mond3d_newton_tides`: `Δln Z = +2.14` vs. 3D Newton (`dm = +0.0002`).
    - All 3D MOND/AQUAL/MI/isolated theories decisively disfavored: `aqual_mls` (`g_e=2.2`: `-13.99`; `g_e=1.8`: `-21.22`), `aqual_simple` (`-19.70`), `qumond_mls` (`-21.98`), `qumond_simple` (`-23.47`), `mi_mond` (`-34.34`), `isolated_mond` (`-316.94`).
    - Continuous 3D AQUAL `a_0` fit (`mond3d_aqual_free_a0`): `log10(a_0 / a_0_fid) = -2.074 ± 0.372` (`R̂ = 1.0020`, `ESS = 1,600`, `0` div).
    - Galactic-Center sky-orientation splits (`meganuts` V5.5 CUDA megakernel): parallel `α_grav = +0.261 ± 0.153` (`N = 2,272`) vs. perpendicular `α_grav = -0.096 ± 0.146` (`N = 2,246`), consistent with zero quadrupole (`1.69σ`).

## [0.2.0] — `meganuts 0.2.0` / `gaia-dr4-wb 1.2.0` (2026-12-07)

### Highlights — V5.5 Exact-Math Silicon Megakernel (`418×–443×` vs. Un-Whitened NumPyro)
- **Promoted `V5.5` persistent CUDA megakernel (`GaiaWbV3Model`):**
  - **Tile-major `pp6_tiled[TOTAL_TILES, 11, 9, 16]`** (`625 MiB` vs. `874 MiB`, `100%`-coalesced `128 B` warp reads + pure-register `__shfl_sync` transpose, `3×` fewer Pass-1a global sectors).
  - **2-tile software-pipelined pure-register FP64 Tensor Cores** (`mma.sync.aligned.m8n8k4.row.col.f64`, `MLP: 8 → 16`, overlapping DRAM behind `mma.sync` on `sm_80`/`sm_90`, scalar FP64 fallback on `sm_89`/CPU).
  - **Transposed `[11, 9, N]` SoA exact FP64 `double2` 2D Triple** + **active-row-only `Z_pure`** (`4.7×` less Pass-1b work, drops 1 block barrier/step).
  - **`384` threads/block** (`__launch_bounds__(384, 1)` → `3.0` warps/scheduler @ `168` regs, lifting active IPC from `0.67 → 1.06`, L1 hit `46.7% → 62.1%`, L2 hit `66.5% → 71.4%`, excessive global sectors down `3.6×`).
  - **Over-dispersed Stan defaults (`init_scale = 1.5`, `target_accept = 0.80`, `n_warmup = 25`, `da_mu_mult = 2.0`):**
    - `21,600` draws (`108 × 200`): **`2.012s`** (**`10,735 ESS/s`**, **`418.5×`** vs. live same-VM un-whitened NumPyro `B0`, **`108.2×`** vs. whitened `B1`).
    - `32,400` draws (`108 × 300`): **`2.852s`** (**`11,359 ESS/s`**, **`442.8×`** vs. `B0`, **`114.5×`** vs. `B1`).
    - `95,040` gold-ref draws (`216 × 440`): **`8.261s`**, `0` divergences.
    - Verified bit-identical CPU parity (`0.000e+00` Gate 0), `5/5` equivalence gates PASS (`R̂ = 1.0000`, `0` divergences, `max|ΔR| = 0.016–0.017`, `C2ST AUC = 0.49–0.51`), and multi-arch clean builds on `sm_80`, `sm_89`, and `sm_90`.

### Added (`meganuts 0.2.0`)
- `meganuts.profiler` + `meganuts profile --ncu --sass`: NVIDIA Nsight Compute (`ncu --set full`) hardware PMU Roofline/stall/coalescing profiler and `cuobjdump` SASS instruction-mix analyzer (`--clock-control none` cloud-container ready), plus `runners/modal/run_dr4_wb.py --profile-ncu`.
- `meganuts::bspline_pick4` zero-spill `SEL` cubic B-spline selector, `meganuts::configure_megakernel_smem_carveout`, and configurable `init_scale` / `da_mu_mult` on `nuts_megakernel` and `run_nuts_cpu`.
- Codified the **V6 Bucket-in-SMEM Crossover Law** (`154×` smaller scratch VRAM, `3.5×` lower DRAM bandwidth, Hopper H100 `912 KB` 4-SM DSMEM corollary) and `LDS.128` bank-conflict rules in `packages/meganuts/docs/silicon-playbook.md`.

## [0.1.0] — Initial Workspace Release (2026-12-06)
- Initial open-source monorepo release of `meganuts`, `gaia-dr4-io`, `gaia-dr4-epochs`, and `gaia-dr4-wb 1.1.0`.

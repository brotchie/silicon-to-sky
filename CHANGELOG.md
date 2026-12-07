# Changelog

All notable changes to `silicon-to-sky` and its workspace packages are documented here.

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

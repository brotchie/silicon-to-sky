# Plan: 100% End-to-End Gaia DR4 Reproducibility from `silicon-to-sky`

All core math, 3D dust, mass relations, AGIS/RVS epoch kernels, 6D $C^2$ cubic B-spline likelihoods, and the `meganuts` CPU/CUDA megakernel already live cleanly inside `packages/`. Closing the **five concrete milestones** below makes the entire Gaia DR4 wide-binary study reproducible from a fresh clone of `silicon-to-sky` with zero external scripts.

---

## Milestone 1 — Wire `meganuts` & `wb ablate --execute` into the `wb` CLI

**Current gap:** `WbCpuMegakernel` and `WbCudaMegakernel` already exist in `packages/gaia-dr4-wb/src/gaia_dr4_wb/inference/megakernel/wrapper.py`, but `nuts_runner.py` raises `NotImplementedError` for `cuda-megakernel` / `modal-gpu`, and `wb ablate` only outputs a dry-run plan.

**Work:**
1. Add `"cpp-cpu-nuts"` (local `$0` multi-threaded C++17 `WbCpuMegakernel`) and `"cuda-megakernel"` (local GPU `WbCudaMegakernel`) dispatch branches in `gaia_dr4_wb/inference/nuts_runner.py`, returning a standard `FitResult` gated by `meganuts.split_rhat_ess_bulk_tail`.
2. Implement `--execute` in `wb ablate` (`cli/cmd_fit.py`) with:
   - Content-hash-bound atomic per-spec checkpoints (`<out_dir>/<spec_name>_<spec_hash>.json`).
   - `--resume` skipping already-converged checkpoints and `--only` filtering.
   - Support for both `ablations_v1p1.json` and `jackknife_12patch.json` (expanding `base` + `patches` into 12 `RunSpec`s).
3. Wire `inference/backends/modal_gpu.py` to dispatch a batch of `RunSpec`s onto a single Modal A100 container running `WbCudaMegakernel` (`~3.67s/fit`, `$0.195` for 65 fits), enforcing `--max-budget-usd` fail-closed (exit code `4`) before launch.

**Exit gate:** `wb fit --spec specs/primary_v1p1.json --backend cpp-cpu-nuts --json` and `wb ablate --suite specs/ablations_v1p1.json --backend local-map --execute --out ./out --json` run end-to-end locally with zero manual glue.

---

## Milestone 2 — Add `wb catalog build` (Stage 1 + Stage 2 → 63-Column Catalog)

**Current gap:** `find_wide_pairs_3d_dust` (`gaia_dr4_wb/catalog/pair_finder.py`) and `extract_epoch_metrics` (`gaia_dr4_epochs/extract.py`) exist, but the assembly script producing the exact 63-column `dr4_wb_primary_catalog.parquet` (`N = 6,061` strict-clean pairs) still lives outside this repo.

**Work:**
1. Port the deterministic catalog assembly pipeline into `gaia_dr4_wb/catalog/build.py`:
   - Query `gaia_source` from any `DR4Store` (`local-nas` or `cdn-range`).
   - Run `find_wide_pairs_3d_dust` with Lallement+22 3D dust (`a550_pair`, `ag_3d_*`, `m_g_*`, `bp_rp_*`).
   - Compute empirical DR4 single-star CMD ridge offsets (`cmd_delta_mg_dr4_1/2`), equal-area 12-patch `sky_patch` indices, and shifted-sky chance-alignment priors (`p_bg_prior`).
   - Join Stage 2 AGIS AL & RVS epoch metrics via `gaia_dr4_epochs.extract_epoch_metrics(...)`.
   - Apply the exact v1.1 strict-clean boolean mask (`in_strict_clean`) and validate against the 63-column `CatalogSchema`.
2. Expose `wb catalog build --store local-nas --out dr4_wb_primary_catalog.parquet --json`.

**Exit gate:** `wb catalog build` reproduces the exact 63-column schema (`wb catalog validate --json` exit `0`) and recovers the `N = 6,061` primary sample on mounted DR4 data (and passes an offline synthetic mock-store build test in CI).

---

## Milestone 3 — Implement Model B (Binned $\gamma_g(s)$) & Bayes Factor ($\Delta \ln Z$)

**Current gap:** `RunSpec.model_family` declares `"model_b_binned_gamma"` and `FitResult` has `delta_lnz_qumond_minus_newton`, but `build_log_posterior` currently implements Model A (`alpha_grav`) only.

**Work:**
1. Add `model_b_binned_gamma` support in `gaia_dr4_wb/likelihood/models.py` (piecewise separation-binned gravitational boost $\gamma_g(s)$ in `1–2, 2–5, 5–10, 10–30 kAU` bins).
2. Add exact marginal-likelihood / Bayes factor (`delta_lnz_qumond_minus_newton`) via importance-sampling / bridge-sampling in `gaia_dr4_wb/inference/evidence.py`, comparing $\alpha_{\mathrm{grav}} = 1$ (QUMOND+EFE) vs. $\alpha_{\mathrm{grav}} = 0$ (Newtonian) on the same packed catalog.
3. Add declarative `specs/model_b_binned_v1p1.json` and unit tests verifying Newton vs. QUMOND $\Delta \ln Z$ sign on synthetic mocks.

**Exit gate:** `wb fit --spec specs/model_b_binned_v1p1.json` populates binned $\gamma_g(s)$ and `delta_lnz_qumond_minus_newton`, consumed automatically by `wb synthesize`.

---

## Milestone 4 — Hosted Release Bundle (`wb catalog fetch-bundle`)

**Current gap:** `wb catalog fetch-bundle` currently prints the expected filenames (`dr4_wb_primary_catalog.parquet`, `lallement22_lbd_300pc.npz`, `hwang24_mlp_weights.npz`) without downloading them.

**Work:**
1. Publish the `~45 MB` checksummed v1.1 release bundle (Zenodo DOI or Hugging Face Dataset) matching `packages/gaia-dr4-wb/data/checksums.sha256`.
2. Implement streaming atomic download + SHA-256 verification (`gaia_dr4_io.bundle.verify_sha256_manifest`) in `wb catalog fetch-bundle --dest ~/.cache/silicon-to-sky/gaia-dr4-wb`.

**Exit gate:** A fresh user on a laptop with zero NAS access can run:
```bash
uv sync --all-packages
uv run wb catalog fetch-bundle --json
uv run wb fit --spec packages/gaia-dr4-wb/specs/primary_v1p1.json --backend psis-is --json
```

---

## Milestone 5 — Self-Contained Golden Parity Fixtures (Zero Legacy Skips)

**Current gap:** Three parity tests (`test_epochs_oracle.py`, `test_physics_oracle.py`, `test_likelihood_parity.py`) currently `pytest.skip` when the legacy prototype repo is absent.

**Work:**
1. Freeze tiny deterministic numeric golden reference snapshots (`< 5 KB` JSON inside `tests/fixtures/`) for `fit_al_epochs`, `fit_rv_epochs`, `compute_pair_kinematics`, `qumond_boost_lut`, and 6D B-spline `(val, grad)`.
2. Assert `< 1e-10` parity against those frozen fixtures unconditionally in CI so every test executes with **0 skipped** on every commit.

---

## Execution Order

| Priority | Milestone | Status | Unlocks |
|---:|---|---|---|
| 1 | **M1: `meganuts` + `wb ablate --execute`** | **Done** | One-command 65-fit suite on local CPU (`cpp-cpu-nuts`) or CUDA (`cuda-megakernel`) with atomic `--resume` |
| 2 | **M5: Frozen Golden Parity Fixtures** | **Done** | 100% non-skipping CI verification (`0` skipped tests) |
| 3 | **M3: Model B ($\gamma_g$) + $\Delta \ln Z$** | **Done** | 11D separation-binned $\gamma_g(s)$ + exact 7D Bayes factor inside `wb` |
| 4 | **M2: `wb catalog build`** | **Done** | Raw Gaia DR4 `DR4Store` → schema-validated 63-column catalog |
| 5 | **M4: Hosted Bundle Download** | **Client ready** *(Zenodo/HF upload deferred)* | `wb catalog fetch-bundle --base-url <url>` with atomic SHA-256 verification |

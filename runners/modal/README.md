# Modal GPU Runners (`runners/modal/`)

One-command cloud GPU runners for `silicon-to-sky` packages on [Modal](https://modal.com), using the `meganuts` V5.5 persistent CUDA megakernel (`2.01s/fit` / `10,735–11,359 ESS/s` on `A100-80GB`, `~$0.11–$0.25` for full Gaia DR4 suites).

## Prerequisites

1. **Modal CLI authenticated:**
   ```bash
   pip install modal
   modal setup
   ```
2. **Gaia DR4 Wide-Binary Data Bundle (`~45 MB`):**
   Point `--bundle-dir` (or `GAIA_DR4_BUNDLE_DIR`) to a directory containing:
   - `dr4_wb_primary_catalog.parquet` (built via `wb catalog build` or fetched via `wb catalog fetch-bundle --base-url <url>`)
   - *(optional, only needed for `hwang24_mc` / raw catalog builds)* `dust/lallement22_lbd_300pc.npz` and `hwang24/hwang24_mlp_weights.npz`

## Usage (`run_dr4_wb.py`)

Always start with `--dry-run` (`$0`) to verify the spec list and estimated cost before launching a GPU container:

```bash
# 1. Dry-run cost & spec check ($0)
modal run runners/modal/run_dr4_wb.py --suite all --dry-run

# 2. Primary Model A (21.6k exact draws via meganuts CUDA megakernel) + 7D Bayes factor (~$0.05 incl. cold start)
modal run runners/modal/run_dr4_wb.py \
  --suite primary \
  --bundle-dir ~/.cache/silicon-to-sky/gaia-dr4-wb \
  --evidence \
  --out-dir ./outputs/dr4_wb

# 3. Full declared suite: primary + Model B + 10 ablations + 12-patch jackknife (~$0.20–$0.25)
modal run runners/modal/run_dr4_wb.py \
  --suite all \
  --bundle-dir ~/.cache/silicon-to-sky/gaia-dr4-wb \
  --max-budget-usd 1.00 \
  --out-dir ./outputs/dr4_wb

# 4. Full 3D non-Keplerian MOND/AQUAL/MI/tidal multi-theory suite (12 fits, ~$0.55 on A100)
modal run runners/modal/run_dr4_wb.py \
  --suite mond3d \
  --bundle-dir ~/.cache/silicon-to-sky/gaia-dr4-wb \
  --evidence \
  --max-budget-usd 1.00 \
  --out-dir ./outputs/mond3d

# 5. Targeted rerun of specific specs inside any suite (e.g., --only mond3d_aqual_mls,mond3d_aqual_free_a0)
modal run runners/modal/run_dr4_wb.py \
  --suite mond3d \
  --only mond3d_aqual_mls,mond3d_aqual_free_a0 \
  --evidence \
  --out-dir ./outputs/mond3d

# 6. Run full NVIDIA Nsight Compute (ncu) hardware PMU + SASS audit on Modal A100 (~$0.03)
modal run runners/modal/run_dr4_wb.py \
  --profile-ncu \
  --bundle-dir ~/.cache/silicon-to-sky/gaia-dr4-wb \
  --out-dir ./outputs/dr4_wb

# 7. Synthesize deterministic results.json + SHA-256 manifest + light-mode HTML locally ($0)
uv run wb synthesize --results-dir ./outputs/dr4_wb --out ./release --json

# 8. Public Gaia eDR3/DR3 published paper replications (no NAS required):
modal run runners/modal/run_hwang22_benchmark.py --out-json hwang22_a100.json
modal run runners/modal/run_dr3_gravity_benchmark.py --out-json dr3_gravity_a100.json
```

## Options

| Flag | Default | Description |
|---|---|---|
| `--suite` | `primary` | `primary`, `model_b`, `ablations`, `jackknife`, `mond3d`, or `all` |
| `--only` | `""` | Comma-separated subset of spec names within `--suite` to execute |
| `--bundle-dir` | `$GAIA_DR4_BUNDLE_DIR` | Local directory containing `dr4_wb_primary_catalog.parquet` |
| `--gpu` | `A100-80GB` | Modal GPU tier (`A100-80GB` or `L4`) |
| `--n-chains` | `108` | Parallel chains for `cuda-megakernel` (`108 × 200 = 21.6k` draws) |
| `--n-warmup` | `25` | Whitened dual-averaging warmup steps per chain (`init_scale=1.5`, `ta=0.80`) |
| `--n-samples` | `200` | Post-warmup draws per chain |
| `--evidence` | `False` | Also compute 7D Bayes factor `delta_lnz_qumond_minus_newton` on Model A specs |
| `--profile-ncu` | `False` | Run NVIDIA Nsight Compute (`ncu --set full`) + `cuobjdump` SASS hardware audit |
| `--max-budget-usd` | `1.00` | Fail-closed budget cap checked locally before spawning any GPU |
| `--dry-run` | `False` | Print resolved specs and estimated spend without launching Modal |
| `--out-dir` | `./outputs/dr4_wb` | Local directory where atomic `FitResult` JSONs are written |

---
name: gaia-dr4-epochs
description: Fit raw Gaia DR4 per-transit AGIS along-scan (AL) astrometry and RVS radial velocity time series using Student-t (nu=4) IRLS, 5p/7p orbital acceleration, scan-angle blending diagnostics, and Schur-complement Fisher sensitivity curves (`gaia-dr4-epochs`).
---

# Skill: Gaia DR4 Raw Epoch Astrometry & RVS Kernels (`gaia-dr4-epochs`)

Activate this skill whenever you need to analyze raw Gaia DR4 per-transit astrometry (`EpochAstrometryGoldenSample`) or radial velocities (`RvsEpochParametersSingle`), separate genuine inner binaries/compact companions from cosmic-ray glitches or close-pair PSF blending, or compute empirical per-star companion detection limits.

## 1. Why Raw Epoch Kernels Beat Catalog `RUWE` & `rv_chisq`

1. **Outlier immunity (`Student-t, nu=4`):** A single bad CCD or RVS transit inflates Gaussian $\chi^2 / \mathrm{dof}$ (`RUWE`), causing false positives. `student_t_wls(..., nu=4.0)` downweights isolated `>5σ` glitches while preserving coherent orbital motion (`ea_t4_excess`, `rv_t4_excess`).
2. **Close-pair scan-angle deblending:** For stars with neighbors within `< 5"`, AGIS residuals correlated with $\cos(2\psi), \sin(2\psi)$ (`ea_scan_harm_r2`) or aligned with the wide-pair position angle (`ea_pa_align_ratio > 1.5`) diagnose instrumental PSF scan blending rather than gravitational acceleration.
3. **Exact phase-aware Fisher floor:** `ea_sens_a_*yr_mas` and `rv_sens_k_*d` project out the 5 single-star astrometric parameters (via exact Schur complement $S = H_{oo} - H_{o5} G_5^{-1} H_{o5}^T$) and systemic RV to yield each star's true $1\sigma$ sensitivity at actual Gaia transit epochs.

## 2. Mandatory Epoch & Bitmask Invariants

- **Reference Epoch:** `t_days` in AGIS/RVS kernels is measured relative to **J2017.5 TCB** (`GAIA_DR4_REF_EPOCH_JD = 2457936.875`, `REF_EPOCH_DAY = 2739.375` days after J2010.0 TCB; `DAYS_PER_YEAR = 365.25`).
- **RVS `invalid_reason` Hygiene (`fit_rv_epochs`):**
  - Keep strictly `invalid_reason == 0` by default (rejecting `bit 9 = 512` `RV_BIT_OUTLIER_PROB`, ESA's outlier-probability invalidation flag, unless `allow_bit9_outlier=True` is explicitly requested for diagnostics).
  - Always reject `invalid_reason & (1 << 62) != 0` (`RV_BIT_UNRELIABLE`), `err <= 0`, non-finite rows, and `|rv| >= 350 km/s`.
  - Check `rv_t4_excess_b0` alongside `rv_t4_excess` to verify bit-512 transits do not induce template-mismatch scatter.

## 3. Standard Usage Patterns

### Checkpointed Batch Extraction Over Any `DR4Store`
```python
from pathlib import Path
from gaia_dr4_io import open_store
from gaia_dr4_epochs import extract_epoch_metrics

store = open_store("auto")
ea_tbl = extract_epoch_metrics(
    store,
    source_ids=target_sids,
    kind="ea",
    checkpoint_path=Path("cache/stage2_ea_metrics.parquet"),  # atomic .tmp.parquet -> .parquet
    batch_size=500,
)
```

### Direct Per-Star Kernel Evaluation
- **Astrometry:** `fit_al_epochs(t_days, psi_deg, pf, eta, sig_form, sig_eff, pair_pa_deg=None)`
  - Key inner-companion indicators: `ea_t4_excess > 0.15`, `ea_acc_snr_t4 > 3.5` (with `ea_scan_harm_r2 < 0.25` to rule out scan blending).
- **RVS:** `fit_rv_epochs(t_days, rv, err, inv_reason, sb2_flag, out_prob, em_flag, vbroad, vbroad_err, vbroad_inv)`
  - Key inner-SB1/SB2 indicators: `rv_t4_excess > 0.20`, `rv_slope_snr > 3.5` (requires `rv_span_yr > 0.25`), `rv_sb2_frac > 0.1`.

## 4. Verification Gate (`$0` Local)
Whenever modifying epoch kernels, always run:
```bash
uv run pytest packages/gaia-dr4-epochs -v
```
Confirm both synthetic Keplerian injection recovery (`oracle`) and exact numerical parity (`parity`) pass before running batch extractions.

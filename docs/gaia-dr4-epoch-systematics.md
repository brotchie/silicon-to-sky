# Gaia DR4 Raw-CCD & Epoch RVS Instrumental Systematics

Empirical null-control findings from refitting raw Gaia DR4 per-transit along-scan CCD centroids (`EpochAstrometryGoldenSample`) and per-transit radial velocities (`RvsEpochParametersSingle`) across `20,001` matched isolated field stars (`9,079` ultra-clean `RUWE < 1.05`, non-NSS single calibrators).

All kernels, raw 9-CCD FoV transit combination, and calibration diagnostics are implemented in [`packages/gaia-dr4-epochs`](../packages/gaia-dr4-epochs/) and [`packages/gaia-dr4-wb/src/gaia_dr4_wb/catalog/null_calibration.py`](../packages/gaia-dr4-wb/src/gaia_dr4_wb/catalog/null_calibration.py).

---

## 1. Three Empirical Gaia DR4 Instrumental Systematics

| Systematic | Affected Regime | Measured Effect on Clean Single Stars | Mitigation Implemented |
|---|---|---|---|
| **Bright-star CCD gate & window-class noise** | `G < 11.5` (`EpochAstrometryGoldenSample`) | Formal per-CCD errors underestimate bright-star scatter, inflating median reduced $\chi^2_\nu$ to **`1.44`** | Combine up to 9 CCDs per FoV transit with 5-MAD single-CCD cosmic-ray clipping and scatter-protected $\sigma_{\mathrm{eff}} = \max(\sigma_{\mathrm{form}},\, s_{\mathrm{CCD}}/\sqrt{N_{\mathrm{CCD}}})$, restoring bright-bin median **`χ²_ν,eff = 0.995`** (`combine_fov_ccd_transit` / `fit_raw_ccd_epochs`). *(Note: taking $\max(\sigma_{\mathrm{form}}, s_{\mathrm{CCD}}/\sqrt{N})$ introduces an expected ~5–8% downward Jensen bias on $\chi^2_{\nu,\mathrm{eff}}$ in the faint Gaussian limit, which is absorbed by calibrating thresholds empirically against the matched single-star null control.)* |
| **Close-pair angular PSF / scan-angle blending** | `θ < 5"` (`EpochAstrometryGoldenSample`) | AL residual RMS alignment ratio (`ea_pa_align_ratio`, along-pair vs. across-pair scan angles) drops to **`0.873`** with **`32.1%`** multipeak rate at `θ ∈ [2", 3")`, transitioning to an isotropic plateau **`0.997–1.000`** for **`θ ≥ 5"`** | Compute `ea_pa_align_ratio` + $2\psi$ harmonic `ea_scan_harm_r2` per component (`fit_al_epochs`), freeze `θ ≥ 5"` for primary samples, and audit vs. $\theta$ via `audit_close_pair_blending` |
| **Faint-end RVS error underestimation + 64-bit invalidation bitmask** | `G_RVS ≥ 12.5` (`RvsEpochParametersSingle`) | Even on strictly clean **`rv_invalid_reason == 0`** transits, Student-$t$ ($\nu=4$) scatter excess rises from median **`0.162`** (`Q98 = 0.280`) at `G_RVS < 10` to **`0.271`** (`Q98 = 0.782`) at `G_RVS ∈ [12.5, 13.5)` and **`1.167`** (`Q98 = 2.377`) at `G_RVS ≥ 13.5`. Including ESA **`bit 9` (`512`, outlier-probability flag)**—which fires on `91.2%` of stars in `G_RVS ∈ [12.5, 13.5)`—further inflates `Q98` from `0.782` to `1.116` (`1.21×`–`1.77×` formal error underestimation). Additionally, 32-bit bitmask truncation misses **`bit 62`** unreliable/SB2 epochs | Full 64-bit `rv_invalid_reason` decoding keeping strictly **`invalid_reason == 0`** by default (`fit_rv_epochs`, rejecting both `bit 9 = 512` `RV_BIT_OUTLIER_PROB` and `bit 62` `RV_BIT_UNRELIABLE`) + magnitude-stratified empirical `Q95`/`Q98` null-control thresholds (`calibrate_null_controls`, `lookup_magnitude_thresholds`) |

---

## 2. Usage on Raw ESA Gaia DR4 Parquet Files

```python
from gaia_dr4_io import open_store
from gaia_dr4_epochs import extract_epoch_metrics
from gaia_dr4_wb.catalog import audit_close_pair_blending, calibrate_null_controls

# Auto-detects raw nested-list 9-CCD EpochAstrometryGoldenSample Parquet files,
# applies sig_eff = max(sig_form, s_CCD / sqrt(N_CCD)), CR clipping, and computes
# ea_pa_align_ratio using optional pair_pa_map:
store = open_store("local-nas", root="/path/to/gaia_dr4")
ea_metrics = extract_epoch_metrics(store, source_ids=sids, kind="ea", pair_pa_map=pair_pa_map)
rv_metrics = extract_epoch_metrics(store, source_ids=sids, kind="rv")

# Calibrate magnitude-stratified Q95/Q98 thresholds & audit bright gate / faint RVS inflation
cal = calibrate_null_controls(ctrl_df, rv_metrics.to_pandas(), ea_metrics.to_pandas())

# Audit close-pair scan-angle blending & multipeak rates vs. angular separation theta
blending_bins = audit_close_pair_blending(pairs_df)
```

# gaia-dr4-epochs

> **Pure NumPy/SciPy Gaia DR4 raw AGIS along-scan astrometry and RVS per-transit statistical kernels, Student-t outlier excess, and Schur-complement Fisher sensitivity curves.**

**PyPI:** `gaia-dr4-epochs` · **Import:** `import gaia_dr4_epochs`

---

## Overview

Catalog-level Gaia summary statistics (`ruwe`, `radial_velocity_error`) compress hundreds of inhomogeneous CCD and RVS transits into single scalars—conflating scan-angle blending, isolated cosmic-ray/crowding glitches, genuine orbital acceleration, and phase-coverage blind spots.

`gaia-dr4-epochs` operates directly on raw Gaia DR4 per-transit time series (`EpochAstrometryGoldenSample` and `RvsEpochParametersSingle`) with **pure NumPy/SciPy and zero JAX/GPU dependencies**:

- **Raw 9-CCD → FoV Transit Combiner (`combine_fov_ccd_transit`, `fit_raw_ccd_epochs`):**
  - Operates directly on nested-list raw ESA Gaia DR4 `EpochAstrometryGoldenSample` transits with `used_by_agis_al` gating, 5-MAD single-CCD cosmic-ray clipping, bright-star gate-noise protection $\sigma_{\mathrm{eff}} = \max(\sigma_{\mathrm{form}},\, s_{\mathrm{CCD}}/\sqrt{N_{\mathrm{CCD}}})$, and gate/window/multipeak/blended telemetry (see [`docs/gaia-dr4-epoch-systematics.md`](../../docs/gaia-dr4-epoch-systematics.md)).
- **Raw AGIS Along-Scan (AL) Astrometry (`fit_al_epochs`):**
  - Exact 5-parameter single-star WLS (`Δα*`, `Δδ`, `ϖ`, `μ_α*`, `μ_δ`) under both formal CCD errors and inflated effective errors.
  - Heavy-tailed **Student-$t$ ($\nu = 4$) IRLS** 5-parameter and 7-parameter (`+ ä_α*, ä_δ` orbital acceleration) fits immune to isolated outlier transits (`ea_t4_excess`, `ea_acc_snr_t4`).
  - Close-pair **scan-angle $2\psi$ harmonic $R^2$** (`ea_scan_harm_r2`) and companion position-angle alignment ratio (`ea_pa_align_ratio`) separating true inner companions from PSF scan blending.
  - **Exact Schur-complement Fisher sensitivity $\alpha_{1\sigma}(P)$** (`0.3` to `30 yr`), projecting out the 5 single-star astrometric parameters to measure each star's exact empirical photocentre detection floor in milliarcseconds.
- **Per-Transit RVS Radial Velocities (`fit_rv_epochs`):**
  - Strict DR4 `invalid_reason` bitmask hygiene (preserving valid solar-like `bit 512` transits while rejecting `bit 62` unreliable epochs).
  - Student-$t$ ($\nu = 4$) constant and linear-trend (`km/s/yr`) fits (`rv_t4_excess`, `rv_slope_snr`), quadrature-deconvolved RV jitter (`rv_jitter_kms`), `vbroad` variability, and per-star circular-orbit Fisher semi-amplitude sensitivity $K_{1\sigma}(P)$ (`10` to `3,000 d`).
- **Batch Store Extractor (`extract_epoch_metrics`):**
  - Streams batches over any [`gaia-dr4-io`](../gaia-dr4-io/) `DR4Store` (`bundle`, `cdn-range`, or `local-nas`) and writes atomic `.tmp.parquet` -> `.parquet` checkpoints.

---

## Quickstart

```python
from gaia_dr4_io import open_store
from gaia_dr4_epochs import extract_epoch_metrics, fit_al_epochs, fit_rv_epochs

# Batch extraction over any DR4Store tier (bundle, cdn-range, or local-nas)
store = open_store("auto")
ea_table = extract_epoch_metrics(
    store,
    source_ids=[5649598233111019264],
    kind="ea",
    checkpoint_path=None,
)

rv_table = extract_epoch_metrics(
    store,
    source_ids=[5649598233111019264],
    kind="rv",
)
```

Direct NumPy kernel call on per-transit arrays:

```python
metrics = fit_al_epochs(
    t_days=t_days,  # Days relative to J2017.5 TCB (JD 2457936.875)
    psi_deg=scan_pa_deg,  # AGIS scan position angle [deg East of North]
    pf=parallax_factor_al,  # Along-scan parallax factor
    eta=centroid_pos_al,  # Observed AL centroid residual [mas]
    sig_form=err_form_al,  # Formal AL centroid error [mas]
    sig_eff=err_eff_al,  # Effective AL error [mas]
    pair_pa_deg=142.5,  # Optional wide-companion PA for scan-blending check
)
print(metrics["ea_t4_excess"], metrics["ea_acc_snr_t4"], metrics["ea_sens_a_3p0yr_mas"])
```

---

## Key Output Metrics

| Prefix | Core Columns | Physical Meaning |
|---|---|---|
| `ea_*` | `ea_n_tr`, `ea_span_yr`, `ea_t4_excess`, `ea_excess_wobble_mas` | Transit count, baseline, Student-$t_4$ astrometric excess, and deconvolved AL wobble [mas] |
| `ea_acc_*` | `ea_dchi2_acc_t4`, `ea_acc_snr_t4`, `ea_acc_amp_masyr2` | 7-parameter Student-$t_4$ orbital acceleration log-likelihood gain, SNR, and amplitude [$\mathrm{mas\,yr^{-2}}$] |
| `ea_scan_*` | `ea_scan_harm_r2`, `ea_pa_align_ratio` | $\cos 2\psi / \sin 2\psi$ residual $R^2$ and along-pair vs. across-pair normalized RMS ratio |
| `ea_sens_*` | `ea_sens_a_{0p3,1p0,3p0,6p0,15p0,30p0}yr_mas` | Schur-complement $1\sigma$ photocentre sensitivity [mas] at $P \in \{0.3, 1, 3, 6, 15, 30\}\,\mathrm{yr}$ |
| `rv_*` | `rv_n_good`, `rv_t4_excess`, `rv_jitter_kms`, `rv_slope_snr` | Hygiene-passing RVS epochs, Student-$t_4$ excess, RV jitter [$\mathrm{km\,s^{-1}}$], and linear RV trend SNR |
| `rv_sens_*` | `rv_sens_k_{10,30,100,300,1000,3000}d` | Per-star $1\sigma$ circular RV semi-amplitude floor [$\mathrm{km\,s^{-1}}$] at $P \in \{10..3000\}\,\mathrm{d}$ |

---

## Agent & Developer Guides
- Agent Contract: [`AGENTS.md`](AGENTS.md)
- Drop-in Agent Skill: [`skills/gaia-dr4-epochs/SKILL.md`](skills/gaia-dr4-epochs/SKILL.md)

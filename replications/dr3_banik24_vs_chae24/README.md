# Common-Likelihood Gaia DR3 Cut-Sensitivity Study (Banik+24 vs. Chae 2023/2024)

A 100% public-data (**no NAS required**) common-likelihood cut-sensitivity study examining how Gaia DR3 wide-binary selection cuts affect gravity inference when the **likelihood, 3D orbit PDE solver, triple-star mixture, and MCMC engine** are held identical across subsamples:

1. **Banik, Pittordis, Sutherland et al. (2024, MNRAS 527, 4573)** — *"Strong constraints on the gravitational law from Gaia DR3 wide binaries"* (published Table 3: `N = 8,611`, `α_grav = -0.021 (+0.065/-0.045)`).
2. **Chae (2023, ApJ 952, 128)** — *"Breakdown of the Newton–Einstein standard gravity at low acceleration in internal dynamics of wide binary stars"* (published Abstract: `N = 26,615`, `γ_g = 1.43 ± 0.06` with self-calibrated `f_multi`).
3. **Chae (2024, ApJ 960, 114; Zenodo [`10986733`](https://zenodo.org/records/10986733) & [`10062232`](https://zenodo.org/records/10062232))** — *"Robust evidence for the breakdown of standard gravity at low acceleration from statistically pure binaries free of hidden companions"* (published revised pure-WB sample `N = 2,463`, fixed `f_multi = 0`).

> **Scope note:** This script does **not** reproduce each author's original likelihood, mass relation, or full sample size (`N_pub`). Instead, it applies our single `gaia-dr4-wb` + `<meganuts/meganuts.cuh>` 6D (`alpha_grav`) and 7D full 3D non-Keplerian PDE (`newton`, `qumond_mls`, `aqual_mls`) hierarchical Bayesian pipeline (with exact 3D spherical perspective subtraction and Gaia DR3 `2.83 yr` baseline) across four harmonized DR3 cut subsets to isolate cut-driven sensitivity.

---

## 1. Public Data & Harmonized Gaia DR3 Cut Definitions

Catalogs are downloaded automatically with MD5 verification from Chae (2024)'s corrected public Zenodo archives:
- **Zenodo `10986733`:** `gaia_dr3_MSMS_d200pc_ruwe.csv` (`md5:1b6c5063163a4e6c07043d13aeb70f55`, fixes the misassigned RUWE column in early Zenodo `8416435`)
- **Zenodo `10062232`:** `gaia_dr3_MSMS_purewb_revised.csv` (`md5:fbcef1865239f5cbb4e7641e33b4a727`, revised ApJ 960, 114 pure-WB sample)

All four subsamples enforce the common model support cuts `v_tilde < 2.5` (and for `d200pc_ruwe`, `M_G ∈ [4, 14]`, `R_chance < 0.01`) plus the per-study quality cuts below:

| Subsample | Source CSV | Separation & Quality Cuts | Published $N_{\text{pub}}$ (for reference) |
|---|---|---|---:|
| `banik24_2_30kau` | `MSMS_d200pc_ruwe.csv` | `2–30 kAU`, `ṽ < 2.5`, `M_G ∈ [4, 14]`, `R_chance < 0.01`, `RUWE < 1.4`, `σ_ṽ < 0.1 max(1, ṽ/2)`, `|d_1 - d_2| <= min(4σ_Δd, 8 pc)` | `8,611` (Banik+24) |
| `banik24_anchor` | `MSMS_d200pc_ruwe.csv` | Same as above extended to `0.5–30 kAU` Newtonian anchor | — |
| `chae23_main` | `MSMS_d200pc_ruwe.csv` | `0.5–30 kAU`, `ṽ < 2.5`, `M_G ∈ [4, 14]`, `R_chance < 0.01`, `RUWE < 1.2`, vector `rel_pm < 0.01`, `rel_d < 0.01`, **no `σ_ṽ` cut** | `26,615` (Chae 2023) |
| `chae24_purewb` | `MSMS_purewb_revised.csv` | `0.5–30 kAU`, `ṽ < 2.5` on Chae (2024)'s revised `purewb` CSV | `2,463` (Chae 2024) |

---

## 2. Tier-0 Clean Binary-Only Synthetic Injection-Recovery Controls

Before fitting real Gaia DR3 sky data, `reproduce_dr3_gravity.py --mode verify` runs two local CPU (`$0`, `91.5s`, `0` divergences) **clean binary-only (`f_triple = 0`)** synthetic controls generated directly from 3D PDE orbits ($N = 1,600$ pairs, $p(a) \propto a^{-1.6}$, Gaussian measurement noise $\sigma_{\tilde{v}} \in [0.015, 0.045]$):

| Synthetic Truth (`f_triple = 0`) | Inferred $\alpha_{\mathrm{grav}}$ (Model A) | Divs | $\Delta \ln Z(\text{3D AQUAL} - \text{Newton})$ | Max PSIS $\hat{k}$ | Gate |
|---|---:|---:|---:|---:|---|
| **Newton** (`alpha_grav = 0.0`) | **`-0.128 ± 0.135`** | `0` | **`-17.38 ± 0.06`** | `-0.022` | **PASS** (decisively favors Newton) |
| **3D Nonlinear AQUAL-MLS** (`a_0 = 1.2×10⁻¹⁰ m s⁻²`) | **`+0.713 ± 0.185`** | `0` | **`+12.04 ± 0.08`** | `+0.112` | **PASS** (decisively detects AQUAL) |

> **Scope note:** These Tier-0 controls verify clean binary-only recovery of Newton vs. 3D AQUAL-MLS using our corrected product-Student-$t$ Sobol IS evidence estimator (`evidence.py`, `psis_khat <= 0.11`). Synthetic recovery *with* injected hierarchical triples is tracked separately in [`docs/credibility-and-validation-checklist.md`](../../docs/credibility-and-validation-checklist.md) (`A2`).

---

## 3. Preliminary Pre-Audit NVIDIA A100-40GB Cut-Sensitivity Run (Archived Zenodo `8416435`)

> **Important provenance notice:** The A100-40GB numbers tabulated below were recorded on the earlier Zenodo `8416435` archive (`81,880` + `1,558` pairs) *prior* to our v0.4.1 remediation (which fixed the `evidence.py` product-$t$ IS proposal density, upgraded to the RUWE-corrected Zenodo `10986733`/`10062232` catalogs, added exact 3D perspective subtraction, switched `rel_pm_err` to total vector error, and set the Gaia DR3 `2.83 yr` baseline). Posterior means from NUTS (`alpha_grav`, `f_triple_raw`, `log10_mass_scale`) were unaffected by `evidence.py`, while `Δln Z` values await a refreshed A100 rerun on `10986733`/`10062232`.

| Subsample ($N_{\text{8416435}}$) | Model A $\alpha_{\mathrm{grav}}$ | $f_{\mathrm{triple,raw}}$ | $\Delta\log_{10} M$ | Preliminary $\Delta\ln Z$ (QUMOND / AQUAL vs. N, pre-v0.4.1) |
|---|---:|---:|---:|---:|
| `banik24_2_30kau` (`5,544`) | `+0.117 ± 0.142` | `0.228 ± 0.011` | `+0.044 ± 0.019` | `-4.59` / `-1.94` *(re-run pending)* |
| `banik24_anchor` (`20,284`) | `-0.032 ± 0.080` | `0.261 ± 0.007` | `+0.055 ± 0.012` | `-40.21` / `-35.23` *(re-run pending)* |
| `chae23_main` (`13,076`) | `+0.337 ± 0.095` | `0.215 ± 0.008` | `+0.057 ± 0.013` | `-0.29` / `+1.38` *(re-run pending)* |
| `chae24_purewb` (`1,137`) | `+0.707 ± 0.303` | `0.111 ± 0.020` | `+0.003 ± 0.022` | `+0.80` / `-0.37` *(re-run pending)* |

### Head-to-Head `meganuts` CUDA vs. `NumPyro` GPU Parity (A100-40GB, Model A)

Running `NumPyro` (FP64, GPU) on the same `Model A` likelihood confirmed sampler-independent posterior equivalence to `≤ 0.003` (`≤ 0.017σ`) while `meganuts` delivered **`15.0×–16.6×` higher end-to-end `ESS/s`** (including table packing, MAP, and Hessian preconditioning):

| Subsample | Engine | `alpha_grav` | `f_triple_raw` | `log10_mass_scale` | End-to-End `wall_sec` | `min ESS_bulk` | End-to-End `ESS/s` | `max R̂` / Divs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `banik24_2_30kau` | **`meganuts` CUDA** | `+0.1165 ± 0.1423` | `0.2276 ± 0.0106` | `+0.0440 ± 0.0194` | `37.8 s` | `21,600` | **`571.2`** (**`16.6×`**) | `1.0000` / `0` |
| `banik24_2_30kau` | `NumPyro` GPU | `+0.1140 ± 0.1431` | `0.2276 ± 0.0112` | `+0.0444 ± 0.0194` | `57.1 s` | `1,962` | `34.4` | `1.0012` / `0` |
| `chae24_purewb` | **`meganuts` CUDA** | `+0.7066 ± 0.3028` | `0.1110 ± 0.0199` | `+0.0030 ± 0.0217` | `29.1 s` | `21,219` | **`728.2`** (**`15.0×`**) | `1.0009` / `0` |
| `chae24_purewb` | `NumPyro` GPU | `+0.7034 ± 0.3013` | `0.1105 ± 0.0203` | `+0.0031 ± 0.0216` | `41.4 s` | `2,009` | `48.5` | `1.0000` / `0` |

---

## 4. Reproduce in One Command

```bash
# 1. Local CPU Tier-0 clean binary-only Newton & 3D AQUAL-MLS positive/negative controls ($0, ~90s)
uv run python replications/dr3_banik24_vs_chae24/reproduce_dr3_gravity.py --mode verify

# 2. Local CPU real Gaia DR3 run (fetches MD5-verified Zenodo 10986733 & 10062232 automatically, no NAS)
uv run python replications/dr3_banik24_vs_chae24/reproduce_dr3_gravity.py \
  --mode real --samples banik24_2_30kau,chae24_purewb

# 3. Full 4-way parallel NVIDIA A100-40GB run (all 4 samples + NumPyro GPU baselines, ~$0.35 total)
modal run runners/modal/run_dr3_gravity_benchmark.py --out-json dr3_gravity_a100.json
```

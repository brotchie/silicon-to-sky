# Example 05: Side-by-Side Gaia DR3 Wide-Binary Gravity Replication (Banik+24 vs. Chae 2023/2024)

Full, 100% public-data (**no NAS required**) side-by-side replication of the central Gaia DR3 wide-binary modified-gravity controversy using the **exact same** fail-closed `gaia-dr4-wb` + `<meganuts/meganuts.cuh>` 6D V5.5 (`alpha_grav`) and 7D full 3D non-Keplerian PDE (`newton`, `qumond_mls`, `aqual_mls`) hierarchical Bayesian pipeline:

1. **Banik, Pittordis, Sutherland et al. (2024, MNRAS 527, 4573)** — *"Strong constraints on the gravitational law from Gaia DR3 wide binaries"* (`alpha_grav = -0.021 (+0.065/-0.045)`, Newton preferred over QUMOND-MLS).
2. **Chae (2023, ApJ 952, 128)** — *"Breakdown of the Newton–Einstein standard gravity at low acceleration in internal dynamics of wide binary stars"* (`gamma_g = 1.43 ± 0.06` with self-calibrated `f_multi`).
3. **Chae (2024, ApJ 960, 114; Zenodo [`doi:10.5281/zenodo.8416435`](https://zenodo.org/records/8416435))** — *"Robust evidence for the breakdown of standard gravity at low acceleration from statistically pure binaries free of hidden companions"* (`N_csv = 1,558`, assumed `f_multi = 0`).
4. **Desmond, Hees & Famaey (2024, MNRAS 530, 1781)** — *"On the incompatibility of the Chae (2023) and Banik et al. (2024) wide binary gravity analyses"* — directly tested here by holding the **likelihood, 3D orbit PDE solver, triple-star mixture, and MCMC engine strictly identical** while varying only the public Gaia DR3 sample cuts.

---

## 1. Public Data & Harmonized Gaia DR3 Subsamples

All catalogs are downloaded automatically on demand from Chae (2024)'s official public Zenodo archive (`doi:10.5281/zenodo.8416435`: `gaia_dr3_MSMS_d200pc.csv`, `81,880` pairs; `gaia_dr3_MSMS_purewb.csv`, `1,558` pairs) and mapped into the exact `gaia-dr4-wb` schema (`s_au`, `vpar_tilde`, `vperp_tilde`, `sig_vt`, `a_n`, `m_tot`, `d_pc`, `p_bg_prior`):

| Subsample | Source CSV | Separation & Quality Cuts | $N_{\text{pairs}}$ | Pairs in `7–30 kAU` |
|---|---|---|---:|---:|
| `banik24_2_30kau` | `MSMS_d200pc.csv` | `2–30 kAU`, `RUWE < 1.4`, `σ_ṽ < 0.1 max(1, ṽ/2)` | `5,544` | `1,015` |
| `banik24_anchor` | `MSMS_d200pc.csv` | `0.5–30 kAU` Newtonian anchor + `RUWE < 1.4`, `σ_ṽ < 0.1 max(1, ṽ/2)` | `20,284` | `1,015` |
| `chae23_main` | `MSMS_d200pc.csv` | `0.5–30 kAU`, `RUWE < 1.2`, `rel_pm < 0.01`, `rel_d < 0.01`, **no `σ_ṽ` cut** | `13,076` | `1,335` |
| `chae24_purewb` | `MSMS_purewb.csv` | Chae (2024) official `purewb` CSV (`0.5–30 kAU`) | `1,137` | `145` |

---

## 2. Tier-0 Synthetic Injection-Recovery Controls (Positive & Negative Controls)

Before fitting real Gaia DR3 sky data, `reproduce_dr3_gravity.py --mode verify` runs two local CPU (`$0`, `85.25 s`, `0` divergences) synthetic controls generated from the forward physics ($N = 1,600$ pairs, $p(a) \propto a^{-1.6}$, realistic inner triples + Gaia astrometric noise):

| Synthetic Truth | Inferred $\alpha_{\mathrm{grav}}$ (Model A) | $\hat{R}$ / Divs | $\Delta \ln Z(\text{3D AQUAL} - \text{Newton})$ | Gate |
|---|---:|---:|---:|---|
| **Newton** (`alpha_grav = 0.0`) | **`-0.129 ± 0.125`** (`1.0σ` from `0.0`) | `1.0009` / `0` | **`-0.85`** | **PASS** (no false MOND detection) |
| **True 3D Nonlinear AQUAL-MLS** (`simulate_3d_orbit_library('aqual_mls')`) | **`+0.722 ± 0.176`** | `1.0000` / `0` | **`+26.07`** (`> 7σ`) | **PASS** (decisive AQUAL detection) |

> **Positive-control proof:** If true 3D nonlinear AQUAL-MLS ($a_0 = 1.2 \times 10^{-10}\text{ m s}^{-2}$, $g_{\mathrm{ext}} = 1.8\,a_0$) governed Gaia wide binaries, our exact 7D B-spline likelihood + `meganuts` Bayesian evidence cleanly detects AQUAL over Newton at **`Δln Z = +26.07`** even on a modest `N = 1,600` sample with hidden triples and measurement noise.

---

## 3. Empirical Binned $\tilde{v}$ & Measurement-Error Profiles (Gaia DR3)

Inspecting the raw separation bins immediately reveals why `σ_ṽ` quality cuts drive the headline disagreement:

| Subsample | `[500, 1500] AU` (`med ṽ` / `med σ_ṽ`) | `[1500, 3000] AU` (`med ṽ` / `med σ_ṽ`) | `[3000, 7000] AU` (`med ṽ` / `med σ_ṽ`) | `[7000, 30000] AU` (`med ṽ` / `med σ_ṽ`) |
|---|---|---|---|---|
| `banik24_anchor` (`20,284`) | `0.6123` / `0.0360` (`n=12,816`) | `0.6119` / `0.0428` (`n=4,054`) | `0.6078` / `0.0474` (`n=2,399`) | `0.6258` / `0.0563` (`n=1,015`) |
| `chae23_main` (`13,076`) | `0.5908` / `0.0233` (`n=6,853`) | `0.6021` / `0.0358` (`n=2,761`) | `0.6154` / `0.0515` (`n=2,127`) | `0.6618` / `0.0816` (`n=1,335`) |
| `chae24_purewb` (`1,137`) | `0.5245` / `0.0090` (`n=538`) | `0.5338` / `0.0150` (`n=254`) | `0.5895` / `0.0217` (`n=200`) | `0.5686` / `0.0366` (`n=145`) |

In `chae23_main` (no `σ_ṽ` cut), the median velocity uncertainty `med(σ_ṽ)` inflates **3.5×** (`0.0233 → 0.0816`) in the `7–30 kAU` MOND bin, whereas `banik24_anchor` bounds `med(σ_ṽ)` to `0.0360 → 0.0563` and exhibits a flat `med(ṽ)` profile across the entire `0.5–30 kAU` range.

---

## 4. NVIDIA A100-40GB Side-by-Side Results (`16` `meganuts` Fits = `345,600` Draws)

All `16` `meganuts` GPU fits (`108` parallel chains × `200` post-warmup draws = `21,600` draws each) passed every convergence gate (`converged = true`, **`0` divergences**, **`max R̂ ≤ 1.0018`**, **`min bulk ESS ≥ 19,841`**):

| Subsample ($N$) | Model A $\alpha_{\mathrm{grav}}$ | $f_{\mathrm{triple,raw}}$ | $\Delta\log_{10} M$ | $\Delta\ln Z(\text{3D QUMOND} - \text{N})$ | $\Delta\ln Z(\text{3D AQUAL} - \text{N})$ | 3D Model Selection Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`banik24_2_30kau`** (`5,544`) | **`+0.117 ± 0.142`** | `0.228 ± 0.011` | `+0.044 ± 0.019` | **`-4.59`** | **`-1.94`** | Newton preferred (`α_grav` `0.8σ` from `0`, `6.2σ` from `1`) |
| **`banik24_anchor`** (`20,284`) | **`-0.032 ± 0.080`** | `0.261 ± 0.007` | `+0.055 ± 0.012` | **`-40.21`** | **`-35.23`** | **Decisive Newton** (`> 8σ`; matches Banik+24 `-0.021 (+0.065/-0.045)`) |
| **`chae23_main`** (`13,076`) | **`+0.337 ± 0.095`** | `0.215 ± 0.008` | `+0.057 ± 0.013` | **`-0.29`** | **`+1.38`** | **Inconclusive** (`α_grav` `3.5σ` > `0` and `7.0σ` < `1`) |
| **`chae24_purewb`** (`1,137`) | **`+0.707 ± 0.303`** | **`0.111 ± 0.020`** | `+0.003 ± 0.022` | **`+0.80`** | **`-0.37`** | **Inconclusive** (`f_triple` halved to `11%`, `145` wide pairs) |

### Head-to-Head `meganuts` CUDA vs. `NumPyro` GPU Parity (A100-40GB)

Running `NumPyro` (FP64, GPU) on the exact same `Model A` likelihood confirms sampler-independent numerical equivalence to `≤ 0.003` (`≤ 0.017σ`) across all parameters while `meganuts` delivers **`15.0×–16.6×` higher end-to-end `ESS/s`** (including table packing, MAP, and Hessian preconditioning) and `11×` more effective posterior draws:

| Subsample | Engine | `alpha_grav` | `f_triple_raw` | `log10_mass_scale` | End-to-End `wall_sec` | `min ESS_bulk` | End-to-End `ESS/s` | `max R̂` / Divs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `banik24_2_30kau` | **`meganuts` CUDA** | **`+0.1165 ± 0.1423`** | **`0.2276 ± 0.0106`** | **`+0.0440 ± 0.0194`** | `37.8 s` | `21,600` | **`571.2`** (**`16.6×`**) | `1.0000` / `0` |
| `banik24_2_30kau` | `NumPyro` GPU | `+0.1140 ± 0.1431` | `0.2276 ± 0.0112` | `+0.0444 ± 0.0194` | `57.1 s` | `1,962` | `34.4` | `1.0012` / `0` |
| `chae24_purewb` | **`meganuts` CUDA** | **`+0.7066 ± 0.3028`** | **`0.1110 ± 0.0199`** | **`+0.0030 ± 0.0217`** | `29.1 s` | `21,219` | **`728.2`** (**`15.0×`**) | `1.0009` / `0` |
| `chae24_purewb` | `NumPyro` GPU | `+0.7034 ± 0.3013` | `0.1105 ± 0.0203` | `+0.0031 ± 0.0216` | `41.4 s` | `2,009` | `48.5` | `1.0000` / `0` |

7D full 3D PDE `meganuts` fits (`mond3d_newton`, `mond3d_qumond_mls`, `mond3d_aqual_mls`, including marginal evidence $\ln Z$) completed in **`16.0–39.8 s`** once compiled (**`484–1,330 ESS/s`**) across all 4 catalogs with `0` divergences.

---

## 5. Scientific Synthesis

1. **Exact replication of Banik+24 on anchored DR3 data:** With Banik+24's velocity-precision cut (`σ_ṽ < 0.1 max(1, ṽ/2)`) anchored at `0.5–30 kAU`, our pipeline recovers **`α_grav = -0.032 ± 0.080`** (published Banik+24 Table 3: `-0.021 (+0.065/-0.045)`) and decisively favors Newton over both 3D QUMOND-MLS (`Δln Z = -40.21`) and full 3D nonlinear AQUAL-MLS (`Δln Z = -35.23`).
2. **Selection cuts—not QUMOND vs. AQUAL physics or MCMC samplers—drive the Banik+24 vs. Chae DR3 divergence:** Removing the `σ_ṽ` cut (`chae23_main`) shifts `α_grav` to `+0.337 ± 0.095`—still `7.0σ` below QUMOND `1.0`—and yields inconclusive 3D Bayes factors (`Δln Z = -0.29` QUMOND, `+1.38` AQUAL) once full 3D orbital projection, measurement-error convolution, and free `f_triple_raw` are applied simultaneously.
3. **Chae (2024) `purewb` halves triples but does not eliminate them—and lacks statistical power for decisive model selection:** On Chae (2024)'s exact Zenodo `purewb` CSV (`N = 1,137`), our free-triple fit confirms his `RUWE + RV` cuts reduce the inferred hidden-triple fraction by more than half (`0.261 → 0.111 ± 0.020`), yet `f_triple_raw` remains `5.5σ` above Chae's fixed `f_multi = 0` assumption, and with only `145` pairs in `7–30 kAU` the full 3D Bayes factors are statistically inconclusive (`Δln Z = +0.80` QUMOND, `-0.37` AQUAL).

---

## 6. Reproduce in One Command

```bash
# 1. Local CPU Tier-0 synthetic Newton & true 3D AQUAL-MLS positive/negative controls ($0, ~85s)
uv run python packages/meganuts/examples/05_dr3_banik24_vs_chae24/reproduce_dr3_gravity.py --mode verify

# 2. Local CPU real Gaia DR3 run (fetches Zenodo 8416435 automatically, no NAS)
uv run python packages/meganuts/examples/05_dr3_banik24_vs_chae24/reproduce_dr3_gravity.py \
  --mode real --samples banik24_2_30kau,chae24_purewb

# 3. Full 4-way parallel NVIDIA A100-40GB replication (all 4 samples + NumPyro GPU baselines, ~$0.35 total)
modal run runners/modal/run_dr3_gravity_benchmark.py --out-json dr3_gravity_a100.json
```

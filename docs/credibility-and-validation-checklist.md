# Scientific & Bayesian HPC Credibility Checklist

A concrete, zero-hype audit checklist for ensuring `silicon-to-sky` (`gaia-dr4-wb` + `meganuts`) stands up to review from **Gaia wide-binary astrophysicists** and **Bayesian HPC / CUDA engineers** alike.

---

## 1. Astrophysics & Gaia Wide-Binary Referees

| # | Requirement | Why It Matters | Status |
|---|---|---|---|
| **A1** | **External published benchmark & Gaia wide-binary paper replications** (Banik & Zhao 2018; Chae & Milgrom 2022; Banik et al. 2024; Chae 2023/2024; Hwang, Ting & Zakamska 2022; Hwang et al. 2022 ApJL) | Internal self-consistency tests are necessary but not sufficient. Must reproduce published QUMOND/AQUAL gravity boosts, non-controversial Gaia wide-binary orbital populations (`N = 77,487` eDR3 pairs + `N = 2,029` twin binaries), and common-likelihood Banik+24 vs. Chae (2023/2024) Gaia DR3 cut sensitivity on 100% public data. | **Done** (`0.000%–0.005%` vs. BZ18 Table 3 in [`replications/banik_zhao_2018/`](../replications/banik_zhao_2018/); Hwang+22 Table 1 & ApJL twins in [`replications/hwang_2022_eccentricity/`](../replications/hwang_2022_eccentricity/); Banik+24 vs. Chae 2023/2024 DR3 cut-sensitivity study on corrected Zenodo `10986733`/`10062232` in [`replications/dr3_banik24_vs_chae24/`](../replications/dr3_banik24_vs_chae24/) + CI oracle gates) |
| **A2** | **3D AQUAL synthetic injection-recovery (positive control) + `free_a0` upper bound** | Prove that if full 3D AQUAL-MLS (`a_0 = 1.2e-10 m/s^2`) were true in the sky, the pipeline cleanly detects AQUAL over Newton ($\Delta\ln Z \gg +10$) and recovers $\log_{10}(a_0/a_{0,\text{fid}}) \approx 0.0$. Bound `log10(a_0/a_0_fid) <= +0.5` (or extend lower shell to `-2.5`) to prevent the unphysical $25\,a_0$ saturated-EFE $\leftrightarrow \Delta\log_{10} M$ mirror degeneracy. | **Clean binary-only (`f_triple = 0`) 3D AQUAL positive/negative control Done** in [`replications/dr3_banik24_vs_chae24/README.md`](../replications/dr3_banik24_vs_chae24/README.md); triple-contaminated synthetic control & `free_a0` upper bound follow-up pending |
| **A3** | **Explicit static-tide scope note on `newton_tides` (or rotating-frame Coriolis term)** | `mond3d_newton_tides` is a static Galactic tidal-tensor control omitting rotating-frame Coriolis forces ($-2\,\boldsymbol{\Omega}_G \times \mathbf{v}$). Explicitly document this scope in `mond_fields.py` and `KNOWN_ISSUES.json` rather than presenting it as a full tidal disruption simulation. | **Documented** in `physics/mond_fields.py` & `KNOWN_ISSUES.json` (`SCOPE-003`); full rotating-frame Coriolis integration deferred |
| **A4** | **Transparent Gaia DR4 catalog provenance & selection-cut funnel** | Report the exact cut-by-cut funnel (`N_raw → ... → N = 6,061` v1.1 vs. `N = 4,518` strict v1.3 cut: `RUWE`, `ipd_gof_harmonic_amplitude`, `rv_renormalised_gof`, `parallax_over_error`, CMD photometric binary cuts) and never mix `6,061` and `4,518` without stating the exact selection difference. | Pending |
| **A5** | **Posterior-predictive physical residual plots** | Show *where in separation $s$ and $\tilde{v}$* the observed wide binaries disagree with AQUAL/QUMOND (e.g., binned $\tilde{v}$ quantiles and $\gamma_g(s)$ across $1\text{–}30\text{ kAU}$), not just scalar $\Delta\ln Z$. | Pending |
| **A6** | **Honest negative controls & quarantined failures** | Keep `KNOWN_ISSUES.json` front-and-center (e.g., `QUARANTINE-002` MLP surrogate failing disk-integral normalization by `13.4σ`, the $C^0$ boundary clamp kink fixed in `v1.3.0`, and the `+1.40` saturated-EFE mirror degeneracy). | Done |

---

## 2. Bayesian HPC / Stan / BlackJAX / CUDA Engineers

| # | Requirement | Why It Matters | Status |
|---|---|---|---|
| **H1** | **Lead with *whitened vs. whitened* (`108×–115×` 6D, `~80×–115×` 7D), alongside combined *vs. un-whitened* (`418×–443×`)** | Comparing a custom MAP+Hessian-preconditioned kernel only against un-preconditioned NumPyro default warmup invites justified skepticism. Always show the exact two-stage stack-up (`~3.8×` preconditioning × `~108×–115×` CUDA megakernel). | Done (audit docs to keep both everywhere) |
| **H2** | **Report BOTH `kernel_sec` AND end-to-end `wall_sec` (including upload, transpose, MAP, Hessian, DtoH)** | Prevents "cherry-picked `cudaEventElapsedTime`" criticism. Report e.g. `2.08s` kernel / `2.29s` cold end-to-end (`2.22s` cached context) on 6D V5.5, and `8.1–11.3s` kernel / `~11.6s` with cached triples on 7D MOND. | Pending (add explicit table in README/docs) |
| **H3** | **Explicit ESS definition & antithetic super-efficiency note** | Explain that `meganuts.split_rhat_ess_bulk_tail` uses exact Vehtari et al. (2021) rank-normalized split-$\hat{R}$ / bulk-ESS / tail-ESS, and note why well-whitened NUTS produces negative lag-1 autocorrelation ($\rho_1 < 0$) causing raw bulk-ESS to reach `100%` of `N_draws` (capped at `N_draws`). | Pending |
| **H4** | **Honest `ptxas` register & spill reporting across all models** | Report exact `ptxas` telemetry without cherry-picking: `0 B` spills on 6D V5.5 (`168` regs, `384` threads), `372–388 B` spill stores / `532–548 B` spill loads (8-level `FlatNutsMachine` tree stack) on 7D MOND. | Done in CHANGELOG; mirror in README |
| **H5** | **Explicit scope limits for fixed-Hessian whitening** | Document clearly in `meganuts` that fixed-`L_chol` identity-mass-matrix NUTS excels on moderate-D unimodal/locally curved posteriors (and 2-stage empirical whitening handles one-sided plateaus like `free_a0`), whereas strong hierarchical funnels (e.g., centered Neal's Funnel) require non-centered reparameterization or per-chain mass adaptation. | Pending |
| **H6** | **Single-command reproducible benchmark runner** | Provide a one-command benchmark script (`wb profile` / `meganuts bench`) logging GPU model, driver, NVCC, JAX/NumPyro versions, `kernel_sec`, `wall_sec`, `ESS/s`, and 5-Gate pass/fail. | Pending |

---

## 3. Tone & Communication Standards

- **Never conflate 1-body axisymmetric PDE + orbit integration with full 2-body nonlinear MOND or cosmological $N$-body MOND (`RAMSES`/`PHANTOM`).** State clearly that wide binaries with a constant Galactic external field are modeled under the standard dominant-mass axisymmetric one-body MOND PDE approximation (Banik & Zhao 2018, §7.3), which agrees with full two-body solutions to a few percent in relative orbital dynamics while enabling fast batched 3D orbit integration.
- **Let exact numbers and failure modes speak:** report `max |Δlogp|`, `max |Δgrad_z|`, `R̂`, `ESS`, `n_div`, `C2ST AUC`, `ptxas` bytes, and `ncu` PMU metrics directly without hyperbolic marketing prose.

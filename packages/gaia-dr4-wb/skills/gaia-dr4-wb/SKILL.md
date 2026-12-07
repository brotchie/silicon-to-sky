---
name: gaia-dr4-wb
description: Run Gaia DR4 wide-binary gravity (Newtonian vs QUMOND+EFE) & orbital population inference, declarative RunSpec ablations, 3D-dust/mass systematics checks, meganuts megakernel sampling, and deterministic synthesis via `gaia-dr4-wb` and the `wb` CLI.
---

# Skill: Gaia DR4 Wide-Binary Gravity & Population Inference (`gaia-dr4-wb`)

Activate this skill whenever running, auditing, extending, or synthesizing wide-binary gravity tests ($\alpha_{\mathrm{grav}}$: `0` Newtonian vs. `1` Milgromian QUMOND + External Field Effect) or wide-binary orbital population fits on Gaia DR4.

## 1. Orient & Validate Contracts First (`$0`, Seconds)

Start every session by querying the self-describing CLI and red-team quarantine log:

```bash
wb describe --json
wb issues --json
wb catalog validate --json
```

## 2. Non-Negotiable Scientific & Numerical Invariants

1. **3D Dust Only:** Always deredden `(G, BP - RP)` at the shared pair `(l, b, d_pc)` using Lallement+22 / Vergely+22 3D extinction + Babusiaux+18 polynomial passband coefficients (`gaia_dr4_wb.physics.dust_3d`). Never substitute catalog `ag_gspphot` (which suffers binary CMD bias).
2. **Exact Disk Selection Integral (`Z_wb`):** Truncating at $\tilde{v} < \tilde{v}_{\max}$ (`2.5` default) makes the likelihood depend on parameters through normalization:
   $$Z_{\mathrm{wb}}(\theta) = (1 - f_{\mathrm{tr}})\,Z_{\mathrm{pure}}(\alpha_{\mathrm{grav}}, \beta_e) + f_{\mathrm{tr}}\,Z_{\mathrm{trip}}(\alpha_{\mathrm{grav}}, \gamma_q, \sigma_{\mathrm{tr}}).$$
   Never replace `bspline6d`, `mond3d_bspline`, `polar_harmonic`, or `exact3d_qr` with an unnormalized or soft-normalized surrogate.
3. **Declarative `RunSpec` Only:** Never edit Python code to test a gravity theory (`newton`, `newton_tides`, `qumond_*`, `aqual_*`, `mi_mond`, `isolated_mond`, `yukawa_screened`), mass relation (`eem2022`, `mamajek_v1`, `hwang24_eval`, `hwang24_mc`), Galactic-Center orientation split (`all`, `parallel`, `perpendicular`), eccentricity freedom (`fit_beta_e`), dark-WD triple fraction (`f_dark_wd_raw`), Galactic EFE (`g_ext_over_a0`), hemisphere split, or 12-patch jackknife (`drop_sky_patch`). Pass `--spec` and `--set key=value`.
4. **Full 3D Non-Keplerian MOND/AQUAL/MI Suite (`v1.3.0`):** Use `specs/mond_theories_v1p3.json` (or `modal run runners/modal/run_dr4_wb.py --suite mond3d --evidence`) to compare spectral axisymmetric QUMOND/AQUAL PDEs + batched 4th-order Sundman–Yoshida 3D orbits (`likelihood="mond3d_bspline"`) via fixed-theory marginal evidence (`mond3d_fixed_theory`), continuous `log10(a_0/a_0_fid)` (`mond3d_free_a0`), and Galactic-Center quadrupole splits.

## 3. Escalate Through the Right-Sized Sampler Ladder

Never jump straight to expensive cloud GPU runs when iterating:

1. **Tier 0 — Synthetic Injection Smoke & Local MAP (`$0`, `< 5s`):**
   ```bash
   wb mocks --true-alpha-grav 0.0 --n-pairs 400 --json
   wb fit --spec packages/gaia-dr4-wb/specs/primary_v1p1.json --backend local-map --json
   ```
2. **Tier 1 — Single Primary Posterior (`$0` Local or `< $0.01` GPU):**
   - Forward-only Sobol Student-$t_6$ Importance Sampling (`--backend psis-is`, certified when `psis_khat < 0.50` and `min_ess_bulk >= 400`).
   - Or [`meganuts`](../../../meganuts/) C++17 CPU (`WbCpuMegakernel`) / persistent CUDA megakernel (`WbCudaMegakernel` / `--backend cuda-megakernel`: **`2.01s/fit`, `10,735–11,359 ESS/s` on A100, `418×–443×` vs. un-whitened NumPyro, `5/5` gates PASS**).
3. **Tier 2 — Full 65-Fit Ablation & Jackknife Suite (`< $0.25` Total on `cuda-megakernel`):**
   ```bash
   # Always dry-run first to inspect spec count and estimated cost!
   wb ablate --suite packages/gaia-dr4-wb/specs/ablations_v1p1.json --backend cuda-megakernel --dry-run --max-budget-usd 1.00 --json
   ```
4. **Tier 3 — Offline Deterministic Synthesis (`$0`, `< 2s`):**
   ```bash
   wb synthesize --results-dir ./fit_outputs --out ./release --json
   ```

## 4. Fail-Closed Verdict & Convergence Rules
- Check `result["gate"]["converged"] == True` and `result["gate"]["quarantined"] == False` (`max_rhat <= 1.015`, `min_ess_bulk >= 400`, `n_divergences == 0`, or `psis_khat < 0.50`).
- Any quarantined fit returns CLI exit code `3` (`EXIT_GATE_FAILED`) and is automatically excluded from headline claims by `wb synthesize`.
- Exceeding `--max-budget-usd` fails closed before launching compute with exit code `4` (`EXIT_BUDGET_GUARD`).

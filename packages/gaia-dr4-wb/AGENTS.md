# `packages/gaia-dr4-wb` — Agent Contract

This package provides end-to-end Gaia DR4 wide-binary gravity & orbital population inference (`wb` CLI, declarative `RunSpec`, 3D dust, pluggable main-sequence mass relations, $C^2$ 6D cubic B-spline likelihoods, `meganuts` persistent CUDA/C++17 megakernel, and deterministic synthesis).

## Non-Negotiable Physics & Inference Rules for Agents

1. **Mandatory 3D Dust (Zero GSP-Phot `ag_gspphot`):**
   - Interstellar extinction MUST use Lallement et al. (2022) / Vergely et al. (2022) 3D dust trilinear $(l, b, d)$ interpolation + Babusiaux+18 Gaia passband coefficients (`physics/dust_3d.py`). Never use catalog `ag_gspphot` in `M_G` or `BP - RP`.
2. **Exact Truncated-Disk Normalization (`Z_pure` & `Z_trip`):**
   - Every likelihood evaluation over `v_tilde < vt_max` MUST divide by the exact disk integral `Z_wb = (1 - f_tr) * Z_pure + f_tr * Z_trip`. Any surrogate failing `|\int_disk P - Z_pure| < 1e-4` is fail-closed quarantined (`wb issues --json`).
3. **Symmetric QUMOND Triples + Dark WD Branch:**
   - Surviving hierarchical triple templates use 7-knot symmetric `alpha_grav` outer-orbit scaling plus the `12%` raw dark inner white-dwarf branch (`l = 0`, `m_WD = 0.60 +- 0.08 M_sun`).
4. **Declarative `RunSpec` Ablations Only:**
   - Switch gravity theories (`newton`, `newton_tides`, `qumond_*`, `aqual_*`, `mi_mond`, `isolated_mond`, `yukawa_screened`), mass relations (`eem2022`, `mamajek_v1`, `hwang24_eval`, `hwang24_mc`), likelihoods (`bspline6d`, `mond3d_bspline`, `polar_harmonic`, `exact3d_qr`), Galactic-Center orientations (`all`, `parallel`, `perpendicular`), sky hemispheres, or 12-patch jackknives strictly via `RunSpec` JSON or `--set key=val` — never fork code to run an ablation.
5. **Hardware & Sampler Right-Sizing (`$0` First, `meganuts` on GPU):**
   - Start on `local-map` (`~2.5s`, `$0`) and `wb mocks` (`$0` local smoke recovery). For full posteriors, prefer `psis-is` (`$0` local / `$0.55` per 65 fits on A100) or the `meganuts` V5.5 persistent CUDA megakernel (`cuda-megakernel`: **`2.01s/fit` sampling, `10,735–11,359 ESS/s`, `~$0.11` per 65 fits on A100, `418×–443×` vs. un-whitened NumPyro**). Always enforce `--max-budget-usd` (exit code `4`).
6. **Fail-Closed `ConvergenceGate` & Deterministic Synthesis:**
   - Never cite a fit failing `max_rhat <= 1.015`, `min_ess_bulk >= 400`, `n_divergences == 0` (or `psis_khat < 0.50` for `psis-is`). Back-to-back `wb synthesize` runs must produce bit-identical SHA-256 hashes for `results.json` and `index.html`.

## Full Guides
- Package Overview & Sampler Ladder: [`README.md`](README.md)
- Drop-in Agent Skill: [`skills/gaia-dr4-wb/SKILL.md`](skills/gaia-dr4-wb/SKILL.md)
- `meganuts` Megakernel Backend: [`src/gaia_dr4_wb/inference/megakernel/README.md`](src/gaia_dr4_wb/inference/megakernel/README.md)

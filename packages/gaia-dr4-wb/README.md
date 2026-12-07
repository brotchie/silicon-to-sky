# gaia-dr4-wb

> **Gaia DR4 wide-binary gravity & orbital population inference — 3D dust, pluggable main-sequence mass relations, $C^2$ 6D cubic B-spline likelihoods, `meganuts` CUDA/C++17 megakernel sampling, and the declarative `wb` CLI.**

**PyPI:** `gaia-dr4-wb` · **Import:** `import gaia_dr4_wb` · **CLI:** `wb`

---

## Overview

Testing Newtonian gravity vs. Milgromian QUMOND + External Field Effect (EFE) at `1–30 kAU` separations in Gaia DR4 requires modeling *every* systematic on equal footing: 3D interstellar extinction, stellar mass–luminosity systematics, perspective effects, anisotropic sky-plane measurement covariance, unresolved inner hierarchical triples (including dark white-dwarf companions), chance alignments, and truncated disk selection normalization.

`gaia-dr4-wb` packages the complete wide-binary inference pipeline as a modular, strictly schema-validated Python package and CLI:

- **Declarative `RunSpec` Architecture:** Every fit, gravity theory swap, mass-model swap, eccentricity prior test, Galactic-Center orientation split, hemisphere split, or 12-patch sky jackknife is a JSON `RunSpec` (`specs/primary_v1p1.json`, `specs/ablations_v1p1.json`, `specs/mond_theories_v1p3.json`) — zero code edits to run ablations.
- **Physics, 3D MOND PDEs & Catalog Hygiene (`gaia_dr4_wb.physics`):**
  - Mandatory **Lallement et al. (2022) / Vergely et al. (2022) 3D dust** trilinear $(l, b, d)$ interpolation + Babusiaux+18 Gaia passband extinction (never GSP-Phot `ag_gspphot`).
  - Pluggable main-sequence mass registry: `eem2022` (default), `mamajek_v1`, `hwang24_eval`, `hwang24_mc`.
  - **11-theory 3D gravity registry (`physics/mond_fields.py`) + spectral axisymmetric QUMOND & nonlinear AQUAL PDE solver (`physics/mond_pde.py`):** `newton`, `newton_tides`, `qumond_{mls,simple,standard}`, `aqual_{mls,simple,standard}`, `mi_mond`, `isolated_mond`, and `yukawa_screened`, stored as a single `110 KB` $C^2$ interpolating B-spline potential $\psi(\ln r, \mu)$ with `|a + \nabla\Phi|/|a| < 10^{-14}` conservative precision.
- **Exact Truncated-Disk Likelihoods (`gaia_dr4_wb.likelihood`):**
  - **6D $C^2$ cubic B-spline** (`bspline6d`, `[17, 9, 104, 104, 11, 9]`) with custom analytic JAX VJP + exact disk integral normalization `Z_wb = (1 - f_tr) * Z_pure + f_tr * Z_trip` over `v_tilde < vt_max` (accelerated by `meganuts` V5.5 CUDA/C++17 megakernel).
  - **Full 3D non-Keplerian 7D $C^2$ cubic B-spline (`mond3d_bspline`, `grid_bspline_3d.py` + `wb_mond3d_model.cuh`):** batched 4th-order log-Hamiltonian Sundman–Yoshida 3D orbit integrator (`orbit_sim_jax.py`, `e` up to `0.995`), zero-bloat `(be, ba)`-innermost `449.5 MB` table with exact `C^2` smooth boundary clamping, **all-SMEM 6D `Z_pure` (`7.1 KB` SMEM, `0 B` VRAM)**, **zero-copy GPU→GPU HBM tile-transpose (`16.4 ms`)**, and **`meganuts` 7D CUDA/C++17 megakernel (`21,600` exact draws in `~8–11s` on A100, `1,660–2,680 ESS/s`, `2,048`-draw GPU `eval_batch` marginal $\ln Z$ in `~85 ms`, `0` divergences)**, supporting 7D fixed-theory Bayes factors (`mond3d_fixed_theory`), continuous 8D `log10(a_0 / a_0_fid)` inference (`mond3d_free_a0`), and Galactic-Center quadrupole orientation splits (`gc_orientation: parallel | perpendicular`).
  - Independent **Polar-Harmonic** (`cos 2kφ`) and **Exact 3D Gauss–Hermite Quadrature** (`exact3d_qr`) verification kernels.
- **Right-Sized Sampler Ladder + `meganuts` Megakernel (`gaia_dr4_wb.inference`):**
  - From `< 3s` `$0` local MAP+Laplace (`local-map`) and forward-only Sobol Student-$t_6$ PSIS-IS (`psis-is`) to whitened JAX HMC/NUTS and the [`meganuts`](../meganuts/) V5.5 persistent CUDA & C++17 megakernel (**`2.01s` / `10,735–11,359 ESS/s` = `418×–443×` vs. un-whitened NumPyro, `108×–115×` vs. whitened NumPyro on A100 via tile-major 2-tile pipelined IEEE FP64 Tensor Cores**).
- **Fail-Closed `ConvergenceGate` & Deterministic Synthesis:**
  - Automatically quarantines any fit violating `max_rhat <= 1.015`, `min_ess_bulk >= 400`, `n_divergences == 0` (or `psis_khat < 0.50` for IS).
  - `wb synthesize` regenerates `results.json`, SHA-256 manifests, and the interactive light-mode HTML explorer with bit-identical hashes across runs.

---

## Sampler Ladder (`N = 4,518–6,061` pairs, `D = 8` parameters)

| Backend (`--backend`) | Hardware | Wall / Fit | Est. Cost / 65 Fits | Best For |
|---|---|---:|---:|---|
| `local-map` | Local CPU | `~2.5s` | **`$0.00`** | Tier-0 point estimates, Hessians, jackknives, smoke debugging |
| `psis-is` | Local CPU / GPU | `~9.8s` (A100) | `$0.55` (`$0` local) | Fast forward-only Sobol Student-$t_6$ IS certified by `psis_khat < 0.5` |
| `whitened-nuts` / `chees-hmc` | Local CPU / GPU | `~35–60s` | `$0.00` local | Pure-JAX MCMC verification without C++/CUDA compilation |
| `cuda-megakernel` (`meganuts` V5.5) | A100 / L4 GPU | **`2.01s` (A100)** | **`~$0.11 – $0.20`** | Full exact NUTS (`21.6k` draws, `init_scale=1.5`, `ta=0.80`, `5/5` equivalence gates PASS) |

---

## Quickstart

### CLI (`wb`)

All `wb` commands support `--json` and emit the uniform `CliEnvelope` (`0` OK, `2` schema/usage, `3` gate failed, `4` `--max-budget-usd` guard tripped, `5` missing data/backend):

```bash
# Full machine-readable discovery of commands, schemas, plugins, and store status
wb describe --json

# Inspect canonical JSON schemas & structured red-team quarantine log
wb schema run-spec --json
wb issues --json

# Run a $0 synthetic orbital injection-recovery smoke test locally
wb mocks --true-alpha-grav 0.0 --n-pairs 400 --json

# Dry-run or execute a declarative RunSpec with fail-closed budget protection
wb fit --spec packages/gaia-dr4-wb/specs/primary_v1p1.json --backend local-map --max-budget-usd 0.50 --json

# Deterministically synthesize release JSON + interactive HTML report
wb synthesize --results-dir ./fit_outputs --out ./release --json
```

### Python API

```python
from pathlib import Path
from gaia_dr4_wb import RunSpec, run_fit_from_spec
from gaia_dr4_wb.catalog.export import load_catalog

spec = RunSpec.model_validate_json(Path("packages/gaia-dr4-wb/specs/primary_v1p1.json").read_text())
df = load_catalog(Path("dr4_wb_primary_catalog.parquet"))

result = run_fit_from_spec(df, spec.model_copy(update={"sampler": "local-map"}))
assert result.gate.converged and not result.gate.quarantined
print(result.parameters["alpha_grav"], result.verdict)
```

---

## Agent & Developer Guides
- Agent Contract: [`AGENTS.md`](AGENTS.md)
- Drop-in Agent Skill: [`skills/gaia-dr4-wb/SKILL.md`](skills/gaia-dr4-wb/SKILL.md)
- Megakernel Implementation (`meganuts`): [`src/gaia_dr4_wb/inference/megakernel/README.md`](src/gaia_dr4_wb/inference/megakernel/README.md)

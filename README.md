# silicon-to-sky

> **Bare-metal GPU acceleration and Bayesian inference packages for astronomy, astrophysics, and cosmology.**

`silicon-to-sky` is a clean `uv` workspace of modular, composable open-source Python, C++17, and CUDA packages designed to run modern survey-scale physics **`10×–443×`** faster on single GPUs (`10×–123×` vs. whitened `BlackJAX`/`NumPyro`, up to `443×` vs. un-whitened `NumPyro`) instead of burning CPU clusters—while keeping full NUTS posterior fidelity on smooth $C^2$ cubic B-spline likelihoods.

---

## Packages

| Package | PyPI / Import | CLI | Purpose |
|---|---|---|---|
| [`packages/meganuts`](packages/meganuts/) | `meganuts` | `meganuts` | Domain-agnostic header-only persistent CUDA & C++17 megakernel NUTS engine (**`108×–115×`** A100 ESS/s speedup vs. whitened NumPyro / **`418×–443×`** vs. un-whitened NumPyro via tile-major 2-tile pipelined FP64 Tensor Cores, SoA active-row contraction, and `384`-thread occupancy) + fail-closed 5-gate posterior equivalence verifier. |
| [`packages/gaia-dr4-io`](packages/gaia-dr4-io/) | `gaia-dr4-io` | `dr4` | Three-tier ESA Gaia DR4 Parquet & epoch data store (`bundle`, live CDN77 `O(log N)` HTTP-Range, 4-level pruned `local-nas`) with exact `source_id >> 35` HEALPix routing. |
| [`packages/gaia-dr4-epochs`](packages/gaia-dr4-epochs/) | `gaia-dr4-epochs` | — | Pure NumPy/SciPy raw AGIS along-scan 5p/7p WLS, Student-$t$ ($\nu=4$) outlier excess, scan-angle blending, and Schur-complement Fisher sensitivity kernels. |
| [`packages/gaia-dr4-wb`](packages/gaia-dr4-wb/) | `gaia-dr4-wb` | `wb` | Gaia DR4 wide-binary gravity & orbital population inference: 3D dust, pluggable mass relations, $C^2$ 6D cubic B-spline likelihoods, `meganuts` megakernel backend, and deterministic synthesis. |

---

## Quickstart

```bash
# Install all workspace packages + dev tools (Python >= 3.12, uv)
uv sync --all-packages --extra dev

# Run lint, format check, full test suite, CLI smoke tests, and wheel builds
make check

# Machine-readable CLI self-discovery
uv run meganuts info --json
uv run dr4 describe --json
uv run wb describe --json
```

---

## Design Principles

1. **Silicon-first, verified-posterior-always:** Optimize down to L1/L2 cache locality, Morton ordering, active-tile pre-contraction, and persistent CUDA megakernels—while enforcing fail-closed equivalence (`R̂ <= 1.01` for 5-gate equivalence, `R̂ <= 1.015` for production `ConvergenceGate`, `0` divergences, `C2ST AUC < 0.52`).
2. **Zero data or binaries in git:** Never commit `.parquet`, `.npz`, `.h5`, `.fits`, `.so`, `.o`, or `.ptx` files. Compile native kernels on demand and fetch survey data via checksummed stores.
3. **Agent-native ergonomics:** Every package ships a `README.md`, concise `AGENTS.md` contract, drop-in `skills/<pkg>/SKILL.md` playbook, PEP 561 `py.typed` marker, and structured `--json` CLI envelopes with deterministic exit codes (`0, 2, 3, 4, 5`).

---

## Documentation & Guides
- Changelog: [`CHANGELOG.md`](CHANGELOG.md)
- Monorepo Agent Contract: [`AGENTS.md`](AGENTS.md)
- Contributing & Standards: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Modal Cloud GPU Runners: [`runners/modal/README.md`](runners/modal/README.md)
- **Published Paper Replications (100% Public Data, No NAS):** [`replications/README.md`](replications/README.md)
  - Banik & Zhao (2018, Table 3) & Milgrom (2010) QUMOND / 3D nonlinear AQUAL PDE benchmark (`0.000%–0.005%` match): [`replications/banik_zhao_2018/`](replications/banik_zhao_2018/) ([`docs/external-mond-benchmark.md`](docs/external-mond-benchmark.md))
  - Hwang, Ting & Zakamska (2022, MNRAS 512, 3383) & Hwang et al. (2022, ApJL 933, L32) wide-binary eccentricity & twin-binary replication (`N = 77,487`, `10.3×–123.5×` A100 ESS/s vs. `BlackJAX`/`NumPyro`, 5-gate equivalence): [`replications/hwang_2022_eccentricity/`](replications/hwang_2022_eccentricity/)
  - Banik et al. (2024, MNRAS 527, 4573) vs. Chae (2023, ApJ 952, 128; 2024, ApJ 960, 114; corrected Zenodo `10986733` & `10062232`) common-likelihood Gaia DR3 cut-sensitivity study + clean binary-only 3D AQUAL-MLS positive/negative controls: [`replications/dr3_banik24_vs_chae24/`](replications/dr3_banik24_vs_chae24/)
- Gaia DR4 Raw-CCD & Epoch RVS Instrumental Systematics: [`docs/gaia-dr4-epoch-systematics.md`](docs/gaia-dr4-epoch-systematics.md)
- Scientific & Bayesian HPC Credibility Checklist: [`docs/credibility-and-validation-checklist.md`](docs/credibility-and-validation-checklist.md)
- Gaia DR4 End-to-End Reproducibility Roadmap: [`docs/dr4-reproducibility-plan.md`](docs/dr4-reproducibility-plan.md)

---

## Acknowledgements

This work makes use of data from the European Space Agency (ESA) mission [Gaia](https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium ([DPAC](https://www.cosmos.esa.int/web/gaia/dpac/consortium)). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the Gaia Multilateral Agreement. Public Gaia eDR3 and DR3 replication studies additionally use catalogs published by El-Badry, Rix & Heintz (2021, VizieR `J/MNRAS/506/2269`) and Chae (2024, Zenodo `10986733` & `10062232`).

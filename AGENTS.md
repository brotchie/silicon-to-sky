# `silicon-to-sky` — Monorepo Agent Contract

`silicon-to-sky` is a `uv` workspace of composable, GPU-accelerated astronomy, astrophysics, and Bayesian inference packages under `packages/`.

## Package Dependency DAG

- `packages/meganuts` (`meganuts` CLI, `import meganuts`): Domain-agnostic header-only persistent CUDA & C++17 megakernel NUTS engine (`<meganuts/meganuts.cuh>`), `ptxas` telemetry parser, Morton sorting, MAP+Hessian whitening, and fail-closed 5-gate equivalence verifier.
- `packages/gaia-dr4-io` (`dr4` CLI, `import gaia_dr4_io`): Three-tier `DR4Store` (`bundle` / `cdn-range` / `local-nas`), exact `source_id >> 35` HEALPix quadtree routing, 4-level pruned PyArrow epoch reader, and MD5-verified mirror planner.
- `packages/gaia-dr4-epochs` (`import gaia_dr4_epochs`, depends on `gaia-dr4-io`): Pure NumPy/SciPy (zero JAX) raw AGIS along-scan 5p/7p WLS, Student-$t$ ($\nu=4$) excess, RVS transit kernels, and Schur-complement Fisher sensitivity curves.
- `packages/gaia-dr4-wb` (`wb` CLI, `import gaia_dr4_wb`, depends on `gaia-dr4-io`, `gaia-dr4-epochs`, `meganuts`): Wide-binary gravity & orbital population inference (3D dust, pluggable mass relations, 6D $C^2$ cubic B-spline + Polar-Harmonic + Exact 3D likelihoods, `meganuts` megakernel backend, and deterministic offline synthesis).

## Quick Commands

```bash
uv sync --all-packages --extra dev
make check
```

## Non-Negotiable Invariants

1. **Zero data or compiled binaries in git:** Never commit `.parquet`, `.npz`, `.h5`, `.fits`, `.so`, `.o`, `.ptx`, or raw survey caches.
2. **Fail-closed convergence & equivalence:** Never promote a fit failing `max_rhat <= 1.015`, `min_ess_bulk >= 400`, `n_divergences == 0` (or `psis_khat < 0.50` for IS), or a GPU speedup failing 5-gate posterior equivalence.
3. **Structured `--json` CLIs:** Every `dr4`, `wb`, and `meganuts` command supports `--json` with deterministic exit codes (`0` OK, `2` usage/schema, `3` gate failed, `4` budget guard, `5` missing data/backend).
4. **Read package-local `AGENTS.md` and `skills/*/SKILL.md`** before modifying any package under `packages/`.

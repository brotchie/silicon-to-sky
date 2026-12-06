# Contributing to `silicon-to-sky`

`silicon-to-sky` is a `uv` workspace of composable, GPU-accelerated astronomy, astrophysics, and Bayesian inference packages.

## Quick Setup

```bash
uv sync --all-packages --extra dev
make check
```

## Standards

1. **Zero data or compiled binaries in git:** Never commit `.parquet`, `.npz`, `.h5`, `.fits`, `.so`, `.o`, `.ptx`, or raw survey caches.
2. **Formatting & Linting:** All Python code must pass `uv run ruff check packages/` and `uv run ruff format --check packages/`.
3. **Fail-closed verification:** Every numerical kernel or sampler change must pass local CPU oracle/parity/contract tests (`make test`) before touching cloud GPUs, and any GPU acceleration must pass 5-gate posterior equivalence (`meganuts.verify`).
4. **Package modularity:** Every package under `packages/` must carry a `README.md`, `AGENTS.md`, `skills/<pkg>/SKILL.md`, `py.typed`, and self-contained tests with zero external repo dependencies.

# Replication: Hwang, Ting & Zakamska (2022) & Hwang et al. (2022) Gaia eDR3 Wide-Binary Eccentricity & Twins

100% public-data (**no NAS required**) replication of:
1. **Hwang, Ting & Zakamska (2022, MNRAS 512, 3383; arXiv:2111.01789)** — `Table 1` across 8 separation bins (`N = 77,487` public El-Badry+21 Gaia eDR3 binaries, exact `diff = 0` bin counts) and `Eq. 29` continuous unbinned separation curve.
2. **Hwang, El-Badry, Rix, Hamilton, Ting & Zakamska (2022, ApJL 933, L32; arXiv:2205.05690)** — wide twin binaries (`400–1000 AU`, $|\Delta G| < 0.25$, `N = 2,029`).

Because these three models are **100% standalone `<meganuts/meganuts.cuh>` CUDA & C++17 megakernels** with zero dependency on `gaia-dr4-wb`, their implementation lives directly inside `meganuts` as its flagship astrophysics example:

- **Full write-up, tables, `ptxas` telemetry & 5-gate equivalence:** [`packages/meganuts/examples/04_hwang22_wide_binary_eccentricity/README.md`](../../packages/meganuts/examples/04_hwang22_wide_binary_eccentricity/README.md)
- **Standalone CUDA/C++17 megakernels (`0/0 B` spills):** [`packages/meganuts/examples/04_hwang22_wide_binary_eccentricity/model.cuh`](../../packages/meganuts/examples/04_hwang22_wide_binary_eccentricity/model.cuh)
- **Modal A100-40GB runner:** [`runners/modal/run_hwang22_benchmark.py`](../../runners/modal/run_hwang22_benchmark.py)

## Reproduce

```bash
# Local CPU Tier-0 oracles, Gate-1 (<1e-10), FD gradients, and synthetic recovery ($0, ~5s)
uv run python packages/meganuts/examples/04_hwang22_wide_binary_eccentricity/reproduce_hwang22.py --mode verify

# Full NVIDIA A100-40GB head-to-head vs. BlackJAX & NumPyro (~$0.15)
modal run runners/modal/run_hwang22_benchmark.py --out-json outputs/hwang22_a100.json
```

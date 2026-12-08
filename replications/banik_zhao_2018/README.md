# Replication: Banik & Zhao (2018) & Milgrom (2010) QUMOND / 3D AQUAL Benchmarks

External PDE benchmark reproducing:
1. **Banik & Zhao (2018, MNRAS 480, 2660, Table 3)** — angle-averaged asymptotic gravity boost factor $\eta$ at Galactic external field $g_{\mathrm{ext}} = 1.785\,a_0$ across all three MOND interpolating functions (`standard`, `simple`, `mls`) for both QUMOND and nonlinear 3D AQUAL (`0.000%–0.005%` agreement).
2. **Milgrom (2010, MNRAS 403, 886, Eq. 57)** — exact analytic deep-EFE potential & acceleration (`4 × 10^-6` agreement).
3. **Chae & Milgrom (2022, ApJ 928, 24)** — verification that nonlinear 3D AQUAL is systematically `~1.3%` softer than QUMOND in the deep-EFE wide-binary regime.

Full comparison tables and methodology are documented in [`docs/external-mond-benchmark.md`](../../docs/external-mond-benchmark.md), and continuously verified in CI via `test_banik_zhao_2018_table3_external_benchmark` in [`packages/gaia-dr4-wb/tests/test_mond_sim_oracle.py`](../../packages/gaia-dr4-wb/tests/test_mond_sim_oracle.py).

## Reproduce (`$0`, `~3 s` local CPU)

```bash
uv run python replications/banik_zhao_2018/reproduce_banik_zhao_2018.py
```

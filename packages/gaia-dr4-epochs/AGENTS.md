# `packages/gaia-dr4-epochs` — Agent Contract

This package provides pure NumPy/SciPy (zero JAX, zero GPU) per-transit Gaia DR4 raw AGIS along-scan (AL) astrometry and RVS radial-velocity statistical kernels, Student-$t$ ($\nu = 4$) IRLS estimators, Schur-complement Fisher sensitivity curves, and checkpointed batch extractors over any `DR4Store`.

## Non-Negotiable Rules for Agents

1. **Exact Gaia DR4 reference epoch & unit constants:**
   - Always import `GAIA_DR4_REF_EPOCH_JD = 2457936.875` (J2017.5 TCB), `REF_EPOCH_DAY = 2739.375` (days since J2010.0 TCB), `DAYS_PER_YEAR = 365.25`, and `NS_PER_DAY = 86_400.0e9` from `gaia_dr4_epochs.constants`.
2. **Strict per-transit bitmask & NaN hygiene:**
   - In `fit_rv_epochs`, preserve strictly clean (`invalid_reason == 0`) transits by default (rejecting `bit 9 = 512` `RV_BIT_OUTLIER_PROB` unless `allow_bit9_outlier=True` is requested for diagnostics, and always rejecting `bit 62` `1 << 62` unreliable epochs and `|rv| >= 350 km/s` glitches). Never silently coerce `NaN` or non-positive uncertainties to zero.
3. **Bit-exact analytical WLS, Student-$t_4$, and Schur-complement Fisher matrices:**
   - Preserve exact 5-parameter (`s, c, pf, dt*s, dt*c`) and 7-parameter (`+ 0.5 dt^2 s, 0.5 dt^2 c`) AL design matrices, Student-$t$ ($\nu = 4$) IRLS weights, $2\psi$ scan-angle harmonic diagnostics, and marginalized Schur-complement Fisher sensitivity `S(P) = H_oo - H_o5 G_5^{-1} H_o5^T` verified against `test_exact_parity_with_legacy_stage2_kernels`.
4. **Offline synthetic injection-recovery oracle (`$0`):**
   - Any modification to `astrometry_kernels.py`, `rvs_kernels.py`, or `extract.py` must pass `uv run pytest packages/gaia-dr4-epochs -v` (including `oracle` and `parity` markers) locally with zero network or NAS access.

## Full Guides
- Package Overview & Output Metric Reference: [`README.md`](README.md)
- Drop-in Agent Skill: [`skills/gaia-dr4-epochs/SKILL.md`](skills/gaia-dr4-epochs/SKILL.md)

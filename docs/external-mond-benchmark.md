# External Published MOND Benchmark Reproduction

Independent validation of `gaia_dr4_wb.physics.mond_pde` (spectral axisymmetric QUMOND & nonlinear AQUAL PDE solvers) and `gaia_dr4_wb.likelihood.orbit_sim_jax` (4th-order log-Hamiltonian Sundman–Yoshida 3D orbit integrator) against published literature benchmarks.

Reproduce all tables locally on CPU (`$0`, `~15s`):

```bash
uv run python replications/banik_zhao_2018/reproduce_banik_zhao_2018.py
```

---

## 1. Banik & Zhao (2018, MNRAS 480, 2660, Table 3) & Milgrom (2010, Eq. 57)

At the Solar-circle Galactic external field $g_{\mathrm{ext}} = 1.785\,a_0$ ($v_{c,\odot} = 232.8\text{ km s}^{-1}$, $R_0 = 8.2\text{ kpc}$, McMillan 2017), Banik & Zhao (2018, Table 3) report exact asymptotic angle-averaged gravity boosts $\eta = \frac{1}{2}\int_{-1}^{1} \frac{g_r(r,\mu)}{g_{N,r}(r)}\,d\mu$ for all three standard interpolating functions (`Standard`, `Simple`, `MLS`) under both **QUMOND** (Eq. 16 / Milgrom 2010 Eq. 57: $\eta = \nu_{\mathrm{ext}}(1 + K_0/3)$) and **nonlinear AQUAL** (Eq. 35: $\eta = \frac{\tan^{-1}\sqrt{L_0}}{\mu_{\mathrm{ext}}\sqrt{L_0}}$).

Evaluating our independent 2D spectral PDE solutions (`mond_pde.py`, standard dominant-mass axisymmetric one-body MOND approximation; Banik & Zhao 2018, §7.3) at $r = 12\,r_M$ ($a_N / a_0 = 0.0069 \ll g_{\mathrm{ext}}/a_0$) via 32-point Gauss–Legendre quadrature reproduces **all 9 published entries to `0.000% – 0.005%` (within 1 ULP in the 4th decimal place)**:

| Interpolating Function | Formulation | $\nu_{\mathrm{ext}}$ (Ours) | $\nu_{\mathrm{ext}}$ (BZ18 Table 3) | $\eta_{\mathrm{PDE}}$ ($r=12\,r_M$) | $\eta$ (BZ18 Table 3) | Rel. Error | $g_{\mathrm{pol}}/g_{\mathrm{eq}}$ (PDE) | $g_{\mathrm{pol}}/g_{\mathrm{eq}}$ (Analytic) | PDE Residual |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard` | QUMOND | `1.1462` | `1.1462` | **`1.0726`** | `1.0726` | **`0.003%`** | `1.1044` | `1.1067` | `0.00e+00` |
| `standard` | AQUAL | `1.1462` | `1.1462` | **`1.0662`** | `1.0661` | **`0.005%`** | `1.1107` | `1.1130` | `2.17e-09` |
| `simple` | QUMOND | `1.5602` | `1.5602` | **`1.4228`** | `1.4228` | **`0.001%`** | `1.1479` | `1.1522` | `0.00e+00` |
| `simple` | AQUAL | `1.5602` | `1.5602` | **`1.4056`** | `1.4056` | **`0.000%`** | `1.1617` | `1.1658` | `9.51e-10` |
| `mls` | QUMOND | `1.5081` | `1.5081` | **`1.3691`** | `1.3692` | **`0.004%`** | `1.1559` | `1.1604` | `0.00e+00` |
| `mls` | AQUAL | `1.5081` | `1.5081` | **`1.3508`** | `1.3508` | **`0.002%`** | `1.1714` | `1.1756` | `1.46e-09` |

All 6 entries are enforced as automated regression gates in `packages/gaia-dr4-wb/tests/test_mond_sim_oracle.py` (`< 0.05%` tolerance).

---

## 2. Banik & Zhao (2018, Fig. 1) — Radial Transition $\eta(r/r_M)$ & AQUAL vs. QUMOND Softening

Evaluating $\eta(r)$ from the inner Newtonian core ($r = 0.10\,r_M$, $a_N = 100\,a_0$) across the MOND transition ($r = r_M$, $a_N = a_0$) into the deep-EFE plateau ($r = 10\,r_M$, $a_N = 0.01\,a_0$) at $g_{\mathrm{ext}} = 1.785\,a_0$:

| $r / r_M$ | $a_N / a_0$ | QUMOND-Simple | AQUAL-Simple | QUMOND-MLS | AQUAL-MLS | `(AQUAL - QUMOND) / QUMOND` (MLS) |
|---:|---:|---:|---:|---:|---:|---:|
| `0.10` | `100.000` | `1.0099` | `1.0099` | `1.0000` | `1.0000` | `+0.00%` |
| `0.25` | `16.000` | `1.0590` | `1.0589` | `1.0187` | `1.0186` | `-0.01%` |
| `0.50` | `4.000` | `1.2019` | `1.1984` | `1.1509` | `1.1471` | `-0.33%` |
| `0.75` | `1.778` | `1.3517` | `1.3372` | `1.3027` | `1.2861` | `-1.27%` |
| `1.00` | `1.000` | `1.4121` | `1.3849` | `1.3588` | `1.3298` | **`-2.13%`** |
| `1.50` | `0.444` | `1.4210` | `1.3982` | `1.3674` | `1.3431` | `-1.78%` |
| `2.00` | `0.250` | `1.4223` | `1.4019` | `1.3686` | `1.3470` | `-1.58%` |
| `3.00` | `0.111` | `1.4227` | `1.4043` | `1.3690` | `1.3494` | `-1.43%` |
| `5.00` | `0.040` | `1.4228` | `1.4053` | `1.3691` | `1.3505` | `-1.36%` |
| `10.00` | `0.010` | `1.4228` | `1.4056` | `1.3691` | `1.3508` | **`-1.34%`** |

Nonlinear AQUAL is systematically softer than QUMOND across the transition, peaking at **`-2.13%`** at $r = r_M$ and asymptoting to **`-1.34%`** in deep EFE — consistent with Chae & Milgrom (2022, ApJ 928, 24) and Banik & Zhao (2018, Sec. 7.2).

---

## 3. Banik et al. (2024, Table 4) & Full 3D Sundman–Yoshida Orbit Benchmarks

Integrating `4,096` isotropic 3D orbits (`e ∈ [0.005, 0.995]`, 7D Sobol QMC phase-randomized) per shell at $g_{\mathrm{ext}} = 1.785\,a_0$ yields the sky-projected effective gravity boost $g_{\mathrm{eff,3D}} \equiv (\langle\tilde{v}\rangle_{\mathrm{MOND}} / \langle\tilde{v}\rangle_{\mathrm{Newton}})^2$:

| $a / r_M$ | $a_N / a_0$ | Newton $\langle\tilde{v}\rangle$ | QUMOND-Simple $g_{\mathrm{eff,3D}}$ | QUMOND-MLS $g_{\mathrm{eff,3D}}$ | AQUAL-MLS $g_{\mathrm{eff,3D}}$ | MI-MOND $g_{\mathrm{eff,3D}}$ |
|---:|---:|---:|---:|---:|---:|---:|
| `0.178` | `31.56` | `0.6035` | `1.0419` | `1.0139` | `1.0137` | `1.0135` |
| `0.562` | `3.17` | `0.6035` | `1.2329` | `1.1983` | `1.1902` | `1.1888` |
| `1.000` | `1.00` | `0.6035` | `1.3286` | `1.2819` | `1.2619` | `1.3353` |
| `1.778` | `0.32` | `0.6035` | `1.3693` | `1.3171` | `1.2984` | `1.4287` |
| `3.162` | `0.10` | `0.6035` | `1.3805` | `1.3287` | `1.3119` | `1.4659` |
| `5.623` | `0.032` | `0.6035` | `1.3818` | `1.3308` | `1.3125` | `1.4783` |

### Key Cross-Checks Against Published Literature
1. **Banik et al. (2024, MNRAS 527, 4573, Table 4) — `MLS` vs. `Simple` equivalent $\alpha_{\mathrm{grav}}$ (`0.88`):**
   - From our spectral PDE $\frac{\sqrt{\eta_{\mathrm{MLS,PDE}}} - 1}{\sqrt{\eta_{\mathrm{Simple,PDE}}} - 1}$: **`0.8821`** (analytic `BZ18_TABLE3` reference: `0.8824`)
   - From full 3D orbital $\frac{\langle\tilde{v}\rangle_{\mathrm{MLS}}/\langle\tilde{v}\rangle_N - 1}{\langle\tilde{v}\rangle_{\mathrm{Simple}}/\langle\tilde{v}\rangle_N - 1}$: **`0.8752`** (published Table 4: **`0.88`**)
2. **Banik & Zhao (2018, Sec. 4) — Maximum sky-projected velocity envelope:**
   - Newton (`e <= 0.995`): `v_max = 1.3993` (analytic escape envelope $\sqrt{2} = 1.4142$).
   - QUMOND-Simple at $a = 20\,r_M$: **`v_max = 1.6946`** (Banik & Zhao 2018, p. 11: **`1.68`**).
3. **Why full 3D time-averaged $g_{\mathrm{eff,3D}}$ (`1.382`) is ~2.9% softer than static angle-averaged $\eta$ (`1.423`):**
   - In the prolate deep-EFE potential $\Phi(r,\theta) = -\frac{\nu_{\mathrm{ext}}}{r}(1 + \frac{K_0}{2}\sin^2\theta)$ ($K_0 < 0$), the well is deeper along the poles ($\theta = 0, \pi$) and shallower in the equatorial plane ($\theta = \pi/2$). By energy conservation, stars move faster through the deeper polar regions and spend **more time** ($dt \propto d\theta / v(\theta)$) in the shallower equatorial regions, so the time-averaged speed squared is strictly smaller than the geometric angle average by Cauchy–Schwarz. This genuine 3D non-Keplerian dynamical effect cannot be captured by static scalar boost templates.
4. **Galactic-Center Quadrupole Orientation Split ($\langle\tilde{v}\rangle_{\parallel} / \langle\tilde{v}\rangle_{\perp}$ at $a = 5.623\,r_M$, $|\cos\psi_{\mathrm{GC}}| > 1/\sqrt{2}$ vs. $\le 1/\sqrt{2}$):**
   - `newton` (null control): **`+0.07%`**
   - `mi_mond` (isotropic null control): **`-0.22%`**
   - `qumond_simple`: **`+2.99%`**
   - `qumond_mls`: **`+3.13%`**
   - `aqual_mls`: **`+3.33%`**

---

## Primary References
- Banik, I., & Zhao, H. (2018), *MNRAS*, 480, 2660 (`arXiv:1805.12273`) — Table 3, Eqs. 14–16, Eqs. 31–35, Fig. 1.
- Banik, I., Pittordis, C., Sutherland, W., et al. (2024), *MNRAS*, 527, 4573 (`doi:10.1093/mnras/stad3393`) — Section 2.2 ($g_e = 1.785\,a_0$), Table 4 (`0.88`).
- Chae, K.-H., & Milgrom, M. (2022), *ApJ*, 928, 24 — Numerical AQUAL vs. QUMOND external field solutions.
- Milgrom, M. (2010), *MNRAS*, 403, 886 (`arXiv:0912.2678`) — QUMOND formulation & Eq. 57 deep-EFE effective mass.

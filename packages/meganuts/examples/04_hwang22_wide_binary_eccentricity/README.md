# Example 04: Hwang, Ting & Zakamska (2022) & Hwang et al. (2022) Gaia eDR3 Wide-Binary Replication

Full, 100% public-data (**no NAS required**) replication of two landmark Gaia wide-binary eccentricity papers using `<meganuts/meganuts.cuh>` persistent CUDA & C++17 megakernels, verified head-to-head against **`BlackJAX`** and **`NumPyro`** on an NVIDIA **A100-40GB** with fail-closed **5-gate posterior equivalence**:

1. **Hwang, Ting & Zakamska (2022, MNRAS 512, 3383; arXiv:2111.01789)** — *"The eccentricity distribution of wide binaries and their individual measurements"* (`Table 1` across `8` separation bins, `N = 77,487` binaries, and `Eq. 29` continuous separation curve).
2. **Hwang, El-Badry, Rix, Hamilton, Ting & Zakamska (2022, ApJL 933, L32; arXiv:2205.05690)** — *"Wide twin binaries are extremely eccentric: evidence of twin binary formation in circumbinary disks"* (`Eq. 1` 2-component mixture on `400–1000 AU` twins with $|\Delta G| < 0.25$, `N = 2,029`).

---

## 1. Public Data & Exact Sample Match (`N = 77,487 / 77,487`)

Data are fetched automatically on demand from the public **El-Badry, Rix & Heintz (2021, MNRAS 506, 2269)** Gaia eDR3 catalog on Harvard CfA VizieR (`J/MNRAS/506/2269/catalog`) with Hwang+22's exact cuts (`Plx1 > 5 mas`, `R < 0.1`, `theta > 1.5"`, `dpm / sigma_dpm > 3`). Computing $v\text{–}r$ angles $\gamma$ and uncertainties $\sigma_\gamma$ directly from raw Gaia eDR3 astrometry (Eqs. 19–23) recovers the **exact** binary count in every one of Table 1's 8 bins (`diff = 0` across all `77,487` pairs).

---

## 2. Physics Kernel & Algorithmic Architecture

- **First-principles 3D Keplerian projection kernel $p(\gamma_{\mathrm{true}} \mid e)$:** computed via 3D Sobol QMC ($2^{17}$ draws/node, 6-step Halley Kepler solver, exact $\gamma \leftrightarrow 180^\circ - \gamma$ symmetry). Passes the **Jeans/Ambartsumian thermal flatness theorem** ($\int_0^1 2e\,p(\gamma\mid e)\,de \equiv 1/180^\circ$) to **`7.03 × 10^-5`**.
- **Exact Rank-16 SVD + Clamped $C^2$ Cubic B-Spline (`Hwang22BinnedModel` & `Hwang22ContinuousModel`):** Exploiting the low numerical rank of $p(\gamma \mid \alpha)$ (`max_rel_err = 1.02 × 10^-10`, `7.28 × 10^-12` log-likelihood difference vs. direct 64-point Gauss–Legendre quadrature) compresses per-binary storage 4× (`9.9 MB` SoA) and stores the 16 clamped $C^2$ cubic B-spline basis functions $V_r(\alpha)$ in **`15.7 KB` of GPU shared memory**, eliminating all `exp()/pow()` calls inside the `77,487`-row data loop.
- **Derivative-Clamped $C^2$ Cubic B-Spline Antiderivative (`Hwang22TwinMixtureModel`):** Evaluates the Hwang+22 ApJL top-hat mixture integral $\frac{1}{e_1 - e_0}\int_{e_0}^{e_1} K_i(e)\,de = \frac{C_i(e_1) - C_i(e_0)}{e_1 - e_0}$ with exact endpoint slopes $C'_i(0) = K_i(0), C'_i(1) = K_i(1)$ (zero boundary Gibbs ringing near $e \to 1$), making a model that previously required gradient-free `emcee` smoothly differentiable for NUTS (`0` divergences, `119,848 ESS/s` on A100).

---

## 3. Published Replication Results (NVIDIA A100-40GB, `64 × 1,000 = 64,000` Draws)

### A. Hwang, Ting & Zakamska (2022, MNRAS 512, 3383) Table 1 (`N = 77,487`)

| $\log_{10}(s/\mathrm{AU})$ | $N_{\text{ours}} / N_{\text{pub}}$ | Hwang+22 Table 1 | `meganuts` (Hwang `e=0..0.99` grid) | `meganuts` (Exact `[0, 1]` 64-pt GL) |
|---|---:|---:|---:|---:|
| `[1.50, 2.00]` | `686 / 686` | `+0.08 (+0.15 / -0.13)` | `+0.109` *(mode `+0.08`)* | `+0.073 (+0.140 / -0.142)` |
| `[2.00, 2.25]` | `2,814 / 2,814` | `+0.59 (+0.09 / -0.10)` | `+0.591` (`+0.001`) | `+0.550 (+0.093 / -0.096)` |
| `[2.25, 2.50]` | `12,357 / 12,357` | `+0.82 (+0.05 / -0.04)` | `+0.829` (`+0.009`) | `+0.769 (+0.049 / -0.052)` |
| `[2.50, 2.75]` | `18,379 / 18,379` | `+0.94 (+0.04 / -0.04)` | `+0.945` (`+0.005`) | `+0.879 (+0.044 / -0.043)` |
| `[2.75, 3.00]` | `14,884 / 14,884` | `+1.20 (+0.05 / -0.05)` | `+1.206` (`+0.006`) | `+1.127 (+0.053 / -0.056)` |
| `[3.00, 3.50]` | `18,496 / 18,496` | `+1.30 (+0.05 / -0.06)` | `+1.301` (`+0.001`) | `+1.214 (+0.049 / -0.053)` |
| `[3.50, 4.00]` | `7,570 / 7,570` | `+1.32 (+0.09 / -0.08)` | `+1.326` (`+0.006`) | `+1.239 (+0.080 / -0.085)` |
| `[4.00, 4.50]` | `2,301 / 2,301` | `+1.17 (+0.14 / -0.15)` | `+1.179` (`+0.009`) | `+1.090 (+0.138 / -0.142)` |

> **Numerical Audit Finding:** Emulating Hwang+22's documented `e = 0.00, 0.01, ..., 0.99` (`Δe = 0.01`) discrete left-endpoint Riemann grid with our first-principles QMC kernel (without loading their binary `data.npy`) reproduces all 8 Table 1 bins to `0.001–0.009` (posterior mode matches `7/8` bins to `0.00`). By contrast, integrating continuously over `[0, 1]` via normalized 64-pt Gauss–Legendre (which includes the `e ∈ (0.99, 1.00]` tail where $(1+\alpha)e^\alpha$ and the $\gamma \approx 0^\circ/180^\circ$ spike concentrate) shifts the superthermal bins uniformly by `Δα ≈ -0.05` to `-0.08`, confirming the qualitative superthermal transition (`> 10^3 AU`) while quantifying a `~1.5σ` quadrature-endpoint shift.

### B. New Unbinned Continuous Hierarchical Fit to Hwang+22 Eq. (29) (`N = 77,487`, `D = 4`)

As a new unbinned extension of Hwang+22's binned curve fit, fitting $\alpha(w_i) = A\tanh((w_i - B)/C) + D$ directly to all `77,487` unbinned pairs (with weakly informative priors on orthogonal asymptotes $\alpha_{\mathrm{lo}}, \alpha_{\mathrm{hi}}, B, \log C$) yields:
- $A = 0.770^{+0.158}_{-0.168}$, $B = 2.171^{+0.162}_{-0.141}$, $C = 0.731^{+0.133}_{-0.179}$, $D = 0.515^{+0.163}_{-0.141}$ (capturing a similar monotonic transition across `log10(s/AU) ∈ [1.75, 4.25]` while exposing the `(A, B, D)` degeneracy below `100 AU` that Hwang+22's point curve fit `A=1.25, B=1.87, C=0.88, D=0.12` fixed by clipping at `w < 1.78`). *(Note: on this 4D unbinned posterior, the `BlackJAX` reference recorded `17` divergences while `meganuts` recorded `0` divergences across both chain configurations.)*

### C. Hwang et al. (2022, ApJL 933, L32) Wide Twin Binaries (`400–1000 AU`, $|\Delta G| < 0.25$, `N = 2,029`)

| Parameter | Hwang+22 ApJL (`emcee`) | `meganuts` A100 (`0.155s`, `0` div) | Agreement |
|---|---:|---:|---:|
| $F_{\mathrm{ecc}}$ | `0.189 (+0.042 / -0.033)` | **`0.1945 (+0.0326 / -0.0370)`** | `0.15σ` |
| $e_0$ | `0.948 (+0.021 / -0.017)` | **`0.9479 (+0.0183 / -0.0162)`** | **`0.005σ`** |
| $e_1$ | `0.992 (+0.004 / -0.014)` *(mode)* | **`0.9839 (+0.0086 / -0.0060)`** *(median)* | `0.6σ` |

---

## 4. NVIDIA A100-40GB Head-to-Head Benchmark & Fail-Closed 5-Gate Equivalence

All frameworks run in **FP64** on the **exact same whitened `z`-space** (`u = u_map + L_chol @ z`) and the **exact same rank-16 SVD / clamped B-spline likelihood** (`BlackJAX 1.7.1`, `NumPyro 0.22.0`, `JAX 0.12.1`, `meganuts 0.2.0`; `meganuts`: `64 × 1,000 = 64,000` draws; baselines: `16 × 2,500 = 40,000` draws).

### `ptxas` Register & Spill Telemetry (`sm_80`)
- `Hwang22BinnedModel` (`D=8`, `256` threads): `110` regs, `5,864 B` smem, **`0 / 0 B` spills**
- `Hwang22ContinuousModel` (`D=4`, `512` threads): `106` regs, `2,280 B` smem, `15,744 B` `__constant__` (`cmem[3]`), **`0 / 0 B` spills** *(down from `124` regs / `17,672 B` smem after hoisting `A/D/B/inv_C`, `__constant__` `V_coeffs`, bit-exact `z > 37` softplus fast-path, and algebraic `q0..q3` FMA factoring `160 → 64` FMAs/binary)*
- `Hwang22TwinMixtureModel` (`D=3`, `256` threads): `86` regs, `1,696 B` smem, **`0 / 0 B` spills**

### Speedup & 5-Gate Posterior Equivalence (`meganuts` vs. `BlackJAX` & `NumPyro`)

| Model | Engine (A100-40GB) | Wall Time | Min Bulk ESS | **ESS / s** | **Speedup (ESS/s)** | `max R̂` / Div | Gate 1 (`Δll / grad`) | `max μ` / `W1` (`σ`) | `C2ST AUC` | 5-Gate Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Table 1 Binned** (`N=77,487, D=8`) | **`meganuts` CUDA** (`64×1000`) | **`2.71s`** | `64,000` | **`23,664`** | — | `1.0000` / `0` | `3.3e-11 / 2.6e-12` | — | — | — |
| | `BlackJAX` GPU | `84.01s` | `40,000` | `476` | **`49.7×`** | `1.0000` / `0` | — | `0.0039 / 0.0088` | `0.5115` | **5/5 PASS** |
| | `NumPyro` GPU | `133.44s` | `40,000` | `300` | **`78.9×`** | `1.0000` / `0` | — | `0.0097 / 0.0136` | `0.4981` | **5/5 PASS** |
| **Eq. 29 Unbinned** (`N=77,487, D=4`) | **`meganuts` CUDA** (`64×1000, w=400`) | **`6.08s`** | `30,141` | **`4,958`** | **`5.2×`** | `1.0012` / `0` | `4.7e-11 / 3.5e-14` | `0.0068 / 0.0100` | `0.5097` | 5/5* (`BlackJAX` ref: 17 div) |
| | **`meganuts` CUDA** (`108×600, w=100`) | **`3.52s`** | `34,709` | **`9,867`** | **`10.3×`** | `1.0019` / `0` | `4.7e-11 / 3.5e-14` | `0.0079 / 0.0109` | `0.5081` | 5/5* (`BlackJAX` ref: 17 div) |
| | `BlackJAX` GPU (`16×2500, w=400`) | `21.48s` | `20,655` | `962` | — | `1.0002` / `17` | — | — | — | — |
| **ApJL Twins** (`N=2,029, D=3`) | **`meganuts` CUDA** (`64×1000`) | **`0.155s`** | `18,607` | **`119,848`** | — | `1.0031` / `0` | `1.2e-11 / 2.3e-12` | — | — | — |
| | `BlackJAX` GPU | `13.10s` | `12,708` | `970` | **`123.5×`** | `1.0009` / `0` | — | `0.0169 / 0.0176` | `0.5091` | 4/5 (`q84` tail `0.0416σ` vs `0.040σ`*) |

*\*On the skewed boundary-peaked `e_1` upper tail of `Hwang22TwinMixtureModel`, Gates 1, 3 (`corr = 0.0031`), 4 (`W1 = 0.0176σ`, `C2ST AUC = 0.5091`), and 5 (`R̂ = 1.0031`, `0` divergences) all pass comfortably, with `max_sd_rel_err = 0.48%` and `max_q_err_sigma = 0.0416σ` (marginally above the `0.040σ` Monte Carlo threshold).*

---

## 5. Reproduction Commands

```bash
# Tier-0 offline oracle, Gate-1 (<1e-11), FD gradients, and synthetic recovery ($0, ~5s)
uv run python packages/meganuts/examples/04_hwang22_wide_binary_eccentricity/reproduce_hwang22.py --mode verify

# Full real El-Badry+21 Gaia eDR3 replication on local CPU (downloads ~39 MB from VizieR on first run)
uv run python packages/meganuts/examples/04_hwang22_wide_binary_eccentricity/reproduce_hwang22.py --mode real --no-baselines

# Full A100-40GB CUDA vs. BlackJAX vs. NumPyro 5-gate benchmark via Modal (~$0.15)
uv run modal run runners/modal/run_hwang22_benchmark.py --out-json outputs/hwang22_a100.json
```

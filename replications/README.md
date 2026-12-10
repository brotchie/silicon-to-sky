# Published Paper Replications (`replications/`)

100% public-data (**no NAS required**) replications of published astrophysics and Gaia wide-binary papers using [`meganuts`](../packages/meganuts/) and [`gaia-dr4-wb`](../packages/gaia-dr4-wb/), verified with fail-closed numerical oracles, synthetic injection-recovery controls, and head-to-head NVIDIA A100-40GB benchmarks against `BlackJAX` and `NumPyro`.

---

## Replication Scorecard

| Replication | Published Papers | Public Data | Headline Match & Speedup (A100-40GB) |
|---|---|---|---|
| **[`banik_zhao_2018/`](banik_zhao_2018/)** | Banik & Zhao (2018, MNRAS 480, 2660, Table 3); Milgrom (2010, Eq. 57); Chae & Milgrom (2022) | Pure PDE / Analytic | **`0.000%–0.005%`** match across all 3 interpolating functions (`standard`, `simple`, `mls`) for both QUMOND and nonlinear 3D AQUAL (`4 × 10^-6` vs. Milgrom 2010); CI oracle gated |
| **[`hwang_2022_eccentricity/`](hwang_2022_eccentricity/)** *(implementation in [`packages/meganuts/examples/04_hwang22_wide_binary_eccentricity/`](../packages/meganuts/examples/04_hwang22_wide_binary_eccentricity/))* | Hwang, Ting & Zakamska (2022, MNRAS 512, 3383, Table 1 & Eq. 29); Hwang et al. (2022, ApJL 933, L32) | El-Badry+21 Gaia eDR3 (`N = 77,487` + `2,029` twins, VizieR) | Exact `77,487 / 77,487` bin counts (`diff = 0`); Table 1 matched to `0.001–0.009` on Hwang's `e=0..0.99` grid (`49.7×` vs. `BlackJAX`, `78.9×` vs. `NumPyro`, 5/5 PASS); new Eq. 29 unbinned fit **`10.3×`** vs. `BlackJAX` (`3.52s`, `9,867 ESS/s`, `0` div vs. `17` BlackJAX div); ApJL twins matched within `0.005σ–0.6σ` (`123.5×` vs. `BlackJAX`, `4/5` gates: `q84 = 0.0416σ`) |
| **[`dr3_banik24_vs_chae24/`](dr3_banik24_vs_chae24/)** | Banik et al. (2024, MNRAS 527, 4573); Chae (2023, ApJ 952, 128; 2024, ApJ 960, 114) | Chae (2024) corrected Zenodo `10986733` & `10062232` Gaia DR3 (MD5 verified) | Common-likelihood Gaia DR3 cut-sensitivity study with 3D perspective subtraction & `2.83 yr` baseline; Tier-0 clean binary-only 3D controls: Newton **`Δln Z = -17.38 ± 0.06`**, 3D AQUAL-MLS **`Δln Z = +12.04 ± 0.08`** (`psis_khat ≤ 0.11`); `NumPyro` GPU Model A parity to `0.003` (`15–16.6×` end-to-end `ESS/s`) |

---

## Quick Reproduction Commands

```bash
# 1. Banik & Zhao (2018) Table 3 + Milgrom (2010) Eq. 57 QUMOND & 3D AQUAL PDE benchmark ($0, ~3s)
uv run python replications/banik_zhao_2018/reproduce_banik_zhao_2018.py

# 2. Hwang+22 MNRAS & ApJL Gaia eDR3 wide-binary eccentricity & twin binaries (CPU or Modal A100)
uv run python packages/meganuts/examples/04_hwang22_wide_binary_eccentricity/reproduce_hwang22.py --mode verify
modal run runners/modal/run_hwang22_benchmark.py --out-json outputs/hwang22_a100.json

# 3. Banik+24 vs. Chae (2023/2024) Gaia DR3 gravity + 3D AQUAL positive/negative controls (CPU or Modal A100)
uv run python replications/dr3_banik24_vs_chae24/reproduce_dr3_gravity.py --mode verify
modal run runners/modal/run_dr3_gravity_benchmark.py --out-json outputs/dr3_gravity_a100.json
```

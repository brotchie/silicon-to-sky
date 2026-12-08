"""One-command Modal A100 GPU runner for Example 04: Hwang+22 Gaia eDR3 Wide-Binary Replication.

Runs `meganuts` CUDA megakernels head-to-head against `BlackJAX` and `NumPyro` on the full
El-Badry+21 Gaia eDR3 sample (`N = 77,487` Table-1 pairs + `N = 2,029` ApJL twin binaries),
verifying fail-closed 5-gate posterior equivalence (`C2ST AUC < 0.52`).

Usage:
    modal run runners/modal/run_hwang22_benchmark.py --out-json outputs/hwang22_a100.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent

app = modal.App("silicon-to-sky-hwang22-benchmark")

cuda_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("g++", "git")
    .pip_install("uv")
    .run_commands(
        "uv pip install --system 'jax[cuda12]>=0.4.30' 'numpyro>=0.15' 'blackjax>=1.2' 'scipy>=1.13' 'pandas>=2.2'"
    )
)
if modal.is_local():
    cuda_image = cuda_image.add_local_dir(
        str(REPO_ROOT / "packages"), remote_path="/workspace/packages", copy=True
    ).run_commands("uv pip install --system --no-deps /workspace/packages/meganuts")


@app.function(image=cuda_image, gpu="A100-40GB", cpu=4, memory=16384, timeout=600)
def run_hwang22_on_a100(
    n_chains: int = 64,
    n_warmup: int = 400,
    n_samples: int = 1000,
    baseline_chains: int = 16,
    baseline_samples: int = 2500,
) -> dict[str, Any]:
    """Execute Tier-0 verify + full real El-Badry+21 CUDA vs BlackJAX vs NumPyro benchmark on A100."""
    ex_dir = "/workspace/packages/meganuts/examples/04_hwang22_wide_binary_eccentricity"
    if ex_dir not in sys.path:
        sys.path.insert(0, ex_dir)

    import reproduce_hwang22 as h

    # 1. Compile CUDA megakernel and record exact ptxas register/spill telemetry
    _, cuda_build = h.load_cuda_lib()
    # 2. Tier-0 oracle + Gate 1 pointwise verification
    verify_res = h.run_verify_mode()
    # 3. Full real Gaia eDR3 replication + BlackJAX & NumPyro 5-gate head-to-head on A100
    real_res = h.run_real_replication(
        use_cuda=True,
        run_baselines=True,
        n_chains=n_chains,
        n_warmup=n_warmup,
        n_samples=n_samples,
        baseline_chains=baseline_chains,
        baseline_samples=baseline_samples,
    )
    return {
        "gpu": "A100-40GB",
        "cuda_build": cuda_build,
        "verify": verify_res,
        "real": real_res,
    }


@app.local_entrypoint()
def main(
    out_json: str = "",
    n_chains: int = 64,
    n_warmup: int = 400,
    n_samples: int = 1000,
    baseline_chains: int = 16,
    baseline_samples: int = 2500,
) -> None:
    res = run_hwang22_on_a100.remote(
        n_chains=n_chains,
        n_warmup=n_warmup,
        n_samples=n_samples,
        baseline_chains=baseline_chains,
        baseline_samples=baseline_samples,
    )
    real = res["real"]
    print("=== A100 CUDA Build (ptxas) ===")
    for k in res["cuda_build"]["kernels"]:
        print(
            f"  {k['entry_name'][:55]:55s} | regs={k['registers']} | smem={k['smem_bytes']} B | "
            f"spills={k['spill_stores_bytes']}/{k['spill_loads_bytes']} B"
        )
    print("\n=== Hwang+22 Table 1 (N=77,487 Gaia eDR3 Wide Binaries, A100) ===")
    for r in real["table1"]["rows"]:
        print(
            f"  {r['bin']} (N={r['n_ours']:5d}/{r['n_pub']:5d}): "
            f"hwang_grid={r['alpha_hwang_grid']:+.3f} (diff={r['diff_hwang_grid']:+.3f}) | "
            f"exact_gl={r['alpha_exact_gl']:+.3f} (+{r['err_hi_exact_gl']:.3f}/-{r['err_lo_exact_gl']:.3f}) | "
            f"pub={r['alpha_pub']:+.2f}"
        )
    print(
        f"  meganuts A100: {real['table1']['sec']}s | ESS={real['table1']['min_ess_bulk']} "
        f"({real['table1']['ess_per_sec']} ESS/s) | Rhat={real['table1']['max_rhat']} | div={real['table1']['n_div']}"
    )
    print("\n=== Hwang+22 Eq. (29) Unbinned Continuous (N=77,487, A100) ===")
    for k, v in real["continuous_eq29"]["params"].items():
        print(f"  {k}: ours={v['ours']:.3f} (+{v['err_hi']:.3f}/-{v['err_lo']:.3f}) | pub={v['pub_point']:.2f}")
    print(
        f"  meganuts A100: {real['continuous_eq29']['sec']}s | ESS={real['continuous_eq29']['min_ess_bulk']} "
        f"({real['continuous_eq29']['ess_per_sec']} ESS/s) | Rhat={real['continuous_eq29']['max_rhat']} | div={real['continuous_eq29']['n_div']}"
    )
    print("\n=== Hwang+22 ApJL 933, L32 Wide Twin Binaries (400-1000 AU, N=2,029, A100) ===")
    for k, v in real["twins_apjl"]["mixture"].items():
        print(
            f"  {k:5s}: ours={v['ours']:.4f} (+{v['err_hi']:.4f}/-{v['err_lo']:.4f}) | pub={v['pub']:.3f} (+{v['pub_hi']:.3f}/-{v['pub_lo']:.3f})"
        )
    print(
        f"  meganuts A100: {real['twins_apjl']['sec']}s | ESS={real['twins_apjl']['min_ess_bulk']} "
        f"({real['twins_apjl']['ess_per_sec']} ESS/s) | Rhat={real['twins_apjl']['max_rhat']} | div={real['twins_apjl']['n_div']}"
    )
    print("\n=== Head-to-Head A100 Baselines & Fail-Closed 5-Gate Equivalence ===")
    for k, v in real["baselines"].items():
        g_key = [gk for gk in v if gk.startswith("5gate_")][0]
        g = v[g_key]
        print(
            f"  {k:22s}: {v['sec']:6.2f}s | {v['ess_per_sec']:8.1f} ESS/s | Rhat={v['max_rhat']} | div={v['n_div']} | "
            f"5-gate={g['all_5_gates_pass']} (mu={g['gate2_marginals']['max_mu_err_sigma']}, "
            f"W1={g['gate4_joint']['max_w1_sigma']}, AUC={g['gate4_joint']['c2st_auc']})"
        )

    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved full JSON results to {p}")

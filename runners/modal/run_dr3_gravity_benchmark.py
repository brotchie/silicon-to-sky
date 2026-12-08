"""One-command Modal A100 GPU runner for Banik+24 vs. Chae (2023/2024) Gaia DR3 Replication.

Fans out all 4 public Gaia DR3 Zenodo samples in parallel across 4 A100-40GB containers (~2.5 min wall
time), running 6D V5.5 (`alpha_grav`) + 7D full 3D non-Keplerian (`newton`, `qumond_mls`, `aqual_mls`)
CUDA megakernels plus head-to-head NumPyro GPU baselines, saving atomic JSON BEFORE printing.

Usage:
    uv run modal run runners/modal/run_dr3_gravity_benchmark.py --out-json outputs/dr3_gravity_a100.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent

app = modal.App("silicon-to-sky-dr3-banik-chae")

cuda_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("g++", "git")
    .pip_install("uv")
    .run_commands(
        "uv pip install --system "
        "'jax[cuda12]>=0.4.30' "
        "'numpyro>=0.15' "
        "'scipy>=1.13' "
        "'pandas>=2.2' "
        "'pydantic>=2.7' "
        "'pyarrow>=16.0' "
        "'typer>=0.12' "
        "'duckdb>=1.0'"
    )
)
if modal.is_local():
    cuda_image = (
        cuda_image.add_local_dir(str(REPO_ROOT / "packages"), remote_path="/workspace/packages", copy=True)
        .add_local_dir(str(REPO_ROOT / "replications"), remote_path="/workspace/replications", copy=True)
        .run_commands(
            "uv pip install --system "
            "/workspace/packages/meganuts "
            "/workspace/packages/gaia-dr4-io "
            "/workspace/packages/gaia-dr4-epochs "
            "/workspace/packages/gaia-dr4-wb"
        )
    )

SAMPLE_ORDER = ("banik24_2_30kau", "banik24_anchor", "chae23_main", "chae24_purewb")


@app.function(image=cuda_image, gpu="A100-40GB", cpu=4, memory=16384, timeout=600)
def run_one_dr3_sample_on_a100(sample_name: str) -> dict[str, Any]:
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    ex_dir = "/workspace/replications/dr3_banik24_vs_chae24"
    if ex_dir not in sys.path:
        sys.path.insert(0, ex_dir)

    import reproduce_dr3_gravity as dr3

    return dr3.run_real_dr3_replication(
        use_cuda=True,
        run_numpyro_baseline=True,
        only_samples=[sample_name],
    )


@app.local_entrypoint()
def main(out_json: str = "") -> None:
    merged_samples: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    for part in run_one_dr3_sample_on_a100.map(list(SAMPLE_ORDER)):
        if not meta:
            meta = {k: v for k, v in part.items() if k != "samples"}
        merged_samples.update(part["samples"])

    res: dict[str, Any] = {
        "gpu": "A100-40GB",
        "real": {**meta, "samples": {k: merged_samples[k] for k in SAMPLE_ORDER if k in merged_samples}},
    }

    # Always persist JSON FIRST before any formatted printing!
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        tmp.replace(p)
        print(f"Saved full JSON results to {p}\n")

    print("=== Real Gaia DR3 Side-by-Side (Banik+24 vs. Chae 2023/2024, A100-40GB) ===")
    for sname, s in res["real"]["samples"].items():
        ma = s["models"]["model_a_alpha_grav"]
        ag = ma["params"]["alpha_grav"]
        ft = ma["params"]["f_triple_raw"]
        dm = ma["params"]["log10_mass_scale"]
        print(
            f"\n[{sname}] N={s['n_pairs']} | "
            f"alpha_grav={ag['mean']:+.3f} +/- {ag['std']:.3f} | "
            f"f_triple_raw={ft['mean']:.3f} +/- {ft['std']:.3f} | "
            f"log10_mass_scale={dm['mean']:+.3f} | "
            f"{ma['wall_sec']:.2f}s ({ma['ess_per_sec']:.0f} ESS/s, Rhat={ma['max_rhat']}, div={ma['n_div']})"
        )
        print(
            f"  3D Bayes Factors: Delta ln Z(QUMOND-MLS - Newton) = {s['delta_lnz_qumond_minus_newton']:+.2f} | "
            f"Delta ln Z(3D AQUAL-MLS - Newton) = {s['delta_lnz_aqual_minus_newton']:+.2f}"
        )
        if "numpyro_baseline_model_a" in s:
            nb = s["numpyro_baseline_model_a"]
            nb_ag = nb["params"]["alpha_grav"]
            print(
                f"  NumPyro GPU: alpha_grav={nb_ag['mean']:+.3f} +/- {nb_ag['std']:.3f} | "
                f"{nb['wall_sec']:.2f}s ({nb['ess_per_sec']:.1f} ESS/s -> "
                f"{ma['ess_per_sec'] / max(nb['ess_per_sec'], 0.1):.1f}x speedup)"
            )

"""One-command Modal A100/L4 GPU runner for Gaia DR4 wide-binary inference (`meganuts` V5.5 CUDA megakernel).

Example:
    modal run runners/modal/run_dr4_wb.py --suite all --bundle-dir ~/.cache/silicon-to-sky/gaia-dr4-wb --out-dir ./outputs/dr4_wb
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
SPECS_DIR = REPO_ROOT / "packages" / "gaia-dr4-wb" / "specs"

# Modal GPU hourly rates (compute + 4 vCPU + 32/16 GB RAM)
GPU_RATES_USD_HR: dict[str, float] = {
    "A100-80GB": 2.9446,
    "L4": 1.1166,
}

app = modal.App("silicon-to-sky-dr4-wb")

cuda_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("g++", "git")
    .pip_install("uv")
)
if modal.is_local():
    cuda_image = cuda_image.add_local_dir(
        str(REPO_ROOT / "packages"), remote_path="/workspace/packages", copy=True
    ).run_commands(
        "uv pip install --system "
        "/workspace/packages/meganuts "
        "/workspace/packages/gaia-dr4-io "
        "/workspace/packages/gaia-dr4-epochs "
        "'/workspace/packages/gaia-dr4-wb[gpu]' "
        "'jax[cuda12]>=0.4.30'"
    )


def _expand_suite_specs(
    suite: str,
    n_chains: int,
    n_warmup: int,
    n_samples: int,
) -> list[dict[str, Any]]:
    """Resolve `suite` name (`primary`, `model_b`, `ablations`, `jackknife`, `all`) into raw RunSpec dicts."""
    specs: list[dict[str, Any]] = []

    def _add(raw: dict[str, Any]) -> None:
        item = dict(raw)
        # Use meganuts CUDA megakernel for all 8D 6D-B-spline Model A fits; fall back to PSIS-IS for exact3d_qr / Model B / fixed beta_e
        is_mk_compatible = (
            item.get("model_family", "model_a_alpha_grav") == "model_a_alpha_grav"
            and item.get("likelihood", "bspline6d") == "bspline6d"
            and item.get("fit_beta_e", True) is True
        )
        if is_mk_compatible:
            item["sampler"] = "cuda-megakernel"
            item["n_chains"] = n_chains
            item["n_warmup"] = n_warmup
            item["n_samples"] = n_samples
        elif item.get("likelihood") == "mond3d_bspline":
            item["sampler"] = item.get("sampler", "psis-is")
        else:
            item["sampler"] = "whitened-nuts"
            item["n_chains"] = 4
            item["n_warmup"] = 100
            item["n_samples"] = 400
        specs.append(item)

    if suite in ("primary", "all"):
        _add(json.loads((SPECS_DIR / "primary_v1p1.json").read_text(encoding="utf-8")))

    if suite in ("model_b", "all"):
        _add(json.loads((SPECS_DIR / "model_b_binned_v1p1.json").read_text(encoding="utf-8")))

    if suite in ("ablations", "all"):
        abl = json.loads((SPECS_DIR / "ablations_v1p1.json").read_text(encoding="utf-8"))
        for s in abl["specs"]:
            if suite == "all" and s["name"] == "primary_eem2022":
                continue
            _add(s)

    if suite in ("jackknife", "all"):
        jk = json.loads((SPECS_DIR / "jackknife_12patch.json").read_text(encoding="utf-8"))
        base = dict(jk["base"])
        for p in jk["patches"]:
            _add({**base, "name": f"jackknife_patch_{int(p):02d}", "drop_sky_patch": int(p)})

    if suite == "mond3d":
        m3 = json.loads((SPECS_DIR / "mond_theories_v1p3.json").read_text(encoding="utf-8"))
        for s in m3["specs"]:
            _add(s)

    if not specs:
        raise ValueError(f"Unknown --suite {suite!r}; expected primary, model_b, ablations, jackknife, mond3d, or all")
    return specs


def _estimate_suite_cost_usd(specs: list[dict[str, Any]], gpu: str) -> tuple[float, float]:
    """Return `(estimated_wall_sec, estimated_cost_usd)` including ~45s cold-start/compile/table overhead."""
    sec = 45.0
    for s in specs:
        if s["sampler"] == "cuda-megakernel":
            sec += 2.10 if gpu.startswith("A100") else 10.0
        elif s.get("likelihood") == "exact3d_qr":
            sec += 35.0
        else:
            sec += 12.0
    rate = GPU_RATES_USD_HR.get(gpu, GPU_RATES_USD_HR["A100-80GB"])
    return round(sec, 1), round((sec / 3600.0) * rate, 4)


@app.function(image=cuda_image, gpu="A100-80GB", timeout=1800, cpu=4, memory=32768)
def run_suite_on_a100(
    spec_dicts: list[dict[str, Any]],
    catalog_bytes: bytes,
    dust_bytes: bytes | None = None,
    hwang24_bytes: bytes | None = None,
    compute_evidence: bool = False,
) -> dict[str, Any]:
    """Execute a batch of RunSpecs inside a single A100-80GB container using `meganuts` V3."""
    return _run_suite_impl(spec_dicts, catalog_bytes, dust_bytes, hwang24_bytes, compute_evidence)


@app.function(image=cuda_image, gpu="L4", timeout=1800, cpu=4, memory=16384)
def run_suite_on_l4(
    spec_dicts: list[dict[str, Any]],
    catalog_bytes: bytes,
    dust_bytes: bytes | None = None,
    hwang24_bytes: bytes | None = None,
    compute_evidence: bool = False,
) -> dict[str, Any]:
    """Execute a batch of RunSpecs inside a single L4 container using `meganuts`."""
    return _run_suite_impl(spec_dicts, catalog_bytes, dust_bytes, hwang24_bytes, compute_evidence)


@app.function(image=cuda_image, gpu="A100-80GB", timeout=600, cpu=4, memory=32768)
def profile_ncu_on_a100(catalog_bytes: bytes) -> dict[str, Any]:
    """Run `meganuts.run_ncu_profile` + `meganuts.dump_sass` on A100-80GB (`sm_80`)."""
    return _profile_ncu_impl(catalog_bytes, arch="sm_80")


@app.function(image=cuda_image, gpu="L4", timeout=600, cpu=4, memory=16384)
def profile_ncu_on_l4(catalog_bytes: bytes) -> dict[str, Any]:
    """Run `meganuts.run_ncu_profile` + `meganuts.dump_sass` on L4 (`sm_89`)."""
    return _profile_ncu_impl(catalog_bytes, arch="sm_89")


def _profile_ncu_impl(catalog_bytes: bytes, arch: str) -> dict[str, Any]:
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    import sys

    import jax
    import meganuts
    import numpy as np
    from gaia_dr4_wb.catalog.export import load_catalog
    from gaia_dr4_wb.contracts import RunSpec
    from gaia_dr4_wb.inference.local_map import compute_map_and_whitening
    from gaia_dr4_wb.inference.pack import pack_catalog_for_spec
    from gaia_dr4_wb.likelihood.grid_bspline import build_pure_kepler_6d_gpu_jax
    from gaia_dr4_wb.likelihood.models import TOTAL_PRIOR_LOG_NORM, build_log_posterior
    from gaia_dr4_wb.physics.gravity import get_qumond_lut_np

    jax.config.update("jax_enable_x64", True)
    t0 = time.perf_counter()

    mk_dir = Path("/usr/local/lib/python3.12/site-packages/gaia_dr4_wb/inference/megakernel")
    so_path = Path("/tmp/libwb_ncu_lineinfo.so")
    build = meganuts.compile_cuda(
        mk_dir / "wb_cuda.cu",
        out_so=so_path,
        gencodes=(arch,),
        maxrregcount=None,
        extra_include_dirs=[mk_dir],
        extra_flags=["-lineinfo"],
    )
    sass_mix = meganuts.dump_sass(so_path, arch=arch)

    cat_p = Path("/tmp/dr4_wb_primary_catalog.parquet")
    cat_p.write_bytes(catalog_bytes)
    df = load_catalog(cat_p)
    spec = RunSpec(name="ncu_profile", likelihood="bspline6d", table_dtype="float32", sampler="local-map")
    tab6 = build_pure_kepler_6d_gpu_jax(n_orbits=2_097_152, seed=20261204, e_max=0.999)
    packed = pack_catalog_for_spec(df, spec, precomputed_tab6=tab6)
    _, lp_u = build_log_posterior(packed, spec)
    mi = compute_map_and_whitening(lp_u)
    g_lut = get_qumond_lut_np(1.8, "mls")
    jax.clear_caches()

    bundle_npz = Path("/tmp/ncu_probe_bundle.npz")
    np.savez(
        bundle_npz,
        n_real=np.int64(packed["n_real"]),
        vp_np=packed["vp_np"],
        vt_np=packed["vt_np"],
        si_np=packed["si_np"],
        an_np=packed["an_np"],
        sa_np=packed["sa_np"],
        pb_np=packed["pb_np"],
        cid_np=packed["cid_np"],
        pp6_T_np=packed["pp6_T_np"],
        zp5_np=packed["zp5_np"],
        pt_sym_np=packed["pt_sym_np"],
        zt_sym_np=packed["zt_sym_np"],
        surv_frac_np=packed["surv_frac_np"],
        u_map=mi["u_map"],
        L_chol=mi["L_chol"],
        g_lut=g_lut,
        prior_norm=np.float64(TOTAL_PRIOR_LOG_NORM),
    )

    target_py = Path("/tmp/ncu_target_one_launch.py")
    target_py.write_text(
        "import numpy as np\n"
        "from pathlib import Path\n"
        "from gaia_dr4_wb.inference.megakernel import WbCudaMegakernel\n"
        f"d = dict(np.load({str(bundle_npz)!r}))\n"
        "d['n_real'] = int(d['n_real'])\n"
        f"mk = WbCudaMegakernel(Path({str(so_path)!r}), d, d['g_lut'], float(d['prior_norm']), max_scratch_blocks=108)\n"
        "mk.run_nuts(d['u_map'], d['L_chol'], n_chains=108, n_warmup=2, n_samples=3, seed=42)\n"
        "mk.close()\n",
        encoding="utf-8",
    )

    ncu_report = meganuts.run_ncu_profile(
        [sys.executable, str(target_py)],
        kernel_regex="nuts_megakernel",
        metric_set="full",
        clock_control="none",
        launch_count=1,
        import_source=True,
    )
    return {
        "arch": arch,
        "container_wall_sec": round(time.perf_counter() - t0, 2),
        "ptxas": [k.to_dict() for k in build.kernels],
        "sass": sass_mix,
        "ncu": ncu_report,
    }


def _run_suite_impl(
    spec_dicts: list[dict[str, Any]],
    catalog_bytes: bytes,
    dust_bytes: bytes | None,
    hwang24_bytes: bytes | None,
    compute_evidence: bool,
) -> dict[str, Any]:
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    from gaia_dr4_wb.catalog.export import load_catalog
    from gaia_dr4_wb.contracts import RunSpec
    from gaia_dr4_wb.inference.nuts_runner import run_fit_from_spec
    from gaia_dr4_wb.likelihood.grid_bspline import build_pure_kepler_6d_gpu_jax

    t0 = time.perf_counter()
    work = Path("/tmp/wb_bundle")
    work.mkdir(parents=True, exist_ok=True)
    cat_path = work / "dr4_wb_primary_catalog.parquet"
    cat_path.write_bytes(catalog_bytes)
    if dust_bytes is not None:
        (work / "dust").mkdir(exist_ok=True)
        (work / "dust" / "lallement22_lbd_300pc.npz").write_bytes(dust_bytes)
    if hwang24_bytes is not None:
        (work / "hwang24").mkdir(exist_ok=True)
        (work / "hwang24" / "hwang24_mlp_weights.npz").write_bytes(hwang24_bytes)
    os.environ["GAIA_DR4_BUNDLE_DIR"] = str(work)

    df = load_catalog(cat_path)
    tab6_cache: dict[float, dict[str, Any]] = {}
    tab3d_cache: dict[tuple[str, float, str, int], dict[str, Any]] = {}
    mk_cache: dict[Any, Any] = {}
    results: dict[str, str] = {}

    from gaia_dr4_wb.likelihood.grid_bspline_3d import build_mond3d_7d_tables

    def _evict_other_mk(keep_key: Any) -> None:
        for k in list(mk_cache.keys()):
            if k != keep_key:
                ctx = mk_cache.pop(k)
                if hasattr(ctx, "close"):
                    ctx.close()

    try:
        for raw in spec_dicts:
            spec = RunSpec.model_validate(raw)
            tab6_use = None
            tab3d_use = None
            mk_key: Any = None
            if spec.likelihood == "mond3d_bspline":
                theory = "qumond_mls" if spec.gravity_theory == "scalar_qumond" else spec.gravity_theory
                key3 = (theory, round(spec.g_ext_over_a0, 4), spec.gc_orientation, spec.mond3d_orbits)
                mk_key = ("mond3d", key3)
                _evict_other_mk(mk_key)
                if key3 not in tab3d_cache:
                    # Free prior GPU 3D table before allocating the next one so peak VRAM stays < 8 GB!
                    tab3d_cache.clear()
                    t_tab = time.perf_counter()
                    tab3d_cache[key3] = build_mond3d_7d_tables(
                        theory_name=theory,
                        g_ext_over_a0=spec.g_ext_over_a0,
                        n_orbits=spec.mond3d_orbits,
                        e_max=min(spec.e_max, 0.995),
                        gc_orientation=spec.gc_orientation,
                        seed=spec.seed,
                        keep_p7_on_device=(spec.sampler == "cuda-megakernel"),
                    )
                    print(
                        f"[modal] built 3D MOND 7D table ({theory}, g_e={spec.g_ext_over_a0}, {spec.mond3d_orbits} orb) "
                        f"in {time.perf_counter() - t_tab:.1f}s (sim={tab3d_cache[key3]['sim_sec']:.1f}s)",
                        flush=True,
                    )
                tab3d_use = tab3d_cache[key3]
            else:
                mk_key = ("6d", spec.e_max)
                _evict_other_mk(mk_key)
                if spec.e_max not in tab6_cache:
                    t_tab = time.perf_counter()
                    tab6_cache[spec.e_max] = build_pure_kepler_6d_gpu_jax(
                        n_orbits=2_097_152, seed=20261204, e_max=spec.e_max
                    )
                    print(
                        f"[modal] built 6D B-spline table (e_max={spec.e_max}) in {time.perf_counter() - t_tab:.1f}s",
                        flush=True,
                    )
                tab6_use = tab6_cache[spec.e_max]

            do_ev = compute_evidence and spec.model_family in ("model_a_alpha_grav", "mond3d_fixed_theory")
            res = run_fit_from_spec(
                df,
                spec,
                precomputed_tab6=tab6_use,
                precomputed_tab3d=tab3d_use,
                compute_evidence=do_ev,
                mk_cache=mk_cache if spec.sampler == "cuda-megakernel" else None,
                mk_cache_key=mk_key,
            )
            fname = f"{spec.name}_{spec.spec_hash()}.json"
            results[fname] = res.model_dump_json(indent=2) + "\n"
            lnz_str = f" lnZ={res.lnz_marginal:.2f}" if res.lnz_marginal is not None else ""
            print(
                f"[modal] {spec.name:28s} sampler={spec.sampler:16s} "
                f"wall={res.wall_sec:6.2f}s{lnz_str} Rhat={res.gate.max_rhat} ESS={res.gate.min_ess_bulk} "
                f"div={res.gate.n_divergences} converged={res.gate.converged}",
                flush=True,
            )
    finally:
        _evict_other_mk(None)

    return {
        "n_fits": len(results),
        "container_wall_sec": round(time.perf_counter() - t0, 2),
        "results": results,
    }


@app.local_entrypoint()
def main(
    suite: str = "primary",
    only: str = "",
    bundle_dir: str = "",
    gpu: str = "A100-80GB",
    n_chains: int = 108,
    n_warmup: int = 25,
    n_samples: int = 200,
    evidence: bool = False,
    profile_ncu: bool = False,
    max_budget_usd: float = 1.00,
    dry_run: bool = False,
    out_dir: str = "./outputs/dr4_wb",
) -> None:
    """Validate budget locally, dispatch suite (or `--profile-ncu`) to Modal GPU, and write JSON outputs."""
    if profile_ncu:
        rate = GPU_RATES_USD_HR.get(gpu, GPU_RATES_USD_HR["A100-80GB"])
        est_cost = round((45.0 / 3600.0) * rate, 4)
        print(f"Mode: Nsight Compute (--profile-ncu) | GPU: {gpu} | Est. cost: ~${est_cost:.4f}")
        if est_cost > max_budget_usd:
            raise SystemExit(
                f"BUDGET GUARD TRIPPED: estimated ${est_cost:.4f} > --max-budget-usd ${max_budget_usd:.2f}"
            )
        if dry_run:
            print("Dry-run complete (zero GPU spend).")
            return
        bdir_str = bundle_dir or os.environ.get("GAIA_DR4_BUNDLE_DIR", "")
        bdir = Path(bdir_str).expanduser() if bdir_str else Path.home() / ".cache" / "silicon-to-sky" / "gaia-dr4-wb"
        cat_path = bdir / "dr4_wb_primary_catalog.parquet"
        if not cat_path.exists():
            raise SystemExit(f"Catalog not found at {cat_path}. Pass --bundle-dir <dir>.")
        p_fn = profile_ncu_on_a100 if gpu.startswith("A100") else profile_ncu_on_l4
        prof = p_fn.remote(cat_path.read_bytes())
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        target = out_path / f"ncu_profile_{prof['arch']}.json"
        target.write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")
        for k in prof["ncu"]["kernels"]:
            print(
                f"\n[ncu {prof['arch']}] {k['kernel_name'][:64]}\n"
                f"  DRAM={k['dram_throughput_pct']:.1f}% ({k['memory_bandwidth_gbps']:.1f} GB/s) "
                f"L1_hit={k['l1_hit_rate_pct']:.1f}% L2_hit={k['l2_hit_rate_pct']:.1f}% "
                f"SM_compute={k['compute_sm_throughput_pct']:.1f}% IPC={k['executed_ipc_active']:.2f}\n"
                f"  Occ={k['achieved_occupancy_pct']:.1f}% Warps/sched={k['active_warps_per_scheduler']:.2f} "
                f"NoEligible={k['no_eligible_warp_pct']:.1f}% Cyc/inst={k['warp_cycles_per_issued_inst']:.2f}"
            )
            for adv in k["advisories"][:5]:
                tag = "local" if adv["is_local_estimate"] else "total"
                print(f"  OPT ({adv['est_speedup_pct']:5.1f}% {tag:5s}) [{adv['section']}] {adv['message'][:110]}...")
        print(f"\nSaved Nsight Compute + SASS profile -> {target}")
        return
    spec_dicts = _expand_suite_specs(suite, n_chains=n_chains, n_warmup=n_warmup, n_samples=n_samples)
    if only:
        want = {x.strip() for x in only.split(",") if x.strip()}
        spec_dicts = [s for s in spec_dicts if s["name"] in want]
        if not spec_dicts:
            raise SystemExit(f"No specs matched --only {only!r} in suite {suite!r}")
    est_wall, est_cost = _estimate_suite_cost_usd(spec_dicts, gpu=gpu)

    print(f"Suite: {suite} ({len(spec_dicts)} fits) | GPU: {gpu}")
    print(f"Estimated wall: ~{est_wall:.1f}s | Estimated cost: ${est_cost:.4f} (cap: ${max_budget_usd:.2f})")
    for s in spec_dicts:
        print(f"  - {s['name']:28s} [{s['sampler']}]")

    if est_cost > max_budget_usd:
        raise SystemExit(
            f"BUDGET GUARD TRIPPED: estimated ${est_cost:.4f} > --max-budget-usd ${max_budget_usd:.2f}. "
            "Raise --max-budget-usd or narrow --suite."
        )
    if dry_run:
        print("Dry-run complete (zero GPU spend).")
        return

    bdir_str = bundle_dir or os.environ.get("GAIA_DR4_BUNDLE_DIR", "")
    bdir = Path(bdir_str).expanduser() if bdir_str else Path.home() / ".cache" / "silicon-to-sky" / "gaia-dr4-wb"
    cat_path = bdir / "dr4_wb_primary_catalog.parquet"
    if not cat_path.exists():
        raise SystemExit(
            f"Catalog not found at {cat_path}. Pass --bundle-dir <dir> containing dr4_wb_primary_catalog.parquet "
            "(built via `wb catalog build` or downloaded via `wb catalog fetch-bundle --base-url <url>`)."
        )

    dust_p = bdir / "dust" / "lallement22_lbd_300pc.npz"
    hw_p = bdir / "hwang24" / "hwang24_mlp_weights.npz"
    catalog_bytes = cat_path.read_bytes()
    dust_bytes = dust_p.read_bytes() if dust_p.exists() else None
    hwang24_bytes = hw_p.read_bytes() if hw_p.exists() else None

    fn = run_suite_on_a100 if gpu.startswith("A100") else run_suite_on_l4
    out = fn.remote(
        spec_dicts=spec_dicts,
        catalog_bytes=catalog_bytes,
        dust_bytes=dust_bytes,
        hwang24_bytes=hwang24_bytes,
        compute_evidence=evidence,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for fname, payload in out["results"].items():
        target = out_path / fname
        tmp = target.with_suffix(".tmp.json")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(target)

    actual_cost = (out["container_wall_sec"] / 3600.0) * GPU_RATES_USD_HR.get(gpu, GPU_RATES_USD_HR["A100-80GB"])
    print(
        f"\nCompleted {out['n_fits']} fits in {out['container_wall_sec']:.1f}s "
        f"(est. actual spend: ${actual_cost:.4f}) -> {out_path}"
    )
    print(f"Synthesize locally ($0): uv run wb synthesize --results-dir {out_path} --out ./release --json")

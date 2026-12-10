"""Unified `RunSpec` -> `FitResult` inference dispatcher with split-Rhat/ESS diagnostics & fail-closed gating."""

from __future__ import annotations

import hashlib
import math
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import meganuts
import numpy as np
import pandas as pd

from ..contracts import ConvergenceGate, FitResult, ParameterSummary, RunSpec
from ..likelihood.models import (
    _LOG_NORM_MOND3D_FIXED,
    PARAM_NAMES,
    TOTAL_PRIOR_LOG_NORM,
    build_log_posterior,
    param_names_for_spec,
    physical_to_unconstrained_mond3d_fixed_np,
    physical_to_unconstrained_mond3d_free_a0_np,
)
from ..physics.constants import DR4_EA_BASELINE_YR
from ..physics.gravity import get_qumond_lut_np
from .evidence import compute_delta_lnz_qumond_vs_newton, compute_marginal_lnz, compute_marginal_lnz_megakernel
from .local_map import compute_map_and_whitening, compute_map_and_whitening_megakernel
from .megakernel import (
    WbCpuMegakernel,
    WbCudaMegakernel,
    WbMond3DCpuMegakernel,
    WbMond3DCudaMegakernel,
    compile_cpu_megakernel,
    compile_cuda_megakernel,
    compile_mond3d_cpu_megakernel,
    compile_mond3d_cuda_megakernel,
)
from .pack import pack_catalog_for_spec
from .samplers import (
    run_chees_hmc,
    run_fsm_nuts,
    run_jittered_mhmc,
    run_sobol_psis_is,
    run_whitened_numpyro_nuts,
)

_MCMC_RUNNERS = {
    "local-cpu-nuts": run_whitened_numpyro_nuts,
    "whitened-nuts": run_whitened_numpyro_nuts,
    "chees-hmc": run_chees_hmc,
    "jittered-mhmc": run_jittered_mhmc,
    "fsm-nuts": run_fsm_nuts,
}


def compute_split_rhat_ess(chains: np.ndarray) -> dict[str, float]:
    """Compute exact Vehtari+21 rank-normalized split-Rhat, bulk-ESS, and 5%/95% tail-ESS via `meganuts`."""
    diag = meganuts.split_rhat_ess_bulk_tail(chains)
    return {
        "max_rhat": round(float(diag["max_rhat"]), 5),
        "min_ess_bulk": round(float(diag["min_ess_bulk"]), 1),
        "min_ess_tail": round(float(diag["min_ess_tail"]), 1),
    }


def _summarize_weighted(
    samples: np.ndarray, weights: np.ndarray, param_names: tuple[str, ...] = PARAM_NAMES
) -> dict[str, ParameterSummary]:
    out: dict[str, ParameterSummary] = {}
    for j, name in enumerate(param_names):
        x = samples[:, j]
        order = np.argsort(x)
        xs, ws = x[order], weights[order]
        cdf = np.cumsum(ws)
        mu = float(np.sum(ws * x))
        sd = float(np.sqrt(max(np.sum(ws * (x - mu) ** 2), 1e-12)))
        q16, q50, q84 = np.interp([0.16, 0.50, 0.84], cdf, xs)
        out[name] = ParameterSummary(
            name=name,
            median=round(float(q50), 5),
            mean=round(mu, 5),
            std=round(sd, 5),
            q16=round(float(q16), 5),
            q84=round(float(q84), 5),
        )
    return out


def _summarize_chains(chains: np.ndarray, param_names: tuple[str, ...] = PARAM_NAMES) -> dict[str, ParameterSummary]:
    flat = chains.reshape(-1, len(param_names))
    out: dict[str, ParameterSummary] = {}
    for j, name in enumerate(param_names):
        x = flat[:, j]
        q16, q50, q84 = np.percentile(x, [16.0, 50.0, 84.0])
        out[name] = ParameterSummary(
            name=name,
            median=round(float(q50), 5),
            mean=round(float(np.mean(x)), 5),
            std=round(float(np.std(x, ddof=1)), 5),
            q16=round(float(q16), 5),
            q84=round(float(q84), 5),
        )
    return out


def _corr_from_samples(flat: np.ndarray, weights: np.ndarray | None = None) -> list[list[float]]:
    """Compute rounded `D x D` posterior correlation matrix from unweighted or weighted draws."""
    x = np.asarray(flat, dtype=np.float64)
    dim = x.shape[1]
    if dim <= 1:
        return [[1.0]]
    if weights is None:
        cov = np.cov(x, rowvar=False)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / max(float(np.sum(w)), 1e-300)
        mu = np.sum(x * w[:, None], axis=0)
        diff = x - mu[None, :]
        cov = (diff.T * w[None, :]) @ diff
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    corr = np.clip(cov / np.outer(sd, sd), -1.0, 1.0)
    return [[round(float(corr[i, j]), 4) for j in range(dim)] for i in range(dim)]


def _code_hash() -> str:
    """Hash all likelihood, triple, calibration, and megakernel source files that affect inference."""
    pkg_dir = Path(__file__).resolve().parents[1]
    rel_paths = (
        "likelihood/models.py",
        "likelihood/triples.py",
        "likelihood/grid_bspline.py",
        "likelihood/grid_bspline_3d.py",
        "catalog/null_calibration.py",
        "inference/evidence.py",
        "inference/megakernel/wb_model.cuh",
        "inference/megakernel/wb_mond3d_model.cuh",
    )
    h = hashlib.sha256()
    for rel in rel_paths:
        p = pkg_dir / rel
        if p.exists():
            h.update(rel.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        sha = out.stdout.strip()
        return sha or None
    except Exception:
        return None


def _meganuts_cache_dir() -> Path:
    d = Path.home() / ".cache" / "silicon-to-sky" / "meganuts_build"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _megakernel_src_hash(kind: str = "6d") -> str:
    mk_dir = Path(__file__).resolve().parent / "megakernel"
    h = hashlib.sha256()
    files = (
        ("wb_model.cuh", "wb_cpu.cpp", "wb_cuda.cu")
        if kind == "6d"
        else ("wb_model.cuh", "wb_mond3d_model.cuh", "wb_mond3d_cpu.cpp", "wb_mond3d_cuda.cu")
    )
    for fname in files:
        h.update((mk_dir / fname).read_bytes())
    return h.hexdigest()[:12]


def _run_meganuts_full_fit(
    packed: dict[str, Any],
    spec: RunSpec,
    target: str,
    compute_evidence: bool = False,
    mk_cache: dict[Any, Any] | None = None,
    cache_key: Any = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float] | None, str]:
    """End-to-end zero-JAX-JIT MAP + parallel FD Hessian + megakernel NUTS (+ optional `eval_batch` lnZ)."""
    if spec.likelihood not in ("bspline6d", "mond3d_bspline"):
        raise ValueError(
            f"meganuts backend requires likelihood='bspline6d' or 'mond3d_bspline', got {spec.likelihood!r}"
        )
    cache_dir = _meganuts_cache_dir()
    is_mond3d = spec.likelihood == "mond3d_bspline"
    free_a0 = spec.model_family == "mond3d_free_a0"
    ag_trip_fixed = 0.0 if spec.gravity_theory in ("newton", "newton_tides") else 1.0
    owned_ctx = False
    mk: Any = None

    if not is_mond3d:
        g_lut = packed.get("g_lut_override")
        if g_lut is None:
            g_lut = get_qumond_lut_np(spec.g_ext_over_a0, spec.gravity_interp)
        src_h = _megakernel_src_hash("6d")
        if target == "cpu":
            so_path = cache_dir / f"libwb_mk_cpu_{src_h}.so"
            if not so_path.exists():
                compile_cpu_megakernel(out_so=so_path)
            mk = WbCpuMegakernel(so_path, packed, g_lut, TOTAL_PRIOR_LOG_NORM)
            hw = f"Local {platform.machine()} CPU (meganuts C++17 MT)"
        else:
            so_path = cache_dir / f"libwb_mk_cuda_{src_h}.so"
            if not so_path.exists():
                compile_cuda_megakernel(out_so=so_path)
            if mk_cache is not None and cache_key is not None and cache_key in mk_cache:
                mk = mk_cache[cache_key]
                mk.update_data(packed, g_lut, TOTAL_PRIOR_LOG_NORM)
            else:
                mk = WbCudaMegakernel(
                    so_path, packed, g_lut, TOTAL_PRIOR_LOG_NORM, max_scratch_blocks=max(spec.n_chains, 108)
                )
                if mk_cache is not None and cache_key is not None:
                    mk_cache[cache_key] = mk
                else:
                    owned_ctx = True
            hw = "CUDA GPU (meganuts V5.5 Tile-Major FP64-TensorCore Megakernel)"
    else:
        src_h = _megakernel_src_hash("mond3d")
        if target == "cpu":
            so_path = cache_dir / f"libwb_mond3d_cpu_{src_h}.so"
            if not so_path.exists():
                compile_mond3d_cpu_megakernel(out_so=so_path)
            lp_norm = TOTAL_PRIOR_LOG_NORM if free_a0 else _LOG_NORM_MOND3D_FIXED
            mk = WbMond3DCpuMegakernel(
                so_path, packed, total_prior_log_norm=lp_norm, free_a0=free_a0, ag_trip_fixed=ag_trip_fixed
            )
            hw = f"Local {platform.machine()} CPU (meganuts 7D MOND C++17 MT)"
        else:
            so_path = cache_dir / f"libwb_mond3d_cuda_{src_h}.so"
            if not so_path.exists():
                b7 = compile_mond3d_cuda_megakernel(out_so=so_path)
                for ki in b7.kernels:
                    if "nuts_megakernel" in ki.entry_name and ki.arch == "sm_80":
                        print(
                            f"[meganuts 7D sm_80] regs={ki.registers} smem={ki.smem_bytes}B "
                            f"stack={ki.stack_bytes}B spill_st={ki.spill_stores_bytes}B spill_ld={ki.spill_loads_bytes}B",
                            flush=True,
                        )
            if mk_cache is not None and cache_key is not None and cache_key in mk_cache:
                mk = mk_cache[cache_key]
                mk.set_mode(free_a0)
                mk.update_data(packed, _LOG_NORM_MOND3D_FIXED, TOTAL_PRIOR_LOG_NORM, ag_trip_fixed=ag_trip_fixed)
            else:
                mk = WbMond3DCudaMegakernel(
                    so_path,
                    packed,
                    total_prior_log_norm_fixed=_LOG_NORM_MOND3D_FIXED,
                    total_prior_log_norm_free=TOTAL_PRIOR_LOG_NORM,
                    free_a0=free_a0,
                    ag_trip_fixed=ag_trip_fixed,
                    max_scratch_blocks=max(spec.n_chains, 108),
                )
                if mk_cache is not None and cache_key is not None:
                    mk_cache[cache_key] = mk
                else:
                    owned_ctx = True
            hw = "CUDA GPU (meganuts 7D MOND Tile-Major FP64-TensorCore + SMEM Z_pure)"

    try:
        map_info = compute_map_and_whitening_megakernel(mk, model_family=spec.model_family)
        u_whiten, L_whiten = map_info["u_map"], map_info["L_chol"]

        ws_blocks = 108 if (target == "cuda" and spec.n_chains > 108) else 0
        # For skewed one-sided plateau `mond3d_free_a0`, run a fast 2-stage pilot to capture empirical cov_u!
        if is_mond3d and free_a0:
            n_pilot_chains = min(spec.n_chains, 32) if target == "cuda" else min(spec.n_chains, 8)
            pilot_kw: dict[str, Any] = {
                "n_chains": n_pilot_chains,
                "n_warmup": 25,
                "n_samples": 40,
                "target_accept": 0.85,
                "init_scale": 1.0,
                "seed": spec.seed + 777,
            }
            if target == "cuda":
                pilot_kw["worksteal_blocks"] = 0
            pilot = mk.run_nuts(u_whiten, L_whiten, **pilot_kw)
            th_flat = pilot["chains"].reshape(-1, 8)
            u_flat = np.array([physical_to_unconstrained_mond3d_free_a0_np(row) for row in th_flat], dtype=np.float64)
            u_whiten = np.mean(u_flat, axis=0)
            cov_emp = np.cov(u_flat, rowvar=False)
            cov_emp = 0.5 * (cov_emp + cov_emp.T) + 1e-8 * np.eye(8)
            L_whiten = np.linalg.cholesky(cov_emp)

        run_kw: dict[str, Any] = {
            "n_chains": spec.n_chains,
            "n_warmup": spec.n_warmup,
            "n_samples": spec.n_samples,
            "seed": spec.seed,
        }
        if target == "cuda":
            run_kw["worksteal_blocks"] = ws_blocks
            if is_mond3d:
                run_kw["target_accept"] = 0.85
                run_kw["init_scale"] = 1.0 if free_a0 else 1.5
        out = mk.run_nuts(u_whiten, L_whiten, **run_kw)

        ev_meta: dict[str, float] | None = None
        if compute_evidence and is_mond3d:
            # Center IS proposal on empirical NUTS covariance for low-khat marginal evidence (~15 ms on GPU!)
            to_u = physical_to_unconstrained_mond3d_free_a0_np if free_a0 else physical_to_unconstrained_mond3d_fixed_np
            dim = 8 if free_a0 else 7
            th_all = out["chains"].reshape(-1, dim)
            step = max(len(th_all) // 2000, 1)
            u_sub = np.array([to_u(row) for row in th_all[::step]], dtype=np.float64)
            u_ev = np.mean(u_sub, axis=0)
            cov_ev = np.cov(u_sub, rowvar=False)
            cov_ev = 0.5 * (cov_ev + cov_ev.T) + 1e-8 * np.eye(dim)
            L_ev = np.linalg.cholesky(cov_ev)
            ev_meta = compute_marginal_lnz_megakernel(
                mk, u_ev, L_ev, n_draws=2048, df=4.0, scale_inflate=1.35, seed=spec.seed
            )
        return out, map_info, ev_meta, hw
    finally:
        if owned_ctx and hasattr(mk, "close"):
            mk.close()


def run_fit_from_spec(
    df: pd.DataFrame,
    spec: RunSpec,
    n_orbits: int = 2_097_152,
    n_triple_draws: int = 131_072,
    precomputed_tab6: dict[str, np.ndarray] | None = None,
    precomputed_tab3d: dict[str, Any] | None = None,
    compute_evidence: bool = False,
    mk_cache: dict[Any, Any] | None = None,
    mk_cache_key: Any = None,
    ea_baseline_yr: float = DR4_EA_BASELINE_YR,
) -> FitResult:
    """Execute a complete inference run strictly from `RunSpec`, returning a fail-closed `FitResult`."""
    t0 = time.perf_counter()
    pnames = param_names_for_spec(spec)
    packed = pack_catalog_for_spec(
        df,
        spec,
        n_orbits=n_orbits,
        n_triple_draws=n_triple_draws,
        precomputed_tab6=precomputed_tab6,
        precomputed_tab3d=precomputed_tab3d,
        ea_baseline_yr=ea_baseline_yr,
    )

    delta_lnz: float | None = None
    lnz_marginal: float | None = None
    lnz_se: float | None = None
    lnz_psis_khat: float | None = None
    param_corr: list[list[float]] | None = None

    if spec.sampler in ("cpp-cpu-nuts", "cuda-megakernel"):
        target = "cpu" if spec.sampler == "cpp-cpu-nuts" else "cuda"
        o, map_info, ev_meta, hw = _run_meganuts_full_fit(
            packed,
            spec,
            target=target,
            compute_evidence=compute_evidence,
            mk_cache=mk_cache,
            cache_key=mk_cache_key,
        )
        if ev_meta is not None:
            lnz_marginal = float(ev_meta["lnz_is"])
            lnz_se = float(ev_meta["lnz_se"])
            lnz_psis_khat = float(ev_meta["psis_khat"])
        h = compute_split_rhat_ess(o["chains"])
        params = _summarize_chains(o["chains"], param_names=pnames)
        param_corr = _corr_from_samples(o["chains"].reshape(-1, len(pnames)))
        if compute_evidence and spec.model_family == "model_a_alpha_grav":
            ev = compute_delta_lnz_qumond_vs_newton(packed, spec, n_draws=2048)
            delta_lnz = float(ev["delta_lnz_qumond_minus_newton"])
            lnz_se = float(ev["delta_lnz_se"])
            lnz_psis_khat = max(float(ev["newton_h0"]["psis_khat"]), float(ev["qumond_h1"]["psis_khat"]))
        gate = ConvergenceGate(
            converged=True,
            max_rhat=h["max_rhat"],
            min_ess_bulk=h["min_ess_bulk"],
            min_ess_tail=h["min_ess_tail"],
            n_divergences=o["n_div"],
            psis_khat=lnz_psis_khat,
        )
    else:
        _, lp_u = build_log_posterior(packed, spec)
        map_info = compute_map_and_whitening(lp_u, model_family=spec.model_family)
        u_map, L_chol = map_info["u_map"], map_info["L_chol"]
        import jax as _jax

        if _jax.default_backend() == "gpu":
            hw = f"JAX GPU ({_jax.devices()[0].device_kind})"
        else:
            hw = f"Local {platform.machine()} CPU"

        o: dict[str, Any] = {}
        if spec.sampler == "local-map":
            params = {}
            for j, name in enumerate(pnames):
                m, s = float(map_info["theta_map"][j]), float(map_info["theta_laplace_std"][j])
                params[name] = ParameterSummary(
                    name=name,
                    median=round(m, 5),
                    mean=round(m, 5),
                    std=round(s, 5),
                    q16=round(m - s, 5),
                    q84=round(m + s, 5),
                )
            cov_u = L_chol @ L_chol.T
            sd_u = np.sqrt(np.maximum(np.diag(cov_u), 1e-18))
            c_u = np.clip(cov_u / np.outer(sd_u, sd_u), -1.0, 1.0)
            param_corr = [[round(float(c_u[i, j]), 4) for j in range(len(pnames))] for i in range(len(pnames))]
            gate = ConvergenceGate(
                converged=map_info["converged"] and map_info["hessian_pd"],
                optimizer_converged=map_info["converged"],
                hessian_pd=map_info["hessian_pd"],
            )
        elif spec.sampler == "psis-is":
            is_chunk = 8 if spec.likelihood == "mond3d_bspline" else 64
            o = run_sobol_psis_is(
                lp_u,
                u_map,
                L_chol,
                n_draws=spec.is_draws,
                chunk_size=is_chunk,
                seed=spec.seed,
                model_family=spec.model_family,
            )
            params = _summarize_weighted(o["samples_flat"], o["weights"], param_names=pnames)
            param_corr = _corr_from_samples(o["samples_flat"], weights=o["weights"])
            gate = ConvergenceGate(
                converged=o["psis_khat"] < 0.50 and o["ess_is"] >= 400.0,
                psis_khat=o["psis_khat"],
                min_ess_bulk=o["ess_is"],
                min_ess_tail=o["ess_is"],
                max_rhat=None,
                n_divergences=0,
            )
        elif spec.sampler in _MCMC_RUNNERS:
            runner_fn = _MCMC_RUNNERS[spec.sampler]
            o = runner_fn(
                lp_u,
                u_map,
                L_chol,
                n_chains=spec.n_chains,
                n_warmup=spec.n_warmup,
                n_samples=spec.n_samples,
                seed=spec.seed,
                model_family=spec.model_family,
            )
            h = compute_split_rhat_ess(o["chains"])
            params = _summarize_chains(o["chains"], param_names=pnames)
            param_corr = _corr_from_samples(o["chains"].reshape(-1, len(pnames)))
            gate = ConvergenceGate(
                converged=True,
                max_rhat=h["max_rhat"],
                min_ess_bulk=h["min_ess_bulk"],
                min_ess_tail=h["min_ess_tail"],
                n_divergences=o["n_div"],
            )
        else:
            raise NotImplementedError(
                f"Remote cloud backend {spec.sampler!r} should be dispatched via `gaia_dr4_wb.inference.backends`."
            )

        if compute_evidence:
            if spec.model_family == "model_a_alpha_grav":
                ev = compute_delta_lnz_qumond_vs_newton(packed, spec, n_draws=2048)
                delta_lnz = float(ev["delta_lnz_qumond_minus_newton"])
                lnz_se = float(ev["delta_lnz_se"])
                lnz_psis_khat = max(float(ev["newton_h0"]["psis_khat"]), float(ev["qumond_h1"]["psis_khat"]))
            elif spec.model_family in ("mond3d_fixed_theory", "mond3d_free_a0"):
                u_center, L_ev = u_map, L_chol
                if spec.sampler in _MCMC_RUNNERS and "u_chains" in o:
                    u_flat = o["u_chains"].reshape(-1, len(u_map))
                    if len(u_flat) > 2 * len(u_map):
                        u_center = np.mean(u_flat, axis=0)
                        cov_emp = np.cov(u_flat, rowvar=False)
                        cov_emp = 0.5 * (cov_emp + cov_emp.T) + 1e-8 * np.eye(len(u_map))
                        L_ev = np.linalg.cholesky(cov_emp)
                ev_m = compute_marginal_lnz(
                    lp_u, u_center, L_ev, n_draws=2048, df=4.0, scale_inflate=1.35, seed=spec.seed
                )
                lnz_marginal = float(ev_m["lnz_is"])
                lnz_se = float(ev_m["lnz_se"])
                lnz_psis_khat = float(ev_m["psis_khat"])
            if lnz_psis_khat is not None:
                worst_khat = (
                    lnz_psis_khat
                    if gate.psis_khat is None
                    else (
                        float("nan")
                        if (not math.isfinite(gate.psis_khat) or not math.isfinite(lnz_psis_khat))
                        else max(gate.psis_khat, lnz_psis_khat)
                    )
                )
                gate = ConvergenceGate(
                    converged=gate.converged,
                    max_rhat=gate.max_rhat,
                    min_ess_bulk=gate.min_ess_bulk,
                    min_ess_tail=gate.min_ess_tail,
                    n_divergences=gate.n_divergences,
                    psis_khat=worst_khat,
                    optimizer_converged=gate.optimizer_converged,
                    hessian_pd=gate.hessian_pd,
                    quarantined=gate.quarantined,
                    failure_reasons=gate.failure_reasons,
                )

    # Symmetric fail-closed decision rule (allows both Newton-consistent and MOND-favored outcomes)
    if gate.quarantined:
        verdict = "QUARANTINED"
    elif spec.model_family == "model_a_alpha_grav":
        ag = params["alpha_grav"]
        sd = max(ag.std, 1e-6)
        if abs(ag.median) <= 2.5 * sd and (1.0 - ag.median) >= 3.0 * sd:
            verdict = "NEWTONIAN_CONSISTENT_SCALAR_QUMOND_TEMPLATE_DISFAVORED"
        elif abs(ag.median - 1.0) <= 2.5 * sd and ag.median >= 3.0 * sd:
            verdict = "MOND_TEMPLATE_FAVORED"
        else:
            verdict = "INCONCLUSIVE"
    elif spec.model_family == "model_b_binned_gamma":
        g_wide = params["gamma_g_gt10kau"]
        sd = max(g_wide.std, 1e-6)
        if abs(g_wide.median - 1.0) <= 2.5 * sd and (1.16 - g_wide.median) >= 3.0 * sd:
            verdict = "NEWTONIAN_CONSISTENT_SCALAR_QUMOND_TEMPLATE_DISFAVORED"
        elif abs(g_wide.median - 1.16) <= 2.5 * sd and (g_wide.median - 1.0) >= 3.0 * sd:
            verdict = "MOND_TEMPLATE_FAVORED"
        else:
            verdict = "INCONCLUSIVE"
    elif spec.model_family == "mond3d_free_a0":
        la0 = params["log10_a0_over_fid"]
        sd = max(la0.std, 1e-6)
        if (0.0 - la0.median) >= 3.0 * sd:
            verdict = "NEWTONIAN_CONSISTENT_SCALAR_QUMOND_TEMPLATE_DISFAVORED"
        elif abs(la0.median) <= 2.5 * sd and (la0.median + 1.5) >= 3.0 * sd:
            verdict = "MOND_TEMPLATE_FAVORED"
        else:
            verdict = "INCONCLUSIVE"
    else:
        verdict = "INCONCLUSIVE"

    return FitResult(
        spec_name=spec.name,
        spec_hash=spec.spec_hash(),
        code_hash=_code_hash(),
        git_sha=_git_sha(),
        catalog_sha256=packed.get("catalog_sha256"),
        table_hash=packed.get("table_hash"),
        sens_used_fallback=packed.get("sens_used_fallback"),
        n_pairs=packed["n_real"],
        sampler=spec.sampler,
        hardware=hw,
        wall_sec=round(time.perf_counter() - t0, 3),
        cost_usd=0.0,
        log_post_map=round(float(map_info["log_post_map"]), 4),
        lnz_marginal=lnz_marginal,
        lnz_se=lnz_se,
        lnz_psis_khat=lnz_psis_khat,
        delta_lnz_qumond_minus_newton=delta_lnz,
        gate=gate,
        parameters=params,
        param_names=list(pnames),
        param_corr=param_corr,
        verdict=verdict,
    )

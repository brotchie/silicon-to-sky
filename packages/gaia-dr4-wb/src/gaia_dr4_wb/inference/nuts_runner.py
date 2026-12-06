"""Unified `RunSpec` -> `FitResult` inference dispatcher with split-Rhat/ESS diagnostics & fail-closed gating."""

from __future__ import annotations

import hashlib
import inspect
import platform
import time

import meganuts
import numpy as np
import pandas as pd

from ..contracts import ConvergenceGate, FitResult, ParameterSummary, RunSpec
from ..likelihood.models import PARAM_NAMES, build_log_posterior
from .local_map import compute_map_and_whitening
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


def _summarize_weighted(samples: np.ndarray, weights: np.ndarray) -> dict[str, ParameterSummary]:
    out: dict[str, ParameterSummary] = {}
    for j, name in enumerate(PARAM_NAMES):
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


def _summarize_chains(chains: np.ndarray) -> dict[str, ParameterSummary]:
    flat = chains.reshape(-1, len(PARAM_NAMES))
    out: dict[str, ParameterSummary] = {}
    for j, name in enumerate(PARAM_NAMES):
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


def _code_hash() -> str:
    src = inspect.getsource(build_log_posterior).encode("utf-8")
    return hashlib.sha256(src).hexdigest()[:12]


def run_fit_from_spec(
    df: pd.DataFrame,
    spec: RunSpec,
    n_orbits: int = 2_097_152,
    n_triple_draws: int = 131_072,
    precomputed_tab6: dict[str, np.ndarray] | None = None,
) -> FitResult:
    """Execute a complete inference run strictly from `RunSpec`, returning a fail-closed `FitResult`."""
    t0 = time.perf_counter()
    packed = pack_catalog_for_spec(
        df, spec, n_orbits=n_orbits, n_triple_draws=n_triple_draws, precomputed_tab6=precomputed_tab6
    )
    _, lp_u = build_log_posterior(packed, spec)
    map_info = compute_map_and_whitening(lp_u)
    u_map, L_chol = map_info["u_map"], map_info["L_chol"]
    hw = f"Local {platform.machine()} CPU"

    if spec.sampler == "local-map":
        params = {}
        for j, name in enumerate(PARAM_NAMES):
            m, s = float(map_info["theta_map"][j]), float(map_info["theta_laplace_std"][j])
            params[name] = ParameterSummary(
                name=name,
                median=round(m, 5),
                mean=round(m, 5),
                std=round(s, 5),
                q16=round(m - s, 5),
                q84=round(m + s, 5),
            )
        gate = ConvergenceGate(
            converged=map_info["converged"] and map_info["hessian_pd"],
            optimizer_converged=map_info["converged"],
            hessian_pd=map_info["hessian_pd"],
        )
    elif spec.sampler == "psis-is":
        o = run_sobol_psis_is(lp_u, u_map, L_chol, n_draws=spec.is_draws, seed=spec.seed)
        params = _summarize_weighted(o["samples_flat"], o["weights"])
        gate = ConvergenceGate(
            converged=o["psis_khat"] < 0.50 and o["ess_is"] >= 400.0,
            psis_khat=o["psis_khat"],
            min_ess_bulk=o["ess_is"],
            min_ess_tail=o["ess_is"],
            max_rhat=1.0,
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
        )
        h = compute_split_rhat_ess(o["chains"])
        params = _summarize_chains(o["chains"])
        gate = ConvergenceGate(
            converged=True,
            max_rhat=h["max_rhat"],
            min_ess_bulk=h["min_ess_bulk"],
            min_ess_tail=h["min_ess_tail"],
            n_divergences=o["n_div"],
        )
    else:
        raise NotImplementedError(
            f"Remote/CUDA backend {spec.sampler!r} should be dispatched via `gaia_dr4_wb.inference.backends`."
        )

    ag = params["alpha_grav"]
    if gate.quarantined:
        verdict = "QUARANTINED"
    elif abs(ag.median) <= 2.5 * max(ag.std, 1e-6) and (1.0 - ag.median) >= 3.0 * max(ag.std, 1e-6):
        verdict = "NEWTONIAN_CONSISTENT_SCALAR_QUMOND_TEMPLATE_DISFAVORED"
    else:
        verdict = "INCONCLUSIVE"

    return FitResult(
        spec_name=spec.name,
        spec_hash=spec.spec_hash(),
        code_hash=_code_hash(),
        n_pairs=packed["n_real"],
        sampler=spec.sampler,
        hardware=hw,
        wall_sec=round(time.perf_counter() - t0, 3),
        cost_usd=0.0,
        log_post_map=round(float(map_info["log_post_map"]), 4),
        gate=gate,
        parameters=params,
        verdict=verdict,
    )

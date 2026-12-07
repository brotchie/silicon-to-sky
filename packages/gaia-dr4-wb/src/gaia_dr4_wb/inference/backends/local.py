"""Local CPU/GPU backend and empirical hardware cost estimator derived from A100 benchmarks & meganuts V5.5 measurements."""

from __future__ import annotations

import pandas as pd

from ...contracts import FitResult, RunSpec
from ..nuts_runner import run_fit_from_spec

# Measured per-fit cost estimates on real N=6,061, D=8 Gaia DR4 wide-binary catalog
ESTIMATED_COST_USD_PER_FIT: dict[str, float] = {
    "local-map": 0.0,
    "local-cpu-nuts": 0.0,
    "cpp-cpu-nuts": 0.0,  # meganuts multi-threaded C++17 CPU mirror ($0 locally)
    "whitened-nuts": 0.0,
    "fsm-nuts": 0.0,
    "chees-hmc": 0.0,
    "jittered-mhmc": 0.0,
    "psis-is": 0.0085,  # 9.8s Sobol Student-t_6 IS on A100 ($0.55 / 65 fits), $0 locally
    "modal-cpu-fanout": 0.0236,  # 4vCPU/8GB @ $0.25/hr ($1.53 / 65 fits)
    "modal-gpu": 0.0381,  # Pure-JAX ChEES-HMC / FSM-NUTS on A100 ($2.48 / 65 fits)
    "cuda-megakernel": 0.0017,  # meganuts V5.5 persistent CUDA megakernel: 2.01s/fit on A100 ($0.11 / 65 fits)
}


def estimate_cost_usd(sampler: str, n_fits: int = 1) -> float:
    """Return estimated cloud spend in USD for `n_fits` runs on `sampler`."""
    return round(ESTIMATED_COST_USD_PER_FIT.get(sampler, 0.05) * max(int(n_fits), 1), 5)


def run_local_spec(df: pd.DataFrame, spec: RunSpec, **kwargs) -> FitResult:
    """Execute a `RunSpec` locally on CPU/GPU."""
    return run_fit_from_spec(df, spec, **kwargs)

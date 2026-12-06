"""Modal GPU (L4 / A100) dispatcher planner with fail-closed budget guard (`exit_code = 4`)."""

from __future__ import annotations

from typing import Any

from ...contracts import RunSpec
from .local import estimate_cost_usd

A100_80_RATE_USD_HR = 2.50 + 4 * 0.04716 + 32 * 0.0080  # $2.94464 / hr
L4_RATE_USD_HR = 0.80 + 4 * 0.04716 + 16 * 0.0080  # $1.11664 / hr


def check_budget_guard(estimated_cost_usd: float, max_budget_usd: float) -> tuple[bool, str]:
    if estimated_cost_usd > max_budget_usd:
        return False, f"Estimated cost ${estimated_cost_usd:.4f} exceeds --max-budget-usd ${max_budget_usd:.4f}"
    return True, "within_budget"


def plan_modal_gpu_dispatch(specs: list[RunSpec], gpu: str = "A100-80GB") -> dict[str, Any]:
    """Return a deterministic dry-run GPU cost & latency plan grounded in Horse Race benchmarks."""
    n_fits = len(specs)
    sampler = specs[0].sampler if specs else "psis-is"
    est_cost = estimate_cost_usd(sampler, n_fits=n_fits)
    sec_per_fit = 10.4 if sampler == "psis-is" else (29.1 if gpu.startswith("A100") else 49.3)
    return {
        "backend": "modal-gpu",
        "gpu": gpu,
        "rate_usd_hr": round(A100_80_RATE_USD_HR if gpu.startswith("A100") else L4_RATE_USD_HR, 4),
        "sampler": sampler,
        "n_fits": n_fits,
        "estimated_wall_sec": round(n_fits * sec_per_fit, 1),
        "estimated_cost_usd": est_cost,
    }

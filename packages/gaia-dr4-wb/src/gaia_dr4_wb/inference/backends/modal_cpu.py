"""Modal CPU-only (4 vCPU / 8 GB @ $0.2526/hr) parallel fan-out planner & cost estimator."""

from __future__ import annotations

from typing import Any

from ...contracts import RunSpec

CPU_4V_8G_RATE_USD_HR = 4 * 0.04716 + 8 * 0.0080  # $0.25264 / hr


def plan_modal_cpu_fanout(specs: list[RunSpec], n_containers: int = 20) -> dict[str, Any]:
    """Produce a dry-run cost & wall-time plan for parallel Modal CPU-only C++17 MT NUTS fan-out."""
    n_fits = len(specs)
    est_fit_sec = 306.0  # Empirically measured on Modal 4vCPU/8GB (Track D)
    waves = max(1, (n_fits + n_containers - 1) // n_containers)
    est_wall_sec = waves * est_fit_sec
    est_cost_usd = (n_fits * est_fit_sec / 3600.0) * CPU_4V_8G_RATE_USD_HR
    return {
        "backend": "modal-cpu-fanout",
        "hardware": "Modal CPU (4 vCPU / 8 GB)",
        "rate_usd_hr": round(CPU_4V_8G_RATE_USD_HR, 4),
        "n_fits": n_fits,
        "n_containers": min(n_containers, max(n_fits, 1)),
        "estimated_wall_sec": round(est_wall_sec, 1),
        "estimated_cost_usd": round(est_cost_usd, 4),
    }

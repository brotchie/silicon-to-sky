"""Execution backends (local CPU/GPU, Modal CPU-only fan-out, Modal GPU + budget guard)."""

from .local import estimate_cost_usd, run_local_spec
from .modal_cpu import plan_modal_cpu_fanout
from .modal_gpu import check_budget_guard, plan_modal_gpu_dispatch

__all__ = [
    "check_budget_guard",
    "estimate_cost_usd",
    "plan_modal_cpu_fanout",
    "plan_modal_gpu_dispatch",
    "run_local_spec",
]

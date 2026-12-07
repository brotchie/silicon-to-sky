"""meganuts: Header-only persistent CUDA & C++17 megakernel NUTS sampler."""

from .compiler import (
    BuildResult,
    PtxasKernelInfo,
    compile_cpu,
    compile_cuda,
    include_dir,
    parse_ptxas_log,
)
from .morton import cell_morton_perm, morton_key_2d, morton_sort_nd
from .profiler import (
    NcuKernelProfile,
    NcuOptimizationAdvice,
    dump_sass,
    parse_ncu_details,
    parse_sass_instruction_mix,
    run_ncu_profile,
)
from .verify import (
    c2st_quadratic_auc,
    check_gate1_pointwise,
    check_grad_vs_fd,
    evaluate_5gate_equivalence,
    psis_khat,
    split_rhat_ess_bulk_tail,
)
from .whitening import compute_map_whitening

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "BuildResult",
    "PtxasKernelInfo",
    "NcuKernelProfile",
    "NcuOptimizationAdvice",
    "include_dir",
    "compile_cpu",
    "compile_cuda",
    "parse_ptxas_log",
    "parse_ncu_details",
    "parse_sass_instruction_mix",
    "dump_sass",
    "run_ncu_profile",
    "morton_key_2d",
    "morton_sort_nd",
    "cell_morton_perm",
    "compute_map_whitening",
    "check_grad_vs_fd",
    "check_gate1_pointwise",
    "split_rhat_ess_bulk_tail",
    "c2st_quadratic_auc",
    "psis_khat",
    "evaluate_5gate_equivalence",
]

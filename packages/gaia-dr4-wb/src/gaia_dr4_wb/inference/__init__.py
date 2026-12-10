"""Inference packing, MAP+Laplace whitening, fast samplers (PSIS-IS, ChEES, FSM-NUTS, CUDA megakernel), and mocks."""

from .evidence import (
    compute_delta_lnz_qumond_vs_newton,
    compute_marginal_lnz,
    sample_sobol_product_student_t,
)
from .local_map import compute_map_and_whitening
from .mocks import generate_synthetic_dataset, run_mock_recovery
from .nuts_runner import compute_split_rhat_ess, run_fit_from_spec
from .pack import pack_catalog_for_spec
from .profile import profile_kernels
from .samplers import (
    psis_khat_approx,
    run_chees_hmc,
    run_fsm_nuts,
    run_jittered_mhmc,
    run_sobol_psis_is,
    run_whitened_numpyro_nuts,
)

__all__ = [
    "compute_delta_lnz_qumond_vs_newton",
    "compute_map_and_whitening",
    "compute_marginal_lnz",
    "compute_split_rhat_ess",
    "generate_synthetic_dataset",
    "pack_catalog_for_spec",
    "profile_kernels",
    "psis_khat_approx",
    "run_chees_hmc",
    "run_fit_from_spec",
    "run_fsm_nuts",
    "run_jittered_mhmc",
    "run_mock_recovery",
    "run_sobol_psis_is",
    "run_whitened_numpyro_nuts",
    "sample_sobol_product_student_t",
]

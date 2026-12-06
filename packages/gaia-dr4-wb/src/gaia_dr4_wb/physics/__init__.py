"""Wide-binary physical constants, exact 3D kinematics, 3D dust, pluggable mass relations, and QUMOND/EFE gravity."""

from .constants import A0_MOND, AU_M, DEG2RAD, DR4_EA_BASELINE_YR, GM_SUN, K_PM_KMS, PC_M, YR_S
from .dust_3d import gaia_extinction_from_a550, query_a550, query_gaia_extinction
from .gravity import (
    get_qumond_lut_np,
    nu_mls,
    nu_simple,
    qumond_g_ratio_jax,
    qumond_velocity_boost,
    solve_ye_newtonian,
    velocity_boost_from_alpha_grav,
)
from .kinematics import compute_pair_kinematics, icrs_to_gal_ecl, simulate_wide_binaries, sky_triad, solve_kepler
from .mass_relations import (
    MASS_MODEL_REGISTRY,
    cmd_delta_mg,
    estimate_ms_mass,
    mass_from_hwang24_mc,
    mass_from_mg,
    mass_from_mg_eem2022,
    ms_mg_from_bprp,
)

__all__ = [
    "A0_MOND",
    "AU_M",
    "DEG2RAD",
    "DR4_EA_BASELINE_YR",
    "GM_SUN",
    "K_PM_KMS",
    "MASS_MODEL_REGISTRY",
    "PC_M",
    "YR_S",
    "cmd_delta_mg",
    "compute_pair_kinematics",
    "estimate_ms_mass",
    "gaia_extinction_from_a550",
    "get_qumond_lut_np",
    "icrs_to_gal_ecl",
    "mass_from_hwang24_mc",
    "mass_from_mg",
    "mass_from_mg_eem2022",
    "ms_mg_from_bprp",
    "nu_mls",
    "nu_simple",
    "query_a550",
    "query_gaia_extinction",
    "qumond_g_ratio_jax",
    "qumond_velocity_boost",
    "simulate_wide_binaries",
    "sky_triad",
    "solve_kepler",
    "solve_ye_newtonian",
    "velocity_boost_from_alpha_grav",
]

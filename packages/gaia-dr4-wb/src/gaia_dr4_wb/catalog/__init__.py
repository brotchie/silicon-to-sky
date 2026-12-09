"""Wide-binary catalog construction, schema validation, and declarative slicing."""

from .background import compute_shifted_dec_background, estimate_empirical_bg_prior
from .build import (
    assign_equal_area_sky_patch,
    build_primary_catalog_from_stars,
    build_primary_catalog_from_store,
    compute_pair_position_angles_deg,
)
from .export import (
    REQUIRED_COLUMN_NAMES,
    export_catalog,
    load_catalog,
    recompute_catalog_masses,
    validate_catalog_dataframe,
)
from .null_calibration import (
    apply_calibrated_cut_ladder,
    apply_strict_clean_cuts,
    audit_close_pair_blending,
    calibrate_null_controls,
    compute_empirical_ms_ridge,
    lookup_magnitude_thresholds,
    sample_matched_single_controls,
    slice_catalog_for_spec,
)
from .pair_finder import find_wide_pairs_3d_dust

__all__ = [
    "REQUIRED_COLUMN_NAMES",
    "apply_calibrated_cut_ladder",
    "apply_strict_clean_cuts",
    "assign_equal_area_sky_patch",
    "audit_close_pair_blending",
    "build_primary_catalog_from_stars",
    "build_primary_catalog_from_store",
    "calibrate_null_controls",
    "compute_empirical_ms_ridge",
    "compute_pair_position_angles_deg",
    "compute_shifted_dec_background",
    "estimate_empirical_bg_prior",
    "export_catalog",
    "find_wide_pairs_3d_dust",
    "load_catalog",
    "lookup_magnitude_thresholds",
    "recompute_catalog_masses",
    "sample_matched_single_controls",
    "slice_catalog_for_spec",
    "validate_catalog_dataframe",
]

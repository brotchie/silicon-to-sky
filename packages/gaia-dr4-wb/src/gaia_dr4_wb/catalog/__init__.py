"""Wide-binary catalog construction, 3D-dust enrichment, empirical null calibration, and schema-validated export."""

from .export import export_catalog, load_catalog, recompute_catalog_masses, validate_catalog_dataframe
from .null_calibration import apply_strict_clean_cuts, compute_empirical_ms_ridge, slice_catalog_for_spec
from .pair_finder import find_wide_pairs_3d_dust

__all__ = [
    "apply_strict_clean_cuts",
    "compute_empirical_ms_ridge",
    "export_catalog",
    "find_wide_pairs_3d_dust",
    "load_catalog",
    "recompute_catalog_masses",
    "slice_catalog_for_spec",
    "validate_catalog_dataframe",
]

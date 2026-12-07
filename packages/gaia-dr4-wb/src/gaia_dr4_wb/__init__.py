"""gaia-dr4-wb: Gaia DR4 wide-binary gravity & orbital population inference."""

from .contracts import (
    CATALOG_COLUMNS,
    CatalogColumn,
    CatalogSchema,
    CliEnvelope,
    CliError,
    ConvergenceGate,
    FitResult,
    ParameterSummary,
    RunSpec,
    export_json_schemas,
)
from .inference.nuts_runner import run_fit_from_spec
from .inference.pack import pack_catalog_for_spec
from .likelihood.models import PARAM_NAMES, build_log_posterior

__version__ = "1.2.0"

__all__ = [
    "__version__",
    "CATALOG_COLUMNS",
    "CatalogColumn",
    "CatalogSchema",
    "CliEnvelope",
    "CliError",
    "ConvergenceGate",
    "FitResult",
    "PARAM_NAMES",
    "ParameterSummary",
    "RunSpec",
    "build_log_posterior",
    "export_json_schemas",
    "pack_catalog_for_spec",
    "run_fit_from_spec",
]

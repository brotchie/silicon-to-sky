"""gaia-dr4-io: Three-tier ESA Gaia DR4 Parquet/epoch data store and agentic CLI."""

from .bundle import BundleStore, verify_sha256_manifest
from .cdn_range import BufferedHTTPRangeFile, CDNRangeStore, DR4CDNStreamer, tap_query
from .nas_parquet import LocalNASStore
from .protocol import (
    EXIT_BACKEND_MISSING,
    EXIT_BUDGET_GUARD,
    EXIT_GATE_FAILED,
    EXIT_OK,
    EXIT_USAGE,
    CliEnvelope,
    CliError,
    DR4Store,
    EpochKind,
    StoreMode,
    StoreStatus,
    emit_cli_envelope,
    open_store,
)
from .regions import extract_shard_region, filter_shards_for_sids, sid_to_healpix12, sid_to_region_prefix

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BufferedHTTPRangeFile",
    "BundleStore",
    "CDNRangeStore",
    "CliEnvelope",
    "CliError",
    "DR4CDNStreamer",
    "DR4Store",
    "EXIT_BACKEND_MISSING",
    "EXIT_BUDGET_GUARD",
    "EXIT_GATE_FAILED",
    "EXIT_OK",
    "EXIT_USAGE",
    "EpochKind",
    "LocalNASStore",
    "StoreMode",
    "StoreStatus",
    "emit_cli_envelope",
    "extract_shard_region",
    "filter_shards_for_sids",
    "open_store",
    "sid_to_healpix12",
    "sid_to_region_prefix",
    "tap_query",
    "verify_sha256_manifest",
]

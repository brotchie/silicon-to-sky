"""DR4Store protocol, uniform CLI JSON envelope, exit codes, and store auto-detection."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal, NoReturn, Protocol, runtime_checkable

import pyarrow as pa
import typer
from pydantic import BaseModel, Field

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_GATE_FAILED = 3
EXIT_BUDGET_GUARD = 4
EXIT_BACKEND_MISSING = 5

StoreMode = Literal["auto", "bundle", "cdn-range", "local-nas"]
EpochKind = Literal["ea", "rv"]


class StoreStatus(BaseModel):
    mode: str
    available: bool
    root_path: str | None = None
    tiers_present: list[str] = Field(default_factory=list)
    cdn_reachable: bool | None = None
    notes: str = ""


class CliError(BaseModel):
    code: str
    message: str
    fix_cmd: str | None = None


class CliEnvelope(BaseModel):
    """Uniform structured CLI output envelope shared across `dr4` and `wb` commands."""

    ok: bool
    command: str
    exit_code: int
    provenance: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    data: Any = None
    warnings: list[str] = Field(default_factory=list)
    error: CliError | None = None


def emit_cli_envelope(env: CliEnvelope, as_json: bool) -> NoReturn:
    """Print `CliEnvelope` as pretty JSON (`--json`) or human-readable summary and exit with `env.exit_code`."""
    if as_json:
        typer.echo(env.model_dump_json(indent=2))
    elif env.ok:
        typer.echo(f"[{env.command}] OK: {json.dumps(env.data, default=str)}")
    else:
        msg = env.error.message if env.error else "Unknown error"
        fix = f" (fix: {env.error.fix_cmd})" if env.error and env.error.fix_cmd else ""
        typer.echo(f"[{env.command}] ERROR ({env.exit_code}): {msg}{fix}", err=True)
    raise typer.Exit(code=env.exit_code)


@runtime_checkable
class DR4Store(Protocol):
    mode: str

    def status(self) -> StoreStatus: ...

    def query_sources(self, sql_where: str, columns: list[str] | None = None, limit: int | None = None) -> pa.Table: ...

    def fetch_epochs(
        self,
        source_ids: list[int],
        kind: EpochKind,
        columns: list[str] | None = None,
    ) -> pa.Table: ...

    def get_asset_path(self, rel_name: str) -> Path: ...


def default_nas_root() -> Path | None:
    env = os.environ.get("GAIA_DR4_NAS_ROOT")
    if env:
        p = Path(env)
        return p if p.exists() else None
    for cand in (Path("/Volumes/astro/gaia_dr4"), Path("/mnt/gaia_dr4")):
        if cand.exists():
            return cand
    return None


def default_bundle_root() -> Path | None:
    env = os.environ.get("GAIA_DR4_BUNDLE_DIR")
    if env:
        p = Path(env)
        return p if p.exists() else None
    for cand in (
        Path.home() / ".cache" / "silicon-to-sky" / "gaia-dr4-wb",
        Path.home() / ".cache" / "gaia-dr4-io" / "bundle",
    ):
        if (cand / "dr4_wb_primary_catalog.parquet").exists():
            return cand
    return None


def open_store(
    mode: StoreMode = "auto",
    nas_root: Path | str | None = None,
    bundle_dir: Path | str | None = None,
    cache_dir: Path | str | None = None,
) -> DR4Store:
    """Auto-detect or open a specific DR4Store tier (`bundle`, `cdn-range`, `local-nas`)."""
    from .bundle import BundleStore
    from .cdn_range import CDNRangeStore
    from .nas_parquet import LocalNASStore

    if mode == "local-nas":
        root = Path(nas_root) if nas_root else default_nas_root()
        if root is None or not root.exists():
            raise FileNotFoundError("Local Gaia DR4 NAS root not mounted. Set GAIA_DR4_NAS_ROOT or pass --nas-root.")
        return LocalNASStore(root)

    if mode == "bundle":
        bdir = Path(bundle_dir) if bundle_dir else default_bundle_root()
        if bdir is None or not bdir.exists():
            raise FileNotFoundError(
                "Release bundle directory not found. Set GAIA_DR4_BUNDLE_DIR or run `wb catalog fetch-bundle`."
            )
        return BundleStore(bdir)

    if mode == "cdn-range":
        cdir = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "gaia-dr4-io"
        return CDNRangeStore(cache_dir=cdir)

    # mode == "auto": prefer local-nas -> bundle -> cdn-range
    nr = Path(nas_root) if nas_root else default_nas_root()
    if nr is not None and nr.exists():
        return LocalNASStore(nr)
    bd = Path(bundle_dir) if bundle_dir else default_bundle_root()
    if bd is not None and bd.exists():
        return BundleStore(bd)
    cdir = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "gaia-dr4-io"
    return CDNRangeStore(cache_dir=cdir)

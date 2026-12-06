"""`wb catalog {validate, slice, fetch-bundle}` subcommands."""

from __future__ import annotations

import time
from pathlib import Path

import typer
from gaia_dr4_io import open_store

from .. import __version__
from ..catalog.export import load_catalog, validate_catalog_dataframe
from ..catalog.null_calibration import slice_catalog_for_spec
from ..contracts import (
    EXIT_BACKEND_MISSING,
    EXIT_GATE_FAILED,
    EXIT_OK,
    CliEnvelope,
    CliError,
    RunSpec,
    emit_cli_envelope,
)

catalog_app = typer.Typer(no_args_is_help=True)


@catalog_app.command("validate")
def validate_cmd(
    path: Path | None = typer.Option(
        None, "--path", help="Path to catalog Parquet/CSV (auto-detected from DR4Store if omitted)"
    ),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Validate a wide-binary catalog against the 63-column v1.1 `catalog.schema.json` contract."""
    t0 = time.perf_counter()
    try:
        if path is None:
            st = open_store("bundle")
            path = st.get_asset_path("dr4_wb_primary_catalog.parquet")
        if not path.exists():
            raise FileNotFoundError(f"Catalog file not found: {path}")
        df = load_catalog(path)
        rep = validate_catalog_dataframe(df)
        env = CliEnvelope(
            ok=rep["valid"],
            command="wb catalog validate",
            exit_code=EXIT_OK if rep["valid"] else EXIT_GATE_FAILED,
            provenance={"package_version": __version__, "catalog_path": str(path)},
            metrics={"wall_sec": round(time.perf_counter() - t0, 4)},
            data=rep,
        )
    except FileNotFoundError as exc:
        env = CliEnvelope(
            ok=False,
            command="wb catalog validate",
            exit_code=EXIT_BACKEND_MISSING,
            error=CliError(code="CATALOG_MISSING", message=str(exc), fix_cmd="wb catalog fetch-bundle --json"),
        )
    emit_cli_envelope(env, as_json)


@catalog_app.command("slice")
def slice_cmd(
    spec_path: Path = typer.Option(..., "--spec", help="Path to RunSpec JSON"),
    catalog: Path = typer.Option(..., "--catalog", help="Input Parquet/CSV catalog"),
    out: Path = typer.Option(..., "--out", help="Output sliced Parquet/CSV path"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Apply RunSpec cuts (hemisphere, jackknife patch, vt_max) deterministically to a catalog."""
    t0 = time.perf_counter()
    spec = RunSpec.model_validate_json(spec_path.read_text(encoding="utf-8"))
    df = load_catalog(catalog)
    sliced = slice_catalog_for_spec(df, spec)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".parquet":
        sliced.to_parquet(out, index=False)
    else:
        sliced.to_csv(out, index=False)
    emit_cli_envelope(
        CliEnvelope(
            ok=True,
            command="wb catalog slice",
            exit_code=EXIT_OK,
            provenance={"package_version": __version__, "spec_hash": spec.spec_hash()},
            metrics={"wall_sec": round(time.perf_counter() - t0, 4)},
            data={"n_in": len(df), "n_out": len(sliced), "out": str(out)},
        ),
        as_json,
    )


@catalog_app.command("fetch-bundle")
def fetch_bundle_cmd(
    dest: Path = typer.Option(Path("./wb_bundle"), "--dest"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Report release bundle manifest assets and local resolution status."""
    pkg_root = Path(__file__).resolve().parents[3]
    checksums = pkg_root / "data" / "checksums.sha256"
    emit_cli_envelope(
        CliEnvelope(
            ok=True,
            command="wb catalog fetch-bundle",
            exit_code=EXIT_OK,
            provenance={"package_version": __version__},
            data={
                "dest": str(dest),
                "manifest": str(checksums),
                "assets": [
                    "dr4_wb_primary_catalog.parquet",
                    "dust/lallement22_lbd_300pc.npz",
                    "hwang24/hwang24_mlp_weights.npz",
                ],
                "note": "Set GAIA_DR4_BUNDLE_DIR to point to a local checkout or Zenodo/HF release bundle.",
            },
        ),
        as_json,
    )

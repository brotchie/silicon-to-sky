"""`wb catalog {build, validate, slice, fetch-bundle}` subcommands."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import requests
import typer
from gaia_dr4_io import StoreMode, open_store, verify_sha256_manifest

from .. import __version__
from ..catalog.build import DEFAULT_SOURCE_WHERE, build_primary_catalog_from_store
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


@catalog_app.command("build")
def build_cmd(
    out: Path = typer.Option(..., "--out", help="Output 63-column catalog Parquet/CSV path"),
    store: StoreMode = typer.Option("auto", "--store", help="DR4Store tier: auto, local-nas, cdn-range, bundle"),
    nas_root: Path | None = typer.Option(None, "--nas-root"),
    where: str = typer.Option(DEFAULT_SOURCE_WHERE, "--where", help="SQL WHERE filter on gaia_source"),
    limit: int | None = typer.Option(None, "--limit", help="Optional row limit for smoke builds"),
    mass_model: str = typer.Option("eem2022", "--mass-model"),
    dust_npz: Path | None = typer.Option(None, "--dust-npz", help="Optional Lallement+22 3D dust .npz path"),
    extract_epochs: bool = typer.Option(True, "--extract-epochs/--no-extract-epochs"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Build the 63-column v1.1 wide-binary catalog from a DR4Store (Stage 1 pairs + Stage 2 AGIS/RVS epochs)."""
    t0 = time.perf_counter()
    try:
        st = open_store(mode=store, nas_root=nas_root)
        rep = build_primary_catalog_from_store(
            store=st,
            out_path=out,
            sql_where=where,
            limit=limit,
            mass_model=mass_model,
            dust_npz_path=str(dust_npz) if dust_npz else None,
            extract_epochs=extract_epochs,
        )
        emit_cli_envelope(
            CliEnvelope(
                ok=True,
                command="wb catalog build",
                exit_code=EXIT_OK,
                provenance={"package_version": __version__, "store": st.mode, "mass_model": mass_model},
                metrics={"wall_sec": round(time.perf_counter() - t0, 3)},
                data=rep,
            ),
            as_json,
        )
    except FileNotFoundError as exc:
        emit_cli_envelope(
            CliEnvelope(
                ok=False,
                command="wb catalog build",
                exit_code=EXIT_BACKEND_MISSING,
                error=CliError(
                    code="STORE_OR_ASSET_MISSING",
                    message=str(exc),
                    fix_cmd="Set GAIA_DR4_NAS_ROOT / GAIA_DR4_DUST_NPZ or pass --nas-root / --dust-npz",
                ),
            ),
            as_json,
        )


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


def _download_atomic(url: str, dest: Path, timeout: int = 120) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, suffix=".tmp")
    n_bytes = 0
    try:
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with os.fdopen(fd, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
                        n_bytes += len(chunk)
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return n_bytes


@catalog_app.command("fetch-bundle")
def fetch_bundle_cmd(
    dest: Path = typer.Option(Path.home() / ".cache" / "silicon-to-sky" / "gaia-dr4-wb", "--dest"),
    base_url: str | None = typer.Option(
        None, "--base-url", help="Optional HTTP(S) mirror base URL hosting the release bundle assets"
    ),
    verify: bool = typer.Option(True, "--verify/--no-verify", help="Verify SHA-256 manifest after download"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Inspect or download & SHA-256 verify the v1.1 Gaia DR4 wide-binary release bundle."""
    t0 = time.perf_counter()
    pkg_root = Path(__file__).resolve().parents[3]
    checksums = pkg_root / "data" / "checksums.sha256"
    assets = [
        "dr4_wb_primary_catalog.parquet",
        "dust/lallement22_lbd_300pc.npz",
        "hwang24/hwang24_mlp_weights.npz",
    ]
    if base_url is None:
        emit_cli_envelope(
            CliEnvelope(
                ok=True,
                command="wb catalog fetch-bundle",
                exit_code=EXIT_OK,
                provenance={"package_version": __version__},
                metrics={"wall_sec": round(time.perf_counter() - t0, 4)},
                data={
                    "dest": str(dest),
                    "manifest": str(checksums),
                    "assets": assets,
                    "note": "Pass --base-url <url> to download & SHA-256 verify, or set GAIA_DR4_BUNDLE_DIR.",
                },
            ),
            as_json,
        )

    downloaded: dict[str, int] = {}
    root_url = base_url.rstrip("/")
    for rel in assets:
        target = dest / rel
        if not target.exists():
            downloaded[rel] = _download_atomic(f"{root_url}/{rel}", target)
        else:
            downloaded[rel] = target.stat().st_size

    if verify:
        report = verify_sha256_manifest(checksums, dest) if checksums.exists() else {}
        all_ok = bool(report) and all(bool(v["ok"]) for v in report.values())
    else:
        report = {}
        all_ok = True
    emit_cli_envelope(
        CliEnvelope(
            ok=all_ok,
            command="wb catalog fetch-bundle",
            exit_code=EXIT_OK if all_ok else EXIT_GATE_FAILED,
            provenance={"package_version": __version__, "base_url": root_url},
            metrics={"wall_sec": round(time.perf_counter() - t0, 4)},
            data={"dest": str(dest), "downloaded_bytes": downloaded, "checksum_ok": all_ok, "verification": report},
        ),
        as_json,
    )

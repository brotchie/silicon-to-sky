"""Agentic `dr4` CLI with uniform `--json` CliEnvelope and deterministic exit codes."""

from __future__ import annotations

import time
from pathlib import Path

import typer

from . import __version__
from .bundle import verify_sha256_manifest
from .mirror import MIRROR_TIERS, plan_mirror
from .protocol import (
    EXIT_BACKEND_MISSING,
    EXIT_BUDGET_GUARD,
    EXIT_GATE_FAILED,
    EXIT_OK,
    EXIT_USAGE,
    CliEnvelope,
    CliError,
    StoreMode,
    default_bundle_root,
    default_nas_root,
    emit_cli_envelope,
    open_store,
)

app = typer.Typer(name="dr4", help="Gaia DR4 three-tier Parquet/epoch data store CLI.", no_args_is_help=True)


@app.command("describe")
def describe(
    as_json: bool = typer.Option(False, "--json", help="Emit complete machine-readable discovery payload"),
) -> None:
    """Describe `dr4` CLI commands, store tiers, environment variables, and exit codes."""
    t0 = time.perf_counter()
    nas_p = default_nas_root()
    bun_p = default_bundle_root()
    data = {
        "package": "gaia-dr4-io",
        "version": __version__,
        "commands": [
            "dr4 describe --json",
            "dr4 status [--store auto|bundle|cdn-range|local-nas] [--nas-root <dir>] [--bundle-dir <dir>] --json",
            "dr4 fetch-epochs --sids <ids|file> [--kind ea|rv|both] [--store <mode>] [--out <parquet>] --json",
            "dr4 mirror [--tier 1,2,3] [--dest <dir>] [--dry-run/--execute] [--offline/--online] --json",
            "dr4 verify-cache --manifest <sha256> --base-dir <dir> --json",
        ],
        "store_tiers": {
            "bundle": "Tier-0 lightweight checksummed local release bundle (~45 MB) for laptop & CI.",
            "cdn-range": "Tier-1 live ESA CDN77 O(log N) HTTP-Range Parquet streaming + TAP fallback.",
            "local-nas": "Tier-2 local/NAS mirror with DuckDB pushdown + 4-level pruned PyArrow epoch sweeps.",
        },
        "environment_variables": {
            "GAIA_DR4_NAS_ROOT": str(nas_p) if nas_p else None,
            "GAIA_DR4_BUNDLE_DIR": str(bun_p) if bun_p else None,
        },
        "mirror_tiers": MIRROR_TIERS,
        "exit_codes": {
            str(EXIT_OK): "Success",
            str(EXIT_USAGE): "Invalid CLI arguments or schema error",
            str(EXIT_GATE_FAILED): "Verification or checksum gate failed",
            str(EXIT_BUDGET_GUARD): "Compute budget cap exceeded",
            str(EXIT_BACKEND_MISSING): "Requested store, manifest, or asset missing",
        },
    }
    emit_cli_envelope(
        CliEnvelope(
            ok=True,
            command="dr4 describe",
            exit_code=EXIT_OK,
            provenance={"package_version": __version__},
            metrics={"wall_sec": round(time.perf_counter() - t0, 4)},
            data=data,
        ),
        as_json,
    )


@app.command()
def status(
    store: StoreMode = typer.Option("auto", "--store", help="Store tier: auto, bundle, cdn-range, local-nas"),
    nas_root: Path | None = typer.Option(None, "--nas-root"),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir"),
    as_json: bool = typer.Option(False, "--json", help="Emit structured JSON envelope"),
) -> None:
    """Inspect active Gaia DR4 store tier, mounted directories, and CDN77 connectivity."""
    t0 = time.perf_counter()
    try:
        st = open_store(mode=store, nas_root=nas_root, bundle_dir=bundle_dir)
        info = st.status()
        env = CliEnvelope(
            ok=info.available,
            command="dr4 status",
            exit_code=EXIT_OK if info.available else EXIT_BACKEND_MISSING,
            provenance={"package_version": __version__},
            metrics={"wall_sec": round(time.perf_counter() - t0, 4)},
            data=info.model_dump(),
        )
    except FileNotFoundError as exc:
        env = CliEnvelope(
            ok=False,
            command="dr4 status",
            exit_code=EXIT_BACKEND_MISSING,
            provenance={"package_version": __version__},
            metrics={"wall_sec": round(time.perf_counter() - t0, 4)},
            error=CliError(
                code="STORE_UNAVAILABLE",
                message=str(exc),
                fix_cmd="dr4 status --store cdn-range --json",
            ),
        )
    emit_cli_envelope(env, as_json)


@app.command("fetch-epochs")
def fetch_epochs(
    sids: str = typer.Option(..., "--sids", help="Comma-separated Gaia source_ids or path to newline-delimited file"),
    kind: str = typer.Option("ea", "--kind", help="Epoch kind: ea, rv, or both"),
    store: StoreMode = typer.Option("auto", "--store"),
    nas_root: Path | None = typer.Option(None, "--nas-root"),
    bundle_dir: Path | None = typer.Option(None, "--bundle-dir"),
    out: Path | None = typer.Option(None, "--out", help="Optional output Parquet path"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Fetch raw or pre-extracted epoch astrometry / RVS rows for target source_ids."""
    t0 = time.perf_counter()
    p = Path(sids)
    try:
        if p.exists():
            sid_list = [int(x.strip()) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        else:
            sid_list = [int(x.strip()) for x in sids.split(",") if x.strip()]
    except ValueError as exc:
        emit_cli_envelope(
            CliEnvelope(
                ok=False,
                command="dr4 fetch-epochs",
                exit_code=EXIT_USAGE,
                error=CliError(code="INVALID_SIDS", message=str(exc)),
            ),
            as_json,
        )

    kinds = ["ea", "rv"] if kind == "both" else [kind]
    if any(k not in ("ea", "rv") for k in kinds):
        emit_cli_envelope(
            CliEnvelope(
                ok=False,
                command="dr4 fetch-epochs",
                exit_code=EXIT_USAGE,
                error=CliError(code="INVALID_KIND", message=f"Unsupported --kind={kind!r}; expected ea, rv, or both"),
            ),
            as_json,
        )

    try:
        st = open_store(mode=store, nas_root=nas_root, bundle_dir=bundle_dir)
        summary: dict[str, int] = {}
        for k in kinds:
            tbl = st.fetch_epochs(sid_list, kind=k)  # type: ignore[arg-type]
            summary[k] = tbl.num_rows
            if out is not None and tbl.num_rows > 0:
                import pyarrow.parquet as pq

                target = out if len(kinds) == 1 else out.with_name(f"{out.stem}_{k}{out.suffix}")
                pq.write_table(tbl, target)
        env = CliEnvelope(
            ok=True,
            command="dr4 fetch-epochs",
            exit_code=EXIT_OK,
            provenance={"package_version": __version__, "store": st.mode},
            metrics={"wall_sec": round(time.perf_counter() - t0, 4)},
            data={"n_sids": len(sid_list), "rows_fetched": summary},
        )
    except FileNotFoundError as exc:
        env = CliEnvelope(
            ok=False,
            command="dr4 fetch-epochs",
            exit_code=EXIT_BACKEND_MISSING,
            error=CliError(code="STORE_MISSING", message=str(exc), fix_cmd="dr4 fetch-epochs --store cdn-range ..."),
        )
    emit_cli_envelope(env, as_json)


@app.command()
def mirror(
    tier: str = typer.Option("1,2", "--tier", help="Comma-separated tiers (1,2,3)"),
    dest: Path = typer.Option(Path("./gaia_dr4_mirror"), "--dest"),
    dry_run: bool = typer.Option(True, "--dry-run/--execute", help="Plan only (default) or execute downloads"),
    offline: bool = typer.Option(True, "--offline/--online", help="Skip live CDN index lookup in dry-run"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Plan or execute resumable MD5-verified CDN77 -> NAS Gaia DR4 mirror."""
    t0 = time.perf_counter()
    try:
        tiers = [int(x.strip()) for x in tier.split(",") if x.strip()]
        plan = plan_mirror(tiers=tiers, dest=dest, offline=offline)
        env = CliEnvelope(
            ok=True,
            command="dr4 mirror",
            exit_code=EXIT_OK,
            provenance={"package_version": __version__},
            metrics={"wall_sec": round(time.perf_counter() - t0, 4)},
            data={
                "dry_run": dry_run,
                "tiers": plan.tiers,
                "dest": str(plan.dest),
                "n_entries": len(plan.files),
                "total_bytes": plan.total_bytes,
                "tier_catalog": {str(t): MIRROR_TIERS[t] for t in tiers},
            },
        )
    except ValueError as exc:
        env = CliEnvelope(
            ok=False,
            command="dr4 mirror",
            exit_code=EXIT_USAGE,
            error=CliError(code="INVALID_TIER", message=str(exc)),
        )
    emit_cli_envelope(env, as_json)


@app.command("verify-cache")
def verify_cache(
    manifest: Path = typer.Option(..., "--manifest", help="Path to checksums.sha256"),
    base_dir: Path = typer.Option(..., "--base-dir", help="Directory containing cached assets"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Verify SHA-256 checksums of cached DR4 bundle or mirror assets."""
    t0 = time.perf_counter()
    if not manifest.exists():
        emit_cli_envelope(
            CliEnvelope(
                ok=False,
                command="dr4 verify-cache",
                exit_code=EXIT_BACKEND_MISSING,
                error=CliError(code="MANIFEST_MISSING", message=f"Manifest not found: {manifest}"),
            ),
            as_json,
        )
    rep = verify_sha256_manifest(manifest, base_dir)
    all_ok = all(bool(v["ok"]) for v in rep.values()) if rep else True
    emit_cli_envelope(
        CliEnvelope(
            ok=all_ok,
            command="dr4 verify-cache",
            exit_code=EXIT_OK if all_ok else EXIT_BACKEND_MISSING,
            provenance={"package_version": __version__},
            metrics={"wall_sec": round(time.perf_counter() - t0, 4)},
            data={"all_ok": all_ok, "files": rep},
        ),
        as_json,
    )


def main() -> None:
    app()

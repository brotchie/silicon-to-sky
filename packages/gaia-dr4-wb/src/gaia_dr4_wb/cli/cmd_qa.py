"""`wb describe`, `wb schema`, `wb issues`, `wb profile`, `wb verify`, and `wb synthesize` commands."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Callable
from importlib import resources as importlib_resources
from pathlib import Path

import typer
from gaia_dr4_io import open_store

from .. import __version__
from ..contracts import (
    CATALOG_COLUMNS,
    EXIT_GATE_FAILED,
    EXIT_OK,
    EXIT_USAGE,
    CatalogSchema,
    CliEnvelope,
    CliError,
    FitResult,
    RunSpec,
)
from ..inference.backends.local import ESTIMATED_COST_USD_PER_FIT
from ..inference.profile import profile_kernels
from ..physics.mass_relations import MASS_MODEL_REGISTRY
from ..physics.mond_fields import GRAVITY_THEORY_REGISTRY
from ..synthesis.aggregate import synthesize_results


def _pkg_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _load_known_issues() -> dict:
    """Load `KNOWN_ISSUES.json` from bundled wheel resources first, falling back to source checkout."""
    try:
        res = importlib_resources.files("gaia_dr4_wb").joinpath("_bundled", "data", "KNOWN_ISSUES.json")
        if res.is_file():
            return json.loads(res.read_text(encoding="utf-8"))
    except Exception:
        pass
    p = _pkg_root() / "data" / "KNOWN_ISSUES.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"quarantined_items": []}


def _list_bundled_specs() -> list[str]:
    """Return sorted declarative spec filenames from bundled wheel resources or source checkout."""
    try:
        res_dir = importlib_resources.files("gaia_dr4_wb").joinpath("_bundled", "specs")
        if res_dir.is_dir():
            return sorted(item.name for item in res_dir.iterdir() if item.name.endswith(".json"))
    except Exception:
        pass
    src_dir = _pkg_root() / "specs"
    return sorted(p.name for p in src_dir.glob("*.json")) if src_dir.exists() else []


def register_qa_commands(app: typer.Typer, emit_envelope: Callable[[CliEnvelope, bool], None]) -> None:
    @app.command("describe")
    def describe_cmd(
        as_json: bool = typer.Option(False, "--json", help="Emit complete machine-readable discovery payload"),
    ) -> None:
        """Describe all `wb` commands, schemas, registered mass/sampler plugins, and active DR4Store."""
        t0 = time.perf_counter()
        try:
            st = open_store("auto").status().model_dump()
        except Exception as exc:
            st = {"mode": "unavailable", "available": False, "notes": str(exc)}
        data = {
            "package": "gaia-dr4-wb",
            "version": __version__,
            "commands": [
                "wb describe --json",
                "wb schema {catalog,run-spec,fit-result,cli-envelope} --json",
                "wb issues --json",
                "wb catalog {validate,slice,fetch-bundle} --json",
                "wb fit --spec <path> [--backend <name>] [--dry-run] [--max-budget-usd <f>] --json",
                "wb ablate --suite <path> [--only <names>] [--dry-run] --json",
                "wb mocks [--true-alpha-grav <f>] --json",
                "wb profile [--likelihood bspline6d|mond3d_bspline|polar_harmonic|exact3d_qr] --json",
                "wb verify [--suite oracle|parity|contract|smoke|all] --json",
                "wb synthesize --results-dir <dir> --out <dir> --json",
            ],
            "registered_mass_models": sorted(MASS_MODEL_REGISTRY.keys()),
            "registered_gravity_theories": sorted(GRAVITY_THEORY_REGISTRY.keys()),
            "registered_likelihoods": ["bspline6d", "mond3d_bspline", "polar_harmonic", "exact3d_qr"],
            "registered_samplers": list(ESTIMATED_COST_USD_PER_FIT.keys()),
            "bundled_specs": _list_bundled_specs(),
            "estimated_cost_usd_per_fit": ESTIMATED_COST_USD_PER_FIT,
            "n_catalog_columns": len(CATALOG_COLUMNS),
            "active_store": st,
            "run_spec_schema": RunSpec.model_json_schema(),
        }
        emit_envelope(
            CliEnvelope(
                ok=True,
                command="wb describe",
                exit_code=EXIT_OK,
                provenance={"package_version": __version__},
                metrics={"wall_sec": round(time.perf_counter() - t0, 4)},
                data=data,
            ),
            as_json,
        )

    @app.command("schema")
    def schema_cmd(
        kind: str = typer.Argument(..., help="Schema name: catalog, run-spec, fit-result, cli-envelope"),
        as_json: bool = typer.Option(False, "--json"),
    ) -> None:
        """Emit canonical Pydantic v2 JSON Schema for contracts or the 63-column catalog."""
        mapping = {
            "catalog": CatalogSchema().model_dump(),
            "run-spec": RunSpec.model_json_schema(),
            "fit-result": FitResult.model_json_schema(),
            "cli-envelope": CliEnvelope.model_json_schema(),
        }
        if kind not in mapping:
            emit_envelope(
                CliEnvelope(
                    ok=False,
                    command="wb schema",
                    exit_code=EXIT_USAGE,
                    error=CliError(
                        code="UNKNOWN_SCHEMA", message=f"Unknown schema {kind!r}; expected {sorted(mapping)}"
                    ),
                ),
                as_json,
            )
        emit_envelope(
            CliEnvelope(
                ok=True,
                command=f"wb schema {kind}",
                exit_code=EXIT_OK,
                provenance={"package_version": __version__},
                data=mapping[kind],
            ),
            as_json,
        )

    @app.command("issues")
    def issues_cmd(as_json: bool = typer.Option(False, "--json")) -> None:
        """Emit structured red-team log & quarantined items (`data/KNOWN_ISSUES.json`)."""
        data = _load_known_issues()
        emit_envelope(
            CliEnvelope(
                ok=True, command="wb issues", exit_code=EXIT_OK, provenance={"package_version": __version__}, data=data
            ),
            as_json,
        )

    @app.command("profile")
    def profile_cmd(
        likelihood: str = typer.Option("bspline6d", "--likelihood", help="bspline6d, polar_harmonic, or exact3d_qr"),
        n_pairs: int = typer.Option(512, "--n-pairs"),
        batch_size: int = typer.Option(4, "--batch-size"),
        as_json: bool = typer.Option(False, "--json"),
    ) -> None:
        """Measure compile + single-eval + batched ms latencies and recommend hardware tier."""
        rep = profile_kernels(likelihood=likelihood, n_pairs=n_pairs, batch_size=batch_size)
        emit_envelope(
            CliEnvelope(
                ok=True,
                command="wb profile",
                exit_code=EXIT_OK,
                provenance={"package_version": __version__},
                metrics={"single_eval_ms": rep["single_eval_ms"]},
                data=rep,
            ),
            as_json,
        )

    @app.command("verify")
    def verify_cmd(
        suite: str = typer.Option("contract", "--suite", help="oracle, parity, contract, smoke, or all"),
        as_json: bool = typer.Option(False, "--json"),
    ) -> None:
        """Run pytest verification suite (`oracle`, `parity`, `contract`, `smoke`, `all`)."""
        t0 = time.perf_counter()
        tests_dir = _pkg_root() / "tests"
        cmd = [sys.executable, "-m", "pytest", str(tests_dir), "-q"]
        if suite != "all":
            cmd.extend(["-m", suite])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        ok = proc.returncode == 0
        emit_envelope(
            CliEnvelope(
                ok=ok,
                command="wb verify",
                exit_code=EXIT_OK if ok else EXIT_GATE_FAILED,
                provenance={"package_version": __version__, "suite": suite},
                metrics={"wall_sec": round(time.perf_counter() - t0, 3)},
                data={"returncode": proc.returncode, "stdout": proc.stdout[-2000:], "stderr": proc.stderr[-1000:]},
            ),
            as_json,
        )

    @app.command("synthesize")
    def synthesize_cmd(
        results_dir: Path = typer.Option(..., "--results-dir", help="Directory of FitResult / v1.1 summary JSONs"),
        out: Path = typer.Option(Path("./release"), "--out", help="Output directory for results.json & manifest"),
        html_out: Path | None = typer.Option(None, "--html-out", help="Optional path for crisp light-mode index.html"),
        as_json: bool = typer.Option(False, "--json"),
    ) -> None:
        """Deterministically synthesize `results.json`, SHA-256 manifest, and crisp light-mode HTML explorer."""
        t0 = time.perf_counter()
        rep = synthesize_results(results_dir=results_dir, out_dir=out, html_out=html_out)
        emit_envelope(
            CliEnvelope(
                ok=True,
                command="wb synthesize",
                exit_code=EXIT_OK,
                provenance={"package_version": __version__},
                metrics={"wall_sec": round(time.perf_counter() - t0, 4)},
                data=rep,
            ),
            as_json,
        )

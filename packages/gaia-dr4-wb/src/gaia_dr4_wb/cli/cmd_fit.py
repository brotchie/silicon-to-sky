"""`wb fit`, `wb ablate`, and `wb mocks` commands with `--dry-run`, `--set k=v`, and `--max-budget-usd`."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import typer
from gaia_dr4_io import open_store

from .. import __version__
from ..catalog.export import load_catalog
from ..contracts import (
    EXIT_BACKEND_MISSING,
    EXIT_BUDGET_GUARD,
    EXIT_GATE_FAILED,
    EXIT_OK,
    EXIT_USAGE,
    CliEnvelope,
    CliError,
    FitResult,
    RunSpec,
)
from ..inference.backends import check_budget_guard, estimate_cost_usd
from ..inference.mocks import run_mock_recovery
from ..inference.nuts_runner import run_fit_from_spec
from ..likelihood.grid_bspline import build_pure_kepler_6d_beta_tables


def _apply_overrides(raw: dict, overrides: list[str]) -> dict:
    out = dict(raw)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid --set override {item!r}; expected key=value")
        k, v = item.split("=", 1)
        try:
            out[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            out[k.strip()] = v
    return out


def register_fit_commands(app: typer.Typer, emit_envelope: Callable[[CliEnvelope, bool], None]) -> None:
    @app.command("fit")
    def fit_cmd(
        spec_path: Path = typer.Option(..., "--spec", help="Path to RunSpec JSON"),
        catalog: Path | None = typer.Option(None, "--catalog", help="Catalog Parquet/CSV path"),
        backend: str | None = typer.Option(None, "--backend", help="Override RunSpec.sampler"),
        set_kv: list[str] = typer.Option([], "--set", help="Override RunSpec fields via key=value"),
        dry_run: bool = typer.Option(False, "--dry-run", help="Validate spec, estimate cost, and exit without running"),
        max_budget_usd: float | None = typer.Option(
            None, "--max-budget-usd", help="Fail closed (exit 4) if cost exceeds cap"
        ),
        evidence: bool = typer.Option(
            False, "--evidence", help="Also compute exact 7D Bayes factor delta_lnz_qumond_minus_newton"
        ),
        out: Path | None = typer.Option(None, "--out", help="Write atomic FitResult JSON"),
        as_json: bool = typer.Option(False, "--json"),
    ) -> None:
        """Run a wide-binary inference fit strictly from a declarative RunSpec."""
        t0 = time.perf_counter()
        try:
            raw = json.loads(spec_path.read_text(encoding="utf-8"))
            raw = _apply_overrides(raw, set_kv)
            if backend is not None:
                raw["sampler"] = backend
            if max_budget_usd is not None:
                raw["max_budget_usd"] = max_budget_usd
            spec = RunSpec.model_validate(raw)
        except Exception as exc:
            emit_envelope(
                CliEnvelope(
                    ok=False,
                    command="wb fit",
                    exit_code=EXIT_USAGE,
                    error=CliError(code="INVALID_SPEC", message=str(exc)),
                ),
                as_json,
            )

        est_cost = estimate_cost_usd(spec.sampler, n_fits=1)
        ok_budget, msg_budget = check_budget_guard(est_cost, spec.max_budget_usd)
        if not ok_budget:
            emit_envelope(
                CliEnvelope(
                    ok=False,
                    command="wb fit",
                    exit_code=EXIT_BUDGET_GUARD,
                    provenance={"package_version": __version__, "spec_hash": spec.spec_hash()},
                    metrics={"estimated_cost_usd": est_cost, "max_budget_usd": spec.max_budget_usd},
                    error=CliError(
                        code="BUDGET_GUARD_TRIPPED",
                        message=msg_budget,
                        fix_cmd="Use --backend local-map or raise --max-budget-usd",
                    ),
                ),
                as_json,
            )

        if dry_run:
            emit_envelope(
                CliEnvelope(
                    ok=True,
                    command="wb fit",
                    exit_code=EXIT_OK,
                    provenance={"package_version": __version__, "spec_hash": spec.spec_hash()},
                    metrics={"wall_sec": round(time.perf_counter() - t0, 4), "estimated_cost_usd": est_cost},
                    data={"dry_run": True, "spec": spec.model_dump(), "estimated_cost_usd": est_cost},
                ),
                as_json,
            )

        try:
            cat_path = catalog
            if cat_path is None:
                st = open_store("bundle")
                cat_path = st.get_asset_path("dr4_wb_primary_catalog.parquet")
            df = load_catalog(cat_path)
            res = run_fit_from_spec(df, spec, compute_evidence=evidence)
            if out is not None:
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".tmp.json")
                tmp.write_text(res.model_dump_json(indent=2) + "\n", encoding="utf-8")
                tmp.replace(out)
            code = EXIT_OK if res.gate.converged else EXIT_GATE_FAILED
            emit_envelope(
                CliEnvelope(
                    ok=res.gate.converged,
                    command="wb fit",
                    exit_code=code,
                    provenance={
                        "package_version": __version__,
                        "spec_hash": spec.spec_hash(),
                        "code_hash": res.code_hash,
                    },
                    metrics={"wall_sec": res.wall_sec, "cost_usd": res.cost_usd},
                    data=res.model_dump(),
                ),
                as_json,
            )
        except FileNotFoundError as exc:
            emit_envelope(
                CliEnvelope(
                    ok=False,
                    command="wb fit",
                    exit_code=EXIT_BACKEND_MISSING,
                    error=CliError(
                        code="CATALOG_MISSING",
                        message=str(exc),
                        fix_cmd="Pass --catalog <path> or set GAIA_DR4_BUNDLE_DIR",
                    ),
                ),
                as_json,
            )

    @app.command("ablate")
    def ablate_cmd(
        suite: Path = typer.Option(..., "--suite", help="Path to ablation or jackknife suite JSON"),
        catalog: Path | None = typer.Option(None, "--catalog", help="Catalog Parquet/CSV path (used with --execute)"),
        backend: str = typer.Option("local-map", "--backend"),
        only: str | None = typer.Option(None, "--only", help="Comma-separated subset of spec names"),
        dry_run: bool = typer.Option(True, "--dry-run/--execute"),
        out_dir: Path = typer.Option(Path("./ablation_results"), "--out-dir", help="Checkpoint output directory"),
        resume: bool = typer.Option(True, "--resume/--no-resume", help="Skip already-converged hash-bound checkpoints"),
        max_budget_usd: float = typer.Option(2.0, "--max-budget-usd"),
        as_json: bool = typer.Option(False, "--json"),
    ) -> None:
        """Plan or execute a declarative ablation / 12-patch jackknife suite with atomic checkpoints."""
        t0 = time.perf_counter()
        raw = json.loads(suite.read_text(encoding="utf-8"))
        if "specs" in raw:
            specs = [RunSpec.model_validate({**s, "sampler": backend}) for s in raw["specs"]]
        elif "base" in raw and "patches" in raw:
            base = dict(raw["base"])
            specs = [
                RunSpec.model_validate(
                    {**base, "name": f"jackknife_patch_{int(p):02d}", "drop_sky_patch": int(p), "sampler": backend}
                )
                for p in raw["patches"]
            ]
        else:
            emit_envelope(
                CliEnvelope(
                    ok=False,
                    command="wb ablate",
                    exit_code=EXIT_USAGE,
                    error=CliError(
                        code="INVALID_SUITE", message="Suite JSON must contain 'specs' or ('base' + 'patches')"
                    ),
                ),
                as_json,
            )

        if only:
            want = {x.strip() for x in only.split(",") if x.strip()}
            specs = [s for s in specs if s.name in want]
        est_cost = estimate_cost_usd(backend, n_fits=len(specs))
        ok_b, msg_b = check_budget_guard(est_cost, max_budget_usd)
        if not ok_b:
            emit_envelope(
                CliEnvelope(
                    ok=False,
                    command="wb ablate",
                    exit_code=EXIT_BUDGET_GUARD,
                    error=CliError(code="BUDGET_GUARD", message=msg_b),
                ),
                as_json,
            )
        if dry_run:
            emit_envelope(
                CliEnvelope(
                    ok=True,
                    command="wb ablate",
                    exit_code=EXIT_OK,
                    provenance={"package_version": __version__, "suite": raw.get("suite")},
                    metrics={"estimated_cost_usd": est_cost, "wall_sec": round(time.perf_counter() - t0, 4)},
                    data={
                        "dry_run": True,
                        "n_specs": len(specs),
                        "names": [s.name for s in specs],
                        "estimated_cost_usd": est_cost,
                    },
                ),
                as_json,
            )

        try:
            cat_path = catalog
            if cat_path is None:
                st = open_store("bundle")
                cat_path = st.get_asset_path("dr4_wb_primary_catalog.parquet")
            df = load_catalog(cat_path)
        except FileNotFoundError as exc:
            emit_envelope(
                CliEnvelope(
                    ok=False,
                    command="wb ablate",
                    exit_code=EXIT_BACKEND_MISSING,
                    error=CliError(
                        code="CATALOG_MISSING",
                        message=str(exc),
                        fix_cmd="Pass --catalog <path> or set GAIA_DR4_BUNDLE_DIR",
                    ),
                ),
                as_json,
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        tab6_cache: dict[float, dict] = {}
        completed: list[str] = []
        resumed: list[str] = []
        quarantined: list[str] = []

        from ..inference.nuts_runner import _code_hash
        from ..inference.pack import compute_catalog_sha256, slice_and_recompute_for_spec

        cur_code_hash = _code_hash()
        for spec in specs:
            ckpt = out_dir / f"{spec.name}_{spec.spec_hash()}.json"
            if resume and ckpt.exists():
                prev = FitResult.model_validate_json(ckpt.read_text(encoding="utf-8"))
                cur_cat_sha = compute_catalog_sha256(slice_and_recompute_for_spec(df, spec))
                if (
                    prev.gate.converged
                    and not prev.gate.quarantined
                    and prev.code_hash == cur_code_hash
                    and prev.catalog_sha256 == cur_cat_sha
                ):
                    resumed.append(spec.name)
                    continue
            if spec.e_max not in tab6_cache:
                tab6_cache[spec.e_max] = build_pure_kepler_6d_beta_tables(
                    n_orbits=2_097_152, seed=20261204, e_max=spec.e_max
                )
            res = run_fit_from_spec(df, spec, precomputed_tab6=tab6_cache[spec.e_max])
            tmp = ckpt.with_suffix(".tmp.json")
            tmp.write_text(res.model_dump_json(indent=2) + "\n", encoding="utf-8")
            tmp.replace(ckpt)
            completed.append(spec.name)
            if res.gate.quarantined:
                quarantined.append(spec.name)

        all_ok = len(quarantined) == 0
        emit_envelope(
            CliEnvelope(
                ok=all_ok,
                command="wb ablate",
                exit_code=EXIT_OK if all_ok else EXIT_GATE_FAILED,
                provenance={"package_version": __version__, "suite": raw.get("suite"), "out_dir": str(out_dir)},
                metrics={"wall_sec": round(time.perf_counter() - t0, 3), "estimated_cost_usd": est_cost},
                data={
                    "dry_run": False,
                    "n_specs": len(specs),
                    "completed": completed,
                    "resumed": resumed,
                    "quarantined": quarantined,
                },
            ),
            as_json,
        )

    @app.command("mocks")
    def mocks_cmd(
        true_alpha_grav: float = typer.Option(0.0, "--true-alpha-grav"),
        n_pairs: int = typer.Option(400, "--n-pairs"),
        seed: int = typer.Option(1001, "--seed"),
        as_json: bool = typer.Option(False, "--json"),
    ) -> None:
        """Run a fast local synthetic injection-recovery smoke calibration (`$0`)."""
        rep = run_mock_recovery(true_alpha_grav=true_alpha_grav, n_pairs=n_pairs, seed=seed)
        ok = bool(rep["converged"])
        emit_envelope(
            CliEnvelope(
                ok=ok,
                command="wb mocks",
                exit_code=EXIT_OK if ok else EXIT_GATE_FAILED,
                provenance={"package_version": __version__},
                metrics={"wall_sec": rep["wall_sec"], "cost_usd": 0.0},
                data=rep,
            ),
            as_json,
        )

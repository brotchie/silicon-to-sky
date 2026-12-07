"""CLI JSON envelope, exit codes (0/2/4), and bit-identical deterministic synthesis tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from gaia_dr4_wb.cli import app
from gaia_dr4_wb.contracts import CliEnvelope
from typer.testing import CliRunner

PKG_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.contract
def test_wb_cli_describe_schema_issues_and_budget_guard():
    runner = CliRunner()

    r_desc = runner.invoke(app, ["describe", "--json"])
    assert r_desc.exit_code == 0
    env = CliEnvelope.model_validate_json(r_desc.stdout)
    assert env.ok is True
    assert env.data["n_catalog_columns"] == 63
    assert "eem2022" in env.data["registered_mass_models"]
    assert "mond3d_bspline" in env.data["registered_likelihoods"]
    assert "aqual_mls" in env.data["registered_gravity_theories"]
    assert "mond_theories_v1p3.json" in env.data["bundled_specs"]
    assert "psis-is" in env.data["registered_samplers"]

    r_sch = runner.invoke(app, ["schema", "catalog", "--json"])
    assert r_sch.exit_code == 0
    assert json.loads(r_sch.stdout)["data"]["n_columns"] == 63

    r_iss = runner.invoke(app, ["issues", "--json"])
    assert r_iss.exit_code == 0
    assert len(json.loads(r_iss.stdout)["data"]["quarantined_items"]) >= 2

    # Dry run passes with exit 0
    spec_p = PKG_ROOT / "specs" / "primary_v1p1.json"
    r_dry = runner.invoke(app, ["fit", "--spec", str(spec_p), "--dry-run", "--json"])
    assert r_dry.exit_code == 0
    assert json.loads(r_dry.stdout)["data"]["dry_run"] is True

    # Budget guard trips with deterministic exit code 4
    r_bud = runner.invoke(
        app, ["fit", "--spec", str(spec_p), "--backend", "modal-gpu", "--max-budget-usd", "0.001", "--json"]
    )
    assert r_bud.exit_code == 4
    env_b = CliEnvelope.model_validate_json(r_bud.stdout)
    assert env_b.ok is False and env_b.error is not None and env_b.error.code == "BUDGET_GUARD_TRIPPED"


@pytest.mark.smoke
def test_wb_synthesize_bit_identical_sha256_and_csp(tmp_path: Path):
    runner = CliRunner()
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"

    r1 = runner.invoke(app, ["synthesize", "--results-dir", str(in_dir), "--out", str(out1), "--json"])
    r2 = runner.invoke(app, ["synthesize", "--results-dir", str(in_dir), "--out", str(out2), "--json"])
    assert r1.exit_code == 0 and r2.exit_code == 0
    d1 = json.loads(r1.stdout)["data"]
    d2 = json.loads(r2.stdout)["data"]
    assert d1["results_sha256"] == d2["results_sha256"]
    assert d1["html_sha256"] == d2["html_sha256"]

    html = (out1 / "index.html").read_text(encoding="utf-8")
    srcs = re.findall(r'<script[^>]+src=["\']([^"\']+)["\']', html)
    assert srcs == []

"""Contract tests for Pydantic v2 models, JSON schemas, declarative specs, and fail-closed gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from gaia_dr4_wb.contracts import CATALOG_COLUMNS, ConvergenceGate, RunSpec, export_json_schemas

PKG_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.contract
def test_catalog_schema_has_exact_63_columns():
    assert len(CATALOG_COLUMNS) == 63
    names = [c.name for c in CATALOG_COLUMNS]
    assert len(set(names)) == 63
    for req in (
        "source_id_1",
        "source_id_2",
        "a550_pair",
        "ag_3d_1",
        "q_wide",
        "vpar_tilde",
        "vperp_tilde",
        "sky_patch",
    ):
        assert req in names


@pytest.mark.contract
def test_convergence_gate_is_fail_closed():
    g_ok = ConvergenceGate(converged=True, max_rhat=1.002, min_ess_bulk=1200.0, n_divergences=0)
    assert g_ok.converged is True and g_ok.quarantined is False

    g_rhat = ConvergenceGate(converged=True, max_rhat=1.05, min_ess_bulk=1200.0, n_divergences=0)
    assert g_rhat.converged is False and g_rhat.quarantined is True

    g_div = ConvergenceGate(converged=True, max_rhat=1.001, min_ess_bulk=1200.0, n_divergences=1)
    assert g_div.converged is False and g_div.quarantined is True

    g_khat = ConvergenceGate(converged=True, psis_khat=0.62, min_ess_bulk=4000.0)
    assert g_khat.converged is False and g_khat.quarantined is True


@pytest.mark.contract
def test_all_declarative_specs_and_schemas_valid():
    schemas_dir = PKG_ROOT / "schemas"
    if not (schemas_dir / "run_spec.schema.json").exists():
        export_json_schemas(schemas_dir)
    for fname in ("catalog.schema.json", "run_spec.schema.json", "fit_result.schema.json", "cli_envelope.schema.json"):
        p = schemas_dir / fname
        assert p.exists()
        json.loads(p.read_text(encoding="utf-8"))

    primary = RunSpec.model_validate_json((PKG_ROOT / "specs" / "primary_v1p1.json").read_text(encoding="utf-8"))
    assert primary.mass_model == "eem2022"
    assert primary.symmetric_qumond_triples is True
    assert len(primary.spec_hash()) == 12

    abl = json.loads((PKG_ROOT / "specs" / "ablations_v1p1.json").read_text(encoding="utf-8"))
    for item in abl["specs"]:
        RunSpec.model_validate(item)

    issues = json.loads((PKG_ROOT / "data" / "KNOWN_ISSUES.json").read_text(encoding="utf-8"))
    assert len(issues["quarantined_items"]) >= 2

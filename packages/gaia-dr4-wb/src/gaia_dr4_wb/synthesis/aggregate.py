"""Deterministic offline aggregation of FitResult JSONs -> `results.json` + `docs/wide-binaries/index.html` + SHA-256 manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..contracts import FitResult
from .site import render_light_docs_html


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def synthesize_results(
    results_dir: Path,
    out_dir: Path,
    html_out: Path | None = None,
) -> dict[str, Any]:
    """Deterministically read saved FitResult / summary JSONs and emit bit-identical `results.json` + light-mode HTML."""
    results_dir = Path(results_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fits: list[dict[str, Any]] = []
    quarantined: list[str] = []
    v1p1_summary: dict[str, Any] | None = None
    horse_race: dict[str, Any] | None = None

    if results_dir.exists():
        for p in sorted(results_dir.glob("*.json")):
            raw = json.loads(p.read_text(encoding="utf-8"))
            if p.name == "wb_v1p1_results.json":
                v1p1_summary = raw
            elif p.name == "horse_race_leaderboard.json":
                horse_race = raw
            elif isinstance(raw, dict) and {"spec_name", "spec_hash", "gate"}.issubset(raw.keys()):
                fr = FitResult.model_validate(raw)
                d = fr.model_dump()
                fits.append(d)
                if fr.gate.quarantined:
                    quarantined.append(fr.spec_name)

    # Also check sibling bench/results/horse_race_leaderboard.json when given outputs dir
    sib_hr = results_dir.parent / "bench" / "results" / "horse_race_leaderboard.json"
    if horse_race is None and sib_hr.exists():
        horse_race = json.loads(sib_hr.read_text(encoding="utf-8"))

    payload: dict[str, Any] = {
        "schema_version": "1.1.0",
        "n_fits": len(fits),
        "n_converged": sum(1 for f in fits if not f["gate"]["quarantined"]),
        "quarantined_fits": sorted(quarantined),
        "fits": sorted(fits, key=lambda x: x["spec_name"]),
        "v1p1_headline": (v1p1_summary or {}).get("verdict"),
        "v1p1_binned_gamma_g": (v1p1_summary or {}).get("binned_gamma_g"),
        "horse_race_top5": ((horse_race or {}).get("leaderboard") or [])[:5],
        "horse_race_spend": (horse_race or {}).get("spend_audit"),
    }

    res_text = _canonical_json(payload)
    res_sha = hashlib.sha256(res_text.encode("utf-8")).hexdigest()
    res_path = out_dir / "results.json"
    res_path.write_text(res_text, encoding="utf-8")

    html_text = render_light_docs_html(payload)
    html_sha = hashlib.sha256(html_text.encode("utf-8")).hexdigest()
    html_target = Path(html_out) if html_out is not None else (out_dir / "index.html")
    html_target.parent.mkdir(parents=True, exist_ok=True)
    html_target.write_text(html_text, encoding="utf-8")

    manifest = {
        "results.json": res_sha,
        html_target.name: html_sha,
    }
    man_path = out_dir / "manifest.sha256.json"
    man_path.write_text(_canonical_json(manifest), encoding="utf-8")

    return {
        "results_json": str(res_path),
        "results_sha256": res_sha,
        "html_path": str(html_target),
        "html_sha256": html_sha,
        "manifest_path": str(man_path),
        "n_fits": len(fits),
        "n_quarantined": len(quarantined),
    }

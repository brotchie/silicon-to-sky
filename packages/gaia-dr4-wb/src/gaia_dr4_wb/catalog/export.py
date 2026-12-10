"""Schema-enforced 63-column wide-binary catalog loader, mass recomputer, and Parquet/CSV exporter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..contracts import CATALOG_COLUMNS, OPTIONAL_DIAGNOSTIC_COLUMNS
from ..physics import AU_M, GM_SUN, estimate_ms_mass

REQUIRED_COLUMN_NAMES = [c.name for c in CATALOG_COLUMNS]


def validate_catalog_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Validate that `df` conforms strictly to the 63-column v1.1 `catalog.schema.json` contract."""
    missing = [c for c in REQUIRED_COLUMN_NAMES if c not in df.columns]
    extra = [c for c in df.columns if c not in set(REQUIRED_COLUMN_NAMES)]
    issues: list[str] = []
    if missing:
        issues.append(f"Missing {len(missing)} required columns: {missing[:10]}")
    if len(df) > 0:
        for col in ("source_id_1", "source_id_2", "s_au", "m_tot", "v_tilde", "q_wide"):
            if col in df.columns and df[col].isna().any():
                issues.append(f"Column {col!r} contains NaN values")
        if "a550_pair" in df.columns and (df["a550_pair"].min() < -1e-9):
            issues.append("Negative 3D dust a550_pair detected")
        if "q_wide" in df.columns and ((df["q_wide"] < 0).any() or (df["q_wide"] > 1.0001).any()):
            issues.append("q_wide out of physical [0, 1] range")
    return {
        "valid": len(issues) == 0,
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "missing_columns": missing,
        "extra_columns": extra,
        "issues": issues,
    }


def load_catalog(path: Path | str, strict_validate: bool = False) -> pd.DataFrame:
    """Load wide-binary catalog (Parquet or CSV) and optionally enforce the 63-column schema."""
    p = Path(path)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    # Guarantee derived `q_wide` column is never missing on legacy files
    if "q_wide" not in df.columns and {"mass_1", "mass_2"}.issubset(df.columns):
        m1 = df["mass_1"].to_numpy(dtype=np.float64)
        m2 = df["mass_2"].to_numpy(dtype=np.float64)
        df["q_wide"] = np.minimum(m1, m2) / np.maximum(np.maximum(m1, m2), 1e-9)
    if strict_validate:
        rep = validate_catalog_dataframe(df)
        if not rep["valid"]:
            raise ValueError(f"Catalog schema validation failed: {rep['issues']}")
    return df


def recompute_catalog_masses(df: pd.DataFrame, mass_model: str = "eem2022", seed: int = 20261205) -> pd.DataFrame:
    """Recompute `mass_1, mass_2, m_tot, q_wide, v_circ, a_n, vpar_tilde, vperp_tilde, v_tilde` in-memory."""
    out = df.copy()
    m1 = estimate_ms_mass(
        out["m_g_1"].to_numpy(np.float64), out["bp_rp_1"].to_numpy(np.float64), model=mass_model, seed=seed
    )
    m2 = estimate_ms_mass(
        out["m_g_2"].to_numpy(np.float64), out["bp_rp_2"].to_numpy(np.float64), model=mass_model, seed=seed + 1
    )
    m_tot = m1 + m2
    s_m = np.maximum(out["s_au"].to_numpy(np.float64) * AU_M, 1.0)
    v_circ = np.sqrt(GM_SUN * m_tot / s_m) / 1000.0
    a_n = GM_SUN * m_tot / (s_m**2)
    out["mass_1"] = m1
    out["mass_2"] = m2
    out["m_tot"] = m_tot
    out["q_wide"] = np.minimum(m1, m2) / np.maximum(np.maximum(m1, m2), 1e-9)
    out["v_circ"] = v_circ
    out["a_n"] = a_n
    out["vpar_tilde"] = out["v_par"].to_numpy(np.float64) / v_circ
    out["vperp_tilde"] = out["v_perp"].to_numpy(np.float64) / v_circ
    out["v_tilde"] = out["v_sky"].to_numpy(np.float64) / v_circ
    return out


def export_catalog(df: pd.DataFrame, out_path: Path | str) -> dict[str, Any]:
    """Schema-validate and atomically export the 63-column core catalog (+ preserved Fisher/diagnostic columns)."""
    rep = validate_catalog_dataframe(df)
    if not rep["valid"]:
        raise ValueError(f"Refusing to export invalid catalog: {rep['issues']}")
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    opt_present = [c for c in OPTIONAL_DIAGNOSTIC_COLUMNS if c in df.columns and c not in REQUIRED_COLUMN_NAMES]
    ordered = df[REQUIRED_COLUMN_NAMES + opt_present]
    tmp = p.with_suffix(".tmp" + p.suffix)
    if p.suffix == ".parquet":
        ordered.to_parquet(tmp, index=False)
    else:
        ordered.to_csv(tmp, index=False)
    tmp.replace(p)
    return {"path": str(p), "preserved_optional_columns": opt_present, **rep}

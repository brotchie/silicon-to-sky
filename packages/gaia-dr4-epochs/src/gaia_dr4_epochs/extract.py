"""Batch region-pruned, checkpointed epoch metric extractor over any `DR4Store`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from gaia_dr4_io.protocol import DR4Store, EpochKind

from .astrometry_kernels import fit_al_epochs
from .rvs_kernels import fit_rv_epochs


def extract_epoch_metrics(
    store: DR4Store,
    source_ids: list[int],
    kind: EpochKind,
    checkpoint_path: Path | None = None,
    batch_size: int = 500,
) -> pa.Table:
    """Fetch per-transit epoch data from `store` and compute per-star RVS or AL metrics."""
    sids = sorted({int(s) for s in source_ids})
    rows: list[dict[str, Any]] = []
    for start in range(0, len(sids), batch_size):
        chunk = sids[start : start + batch_size]
        tbl = store.fetch_epochs(chunk, kind=kind)
        if tbl.num_rows == 0:
            continue
        # If Tier-0 bundle already contains pre-extracted metrics, pass through directly
        if kind == "ea" and "ea_t4_excess" in tbl.column_names:
            rows.extend(tbl.to_pylist())
            continue
        if kind == "rv" and "rv_t4_excess" in tbl.column_names:
            rows.extend(tbl.to_pylist())
            continue

        d = tbl.to_pydict()
        sid_arr = np.asarray(d["source_id"], dtype=np.int64)
        for sid in np.unique(sid_arr):
            m = sid_arr == sid
            if kind == "rv":
                n = int(np.sum(m))
                met = fit_rv_epochs(
                    t_days=np.asarray(d["t_days"], dtype=np.float64)[m],
                    rv=np.asarray(d["radial_velocity"], dtype=np.float64)[m],
                    err=np.asarray(d["radial_velocity_error"], dtype=np.float64)[m],
                    inv_reason=np.asarray(d.get("invalid_reason", np.zeros(n)), dtype=np.int64)[m],
                    sb2_flag=np.asarray(d.get("sb2_flag", np.zeros(n)), dtype=np.float64)[m],
                    out_prob=np.asarray(d.get("outlier_prob", np.zeros(n)), dtype=np.float64)[m],
                    em_flag=np.asarray(d.get("emission_flag", np.zeros(n)), dtype=np.float64)[m],
                    vbroad=np.asarray(d.get("vbroad", np.full(n, np.nan)), dtype=np.float64)[m],
                    vbroad_err=np.asarray(d.get("vbroad_error", np.full(n, np.nan)), dtype=np.float64)[m],
                    vbroad_inv=np.asarray(d.get("vbroad_invalid_reason", np.zeros(n)), dtype=np.int64)[m],
                )
            else:
                met = fit_al_epochs(
                    t_days=np.asarray(d["t_days"], dtype=np.float64)[m],
                    psi_deg=np.asarray(d["scan_pos_angle"], dtype=np.float64)[m],
                    pf=np.asarray(d["parallax_factor_al"], dtype=np.float64)[m],
                    eta=np.asarray(d["centroid_pos_al"], dtype=np.float64)[m],
                    sig_form=np.asarray(d["centroid_pos_error_al"], dtype=np.float64)[m],
                    sig_eff=np.asarray(d.get("sig_eff_al", d["centroid_pos_error_al"]), dtype=np.float64)[m],
                )
            met["source_id"] = int(sid)
            rows.append(met)

    out = pa.Table.from_pylist(rows) if rows else pa.table({})
    if checkpoint_path is not None and out.num_rows > 0:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = checkpoint_path.with_suffix(".tmp.parquet")
        pq.write_table(out, tmp)
        tmp.replace(checkpoint_path)
    return out

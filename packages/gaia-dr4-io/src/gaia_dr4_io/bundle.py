"""Tier-0 BundleStore: lightweight checksummed Zenodo/HF release bundle (~45 MB) for laptop & CI."""

from __future__ import annotations

import hashlib
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .protocol import EpochKind, StoreStatus


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_sha256_manifest(manifest_path: Path, base_dir: Path) -> dict[str, dict[str, object]]:
    """Verify files listed in a `<sha256>  <relpath>` manifest against `base_dir`."""
    report: dict[str, dict[str, object]] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        expected, rel = parts[0].strip(), parts[1].strip().lstrip("*")
        target = base_dir / rel
        if not target.exists():
            report[rel] = {"exists": False, "ok": False, "expected": expected, "actual": None}
        else:
            actual = sha256_file(target)
            report[rel] = {"exists": True, "ok": actual == expected, "expected": expected, "actual": actual}
    return report


class BundleStore:
    """Read-only Tier-0 local bundle store (primary catalog, pre-extracted Stage 2 metrics, 3D dust)."""

    mode: str = "bundle"

    def __init__(self, root_dir: Path | str):
        self.root_dir = Path(root_dir)

    def status(self) -> StoreStatus:
        cat = self.root_dir / "dr4_wb_primary_catalog.parquet"
        tiers = ["bundle_catalog"] if cat.exists() else []
        return StoreStatus(
            mode=self.mode,
            available=self.root_dir.exists(),
            root_path=str(self.root_dir),
            tiers_present=tiers,
            notes="Tier-0 lightweight local release bundle (~45 MB).",
        )

    def get_asset_path(self, rel_name: str) -> Path:
        cand = self.root_dir / rel_name
        if cand.exists():
            return cand
        # Also search sibling cache directory if using spike layout
        sib = self.root_dir.parent / "cache" / rel_name
        if sib.exists():
            return sib
        raise FileNotFoundError(f"Asset {rel_name!r} not found under bundle {self.root_dir}")

    def query_sources(self, sql_where: str, columns: list[str] | None = None, limit: int | None = None) -> pa.Table:
        cat_path = self.get_asset_path("dr4_wb_primary_catalog.parquet")
        cols = ", ".join(columns) if columns else "*"
        lim = f" LIMIT {int(limit)}" if limit is not None else ""
        q = f"SELECT {cols} FROM read_parquet('{cat_path.as_posix()}') WHERE {sql_where}{lim}"
        res = duckdb.sql(q).arrow()
        return res.read_all() if isinstance(res, pa.RecordBatchReader) else res

    def fetch_epochs(
        self,
        source_ids: list[int],
        kind: EpochKind,
        columns: list[str] | None = None,
    ) -> pa.Table:
        fname = "stage2_ea_metrics.parquet" if kind == "ea" else "stage2_rv_metrics.parquet"
        path = self.get_asset_path(fname)
        if columns is not None:
            avail = set(pq.read_schema(path).names)
            cols = [c for c in columns if c in avail]
            if "source_id" in avail and "source_id" not in cols:
                cols = ["source_id", *cols]
            tbl = pq.read_table(path, columns=cols or None)
        else:
            tbl = pq.read_table(path)
        if "source_id" in tbl.column_names and source_ids:
            sid_set = pa.array([int(s) for s in source_ids], type=pa.int64())
            return tbl.filter(pa.compute.is_in(tbl["source_id"], value_set=sid_set))
        return tbl

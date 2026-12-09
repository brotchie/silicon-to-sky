"""Tier-2 LocalNASStore: DuckDB catalog pushdown + 4-level pruned PyArrow epoch reader + swap guard."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .protocol import EpochKind, StoreStatus
from .regions import filter_shards_for_sids, sid_to_region_prefix

MAX_IO_THREADS = 6


def _read_single_shard_pruned(
    shard_path: Path,
    target_sids: list[int],
    sid_min: int,
    sid_max: int,
    columns: list[str] | None,
) -> pa.Table | None:
    """4-level pruned PyArrow shard reader:
    1) Caller already pruned by `region=` directory prefix.
    2) Parquet footer min/max statistics prune non-overlapping row groups.
    3) Read ONLY `source_id` column in surviving row groups to locate exact row indices.
    4) Read requested payload columns ONLY for surviving row groups and `.take()` matching indices!
    """
    pf = pq.ParquetFile(shard_path)
    meta = pf.metadata
    if meta.num_row_groups == 0:
        return None
    rg0 = meta.row_group(0)
    sid_col = next(
        (i for i in range(rg0.num_columns) if rg0.column(i).path_in_schema == "source_id"),
        None,
    )
    if sid_col is None:
        return None

    # Level 2: footer min/max pruning
    surviving_rgs: list[int] = []
    for rg_idx in range(meta.num_row_groups):
        stats = meta.row_group(rg_idx).column(sid_col).statistics
        if stats is None or not stats.has_min_max or not (stats.max < sid_min or stats.min > sid_max):
            surviving_rgs.append(rg_idx)
    if not surviving_rgs:
        return None

    # Level 3: source_id-only scan
    t_sid = pf.read_row_groups(surviving_rgs, columns=["source_id"])
    sid_set = pa.array(target_sids, type=pa.int64())
    mask = pc.is_in(t_sid["source_id"], value_set=sid_set)
    hit_idx = pc.indices_nonzero(mask)
    if len(hit_idx) == 0:
        return None

    # Level 4: payload columns + .take() (intersect with shard schema so optional columns never fail)
    cols = columns
    if cols is not None:
        avail = set(pf.schema_arrow.names)
        cols = [c for c in cols if c in avail]
        if "source_id" not in cols:
            cols = ["source_id", *cols]
    t_pay = pf.read_row_groups(surviving_rgs, columns=cols)
    return t_pay.take(hit_idx)


class LocalNASStore:
    """Tier-2 local/NAS store supporting full-sky DuckDB queries and 4-level pruned PyArrow epoch sweeps."""

    mode: str = "local-nas"

    def __init__(self, root_dir: Path | str, max_workers: int = MAX_IO_THREADS):
        self.root_dir = Path(root_dir)
        self.max_workers = max(1, min(int(max_workers), MAX_IO_THREADS))

    def _subdir_for_kind(self, kind: EpochKind) -> Path:
        candidates = (
            ("epoch_astrometry", "Golden_sample/EpochAstrometryGoldenSample", "EpochAstrometry")
            if kind == "ea"
            else ("epoch_radial_velocity", "Spectroscopy/RvsEpochParametersSingle", "RvsEpochParametersSingle")
        )
        for rel in candidates:
            p = self.root_dir / rel
            if p.exists():
                return p
        return self.root_dir / candidates[0]

    def _source_glob(self) -> str:
        for rel in ("gaia_source", "source", "GaiaSource", "GaiaSourceWithRv"):
            p = self.root_dir / rel
            if p.exists():
                return str(p / "**" / "*.parquet")
        return str(self.root_dir / "*.parquet")

    def status(self) -> StoreStatus:
        tiers: list[str] = []
        for label, rels in [
            ("gaia_source", ("gaia_source", "source", "GaiaSource", "GaiaSourceWithRv")),
            ("epoch_astrometry", ("epoch_astrometry", "Golden_sample/EpochAstrometryGoldenSample")),
            ("epoch_radial_velocity", ("epoch_radial_velocity", "Spectroscopy/RvsEpochParametersSingle")),
            ("non_single_stars", ("Non-single_stars", "non_single_stars")),
        ]:
            if any((self.root_dir / r).exists() for r in rels):
                tiers.append(label)
        return StoreStatus(
            mode=self.mode,
            available=self.root_dir.exists(),
            root_path=str(self.root_dir),
            tiers_present=tiers,
            notes=f"Tier-2 local/NAS Parquet store (bounded {self.max_workers}-thread 4-level pruning).",
        )

    def query_sources(self, sql_where: str, columns: list[str] | None = None, limit: int | None = None) -> pa.Table:
        glob_pat = self._source_glob()
        cols = ", ".join(columns) if columns else "*"
        lim = f" LIMIT {int(limit)}" if limit is not None else ""
        q = f"SELECT {cols} FROM read_parquet('{glob_pat}', hive_partitioning=true) WHERE {sql_where}{lim}"
        res = duckdb.sql(q).arrow()
        return res.read_all() if isinstance(res, pa.RecordBatchReader) else res

    def fetch_epochs(
        self,
        source_ids: list[int],
        kind: EpochKind,
        columns: list[str] | None = None,
    ) -> pa.Table:
        if not source_ids:
            return pa.table({})
        sids = sorted({int(s) for s in source_ids})
        sid_min, sid_max = sids[0], sids[-1]
        base = self._subdir_for_kind(kind)
        if not base.exists():
            raise FileNotFoundError(f"Epoch directory not found on NAS: {base}")

        # Level 1: exact `source_id >> 35` directory pruning BEFORE walking subtrees
        data_dir = (base / "data") if (base / "data").is_dir() else base
        prefixes = {sid_to_region_prefix(s) for s in sids}
        pruned_shards: list[Path] = []
        region_dirs = [p for p in data_dir.iterdir() if p.is_dir() and p.name.startswith("region=")]
        if region_dirs:
            for rdir in sorted(region_dirs):
                reg = rdir.name[len("region=") :]
                if any(pref.startswith(reg) for pref in prefixes):
                    pruned_shards.extend(sorted(rdir.rglob("*.parquet")))
            # Also include any flat unpartitioned parquet directly in data_dir
            pruned_shards.extend(sorted(p for p in data_dir.glob("*.parquet")))
        else:
            all_shards = [str(p) for p in data_dir.rglob("*.parquet")]
            pruned_shards = [Path(p) for p in filter_shards_for_sids(all_shards, sids)]
        if not pruned_shards:
            return pa.table({})

        tables: list[pa.Table] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = [pool.submit(_read_single_shard_pruned, sp, sids, sid_min, sid_max, columns) for sp in pruned_shards]
            for fut in futs:
                res = fut.result()
                if res is not None and res.num_rows > 0:
                    tables.append(res)
        return pa.concat_tables(tables) if tables else pa.table({})

    def fetch_nss_source_ids(self, source_ids: list[int]) -> dict[str, set[int]]:
        """Semi-join `source_ids` against ESA Gaia DR4 `Non-single_stars/` Parquet tables.

        Queries all five DR4 NSS tables (`NssTwoBodyOrbit`, `NssTwoBodyOrbitSupp`,
        `NssAccelerationAstro`, `NssAccelerationAstroSupp`, `NssMultipleOrbits`) when present
        and returns `{"nss_2b", "nss_acc", "nss_mult", "nss_any"}`. Returns empty sets if the
        store does not contain a `Non-single_stars` directory.
        """
        empty: dict[str, set[int]] = {"nss_2b": set(), "nss_acc": set(), "nss_mult": set(), "nss_any": set()}
        if not source_ids:
            return empty
        nss_base = next(
            (self.root_dir / rel for rel in ("Non-single_stars", "non_single_stars") if (self.root_dir / rel).exists()),
            None,
        )
        if nss_base is None:
            return empty

        con = duckdb.connect()
        try:
            con.execute(f"PRAGMA threads={self.max_workers};")
            ids_tbl = pa.table({"source_id": pa.array(sorted({int(s) for s in source_ids}), type=pa.int64())})
            con.register("cand_ids", ids_tbl)

            def _semi(subdir: str) -> set[int]:
                sub = nss_base / subdir
                if not sub.exists():
                    return set()
                pat = str(sub / "**" / "*.parquet")
                if not any(sub.rglob("*.parquet")):
                    return set()
                rows = con.execute(
                    f"""
                    SELECT DISTINCT t.source_id
                    FROM read_parquet('{pat}', hive_partitioning=false) t
                    INNER JOIN cand_ids c ON t.source_id = c.source_id
                    """
                ).fetchall()
                return {int(r[0]) for r in rows}

            nss_2b = _semi("NssTwoBodyOrbit") | _semi("NssTwoBodyOrbitSupp")
            nss_acc = _semi("NssAccelerationAstro") | _semi("NssAccelerationAstroSupp")
            nss_mult = _semi("NssMultipleOrbits")
            return {
                "nss_2b": nss_2b,
                "nss_acc": nss_acc,
                "nss_mult": nss_mult,
                "nss_any": nss_2b | nss_acc | nss_mult,
            }
        finally:
            con.close()

    def get_asset_path(self, rel_name: str) -> Path:
        p = self.root_dir / rel_name
        if p.exists():
            return p
        raise FileNotFoundError(f"Asset {rel_name!r} not found under NAS root {self.root_dir}")

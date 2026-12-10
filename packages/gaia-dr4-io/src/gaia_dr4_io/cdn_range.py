"""Tier-1 CDNRangeStore: live ESA CDN77 O(log N) HTTP-Range Parquet + TAP fallback + SHA-256 cache."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

from .protocol import EpochKind, StoreStatus
from .regions import extract_shard_region, sid_to_region_prefix

TAP_ENDPOINTS = (
    "https://gea.esac.esa.int/tap-server/tap/sync",
    "https://gaia.ari.uni-heidelberg.de/tap/sync",
)

CDN_BASE = "https://cdn.gea.esac.esa.int/Gaia/gdr4/"
EA_GOLDEN_BASE = CDN_BASE + "Golden_sample/EpochAstrometryGoldenSample/"
RV_SINGLE_BASE = CDN_BASE + "Spectroscopy/RvsEpochParametersSingle/"


def _atomic_write_bytes(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return hashlib.sha256(payload).hexdigest()


def tap_query(adql: str, timeout: int = 45) -> list[dict[str, Any]]:
    """Run synchronous ADQL query against ESA Gaia DR4 TAP (with ARI Heidelberg mirror fallback)."""
    last_err: Exception | None = None
    for endpoint in TAP_ENDPOINTS:
        try:
            r = requests.get(
                endpoint,
                params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
                timeout=timeout,
            )
            r.raise_for_status()
            payload = r.json()
            cols = [m["name"] for m in payload["metadata"]]
            return [dict(zip(cols, row, strict=True)) for row in payload["data"]]
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"All Gaia DR4 TAP endpoints failed: {last_err}")


class BufferedHTTPRangeFile(io.IOBase):
    """Seekable HTTP Range reader with 4 MiB read-ahead buffer for remote Parquet reads."""

    def __init__(self, url: str, session: requests.Session, chunk_size: int = 4 * 1024 * 1024):
        self.url = url
        self.session = session
        self.chunk_size = chunk_size
        head = self.session.head(url, timeout=15)
        head.raise_for_status()
        self._size = int(head.headers["Content-Length"])
        self._pos = 0
        self._buf = b""
        self._buf_start = 0
        self.bytes_read = 0
        self.n_requests = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        else:
            raise ValueError(f"Unsupported whence={whence}")
        return self._pos

    def read(self, n: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if n < 0:
            n = self._size - self._pos
        end = min(self._size, self._pos + n)
        if self._buf_start <= self._pos and end <= self._buf_start + len(self._buf):
            s = self._pos - self._buf_start
            out = self._buf[s : s + (end - self._pos)]
            self._pos = end
            return out
        if self._size - self._pos <= 131_072:
            fetch_len = self._size - self._pos
        else:
            fetch_len = max(end - self._pos, min(self.chunk_size, self._size - self._pos))
        fetch_end = min(self._size - 1, self._pos + fetch_len - 1)
        r = self.session.get(self.url, headers={"Range": f"bytes={self._pos}-{fetch_end}"}, timeout=45)
        r.raise_for_status()
        self._buf = r.content
        self._buf_start = self._pos
        self.bytes_read += len(self._buf)
        self.n_requests += 1
        out = self._buf[: end - self._pos]
        self._pos += len(out)
        return out


class DR4CDNStreamer:
    """Streams per-source rows from sorted HEALPix-sharded Gaia DR4 Parquet tables on ESA CDN77."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.session = requests.Session()
        self._indexes: dict[str, list[str]] = {}

    def _get_index(self, key: str, base_url: str) -> list[str]:
        if key in self._indexes:
            return self._indexes[key]
        idx_path = self.cache_dir / f"index_{key}.txt"
        if idx_path.exists():
            text = idx_path.read_text(encoding="utf-8")
        else:
            r = self.session.get(base_url + "_data_file_sizes.txt", timeout=30)
            r.raise_for_status()
            text = r.text
            _atomic_write_bytes(idx_path, text.encode("utf-8"))
        files = [line.split("\t")[0].lstrip("./") for line in text.strip().splitlines() if line.strip()]
        self._indexes[key] = files
        return files

    def stream_source_table(
        self, key: str, base_url: str, source_id: int, columns: list[str] | None = None
    ) -> pa.Table | None:
        files = self._get_index(key, base_url)
        pref = sid_to_region_prefix(source_id)
        candidates = [f for f in files if (reg := extract_shard_region(f)) is not None and pref.startswith(reg)]
        if not candidates:
            return None

        lo, hi = 0, len(candidates) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            hf = BufferedHTTPRangeFile(base_url + candidates[mid], self.session)
            pf = pq.ParquetFile(hf)
            meta = pf.metadata
            sid_col = next(
                i
                for i in range(meta.row_group(0).num_columns)
                if meta.row_group(0).column(i).path_in_schema == "source_id"
            )
            smin = meta.row_group(0).column(sid_col).statistics.min
            smax = meta.row_group(meta.num_row_groups - 1).column(sid_col).statistics.max
            if source_id < smin:
                hi = mid - 1
            elif source_id > smax:
                lo = mid + 1
            else:
                rgs = [
                    i
                    for i in range(meta.num_row_groups)
                    if meta.row_group(i).column(sid_col).statistics.min
                    <= source_id
                    <= meta.row_group(i).column(sid_col).statistics.max
                ]
                if not rgs:
                    return None
                t_id = pf.read_row_groups(rgs, columns=["source_id"])
                mask = pc.equal(t_id["source_id"], source_id)
                if not pc.sum(mask).as_py():
                    return None
                return pf.read_row_groups(rgs, columns=columns).filter(mask)
        return None


class CDNRangeStore:
    """Tier-1 store using live ESA CDN77 HTTP-Range Parquet streaming + TAP queries."""

    mode: str = "cdn-range"

    def __init__(self, cache_dir: Path | str):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.streamer = DR4CDNStreamer(self.cache_dir)

    def status(self) -> StoreStatus:
        reachable = False
        try:
            r = self.streamer.session.head(EA_GOLDEN_BASE + "_data_file_sizes.txt", timeout=5)
            reachable = r.status_code < 400
        except Exception:
            reachable = False
        return StoreStatus(
            mode=self.mode,
            available=True,
            root_path=str(self.cache_dir),
            tiers_present=["cdn_ea_golden", "cdn_rv_single", "tap_adql"],
            cdn_reachable=reachable,
            notes="Tier-1 live ESA CDN77 O(log N) HTTP-Range Parquet + TAP fallback.",
        )

    def query_sources(self, sql_where: str, columns: list[str] | None = None, limit: int | None = None) -> pa.Table:
        default_cols = (
            "source_id, ra, dec, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, "
            "pmra_pmdec_corr, phot_g_mean_mag, bp_rp, ruwe, radial_velocity, radial_velocity_error"
        )
        cols = ", ".join(columns) if columns else default_cols
        top = f"TOP {int(limit)} " if limit is not None else ""
        adql = f"SELECT {top}{cols} FROM gaiadr4.gaia_source WHERE {sql_where}"
        rows = tap_query(adql)
        return pa.Table.from_pylist(rows) if rows else pa.table({})

    def fetch_epochs(
        self,
        source_ids: list[int],
        kind: EpochKind,
        columns: list[str] | None = None,
    ) -> pa.Table:
        key = "ea_golden" if kind == "ea" else "rv_single"
        base = EA_GOLDEN_BASE if kind == "ea" else RV_SINGLE_BASE
        tables: list[pa.Table] = []
        for sid in source_ids:
            cpath = self.cache_dir / f"{key}_{int(sid)}.parquet"
            if cpath.exists():
                t = pq.read_table(cpath, columns=columns)
                tables.append(t)
                continue
            t = self.streamer.stream_source_table(key, base, int(sid), columns=columns)
            if t is not None and t.num_rows > 0:
                pq.write_table(t, cpath)
                tables.append(t)
        return pa.concat_tables(tables) if tables else pa.table({})

    def get_asset_path(self, rel_name: str) -> Path:
        p = self.cache_dir / rel_name
        if not p.exists():
            raise FileNotFoundError(
                f"Asset {rel_name!r} not in CDN cache {self.cache_dir}. Download bundle or specify --bundle-dir."
            )
        return p

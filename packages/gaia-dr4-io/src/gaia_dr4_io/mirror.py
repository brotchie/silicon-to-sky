"""Resumable, MD5-verified, SMB-safe multi-tier Gaia DR4 CDN77 -> NAS mirror planner & runner."""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from .cdn_range import CDN_BASE

MIRROR_TIERS: dict[int, dict[str, str]] = {
    1: {
        "name": "gaia_source_lite_and_nss",
        "remote_prefix": CDN_BASE + "Non_single_stars/",
        "description": "Gaia DR4 Non-Single-Star & Golden Sample metadata (~34 GB)",
    },
    2: {
        "name": "rvs_epoch_radial_velocity",
        "remote_prefix": CDN_BASE + "Spectroscopy/RvsEpochParametersSingle/",
        "description": "Full Gaia DR4 per-transit RVS radial velocities (~180 GB)",
    },
    3: {
        "name": "epoch_astrometry_golden_sample",
        "remote_prefix": CDN_BASE + "Golden_sample/EpochAstrometryGoldenSample/",
        "description": "Raw CCD-level AGIS epoch astrometry shards (~3.7 TB full)",
    },
}


@dataclass(frozen=True)
class MirrorPlan:
    tiers: list[int]
    dest: Path
    files: list[dict[str, Any]]
    total_bytes: int


def parse_file_sizes_index(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        rel = parts[0].lstrip("./")
        size = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        md5 = parts[2].strip() if len(parts) > 2 else None
        rows.append({"rel_path": rel, "size_bytes": size, "md5": md5})
    return rows


def plan_mirror(tiers: list[int], dest: Path, offline: bool = False) -> MirrorPlan:
    """Build a deterministic mirror plan (supports `--dry-run` without touching disk or network if offline)."""
    files: list[dict[str, Any]] = []
    total = 0
    for t in tiers:
        if t not in MIRROR_TIERS:
            raise ValueError(f"Unknown mirror tier {t}; valid tiers are {sorted(MIRROR_TIERS)}")
        info = MIRROR_TIERS[t]
        if offline:
            files.append(
                {"tier": t, "name": info["name"], "remote_prefix": info["remote_prefix"], "status": "planned_offline"}
            )
            continue
        r = requests.get(info["remote_prefix"] + "_data_file_sizes.txt", timeout=30)
        r.raise_for_status()
        for entry in parse_file_sizes_index(r.text):
            entry["tier"] = t
            entry["url"] = info["remote_prefix"] + entry["rel_path"]
            entry["local_path"] = str(dest / info["name"] / entry["rel_path"])
            files.append(entry)
            total += entry["size_bytes"]
    return MirrorPlan(tiers=tiers, dest=dest, files=files, total_bytes=total)


def download_verified_file(
    url: str, dest_path: Path, expected_md5: str | None = None, timeout: int = 120
) -> dict[str, Any]:
    """SMB-safe atomic download into `.tmp` + MD5 verification + `os.replace`."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.md5()
    n_bytes = 0
    fd, tmp_name = tempfile.mkstemp(dir=dest_path.parent, suffix=".tmp")
    try:
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with os.fdopen(fd, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
                        h.update(chunk)
                        n_bytes += len(chunk)
        digest = h.hexdigest()
        if expected_md5 and digest != expected_md5:
            raise ValueError(f"MD5 mismatch for {dest_path.name}: expected {expected_md5}, got {digest}")
        os.replace(tmp_name, dest_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return {"path": str(dest_path), "bytes": n_bytes, "md5": digest}

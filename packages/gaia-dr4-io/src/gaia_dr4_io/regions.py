"""Exact Gaia DR4 HEALPix level-12 quadtree region mapping (`source_id >> 35`).

Gaia `source_id` 64-bit integer bit layout (ESA Gaia Archive convention):
  - Bits [62:59] (4 bits)  : Base HEALPix pixel `0..11` (rendered as uppercase hex `0..B`).
  - Bits [58:35] (24 bits) : 12 nested level-1..12 quadtree subdivisions (`2` bits per level, `0..3`).
  - Bits [34:0]  (35 bits) : Running intra-cell source number and Data Processing Centre flags.

Right-shifting `source_id >> 35` therefore recovers the exact 28-bit nested level-12 HEALPix index
`h12 = (base_pixel << 24) | quadtree_bits` with zero spherical trigonometry or rounding ambiguity.
ESA's CDN77 and NAS Parquet shards use prefixes of the resulting 13-character string
`<hex_base><d1><d2>...<d12>` in Hive-partitioned directory names (`region=7022.../`).
"""

from __future__ import annotations

from collections.abc import Iterable


def sid_to_healpix12(source_id: int) -> int:
    """Return exact nested level-12 HEALPix pixel index (`source_id >> 35`)."""
    sid = int(source_id)
    if sid < 0:
        raise ValueError(f"Gaia source_id must be non-negative, got {sid}")
    return sid >> 35


def sid_to_region_prefix(source_id: int) -> str:
    """Convert Gaia `source_id` to its 13-char DR4 quadtree region string (`<hex_base><12 base-4 digits>`)."""
    h12 = sid_to_healpix12(source_id)
    base_pixel = h12 >> 24
    quadtree_bits = h12 & ((1 << 24) - 1)
    digits = [str((quadtree_bits >> (22 - 2 * level)) & 3) for level in range(12)]
    return f"{base_pixel:X}" + "".join(digits)


def extract_shard_region(shard_path: str) -> str | None:
    """Extract the `region=<prefix>` token from a Gaia DR4 Hive-partitioned Parquet shard path."""
    marker = "region="
    idx = shard_path.find(marker)
    if idx < 0:
        return None
    tail = shard_path[idx + len(marker) :]
    return tail.split("/", 1)[0]


def filter_shards_for_sids(shards: Iterable[str], source_ids: Iterable[int]) -> list[str]:
    """Return sorted subset of Hive-partitioned shard paths whose `region=` prefix matches at least one `source_id`."""
    prefixes = {sid_to_region_prefix(int(s)) for s in source_ids}
    matched: list[str] = []
    for sh in shards:
        reg = extract_shard_region(sh)
        if reg is None:
            # Unpartitioned flat Parquet file: retain conservatively for footer min/max check
            matched.append(sh)
            continue
        if any(p.startswith(reg) for p in prefixes):
            matched.append(sh)
    return sorted(matched)

# gaia-dr4-io

> **Three-tier ESA Gaia DR4 Parquet & epoch data store — portable across laptops, live CDN77 HTTP-Range streaming, and multi-TB local NAS mirrors.**

**PyPI:** `gaia-dr4-io` · **Import:** `import gaia_dr4_io` · **CLI:** `dr4`

---

## Overview

Gaia DR4 ships multi-terabyte Hive-partitioned Parquet tables (`gaia_source`, raw CCD along-scan `EpochAstrometryGoldenSample`, and per-transit `RvsEpochParametersSingle`). Writing science code that works identically on a researcher's laptop, in CI, against ESA's live CDN77 servers, and over a mounted 4 TB local NAS mirror requires a clean storage abstraction.

`gaia-dr4-io` provides the unified `DR4Store` protocol, exact `source_id >> 35` HEALPix quadtree shard routing, a 4-level pruned PyArrow epoch reader, and an agent-friendly `dr4` CLI with structured `--json` envelopes. Zero JAX or GPU dependencies.

---

## Three-Tier `DR4Store` Architecture

| Tier | Mode (`--store`) | Backing Storage | Typical Footprint | Best For |
|---|---|---|---|---|
| **Tier 0** | `bundle` | Checksummed local release bundle (`GAIA_DR4_BUNDLE_DIR`) | `~45 MB` | Laptops, CI, reproducible paper replication |
| **Tier 1** | `cdn-range` | Live ESA CDN77 `O(log N)` HTTP-Range Parquet + TAP/ADQL fallback | `~/.cache/gaia-dr4-io` | Ad-hoc target lists (`1–1,000` stars) with zero bulk download |
| **Tier 2** | `local-nas` | Full or partial NAS mirror (`GAIA_DR4_NAS_ROOT`) + DuckDB pushdown | `34 GB – 3.9 TB` | Full-sky catalog selection & `10k+` star epoch sweeps |

`open_store("auto")` automatically resolves `local-nas` → `bundle` → `cdn-range`.

### Exact HEALPix Quadtree & 4-Level Parquet Pruning
Every Gaia `source_id` encodes its exact nested level-12 HEALPix pixel in bits `35..63` (`h12 = source_id >> 35`):
1. **Level 1 (Directory prefix):** `sid_to_region_prefix(source_id)` maps `h12` into ESA's exact 13-character `region=<hex_base><12_base4_digits>` Hive directory prefix, skipping `>99%` of Parquet shards before opening a single file.
2. **Level 2 (Footer min/max):** Parquet row-group `source_id` min/max statistics prune non-overlapping row groups in memory (`cdn-range` binary-searches remote shards via `4 MiB` HTTP `Range` requests).
3. **Level 3 (`source_id`-only scan):** Reads *only* the `source_id` column of surviving row groups to locate exact matching row indices.
4. **Level 4 (Payload `.take()`):** Reads requested payload columns only for surviving row groups and extracts matching rows via `Table.take()`, bounded to `<= 6` worker threads for SMB/NAS stability.

---

## Quickstart

### CLI (`dr4`)

Every command supports `--json` and returns a uniform `CliEnvelope` with deterministic exit codes (`0` OK, `2` usage/schema, `3` verification failed, `4` budget guard, `5` store/asset missing):

```bash
# Discover commands, store tiers, env vars, and exit codes
dr4 describe --json

# Check active store tier and connectivity
dr4 status --json

# Stream raw epoch astrometry + RVS transits for specific Gaia source_ids
dr4 fetch-epochs --sids 5649598233111019264 --kind both --store cdn-range --out epochs.parquet --json

# Plan a resumable MD5-verified mirror of DR4 Non-Single-Star + RVS tiers
dr4 mirror --tier 1,2 --dest /Volumes/astro/gaia_dr4 --dry-run --offline --json

# Verify SHA-256 checksum manifest of a local bundle
dr4 verify-cache --manifest checksums.sha256 --base-dir ./wb_bundle --json
```

### Python API

```python
from gaia_dr4_io import open_store, sid_to_healpix12, sid_to_region_prefix

# Exact bit-level HEALPix routing (never approximate from RA/Dec when source_id is known)
h12 = sid_to_healpix12(5649598233111019264)
prefix = sid_to_region_prefix(5649598233111019264)  # e.g. '7022211211121'

store = open_store("auto")
sources = store.query_sources("parallax > 10.0 AND ruwe < 1.4", limit=100)
ea_rows = store.fetch_epochs(sources["source_id"].to_pylist(), kind="ea")
```

---

## Agent & Developer Guides
- Agent Contract: [`AGENTS.md`](AGENTS.md)
- Drop-in Agent Skill: [`skills/gaia-dr4-io/SKILL.md`](skills/gaia-dr4-io/SKILL.md)

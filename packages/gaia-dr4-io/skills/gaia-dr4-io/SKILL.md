---
name: gaia-dr4-io
description: Query Gaia DR4 catalogs, stream per-star raw epoch astrometry/RVS transits over ESA CDN77 HTTP-Range or 4-level pruned local NAS shards, and manage SHA-256/MD5-verified mirrors via `gaia-dr4-io` and the `dr4` CLI.
---

# Skill: Gaia DR4 Data Access & Shard Pruning (`gaia-dr4-io`)

Activate this skill whenever you need to read ESA Gaia DR4 `gaia_source` rows, extract raw per-transit `EpochAstrometryGoldenSample` (`ea`) or `RvsEpochParametersSingle` (`rv`) time series, verify cached release bundles, or plan a CDN77-to-NAS mirror.

## 1. Discover Environment & Store Tier First (`$0`)

Always inspect available storage before choosing a query strategy:

```bash
dr4 describe --json
dr4 status --json
```

| Tier (`--store`) | Env Var / Default | When to Use |
|---|---|---|
| `bundle` | `GAIA_DR4_BUNDLE_DIR` | Reproducing published catalogs/metrics on laptop or CI (`~45 MB`, offline) |
| `cdn-range` | `~/.cache/gaia-dr4-io` | Fetching raw epochs for `1–1,000` target `source_id`s directly from ESA CDN77 (`O(log N)` HTTP `Range`, zero bulk download) |
| `local-nas` | `GAIA_DR4_NAS_ROOT` | Full-sky SQL catalog pushdown or `10,000+` star epoch sweeps over mounted NAS |

## 2. Exact `source_id >> 35` HEALPix Routing Rule

Every Gaia `source_id` embeds its exact nested level-12 HEALPix index in bits `35..63`.
- **DO:** Use `sid_to_healpix12(sid)` and `sid_to_region_prefix(sid)` (`<hex_base><12 base-4 digits>`) + `filter_shards_for_sids(shards, sids)` to prune Hive-partitioned `region=.../` directories deterministically.
- **DO NOT:** Compute approximate HEALPix pixels from `(ra, dec)` when `source_id` is already known—boundary rounding near pixel edges silently drops stars!

## 3. Standard CLI & Python Workflows

### Fetch Raw Epoch Rows via CLI
```bash
# Single or comma-separated source_ids (or path to newline-delimited file)
dr4 fetch-epochs --sids 5649598233111019264 --kind both --store auto --out target_epochs.parquet --json
```

### Python `DR4Store` Protocol
```python
from gaia_dr4_io import open_store

store = open_store("auto")  # local-nas -> bundle -> cdn-range
cat = store.query_sources(
    "parallax > 5.0 AND parallax_over_error > 20", columns=["source_id", "ra", "dec", "parallax"], limit=500
)
ea = store.fetch_epochs(cat["source_id"].to_pylist(), kind="ea")
```

### Mirror Planning & Cache Verification
```bash
# Always dry-run mirror plans first before downloading multi-GB tiers
dr4 mirror --tier 1,2 --dest /Volumes/astro/gaia_dr4 --dry-run --offline --json

# Verify SHA-256 manifest (exits 0 if all match, 5 if missing/corrupt)
dr4 verify-cache --manifest checksums.sha256 --base-dir ./wb_bundle --json
```

## 4. Deterministic Exit Codes (`CliEnvelope`)
- `0`: `EXIT_OK` — Command succeeded.
- `2`: `EXIT_USAGE` — Malformed `--sids`, `--kind`, or `--tier`.
- `3`: `EXIT_GATE_FAILED` — Verification gate failed.
- `4`: `EXIT_BUDGET_GUARD` — Budget cap exceeded.
- `5`: `EXIT_BACKEND_MISSING` — Store/manifest missing; inspect `envelope["error"]["fix_cmd"]` for exact recovery command.

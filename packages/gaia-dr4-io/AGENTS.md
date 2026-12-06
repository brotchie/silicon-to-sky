# `packages/gaia-dr4-io` — Agent Contract

This package provides the three-tier ESA Gaia DR4 Parquet & epoch data store (`bundle`, `cdn-range`, `local-nas`) and the agentic `dr4` CLI (`CliEnvelope` + deterministic exit codes). Zero JAX or GPU dependencies.

## Non-Negotiable Rules for Agents

1. **Exact HEALPix quadtree region mapping (`source_id >> 35`):**
   - Always use `sid_to_healpix12(source_id)` and `sid_to_region_prefix(source_id)` when `source_id` is known. Never approximate shard regions from `(ra, dec)` spherical coordinates.
2. **Three-tier `DR4Store` portability:**
   - Every workflow must accept `--store {auto,bundle,cdn-range,local-nas}` via `open_store(...)`. Never hardcode `/Volumes/...` or `/mnt/...` NAS paths as required defaults.
3. **4-level PyArrow pruning & SMB safety on `local-nas`:**
   - Preserve the 4-level pruning order: (1) `region=` Hive directory filter → (2) Parquet row-group `source_id` min/max footer pruning → (3) `source_id`-only column scan → (4) payload `.take()`, bounded to `<= 6` threads (`MAX_IO_THREADS`) and atomic `.tmp` → `os.replace` writes.
4. **Live ESA CDN77 HTTP-Range (`cdn-range`):**
   - Use `O(log N)` binary search over sorted HEALPix shards with `4 MiB` `Range` read-ahead (`BufferedHTTPRangeFile`) and local per-source Parquet caching, falling back to ESA/ARI TAP only for catalog ADQL queries.
5. **Uniform CLI contract & zero data in git:**
   - All `dr4` subcommands must support `--json`, emit `CliEnvelope` via `emit_cli_envelope`, and exit with `0` (OK), `2` (usage), `3` (checksum/gate fail), `4` (budget), or `5` (missing store/asset with `error.fix_cmd`). Never commit `.parquet`, `.fits`, or cached shards to git.

## Full Guides
- Package Overview & Quickstart: [`README.md`](README.md)
- Drop-in Agent Skill: [`skills/gaia-dr4-io/SKILL.md`](skills/gaia-dr4-io/SKILL.md)

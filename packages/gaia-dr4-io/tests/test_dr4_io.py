"""Offline mock-shard, region-mapping, and CLI contract tests for `gaia-dr4-io`."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from gaia_dr4_io import LocalNASStore, filter_shards_for_sids, sid_to_healpix12, sid_to_region_prefix
from gaia_dr4_io.bundle import sha256_file, verify_sha256_manifest
from gaia_dr4_io.cli import app
from gaia_dr4_io.protocol import CliEnvelope
from typer.testing import CliRunner


@pytest.mark.contract
def test_healpix12_region_prefix_exact():
    # Known Gaia DR4 source_id -> exact bitshift source_id >> 35
    sid = 5649598233111019264
    h12 = sid_to_healpix12(sid)
    assert h12 == (sid >> 35)
    pref = sid_to_region_prefix(sid)
    assert len(pref) == 13
    assert pref[0] in "0123456789ABCDEF"
    assert all(ch in "0123" for ch in pref[1:])
    with pytest.raises(ValueError):
        sid_to_healpix12(-1)


@pytest.mark.oracle
def test_local_nas_4level_pruning_offline_mock_shards(tmp_path: Path):
    """Build two synthetic Hive-partitioned region shards & verify 4-level pruning retrieves exact rows."""
    sid_a = 1000 << 35 | 12345
    sid_b = 1000 << 35 | 99999
    sid_other = (9 << 24 | 7) << 35 | 555

    reg_a = sid_to_region_prefix(sid_a)[:3]
    reg_other = sid_to_region_prefix(sid_other)[:3]

    ea_root = tmp_path / "epoch_astrometry"
    d_a = ea_root / f"region={reg_a}"
    d_o = ea_root / f"region={reg_other}"
    d_a.mkdir(parents=True)
    d_o.mkdir(parents=True)

    t_a = pa.table(
        {
            "source_id": pa.array([sid_a, sid_a, sid_b], type=pa.int64()),
            "t_days": pa.array([10.0, 20.0, 30.0], type=pa.float64()),
            "centroid_pos_al": pa.array([0.1, -0.2, 0.3], type=pa.float64()),
        }
    )
    t_o = pa.table(
        {
            "source_id": pa.array([sid_other], type=pa.int64()),
            "t_days": pa.array([99.0], type=pa.float64()),
            "centroid_pos_al": pa.array([9.9], type=pa.float64()),
        }
    )
    pq.write_table(t_a, d_a / "part_000.parquet", row_group_size=2)
    pq.write_table(t_o, d_o / "part_000.parquet", row_group_size=1)

    shards = [str(d_a / "part_000.parquet"), str(d_o / "part_000.parquet")]
    pruned = filter_shards_for_sids(shards, [sid_a])
    assert len(pruned) == 1 and reg_a in pruned[0]

    store = LocalNASStore(tmp_path)
    assert store.status().available
    out = store.fetch_epochs([sid_a], kind="ea", columns=["t_days", "centroid_pos_al"])
    assert out.num_rows == 2
    assert set(out["source_id"].to_pylist()) == {sid_a}
    assert out["t_days"].to_pylist() == [10.0, 20.0]


@pytest.mark.contract
def test_bundle_checksum_and_dr4_cli_json_envelope(tmp_path: Path):
    asset = tmp_path / "sample.txt"
    asset.write_text("gaia-dr4-test", encoding="utf-8")
    digest = sha256_file(asset)
    manifest = tmp_path / "checksums.sha256"
    manifest.write_text(f"{digest}  sample.txt\n", encoding="utf-8")

    rep = verify_sha256_manifest(manifest, tmp_path)
    assert rep["sample.txt"]["ok"] is True

    runner = CliRunner()
    res_desc = runner.invoke(app, ["describe", "--json"])
    assert res_desc.exit_code == 0
    env_desc = CliEnvelope.model_validate_json(res_desc.stdout)
    assert env_desc.ok is True and "bundle" in env_desc.data["store_tiers"]

    res_txt = runner.invoke(app, ["describe"])
    assert res_txt.exit_code == 0 and res_txt.stdout.startswith("[dr4 describe] OK:")

    res = runner.invoke(app, ["verify-cache", "--manifest", str(manifest), "--base-dir", str(tmp_path), "--json"])
    assert res.exit_code == 0
    env = CliEnvelope.model_validate_json(res.stdout)
    assert env.ok is True
    assert env.data["all_ok"] is True

    # Missing NAS returns deterministic exit code 5 + fix_cmd
    res_miss = runner.invoke(app, ["status", "--store", "local-nas", "--nas-root", str(tmp_path / "nope"), "--json"])
    assert res_miss.exit_code == 5
    env_miss = CliEnvelope.model_validate_json(res_miss.stdout)
    assert env_miss.ok is False and env_miss.error is not None and env_miss.error.fix_cmd is not None

    # Offline dry-run mirror planner returns valid JSON envelope
    res_mir = runner.invoke(
        app, ["mirror", "--tier", "1,2", "--dest", str(tmp_path / "m"), "--dry-run", "--offline", "--json"]
    )
    assert res_mir.exit_code == 0
    env_mir = json.loads(res_mir.stdout)
    assert env_mir["ok"] is True and env_mir["data"]["tiers"] == [1, 2]

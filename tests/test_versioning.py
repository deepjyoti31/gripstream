from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gripstream.cli import app
from gripstream.format import PackOptions, pack
from gripstream.testing import make_episode
from gripstream.tools import merge, subset
from gripstream.versioning import diff, fingerprint, hash_dataset, verify_hashes

pytest.importorskip("av")
pytest.importorskip("zstandard")

OPTS = PackOptions(profile="random_access", lowdim_chunk=8)


def _pack(out: Path, n: int = 5, start: int = 0) -> dict:  # type: ignore[type-arg]
    eps = [make_episode(i, num_frames=20, image_size=(24, 32)) for i in range(start, start + n)]
    return pack(eps, out, OPTS, name=out.name, source="synthetic")


def _manifest(p: Path) -> dict:  # type: ignore[type-arg]
    return json.loads((p / "manifest.json").read_text())  # type: ignore[no-any-return]


def test_pack_records_hashes_and_lineage(tmp_path: Path) -> None:
    m = _pack(tmp_path / "a")
    assert m["hash_algo"] == "sha256"
    assert all(len(e["hash"]) == 64 and e["stream_hashes"] for e in m["episodes"])
    assert m["fingerprint"] == fingerprint(m)
    assert m["lineage"][0]["op"] == "pack"
    assert m["lineage"][0]["source"] == "synthetic"
    problems, checked = verify_hashes(tmp_path / "a")
    assert problems == [] and checked == 5


def test_tools_keep_hashes(tmp_path: Path) -> None:
    a = _pack(tmp_path / "a")
    s = subset(tmp_path / "a", tmp_path / "s", [3, 1])
    assert [e["hash"] for e in s["episodes"]] == [
        a["episodes"][3]["hash"],
        a["episodes"][1]["hash"],
    ]
    assert s["lineage"][-1]["source_fingerprint"] == a["fingerprint"]
    # same episodes in the same order -> same fingerprint
    full = subset(tmp_path / "a", tmp_path / "full", list(range(5)))
    assert full["fingerprint"] == a["fingerprint"]
    # merged episodes keep their hashes; the merge records its inputs
    b = _pack(tmp_path / "b", 2, start=7)
    mm = merge([tmp_path / "a", tmp_path / "b"], tmp_path / "m")
    assert [e["hash"] for e in mm["episodes"]] == [e["hash"] for e in a["episodes"] + b["episodes"]]
    assert [i["fingerprint"] for i in mm["lineage"][0]["inputs"]] == [
        a["fingerprint"],
        b["fingerprint"],
    ]


def test_diff_names_removed_episodes(tmp_path: Path) -> None:
    _pack(tmp_path / "a")
    subset(tmp_path / "a", tmp_path / "s", [0, 2, 4])
    d = diff(tmp_path / "a", tmp_path / "s")
    assert not d["same"]
    assert d["only_a"] == [1, 3] and d["only_b"] == []
    assert d["common"] == [[0, 0], [2, 1], [4, 2]]
    assert diff(tmp_path / "a", tmp_path / "a")["same"]
    subset(tmp_path / "a", tmp_path / "r", [1, 0])
    assert diff(tmp_path / "a", tmp_path / "r")["reordered"]
    subset(tmp_path / "a", tmp_path / "low", streams=["action", "observation.state"])
    d = diff(tmp_path / "a", tmp_path / "low")
    assert d["streams"]["only_a"] == ["observation.images.cam0"]
    assert len(d["only_a"]) == 5  # episode content changed (camera dropped)


def test_flipped_byte_is_caught(tmp_path: Path) -> None:
    m = _pack(tmp_path / "a")
    ep = m["episodes"][2]
    from gripstream.format import GsxDataset

    ds = GsxDataset(tmp_path / "a")
    off, ln, _, _ = ds._stream(2, "observation.images.cam0").chunks[0]
    ds.close()
    shard = tmp_path / "a" / m["shards"][ep["shard"]]["file"]
    raw = bytearray(shard.read_bytes())
    raw[off + ln // 2] ^= 0x01
    shard.write_bytes(bytes(raw))
    problems, _ = verify_hashes(tmp_path / "a")
    assert problems == ["episode 2 observation.images.cam0: content hash mismatch"]
    r = CliRunner().invoke(app, ["verify", str(tmp_path / "a"), "--hash-only"])
    assert r.exit_code == 1
    assert "episode 2 observation.images.cam0" in r.stdout


def test_hash_old_dataset_and_cli(tmp_path: Path) -> None:
    m = _pack(tmp_path / "a")
    old = dict(m)
    old["episodes"] = [
        {k: v for k, v in e.items() if k not in ("hash", "stream_hashes")} for e in m["episodes"]
    ]
    for k in ("fingerprint", "hash_algo", "lineage"):
        old.pop(k)
    (tmp_path / "a" / "manifest.json").write_text(json.dumps(old))
    runner = CliRunner()
    r = runner.invoke(app, ["verify", str(tmp_path / "a"), "--hash-only"])
    assert r.exit_code == 0 and "no content" in r.stdout
    r = runner.invoke(app, ["diff", str(tmp_path / "a"), str(tmp_path / "a")])
    assert r.exit_code == 2
    hash_dataset(tmp_path / "a")
    assert _manifest(tmp_path / "a")["fingerprint"] == m["fingerprint"]
    subset(tmp_path / "a", tmp_path / "s", [4])
    r = runner.invoke(app, ["diff", str(tmp_path / "a"), str(tmp_path / "s")])
    assert r.exit_code == 0 and "4 only in a: 0,1,2,3" in r.stdout
    r = runner.invoke(app, ["log", str(tmp_path / "s")])
    assert r.exit_code == 0
    assert "hash" in r.stdout and "subset" in r.stdout
    _pack(tmp_path / "b", 1, start=9)
    merge([tmp_path / "s", tmp_path / "b"], tmp_path / "m")
    r = runner.invoke(app, ["log", str(tmp_path / "m")])
    assert "merge" in r.stdout and "input" in r.stdout and "pack" in r.stdout

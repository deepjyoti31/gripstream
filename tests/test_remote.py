from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import PackOptions, pack
from gripstream.format.reader import GsxDataset
from gripstream.loader import GsxFrameDataset, NumpyLoader
from gripstream.testing import make_episode
from gripstream.testing.http_server import serve_directory

pytest.importorskip("av")
pytest.importorskip("fsspec")
pytest.importorskip("aiohttp")

FPS = 10.0


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Any:
    base = tmp_path_factory.mktemp("site")
    eps = [make_episode(i, num_frames=25 + 5 * i, fps=FPS, image_size=(32, 32)) for i in range(4)]
    pack(eps, base / "ds", PackOptions(profile="random_access"))
    with serve_directory(base) as server:
        yield base, server


def _same(a: dict[str, Any], b: dict[str, Any]) -> None:
    assert set(a) == set(b)
    for k, v in a.items():
        if isinstance(v, str):
            assert v == b[k]
        else:
            np.testing.assert_array_equal(v, b[k], err_msg=k)


def test_range_server(site: Any) -> None:
    import fsspec

    base, server = site
    fs = fsspec.filesystem("http")
    url = f"{server.url}/ds/manifest.json"
    raw = (base / "ds" / "manifest.json").read_bytes()
    assert fs.cat_file(url, start=5, end=20) == raw[5:20]
    assert fs.cat_file(url) == raw


def test_http_dataset_matches_local(site: Any, tmp_path: Path) -> None:
    """Done-when for M14: a dataset served over HTTP range requests yields the same samples."""
    base, server = site
    kw: dict[str, Any] = {"chunk_len": 4, "delta_timestamps": {"observation.state": [-0.1, 0]}}
    local = GsxFrameDataset(base / "ds", **kw)
    before = server.range_requests
    remote = GsxFrameDataset(
        f"{server.url}/ds", cache_dir=tmp_path, block_size=4096, readahead=1, **kw
    )
    assert remote.ds.remote and remote.ds.url == f"{server.url}/ds"
    assert len(remote) == len(local)
    for i in range(len(local)):
        _same(local[i], remote[i])
    assert server.range_requests > before  # it really read through ranges
    np.testing.assert_array_equal(
        remote.ds.episode(2).streams["action"].data, local.ds.episode(2).streams["action"].data
    )

    # warm cache: a fresh dataset object reads everything from disk, no range requests
    before = server.range_requests
    again = GsxFrameDataset(f"{server.url}/ds", cache_dir=tmp_path, block_size=4096, **kw)
    for i in range(len(local)):
        _same(local[i], again[i])
    assert server.range_requests == before
    assert again.ds.store.requests == 0


def test_cache_cleared_when_remote_changes(site: Any, tmp_path: Path) -> None:
    base, server = site
    shutil.copytree(base / "ds", base / "ds2")
    url = f"{server.url}/ds2"
    ds = GsxDataset(url, cache_dir=tmp_path, block_size=4096)
    a = ds.read(0, "action")
    eps = [make_episode(9, num_frames=12, fps=FPS, image_size=(32, 32))]
    shutil.rmtree(base / "ds2")
    pack(eps, base / "ds2", PackOptions(profile="random_access"))
    ds2 = GsxDataset(url, cache_dir=tmp_path, block_size=4096)
    b = ds2.read(0, "action")
    assert a.shape[0] == 25 and b.shape[0] == 12
    np.testing.assert_array_equal(b, eps[0].streams["action"].data)
    assert json.loads((ds2.root / "manifest.json").read_text())["num_episodes"] == 1


def test_warm_whole_dataset_and_partial_blocks(site: Any, tmp_path: Path) -> None:
    base, server = site
    ds = GsxDataset(f"{server.url}/ds", cache_dir=tmp_path, block_size=1000, readahead=0)
    ds.store.warm()
    rel = ds.manifest["shards"][0]["file"]
    assert (tmp_path / ds.root.name / rel).read_bytes() == (base / "ds" / rel).read_bytes()
    n = ds.store.requests
    ds.store.pread(rel, 999, 2)  # straddles two blocks, both cached
    assert ds.store.requests == n


def test_numpy_loader_workers_over_http(site: Any, tmp_path: Path) -> None:
    base, server = site
    ds = GsxFrameDataset(f"{server.url}/ds", cache_dir=tmp_path, block_size=8192, chunk_len=4)
    local = GsxFrameDataset(base / "ds", chunk_len=4)
    with NumpyLoader(ds, batch_size=8, num_workers=2, shuffle=None, drop_last=False) as dl:
        batches = list(dl)
    with NumpyLoader(local, batch_size=8, num_workers=0, shuffle=None, drop_last=False) as dl:
        want = list(dl)
    assert len(batches) == len(want)
    for a, b in zip(batches, want, strict=True):
        _same(a, b)


def test_damaged_cache_is_fetched_again(site: Any, tmp_path: Path) -> None:
    """A checksum mismatch first blames the local cache; only a damaged original raises."""
    from gripstream.format import CorruptShardError

    base, server = site
    name = "action"
    local = GsxDataset(base / "ds")
    off, ln, _, _ = local._stream(2, name).chunks[0]
    rel = local.manifest["shards"][0]["file"]
    want = local.read(2, name)

    def damage(path: Path, pos: int) -> None:
        raw = bytearray(path.read_bytes())
        raw[pos] ^= 0x10
        path.write_bytes(bytes(raw))

    def remote(url: str) -> GsxDataset:
        return GsxDataset(url, cache_dir=tmp_path / "cache", block_size=512, readahead=0)

    ds = remote(f"{server.url}/ds")
    np.testing.assert_array_equal(ds.read(2, name), want)
    cached = ds.store.root / rel
    ds.close()
    footer_at = cached.stat().st_size - 200
    for pos in (off + ln // 2, footer_at):
        damage(cached, pos)
        ds = remote(f"{server.url}/ds")
        np.testing.assert_array_equal(ds.read(2, name), want)
        ds.close()
        assert cached.read_bytes()[pos] == (base / "ds" / rel).read_bytes()[pos]  # repaired

    shutil.copytree(base / "ds", base / "bad")
    damage(base / "bad" / rel, off + ln // 2)
    with pytest.raises(CorruptShardError, match="episode 2, stream 'action', chunk 0"):
        remote(f"{server.url}/bad").read(2, name)

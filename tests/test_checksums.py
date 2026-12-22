"""Checked reads (M55): damaged shard bytes raise an error instead of returning wrong samples."""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import CorruptShardError, GsxDataset, PackOptions, pack
from gripstream.format.shard import (
    _HEADER,
    _TRAILER,
    FORMAT_VERSION,
    ShardFileWriter,
    read_footer,
)
from gripstream.renditions import add_rendition, drop_rendition
from gripstream.schema import Stream, StreamKind
from gripstream.testing import make_episode
from gripstream.testing.old_shards import downgrade_to_v6
from gripstream.tools import apply_edits, merge, subset
from gripstream.versioning import verify_hashes

CAM = "observation.images.cam0"
DEPTH = "observation.depth.cam0"


def _episode(i: int) -> Any:
    ep = make_episode(i, num_frames=30, fps=10.0, image_size=(32, 48))
    rng = np.random.default_rng(i)
    depth = rng.integers(400, 3000, size=(30, 24, 32)).astype(np.uint16)
    ep.streams[DEPTH] = Stream(DEPTH, StreamKind.DEPTH, depth, ep.streams["action"].timestamps)
    return ep


@pytest.fixture(scope="module")
def packed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("sums") / "ds"
    opts = PackOptions(codec="ffv1", profile="balanced", lowdim_chunk=8, renditions=("16x24",))
    pack([_episode(i) for i in range(3)], out, opts)
    return out


def _shard(root: Path) -> Path:
    return root / "shards" / "shard-00000.gsx"


def _flip(path: Path, pos: int, bit: int = 0) -> None:
    raw = bytearray(path.read_bytes())
    raw[pos] ^= 1 << bit
    path.write_bytes(bytes(raw))


def _segments(ds: GsxDataset) -> list[tuple[int, str, str, int, int]]:
    """(episode, stream, "timestamps" or "chunk N", offset, length) of everything stored."""
    out = []
    for ep in range(ds.num_episodes):
        for name, m in ds._episode_footer(ep)["streams"].items():
            out.append((ep, name, "timestamps", *m["timestamps"]))
            streams = {name: m["chunks"]}
            streams |= {f"{name}@{k}": r["chunks"] for k, r in m.get("renditions", {}).items()}
            for full, chunks in streams.items():
                out += [(ep, full, f"chunk {i}", c[0], c[1]) for i, c in enumerate(chunks)]
    return out


def test_every_stored_byte_has_a_checksum(packed: Path) -> None:
    ds = GsxDataset(packed)
    sums = ds._block_sums(0)
    assert sums is not None and read_footer(_shard(packed))["version"] == FORMAT_VERSION
    end = _TRAILER.unpack(_shard(packed).read_bytes()[-_TRAILER.size :])[0]
    assert sums.starts[0] == _HEADER.size and sums.starts[-1] == end
    for _, _, _, off, ln in _segments(ds):  # whole segments are made of whole blocks
        assert sums.matches(off, ln, ds._pread(0, off, ln, check=False))
    # depth frames have blocks of their own, so one frame is checked without the others
    off, ln, _, count = ds._stream(0, DEPTH).chunks[0]
    inside = (sums.starts >= off) & (sums.starts < off + ln)
    assert int(inside.sum()) == count + 1


def test_damage_in_any_segment_names_the_place(packed: Path, tmp_path: Path) -> None:
    segments = _segments(GsxDataset(packed))
    rng = np.random.default_rng(0)
    root = tmp_path / "bad"
    shutil.copytree(packed, root)
    clean = _shard(packed).read_bytes()
    for ep, name, part, off, ln in segments:
        _shard(root).write_bytes(clean)
        _flip(_shard(root), off + int(rng.integers(ln)), int(rng.integers(8)))
        ds = GsxDataset(root)
        with pytest.raises(CorruptShardError) as e:
            if part == "timestamps":
                ds.timestamps(ep, name)
            else:
                ds.read(ep, name)
        msg = str(e.value)
        assert "shard-00000.gsx" in msg and f"episode {ep}," in msg and part in msg, msg
        if part != "timestamps":  # streams on one clock share their timestamps
            assert f"stream {name!r}, {part};" in msg, msg


def test_one_bad_depth_frame_leaves_the_others_readable(packed: Path, tmp_path: Path) -> None:
    root = tmp_path / "bad"
    shutil.copytree(packed, root)
    ds = GsxDataset(root)
    want = ds.read(1, DEPTH)
    sums = ds._block_sums(0)
    assert sums is not None
    off = ds._stream(1, DEPTH).chunks[1][0]
    first = int(np.searchsorted(sums.starts, off)) + 1  # the chunk's header comes first
    _flip(_shard(root), int(sums.starts[first + 4]) + 3)
    ds = GsxDataset(root)
    for k in range(20):
        if k == 14:
            with pytest.raises(CorruptShardError, match="chunk 1"):
                ds.read(1, DEPTH, k, k + 1)
        else:
            np.testing.assert_array_equal(ds.read(1, DEPTH, k, k + 1), want[k : k + 1])


def test_damaged_footer_and_trailer(packed: Path, tmp_path: Path) -> None:
    root = tmp_path / "bad"
    shutil.copytree(packed, root)
    clean = _shard(packed).read_bytes()
    offset = _TRAILER.unpack(clean[-_TRAILER.size :])[0]
    rng = np.random.default_rng(1)
    spots = [*range(_HEADER.size), *range(len(clean) - _TRAILER.size - 4, len(clean))]
    spots += rng.integers(offset, len(clean) - 24, 60).tolist()
    for pos in spots:
        for bit in (0, 3, 7):
            _shard(root).write_bytes(clean)
            _flip(_shard(root), pos, bit)
            with pytest.raises(ValueError, match="shard|newer"):
                GsxDataset(root).read(0, "action")
    _shard(root).write_bytes(clean[: len(clean) // 2])
    with pytest.raises(CorruptShardError, match="truncated"):
        GsxDataset(root).read(0, "action")


def test_older_shards_still_read(packed: Path, tmp_path: Path) -> None:
    root = tmp_path / "v6"
    shutil.copytree(packed, root)
    downgrade_to_v6(root)
    old, new = GsxDataset(root), GsxDataset(packed)
    assert old._block_sums(0) is None
    for ep in range(3):
        for name in [*new.stream_names, f"{CAM}@16x24", f"{DEPTH}@16x24"]:
            np.testing.assert_array_equal(old.read(ep, name), new.read(ep, name))
            np.testing.assert_array_equal(old.read(ep, name, 13, 14), new.read(ep, name, 13, 14))
    assert verify_hashes(root) == ([], 3)


def test_tools_add_checksums_and_keep_fingerprints(packed: Path, tmp_path: Path) -> None:
    root = tmp_path / "v6"
    shutil.copytree(packed, root)
    downgrade_to_v6(root)
    fp = json.loads((packed / "manifest.json").read_text())["fingerprint"]
    copy = subset(root, tmp_path / "copy", [0, 1, 2])
    assert copy["version"] == FORMAT_VERSION and copy["fingerprint"] == fp
    subset(root, tmp_path / "one", [1])
    merge([tmp_path / "copy", tmp_path / "one"], tmp_path / "both")
    add_rendition(root, "8x12")
    drop_rendition(root, "16x24")
    assert json.loads((root / "manifest.json").read_text())["fingerprint"] == fp
    for out in (tmp_path / "copy", tmp_path / "both", root):
        ds = GsxDataset(out)
        assert ds._block_sums(0) is not None
        whole = ds.read(0, DEPTH)
        np.testing.assert_array_equal(ds.read(0, DEPTH, 14, 15), whole[14:15])
        assert verify_hashes(out)[0] == []


@pytest.mark.parametrize("version", [6, FORMAT_VERSION])
def test_tools_refuse_to_copy_damage(packed: Path, tmp_path: Path, version: int) -> None:
    """A copy of damaged bytes would otherwise get checksums that say it is fine."""
    root = tmp_path / "bad"
    shutil.copytree(packed, root)
    off, ln, _, _ = GsxDataset(root)._stream(2, CAM).chunks[1]
    if version == 6:
        downgrade_to_v6(root)
    _flip(_shard(root), off + ln // 2)
    subset(root, tmp_path / "fine", [0, 1])
    with pytest.raises(CorruptShardError, match="episode 2"):
        subset(root, tmp_path / "copy", [2])
    before = _shard(root).read_bytes()
    with pytest.raises(CorruptShardError, match="episode 2"):
        add_rendition(root, "8x12")
    assert _shard(root).read_bytes() == before
    assert verify_hashes(root)[0] == [f"episode 2 {CAM}: content hash mismatch"]


def test_append_to_an_older_dataset(packed: Path, tmp_path: Path) -> None:
    from gripstream.format import DatasetWriter

    root = tmp_path / "v6"
    shutil.copytree(packed, root)
    downgrade_to_v6(root)
    with DatasetWriter.resume(root) as w:
        w.add(_episode(3))
    ds = GsxDataset(root)
    assert ds._block_sums(0) is None and ds._block_sums(1) is not None
    np.testing.assert_array_equal(ds.read(3, DEPTH), _episode(3).streams[DEPTH].data)
    assert verify_hashes(root) == ([], 4)


def test_edited_copy_has_checksums(packed: Path, tmp_path: Path) -> None:
    from gripstream.edits import EpisodeEdits, load_edits

    root = tmp_path / "v6"
    shutil.copytree(packed, root)
    downgrade_to_v6(root)
    load_edits(GsxDataset(root)).set(1, EpisodeEdits(start=0.45))  # cuts through chunk 0
    apply_edits(root, tmp_path / "out")
    src, out = GsxDataset(root), GsxDataset(tmp_path / "out")
    n = src.episode_length(1) - out.episode_length(1)
    assert n == 5 and out._block_sums(0) is not None
    for name in out.stream_names:
        np.testing.assert_array_equal(out.read(1, name), src.read(1, name, n))
        np.testing.assert_array_equal(out.read(1, name, 7, 8), src.read(1, name, n + 7, n + 8))
    assert verify_hashes(tmp_path / "out")[0] == []


def test_append_rejects_parts_that_do_not_add_up(tmp_path: Path) -> None:
    w = ShardFileWriter(tmp_path / "x.gsx")
    with pytest.raises(ValueError, match="parts"):
        w.append(b"12345", [2, 2])
    assert w.append(b"12345", [2, 3]) == (_HEADER.size, 5)
    w.close({"version": FORMAT_VERSION, "episodes": []})
    table = read_footer(tmp_path / "x.gsx")["blocks"]
    assert [n for n, _ in struct.iter_unpack("<II", table)] == [2, 3]


def test_loader_workers_report_the_place(packed: Path, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from gripstream.loader import GsxTorchDataset, make_dataloader

    root = tmp_path / "bad"
    shutil.copytree(packed, root)
    off, ln, _, _ = GsxDataset(root)._stream(1, CAM).chunks[2]
    _flip(_shard(root), off + ln // 2)
    dl = make_dataloader(GsxTorchDataset(root, streams=[CAM, "action"]), 8, num_workers=1)
    with pytest.raises(CorruptShardError, match=f"episode 1, stream '{CAM}', chunk 2"):
        for _ in dl:
            pass

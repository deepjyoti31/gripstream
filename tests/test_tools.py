from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from gripstream.annotations import Annotations, EpisodeAnnotation
from gripstream.cli import app
from gripstream.format import GsxDataset, PackOptions, pack
from gripstream.testing import make_episode
from gripstream.tools import (
    merge,
    parse_episode_list,
    parse_ratios,
    select_episodes,
    split,
    split_positions,
    subset,
)

pytest.importorskip("av")
pytest.importorskip("zstandard")

OPTS = PackOptions(profile="random_access", lowdim_chunk=8)


def _episodes(n: int, start: int = 0, cams: int = 1) -> list:  # type: ignore[type-arg]
    eps = []
    for i in range(start, start + n):
        ep = make_episode(i, num_frames=20 + i, image_size=(24, 32), num_cameras=cams)
        ep.task = "pick" if i % 2 == 0 else "place"
        eps.append(ep)
    return eps


@pytest.fixture()
def packed(tmp_path: Path) -> Path:
    out = tmp_path / "src"
    pack(_episodes(6), out, OPTS, name="src")
    return out


def _same_episode(a: GsxDataset, ea: int, b: GsxDataset, eb: int) -> None:
    assert a.stream_names == b.stream_names
    for name in a.stream_names:
        np.testing.assert_array_equal(a.read(ea, name), b.read(eb, name))
        np.testing.assert_array_equal(a.timestamps(ea, name), b.timestamps(eb, name))


def _camera_bytes(ds: GsxDataset, ep: int, name: str) -> list[bytes]:
    idx = ds._stream(ep, name)
    shard = int(ds.manifest["episodes"][ep]["shard"])
    return [ds._pread(shard, off, ln) for off, ln, _, _ in idx.chunks]


def test_parsers() -> None:
    assert parse_episode_list("0,3,5-7") == [0, 3, 5, 6, 7]
    assert parse_ratios("train=8,val=2") == {"train": 0.8, "val": 0.2}
    with pytest.raises(ValueError):
        parse_ratios("train")


def test_subset_is_bit_exact_and_not_reencoded(packed: Path, tmp_path: Path) -> None:
    m = subset(packed, tmp_path / "sub", [4, 1])
    assert m["num_episodes"] == 2
    assert [e["index"] for e in m["episodes"]] == [4, 1]
    assert m["episodes"][0]["origin"] == {"dataset": "src", "position": 4, "index": 4}
    assert [x["op"] for x in m["lineage"]] == ["pack", "subset"]
    src, dst = GsxDataset(packed), GsxDataset(tmp_path / "sub")
    for new, old in enumerate([4, 1]):
        _same_episode(src, old, dst, new)
        cam = "observation.images.cam0"
        assert _camera_bytes(src, old, cam) == _camera_bytes(dst, new, cam)
    # norm stats match a fresh pack of the same episodes
    eps = _episodes(6)
    pack([eps[4], eps[1]], tmp_path / "fresh", OPTS)
    fresh = json.loads((tmp_path / "fresh" / "norm_stats.json").read_text())
    got = json.loads((tmp_path / "sub" / "norm_stats.json").read_text())
    assert fresh.keys() == got.keys()
    for k in fresh:
        np.testing.assert_allclose(fresh[k]["mean"], got[k]["mean"], rtol=1e-6)
        np.testing.assert_allclose(fresh[k]["p99"], got[k]["p99"], rtol=1e-6)


def test_subset_keeps_streams_and_small_shards(packed: Path, tmp_path: Path) -> None:
    m = subset(
        packed,
        tmp_path / "lowdim",
        [0, 1, 2],
        streams=["observation.state", "action"],
        shard_bytes=1,
    )
    assert list(m["streams"]) == ["observation.state", "action"]
    assert len(m["shards"]) == 3
    dst = GsxDataset(tmp_path / "lowdim")
    assert dst.stream_names == ["observation.state", "action"]
    np.testing.assert_array_equal(dst.read(2, "action"), GsxDataset(packed).read(2, "action"))


def test_filters(packed: Path) -> None:
    assert select_episodes(packed, task="^pick$") == [0, 2, 4]
    assert select_episodes(packed, min_length=23) == [3, 4, 5]
    assert select_episodes(packed, episodes=[5, 0, 2], task="pick") == [0, 2]
    ann = Annotations.load(packed)
    ann.set(1, EpisodeAnnotation(rating="good", tags=["grasp"]))
    ann.set(2, EpisodeAnnotation(rating="bad"))
    ann.set(3, EpisodeAnnotation(rating="good"))
    assert select_episodes(packed, annotations="good") == [1, 3]
    assert select_episodes(packed, annotations="good+tag:grasp") == [1]
    assert select_episodes(packed, annotations="not-bad") == [0, 1, 3, 4, 5]
    with pytest.raises(FileNotFoundError):
        select_episodes(packed, quality="pass")
    report = {
        "format": "gsx-quality",
        "version": 1,
        "profile": "standard",
        "config": {},
        "summary": {},
        "episodes": {
            str(p): {"index": p, "status": s, "flags": []}
            for p, s in enumerate(["pass", "warn", "fail", "pass", "warn", "pass"])
        },
    }
    (packed / "quality.json").write_text(json.dumps(report))
    assert select_episodes(packed, quality="pass") == [0, 3, 5]
    assert select_episodes(packed, quality="warn") == [0, 1, 3, 4, 5]


def test_sidecars_follow_episodes(packed: Path, tmp_path: Path) -> None:
    ann = Annotations.load(packed)
    ann.set(4, EpisodeAnnotation(rating="good", notes="nice"))
    report = {
        "format": "gsx-quality",
        "version": 1,
        "profile": "standard",
        "config": {},
        "summary": {},
        "episodes": {
            str(p): {
                "index": p,
                "status": "warn" if p == 4 else "pass",
                "flags": [{"check": "spike"}] if p == 4 else [],
            }
            for p in range(6)
        },
    }
    (packed / "quality.json").write_text(json.dumps(report))
    subset(packed, tmp_path / "sub", [4, 1])
    got = Annotations.load(tmp_path / "sub")
    assert got.get(0).rating == "good" and got.get(0).notes == "nice"
    assert got.get(0).index == 4
    assert got.get(1).rating is None
    q = json.loads((tmp_path / "sub" / "quality.json").read_text())
    assert q["episodes"]["0"]["status"] == "warn"
    assert q["summary"] == {
        "episodes": 2,
        "pass": 1,
        "warn": 1,
        "fail": 0,
        "flag_counts": {"spike": 1},
    }


def test_split(packed: Path, tmp_path: Path) -> None:
    parts = split(packed, tmp_path / "splits", {"train": 0.5, "val": 0.5}, seed=3)
    tr = GsxDataset(tmp_path / "splits" / "train")
    va = GsxDataset(tmp_path / "splits" / "val")
    a = [e["origin"]["position"] for e in tr.episodes]
    b = [e["origin"]["position"] for e in va.episodes]
    assert sorted(a + b) == list(range(6)) and len(a) == len(b) == 3
    assert parts["train"]["name"] == "src-train"
    meta = json.loads((tmp_path / "splits" / "splits.json").read_text())
    assert meta["splits"]["train"] == a
    # same seed, same split; stratified split keeps both tasks in each part
    again = split_positions(list(range(6)), {"train": 0.5, "val": 0.5}, seed=3)
    assert again["train"] == a
    tasks = ["pick" if p % 2 == 0 else "place" for p in range(6)]
    strat = split_positions(list(range(6)), {"train": 2 / 3, "val": 1 / 3}, seed=1, groups=tasks)
    assert len(strat["train"]) == 4
    assert {tasks[p] for p in strat["val"]} == {"pick", "place"}


def test_merge(tmp_path: Path) -> None:
    pack(_episodes(3), tmp_path / "a", OPTS, name="a")
    pack(_episodes(2, start=1), tmp_path / "b", PackOptions(profile="compact"), name="b")
    m = merge([tmp_path / "a", tmp_path / "b"], tmp_path / "ab")
    assert m["num_episodes"] == 5
    assert [e["index"] for e in m["episodes"]] == [0, 1, 2, 3, 4]  # indices collided
    assert m["pack"]["mixed"] is True
    ab, a, b = (GsxDataset(tmp_path / n) for n in ("ab", "a", "b"))
    for k in range(3):
        _same_episode(a, k, ab, k)
    for k in range(2):
        _same_episode(b, k, ab, 3 + k)
    assert ab.episodes[3]["origin"] == {"dataset": "b", "position": 0, "index": 1}


def test_merge_streams(tmp_path: Path) -> None:
    pack(_episodes(1), tmp_path / "a", OPTS, name="a")
    pack(_episodes(1, start=5, cams=2), tmp_path / "b", OPTS, name="b")
    with pytest.raises(ValueError, match="different streams"):
        merge([tmp_path / "a", tmp_path / "b"], tmp_path / "x")
    m = merge([tmp_path / "a", tmp_path / "b"], tmp_path / "c", common_streams=True)
    assert "observation.images.cam1" not in m["streams"]
    assert [e["index"] for e in m["episodes"]] == [0, 5]
    # rename one source's camera so they line up
    m = merge(
        [tmp_path / "a", tmp_path / "b"],
        tmp_path / "r",
        rename=[{"observation.images.cam0": "cam"}, {"observation.images.cam1": "cam"}],
        streams=["observation.state", "action", "cam"],
    )
    r, b = GsxDataset(tmp_path / "r"), GsxDataset(tmp_path / "b")
    np.testing.assert_array_equal(r.read(1, "cam"), b.read(0, "observation.images.cam1"))
    with pytest.raises(FileExistsError):
        merge([tmp_path / "a", tmp_path / "b"], tmp_path / "r", common_streams=True)


def test_cli_tools(packed: Path, tmp_path: Path) -> None:
    runner = CliRunner()
    r = runner.invoke(app, ["subset", str(packed), "-o", str(tmp_path / "s"), "--task", "place"])
    assert r.exit_code == 0, r.stdout
    assert GsxDataset(tmp_path / "s").num_episodes == 3
    r = runner.invoke(
        app, ["split", str(packed), "-o", str(tmp_path / "sp"), "--ratios", "train=2,val=1"]
    )
    assert r.exit_code == 0, r.stdout
    assert GsxDataset(tmp_path / "sp" / "train").num_episodes == 4
    r = runner.invoke(app, ["merge", str(packed), str(tmp_path / "s"), "-o", str(tmp_path / "m")])
    assert r.exit_code == 0, r.stdout
    assert GsxDataset(tmp_path / "m").num_episodes == 9
    r = runner.invoke(app, ["subset", str(packed), "-o", str(tmp_path / "e"), "--task", "zzz"])
    assert r.exit_code == 2
    r = runner.invoke(app, ["verify", str(tmp_path / "m")])
    assert r.exit_code == 0, r.stdout


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_overwrite_never_deletes_a_source(packed: Path, tmp_path: Path) -> None:
    """An output folder that holds the source, or lies among its shards, is refused."""
    before = _tree(packed)
    link = tmp_path / "link"
    link.symlink_to(packed)
    for out in (packed, link, packed.parent, packed / "shards", packed / "shards" / "x"):
        with pytest.raises(ValueError, match="the output folder"):
            subset(packed, out, [0], overwrite=True)
    assert _tree(packed) == before
    r = CliRunner().invoke(app, ["subset", str(packed), "-o", str(tmp_path), "--overwrite"])
    assert r.exit_code != 0 and _tree(packed) == before
    assert subset(packed, packed / "picks", [0], overwrite=True)["num_episodes"] == 1


def test_a_failed_overwrite_leaves_the_old_output(
    packed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, other = tmp_path / "out", tmp_path / "other"
    subset(packed, out, [1, 2])
    (out / "README.md").write_text("mine")
    before = _tree(out)
    eps = [make_episode(0, num_frames=9, image_size=(16, 16))]
    pack(eps, other, OPTS, name="other")
    with pytest.raises(ValueError, match="shape"):  # refused before anything is deleted
        merge([packed, other], out, overwrite=True)
    assert _tree(out) == before

    def stop(k: int) -> None:
        assert _tree(out).items() >= before.items()  # the old dataset is there while it runs
        if k == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        subset(packed, out, [0, 3, 4], overwrite=True, progress=stop)
    assert _tree(out) == before
    m = subset(packed, out, [0, 3, 4], overwrite=True)
    assert m["name"] == "out" and sorted(p.name for p in out.iterdir()) == [
        "manifest.json",
        "norm_stats.json",
        "shards",
    ]
    ds, src = GsxDataset(out), GsxDataset(packed)
    for new, old in enumerate([0, 3, 4]):
        _same_episode(src, old, ds, new)

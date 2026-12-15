from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from gripstream.cli import app
from gripstream.format import GsxDataset, PackOptions, pack
from gripstream.format.writer import pack_reader, parse_bytes, plan_read_ahead
from gripstream.ingest.base import Reader
from gripstream.schema import Episode
from gripstream.testing import make_episode

pytest.importorskip("av")
pytest.importorskip("zstandard")

# tiny shards so a run of a few episodes closes several of them (each is a checkpoint)
# FFV1: H.264 (x264 mb-tree) can differ by a few bits between runs on the same frames, and
# these tests compare fingerprints of separate packs
OPTS = PackOptions(codec="ffv1", lowdim_chunk=8, shard_bytes=1)


class SynthReader(Reader):
    format_name = "synthetic"

    def __init__(self, n: int = 6, fail_at: int | None = None, cams: int = 1) -> None:
        self.n, self.fail_at, self.cams = n, fail_at, cams
        self.reads: list[int] = []
        self.threads: set[str] = set()

    @property
    def num_episodes(self) -> int:
        return self.n

    @property
    def name(self) -> str:
        return "synth"

    def read_episode(self, index: int) -> Episode:
        if index == self.fail_at:
            raise KeyboardInterrupt  # as if the user pressed Ctrl-C mid-pack
        self.reads.append(index)
        self.threads.add(threading.current_thread().name)
        return make_episode(
            index, num_frames=20 + index, image_size=(24, 32), num_cameras=self.cams
        )


def _m(p: Path) -> dict:  # type: ignore[type-arg]
    return json.loads((p / "manifest.json").read_text())  # type: ignore[no-any-return]


def test_parse_and_plan() -> None:
    assert parse_bytes("6GB") == 6 * 1024**3
    assert parse_bytes("512 MiB") == 512 * 1024**2
    assert parse_bytes("1000") == 1000
    gb = 1024**3
    assert plan_read_ahead(gb, None, 3) == 3
    assert plan_read_ahead(gb, 6 * gb, 8) == 4  # 1.1 GB per episode: 5 fit, 1 is encoding
    assert plan_read_ahead(4 * gb, 6 * gb, 8) == 0  # only one fits: no read-ahead
    assert plan_read_ahead(gb // 100, 6 * gb, 2) == 2  # capped by workers


def test_read_ahead_matches_plain_pack(tmp_path: Path) -> None:
    eps = [make_episode(i, num_frames=20 + i, image_size=(24, 32)) for i in range(6)]
    ref = pack(eps, tmp_path / "ref", OPTS, name="synth")
    r = SynthReader()
    m = pack_reader(r, tmp_path / "ra", OPTS, read_workers=3, source="synth")
    assert sorted(r.reads) == list(range(6))  # read workers may finish out of order
    assert any(t.startswith("gs-read") for t in r.threads)
    assert m["fingerprint"] == ref["fingerprint"]
    assert "in_progress" not in m
    assert m["lineage"][-1]["op"] == "pack" and m["lineage"][-1]["episodes"] == 6


def test_resume_after_interrupt(tmp_path: Path) -> None:
    full = pack_reader(SynthReader(), tmp_path / "full", OPTS, read_workers=0, source="s")
    out = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        pack_reader(SynthReader(fail_at=4), out, OPTS, read_workers=0, source="s")
    part = _m(out)
    assert part["in_progress"] is True
    assert part["num_episodes"] == 4
    assert part["lineage"][-1]["episodes"] == 4
    assert GsxDataset(out).episode(3).index == 3  # the partial dataset reads fine
    # a stray shard from a crash is cleaned up
    (out / "shards" / "shard-00099.gsx").write_bytes(b"junk")
    r = SynthReader()
    m = pack_reader(r, out, None, read_workers=2, resume=True, source="s")
    assert r.reads == [4, 5]
    assert "in_progress" not in m
    assert m["fingerprint"] == full["fingerprint"]
    assert [x["op"] for x in m["lineage"]] == ["pack"]
    assert m["lineage"][0]["episodes"] == 6
    assert not (out / "shards" / "shard-00099.gsx").exists()
    assert json.loads((out / "norm_stats.json").read_text()) == json.loads(
        (tmp_path / "full" / "norm_stats.json").read_text()
    )
    # resuming a finished pack does nothing; resuming from another source is refused
    again = pack_reader(SynthReader(), out, None, resume=True, source="s")
    assert again["fingerprint"] == full["fingerprint"]
    with pytest.raises(ValueError, match="append"):
        pack_reader(SynthReader(), out, None, resume=True, source="other")


def test_append(tmp_path: Path) -> None:
    out = tmp_path / "out"
    pack_reader(SynthReader(3), out, OPTS, source="a")
    m = pack_reader(SynthReader(6), out, None, positions=[3, 4, 5], append=True, source="b")
    full = pack_reader(SynthReader(6), tmp_path / "full", OPTS, source="a")
    assert [e["hash"] for e in m["episodes"]] == [e["hash"] for e in full["episodes"]]
    assert [(x["op"], x["source"], x["episodes"]) for x in m["lineage"]] == [
        ("pack", "a", 3),
        ("append", "b", 3),
    ]
    a = json.loads((out / "norm_stats.json").read_text())
    b = json.loads((tmp_path / "full" / "norm_stats.json").read_text())
    np.testing.assert_allclose(a["action"]["mean"], b["action"]["mean"], rtol=1e-6)
    with pytest.raises(ValueError, match="does not match"):
        pack_reader(SynthReader(1, cams=2), out, None, append=True, source="c")
    with pytest.raises(FileNotFoundError):
        pack_reader(SynthReader(1), tmp_path / "nope", None, append=True, source="c")


def test_cli_append_and_resume(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    from gripstream.testing.lerobot_fake import write_fake_lerobot

    src = write_fake_lerobot(tmp_path / "src", version="v3.0", num_episodes=4)
    out = tmp_path / "packed"
    runner = CliRunner()
    r = runner.invoke(app, ["pack", str(src), "-o", str(out), "--max-episodes", "2"])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["pack", str(src), "-o", str(out), "--resume"])
    assert r.exit_code == 0 and "nothing to do" in r.output, r.output
    r = runner.invoke(app, ["pack", str(src), "-o", str(out), "--append", "--workers", "2"])
    assert r.exit_code == 0, r.output
    m = _m(out)
    assert m["num_episodes"] == 6  # 2 packed, then all 4 appended
    assert [x["op"] for x in m["lineage"]] == ["pack", "append"]
    r = runner.invoke(app, ["verify", str(out)])
    assert r.exit_code == 0, r.output

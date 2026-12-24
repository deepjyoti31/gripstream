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
from gripstream.schema import Episode, Stream, StreamKind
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


def _with_sidecars(root: Path) -> dict[str, str]:
    """Edits, a rating, labels and masks as people make them for the dataset in `root`."""
    from gripstream.annotations import Annotations, EpisodeAnnotation
    from gripstream.edits import Edits, EpisodeEdits

    Edits(root).set(0, EpisodeEdits(end=0.2))
    Annotations(root).set(0, EpisodeAnnotation(rating="bad"))
    (root / "labels.json").write_text('{"format": "gsx-labels", "version": 1, "episodes": {}}')
    (root / "masks").mkdir()
    (root / "masks" / "index.json").write_text('{"format": "gsx-masks", "version": 1}')
    (root / "README.md").write_text("my notes")
    return {
        str(f.relative_to(root)): f.read_text()
        for f in [*root.glob("*.json"), *root.glob("masks/*")]
        if f.name not in ("manifest.json", "norm_stats.json")
    }


def test_a_new_pack_does_not_inherit_sidecars(tmp_path: Path) -> None:
    """Edits and reviews of the dataset that was in the folder must not apply to the new one."""
    from gripstream.loader import GsxFrameDataset

    out = tmp_path / "out"
    pack_reader(SynthReader(2), out, OPTS, source="old")
    before = _with_sidecars(out)
    assert len(before) == 4 and len(GsxFrameDataset(out)) < 41  # the edits cut episode 0
    moved: list[Path] = []
    m = pack_reader(SynthReader(3), out, OPTS, source="new", on_replace=moved.append)
    assert len(GsxFrameDataset(out)) == m["num_frames"] == 20 + 21 + 22
    assert not any((out / name).exists() for name in before)
    assert (out / "README.md").read_text() == "my notes"
    # nothing people made is lost: it is in the folder that the caller was told about
    (folder,) = moved
    assert folder.parent == out
    assert {n: (folder / n).read_text() for n in before} == before
    # `pack` replaces a dataset the same way, and says so with a warning
    _with_sidecars(out)
    with pytest.warns(UserWarning, match="annotations.json, edits.json, labels.json, masks moved"):
        pack([make_episode(0, num_frames=9, image_size=(24, 32))], out, OPTS)
    assert len(GsxFrameDataset(out)) == 9
    assert len(list(out.glob("replaced-*"))) == 2


def test_append_and_resume_keep_sidecars(tmp_path: Path) -> None:
    out = tmp_path / "out"
    pack_reader(SynthReader(2), out, OPTS, source="s")
    before = _with_sidecars(out)
    pack_reader(SynthReader(6), out, None, positions=[2, 3], append=True, source="s")
    pack_reader(SynthReader(6), out, None, resume=True, source="s")
    assert {n: (out / n).read_text() for n in before} == before
    assert not list(out.glob("replaced-*"))


def test_every_sidecar_is_known() -> None:
    """A new sidecar must be listed, or a new pack leaves the old one's behind."""
    from gripstream.annotations import ANNOTATIONS_FILE
    from gripstream.blur.core import BLUR_FILE
    from gripstream.edits import EDITS_FILE
    from gripstream.embed.dedupe import DUPLICATES_FILE
    from gripstream.embed.store import EMBEDDINGS_FILE
    from gripstream.evals.sidecar import EVALS_FILE
    from gripstream.influence.sidecar import INFLUENCE_FILE
    from gripstream.labels.sidecar import LABELS_FILE
    from gripstream.masks.store import MASKS_DIR
    from gripstream.quality.report import REPORT_FILE
    from gripstream.record.operator import OPERATORS_FILE
    from gripstream.review.team import QUEUES_FILE, REVIEWS_FILE
    from gripstream.scoring import SCORES_FILE
    from gripstream.sidecars import SIDECARS
    from gripstream.vla.action_tokens import SIDECAR as TOKENIZERS_FILE

    assert set(SIDECARS) == {
        ANNOTATIONS_FILE,
        BLUR_FILE,
        DUPLICATES_FILE,
        EDITS_FILE,
        EMBEDDINGS_FILE,
        EVALS_FILE,
        INFLUENCE_FILE,
        LABELS_FILE,
        MASKS_DIR,
        OPERATORS_FILE,
        QUEUES_FILE,
        REPORT_FILE,
        REVIEWS_FILE,
        SCORES_FILE,
        TOKENIZERS_FILE,
    }


def test_resume_when_no_episode_was_stored(tmp_path: Path) -> None:
    opts = PackOptions(codec="ffv1", lowdim_chunk=8, renditions=("16x16",))
    full = pack_reader(SynthReader(), tmp_path / "full", opts, source="s")
    for how in ("resume", "append"):
        out = tmp_path / how
        with pytest.raises(KeyboardInterrupt):  # Ctrl-C while the first episode is read
            pack_reader(SynthReader(fail_at=0), out, opts, read_workers=0, source="s")
        assert _m(out)["in_progress"] is True and _m(out)["num_episodes"] == 0
        m = pack_reader(SynthReader(), out, None, source="s", **{how: True})
        assert m["fingerprint"] == full["fingerprint"]  # with the settings of the first try
        assert m["pack"] == full["pack"] and m["streams"] == full["streams"]
        assert [(x["op"], x["episodes"]) for x in m["lineage"]] == [("pack", 6)]


def test_append_after_a_pack_of_other_streams_stored_nothing(tmp_path: Path) -> None:
    """The stream table of an episode that was never stored binds nobody."""

    class Broken(SynthReader):
        def read_episode(self, index: int) -> Episode:
            ep = super().read_episode(index)
            depth = np.zeros((20, 8), np.float32)  # not images: packing it fails
            t = ep.streams["action"].timestamps
            ep.streams["d"] = Stream("d", StreamKind.DEPTH, depth, t)
            return ep

    out = tmp_path / "out"
    with pytest.raises(ValueError, match="depth stream"):
        pack_reader(Broken(1, cams=2), out, OPTS, source="s")
    assert _m(out)["streams"] and not _m(out)["episodes"]
    m = pack_reader(SynthReader(2), out, None, append=True, source="other")
    assert m["num_episodes"] == 2 and "d" not in m["streams"]
    assert GsxDataset(out).episode(1).index == 1


def test_resume_with_nothing_to_resume_uses_the_given_shard_size(tmp_path: Path) -> None:
    m = pack_reader(SynthReader(3), tmp_path / "o", None, resume=True, shard_bytes=1, source="s")
    assert len(m["shards"]) == 3

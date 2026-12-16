"""Face and person blurring: box handling, the dataset tool, lineage, verify and the CLI.

The pipeline tests use a stand-in detector (a box wherever a planted bright square is), so
they need neither OpenCV's models nor network; `test_real_models` runs the real detectors.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import GsxDataset, PackOptions
from gripstream.format.writer import pack
from gripstream.schema import Episode
from gripstream.testing import make_episode
from gripstream.versioning import verify_hashes

pytest.importorskip("av")
pytest.importorskip("zstandard")
cv2 = pytest.importorskip("cv2")

from gripstream.blur import (  # noqa: E402
    BlurOptions,
    Blurrer,
    blur_boxes,
    blur_dataset,
    hold_boxes,
    load_blur,
)

CAM = "observation.images.cam0"
LOSSLESS = {"codec": "ffv1", "profile": "random_access"}
SQ = 12  # side of the planted "face"


def _episodes(n: int = 3, frames: int = 30) -> list[Episode]:
    """Episode 1 has a white square in frames 12..15 of cam0; the others have none."""
    eps = []
    for i in range(n):
        ep = make_episode(i, num_frames=frames, fps=10, image_size=(48, 64), num_cameras=2)
        if i == 1:
            data = ep.streams[CAM].data
            data[12:16, 10 : 10 + SQ, 20 : 20 + SQ] = 255
        eps.append(ep)
    return eps


class _FakeBlurrer(Blurrer):
    """Finds pure white squares instead of faces."""

    def __init__(self, options: BlurOptions | None = None) -> None:
        self.options = options or BlurOptions()
        self.face = self.person = self.gate = None
        self.models = {"faces": {"name": "fake", "sha256": "0", "licence": "none"}}

    def detect(self, frame: np.ndarray) -> np.ndarray:  # type: ignore[override]
        ys, xs = np.nonzero((frame == 255).all(axis=-1))
        if ys.size < SQ * SQ:
            return np.zeros((0, 5), np.float32)
        return np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, 0.99]], np.float32)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> None:
    import gripstream.blur.core as core

    monkeypatch.setattr(core, "Blurrer", _FakeBlurrer)


def test_hold_and_blur_boxes() -> None:
    e = np.zeros((0, 5), np.float32)
    b = np.array([[1, 1, 5, 5, 0.9]], np.float32)
    held = hold_boxes([e, e, b, e, e, e], 1)
    assert [len(x) for x in held] == [0, 1, 1, 1, 0, 0]
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)
    box = np.array([[8, 8, 24, 24, 1.0]], np.float32)
    for method in ("gaussian", "pixelate", "fill"):
        out = blur_boxes(frame, box, method)
        assert out.shape == frame.shape and out.dtype == np.uint8
        np.testing.assert_array_equal(out[:8], frame[:8])  # outside the box: untouched
        np.testing.assert_array_equal(out[:, 24:], frame[:, 24:])
        inside = out[8:24, 8:24].astype(float)
        if method == "pixelate":  # at most 6 blocks across
            assert len(np.unique(inside.reshape(-1, 3), axis=0)) <= 64
        else:
            assert inside.std() < frame[8:24, 8:24].std() / 3  # detail is gone
    with pytest.raises(ValueError):
        BlurOptions(faces=False, people=False)
    with pytest.raises(ValueError):
        BlurOptions(method="swirl")


def test_head_boxes() -> None:
    from gripstream.blur import head_boxes

    people = np.array([[10, 0, 50, 100, 0.8], [100, 20, 140, 120, 0.7]], np.float32)
    # no faces: the top 0.35 of each box (35 px, under the 40 px width)
    heads = head_boxes(people, np.zeros((0, 5), np.float32))
    assert heads[:, :4].tolist() == [[10, 0, 50, 35], [100, 20, 140, 55]]
    # a face in the upper half of the first person: only the second gets a head box
    faces = np.array([[25, 10, 35, 20, 0.9]], np.float32)
    assert head_boxes(people, faces)[:, :4].tolist() == [[100, 20, 140, 55]]
    # a face low in the box (a hand, a logo) does not count as the head
    low = np.array([[25, 80, 35, 90, 0.9]], np.float32)
    assert len(head_boxes(people, low)) == 2
    # wide and short (a seated person cut by the frame): height capped by 0.35 of the box
    wide = np.array([[0, 0, 200, 40, 0.9]], np.float32)
    assert head_boxes(wide, np.zeros((0, 5), np.float32))[0, 3] == pytest.approx(14)


def test_detect_adds_heads_for_confident_people_only() -> None:
    blur = Blurrer.__new__(Blurrer)
    blur.options = BlurOptions(margin=0.0)
    blur.person = None
    blur.face = lambda f: np.zeros((0, 5), np.float32)  # type: ignore[assignment]
    people = np.array([[10, 0, 50, 100, 0.8], [100, 0, 140, 100, 0.3]], np.float32)
    blur.gate = lambda f: people  # type: ignore[assignment]
    frame = np.zeros((120, 160, 3), np.uint8)
    assert blur.detect(frame)[:, :4].tolist() == [[10, 0, 50, 35]]
    blur.options = BlurOptions(margin=0.0, heads=False)
    assert len(blur.detect(frame)) == 0


def test_blur_dataset_reencodes_only_detected_chunks(tmp_path: Path, fake: None) -> None:
    eps = _episodes()
    src = tmp_path / "src"
    pack(eps, src, PackOptions(renditions=("24x32",), **LOSSLESS))
    out = tmp_path / "out"
    m = blur_dataset(src, out, BlurOptions(hold_s=0.1, margin=0.0))
    a, b = GsxDataset(src), GsxDataset(out)

    # every stream of the untouched episodes, and every other stream, is bit-exact
    for pos in range(3):
        for name in a.stream_names:
            if pos == 1 and name == CAM:
                continue
            assert (
                a.manifest["episodes"][pos]["stream_hashes"][name]
                == (b.manifest["episodes"][pos]["stream_hashes"][name])
            )
    assert a.manifest["episodes"][0]["hash"] == b.manifest["episodes"][0]["hash"]
    assert a.manifest["episodes"][1]["hash"] != b.manifest["episodes"][1]["hash"]

    # only the chunks holding frames 11..16 (12..15 plus one frame of hold) changed
    fa, fb = a._episode_footer(1)["streams"][CAM], b._episode_footer(1)["streams"][CAM]
    changed = []
    for ci, (ca, cb) in enumerate(zip(fa["chunks"], fb["chunks"], strict=True)):
        assert ca[2:] == cb[2:]  # same chunk boundaries
        sa, sb = (int(d.manifest["episodes"][1]["shard"]) for d in (a, b))
        same = a._pread(sa, ca[0], ca[1]) == b._pread(sb, cb[0], cb[1])
        if not same:
            changed.append(ci)
            assert ca[2] <= 16 and ca[2] + ca[3] > 11
    assert changed

    orig, new = a.read(1, CAM), b.read(1, CAM)
    for t in range(30):
        if 11 <= t <= 16:
            assert not (new[t] == 255).all(axis=-1).any()  # the square is gone
        else:
            np.testing.assert_array_equal(new[t], orig[t])  # lossless, untouched frames
    small = b.read(1, f"{CAM}@24x32")  # the rendition is blurred too
    assert small[13].max() < 250

    step = m["lineage"][-1]
    assert step["op"] == "blur" and step["episodes"] == 1 and step["frames"] == 6
    assert step["chunks_blurred"] == len(changed)
    assert step["source_fingerprint"] == a.manifest["fingerprint"]
    side = load_blur(out)
    assert side is not None and list(side["episodes"]) == ["1"]
    rec = side["episodes"]["1"]["streams"][CAM]
    assert rec["chunks"] == changed and sorted(map(int, rec["boxes"])) == list(range(11, 17))
    problems, checked = verify_hashes(out)
    assert problems == [] and checked == 3


def test_blur_cli_verify_and_log(tmp_path: Path, fake: None) -> None:
    from typer.testing import CliRunner

    from gripstream.cli import app

    src = tmp_path / "src"
    pack(_episodes(2), src, PackOptions(**LOSSLESS))
    runner = CliRunner()
    r = runner.invoke(app, ["blur", str(src), str(tmp_path / "out"), "--stream", CAM])
    assert r.exit_code == 0, r.output
    assert "chunks encoded again" in r.output
    r = runner.invoke(app, ["verify", str(tmp_path / "out")])
    assert r.exit_code == 0, r.output
    assert "blur" in r.output and "faces" in r.output
    r = runner.invoke(app, ["log", str(tmp_path / "out")])
    assert r.exit_code == 0 and "blur" in r.output and "frames in 1 ep" in r.output
    r = runner.invoke(app, ["blur", str(src), str(tmp_path / "o2"), "--stream", "nope"])
    assert r.exit_code == 2 and "not camera streams" in r.output


def test_blur_at_record_time(tmp_path: Path, fake: None) -> None:
    from gripstream.record import Recorder

    ep = _episodes(2)[1]
    rec = Recorder(
        tmp_path / "rec",
        options=PackOptions(**LOSSLESS),
        quality=None,
        blur=BlurOptions(hold_s=0.0, margin=0.0),
    )
    rec.start_episode()
    for t in range(ep.streams[CAM].num_samples):
        rec.add_frame(
            {n: s.data[t] for n, s in ep.streams.items()},
            t_ns=int(ep.streams[CAM].timestamps[t] * 1e9),
        )
    rec.stop_episode()
    rec.close()
    ds = GsxDataset(tmp_path / "rec")
    frames = ds.read(0, CAM)
    assert not (frames == 255).all(axis=-1).any()
    lin = ds.manifest["lineage"]
    assert any(op["op"] == "blur" and op.get("at") == "record" for op in lin)
    side = load_blur(tmp_path / "rec")
    assert side is not None and side["episodes"]["0"]["streams"][CAM]["frames"] == 4
    assert not (tmp_path / "rec" / ".recording").exists()  # unblurred spill files are gone


@pytest.mark.skipif(
    not os.environ.get("GRIPSTREAM_MODEL_TESTS"),
    reason="downloads models (set GRIPSTREAM_MODEL_TESTS=1)",
)
def test_real_models() -> None:
    """Downloads YuNet and YOLOX-S (pinned revisions and checksums) and runs them."""
    blur = Blurrer(BlurOptions(people=True))
    frame = np.full((240, 320, 3), 128, np.uint8)
    assert blur.detect(frame).shape[1] == 5
    meta: dict[str, Any] = blur.models
    assert set(meta) == {"faces", "people"}
    json.dumps(meta)


def test_model_download_is_safe_in_parallel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Several processes (here threads) fetching the same model must not trip over one
    another's partial file, and a bad checksum leaves nothing behind."""
    import hashlib
    import threading

    from gripstream.blur import detect
    from gripstream.testing.http_server import serve_directory

    site = tmp_path / "site"
    site.mkdir()
    blob = bytes(range(256)) * 4000
    (site / "m.onnx").write_bytes(blob)
    cache = tmp_path / "cache"
    monkeypatch.setenv("GRIPSTREAM_MODELS", str(cache))
    with serve_directory(site) as server:
        good = detect.ModelFile(
            "m.onnx", f"{server.url}/m.onnx", hashlib.sha256(blob).hexdigest(), "MIT"
        )
        monkeypatch.setitem(detect.MODELS, "test", good)
        out: list[Any] = []

        def get() -> None:
            try:
                out.append(detect.model_path("test"))
            except Exception as e:  # noqa: BLE001
                out.append(e)

        threads = [threading.Thread(target=get) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert all(isinstance(p, Path) and p.read_bytes() == blob for p in out), out
        assert sorted(x.name for x in cache.iterdir()) == ["m.onnx"]
        bad = detect.ModelFile("x.onnx", f"{server.url}/m.onnx", "0" * 64, "MIT")
        monkeypatch.setitem(detect.MODELS, "bad", bad)
        with pytest.raises(ValueError, match="checksum"):
            detect.model_path("bad")
        assert sorted(x.name for x in cache.iterdir()) == ["m.onnx"]

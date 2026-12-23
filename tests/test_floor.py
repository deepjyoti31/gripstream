"""M59: a quality floor for camera streams. No stored frame is below it, whatever the footage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from gripstream.format import DatasetWriter, GsxDataset, PackOptions, pack
from gripstream.format import floor as fl
from gripstream.format.writer import options_from_manifest
from gripstream.renditions import add_rendition, resize_frames
from gripstream.schema import Episode, Stream, StreamKind
from gripstream.testing import make_episode
from gripstream.tools import apply_edits, merge, subset
from gripstream.video import psnr

pytest.importorskip("av")

CAM = "observation.images.cam0"
EASY = "observation.images.cam1"
FLOOR = 36.0


def _hard(frames: int, size: tuple[int, int], seed: int = 0) -> npt.NDArray[np.uint8]:
    """Sharp shapes moving over a textured background, which a high CRF smears."""
    h, w = size
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    back = (120 + 40 * np.sin(x / 2.3) * np.cos(y / 1.9))[..., None] + rng.normal(0, 6, (h, w, 1))
    out = np.repeat(np.clip(back, 0, 255).astype(np.uint8)[None], frames, 0).repeat(3, -1)
    for t in range(frames):
        for k in range(4):
            cy = int(h * (0.5 + 0.4 * np.sin(t / 5 + k)))
            cx = int(w * (0.5 + 0.4 * np.cos(t / 7 + 2 * k)))
            box = (slice(max(0, cy - 4), cy + 4), slice(max(0, cx - 5), cx + 5))
            out[(t, *box)] = 40 + 50 * k
    return out


def _episode(i: int, size: tuple[int, int] = (64, 80), frames: int = 40) -> Episode:
    ep = make_episode(i, num_frames=frames, fps=10.0, image_size=(16, 16), num_cameras=2)
    ts = ep.streams["action"].timestamps
    ep.streams[CAM] = Stream(CAM, StreamKind.CAMERA, _hard(frames, size, i), ts)
    ramp = np.linspace(60, 180, 96)[None, None, :, None] + np.arange(frames)[:, None, None, None]
    easy = np.broadcast_to(ramp, (frames, 64, 96, 3)).astype(np.uint8)
    ep.streams[EASY] = Stream(EASY, StreamKind.CAMERA, easy, ts)
    return ep


def _worst(root: Path, eps: list[Episode], cam: str = CAM) -> float:
    ds = GsxDataset(root)
    return min(
        psnr(a, b)
        for i, ep in enumerate(eps)
        for a, b in zip(ds.read(i, cam), ep.streams[cam].data, strict=True)
    )


def test_psnr_is_exact() -> None:
    rng = np.random.default_rng(0)
    for shape in ((33, 48, 3), (16, 16, 3), (5, 7, 3)):
        a = rng.integers(0, 256, shape, dtype=np.uint8)
        b = rng.integers(0, 256, shape, dtype=np.uint8)
        assert fl.frame_psnr(a, b) == pytest.approx(psnr(a, b), abs=1e-9)
        assert fl.frame_psnr(a, a) == float("inf")


def test_which_packs_have_a_floor() -> None:
    assert PackOptions().min_psnr == fl.DEFAULT_MIN_PSNR
    assert PackOptions(crf=48).min_psnr == 0.0  # a CRF set by hand is used as it is
    assert PackOptions(codec="h264").min_psnr == 0.0
    assert PackOptions(codec="h264", min_psnr=38).min_psnr == 38
    assert PackOptions(crf=40, min_psnr=35).min_psnr == 35
    assert PackOptions(min_psnr=0).min_psnr == 0
    assert PackOptions(codec="ffv1", min_psnr=40).min_psnr == 0.0  # lossless
    with pytest.raises(ValueError, match="min_psnr"):
        PackOptions(min_psnr=-1)


@pytest.mark.parametrize("size", [(64, 80), (45, 67)])  # odd sizes are padded on disk
def test_floor_holds_for_every_frame(tmp_path: Path, size: tuple[int, int]) -> None:
    eps = [_episode(i, size) for i in range(3)]
    pack(eps, tmp_path / "plain", PackOptions(crf=48))
    assert _worst(tmp_path / "plain", eps) < FLOOR - 3
    m = pack(eps, tmp_path / "floor", PackOptions(min_psnr=FLOOR))
    worst = _worst(tmp_path / "floor", eps)
    assert worst >= FLOOR
    spec = m["streams"][CAM]
    assert m["pack"]["min_psnr"] == FLOOR and spec["crf"] < 48
    assert spec["worst_psnr"] == pytest.approx(worst, abs=0.011)
    # a camera that never needed it is stored just as without a floor
    assert m["streams"][EASY]["crf"] == 48
    a, b = (GsxDataset(tmp_path / n) for n in ("plain", "floor"))
    assert a.read_chunk(1, EASY, 0) == b.read_chunk(1, EASY, 0)


def test_large_frames_are_checked_every_other_time(tmp_path: Path) -> None:
    eps = [_episode(i, (240, 320), 20) for i in range(2)]
    m = pack(eps, tmp_path / "floor", PackOptions(min_psnr=FLOOR))
    ds = GsxDataset(tmp_path / "floor")
    all_db = np.asarray(
        [
            [psnr(a, b) for a, b in zip(ds.read(i, CAM), ep.streams[CAM].data, strict=True)]
            for i, ep in enumerate(eps)
        ]
    )
    checked = all_db.reshape(-1, 10)[:, 1::2]  # 1 s chunks at 10 fps
    assert checked.min() >= FLOOR and all_db.min() >= FLOOR - 0.5
    assert m["streams"][CAM]["worst_psnr"] == pytest.approx(checked.min(), abs=0.011)


def test_h264_floor(tmp_path: Path) -> None:
    eps = [_episode(0)]
    pack(eps, tmp_path / "plain", PackOptions(codec="h264", crf=40, profile="balanced"))
    assert _worst(tmp_path / "plain", eps) < FLOOR
    opts = PackOptions(codec="h264", crf=40, profile="balanced", min_psnr=FLOOR)
    pack(eps, tmp_path / "floor", opts)
    assert _worst(tmp_path / "floor", eps) >= FLOOR


def test_what_420_video_cannot_hold_is_not_chased() -> None:
    """Red and blue pixels side by side lose their colour in 4:2:0 at any CRF."""
    frames = np.zeros((10, 32, 32, 3), np.uint8)
    frames[:, :, ::2, 0] = 255
    frames[:, :, 1::2, 2] = 255
    ceiling = fl._ceiling(frames[0])
    assert ceiling < FLOOR
    got = fl.encode_above(frames, 10.0, "av1", 48, 10, FLOOR)
    assert ceiling - fl.CEILING_MARGIN <= got.worst <= ceiling + 1 and got.passes < 12


def _holds(chunk: npt.NDArray[np.uint8], crf: int) -> bool:
    data = fl.encode_above(chunk, 10.0, "av1", crf, 10).data
    return fl.shortfall(data, chunk, "av1", FLOOR)[1] == 0


def test_probe_finds_the_highest_crf_that_holds() -> None:
    chunks = [_hard(10, (64, 80), i) for i in range(3)]
    crf, done = fl.choose_crf(chunks, 10.0, "av1", 48, 10, FLOOR)
    assert crf < 48 and all(_holds(c, crf) for c in chunks)
    assert not all(_holds(c, crf + 1) for c in chunks)
    assert done
    for i, e in done.items():  # what the writer stores instead of encoding it again
        again = fl.encode_above(chunks[i], 10.0, "av1", crf, 10, FLOOR)
        assert again == e and e.worst >= FLOOR


@pytest.mark.parametrize(
    ("needs", "want"),
    [
        ([40, 12, 44, 41, 48, 47, 43, 42, 45], 40),  # one odd chunk does not decide
        ([40, 12, 44], 12),  # too few chunks to call one odd
        ([48] * 8 + [30], 48),
        ([48] * 7 + [30, 31], 31),
        ([5] * 9, fl.MIN_CRF["av1"]),  # no CRF is enough
        ([48] * 4, 48),
    ],
)
def test_search_encodes_few_chunks(
    needs: list[int], want: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chunk i holds the floor at CRF needs[i] and below, by 0.35 dB per step above it."""
    encoded: list[tuple[int, int]] = []

    def encode(chunk: Any, fps: float, codec: str, crf: int, gop: int, threads: int) -> bytes:
        encoded.append((int(chunk[0]), crf))
        return bytes([crf])

    def short(data: bytes, chunk: Any, *a: Any) -> tuple[float, float]:
        return FLOOR, max(0.0, 0.35 * (data[0] - needs[int(chunk[0])]))

    monkeypatch.setattr("gripstream.video.encode_packets", encode)
    monkeypatch.setattr(fl, "shortfall", short)
    chunks = [np.asarray([i]) for i in range(len(needs))]
    crf, done = fl.choose_crf(chunks, 10.0, "av1", 48, 10, FLOOR)
    assert crf == want
    assert all(e.crf == crf and needs[i] >= crf for i, e in done.items())
    assert len(encoded) == len(set(encoded)) <= 8 * len(needs)
    if want == 48:
        assert len(encoded) == len(needs)


def test_probe_starts() -> None:
    assert fl.probe_starts(25, 10) == [0, 10, 20]
    many = fl.probe_starts(3000, 10)
    assert len(many) == fl.PROBE_CHUNKS and many[0] == 0 and many[-1] == 2990
    assert all(s % 10 == 0 for s in many)


def _manifest(root: Path) -> dict[str, Any]:
    m: dict[str, Any] = json.loads((root / "manifest.json").read_text())
    return m


def test_append_keeps_the_choice(tmp_path: Path) -> None:
    eps = [_episode(i) for i in range(4)]
    whole = pack(eps, tmp_path / "whole", PackOptions(min_psnr=FLOOR))
    first = pack(eps[:2], tmp_path / "parts", PackOptions(min_psnr=FLOOR))
    assert options_from_manifest(first).min_psnr == FLOOR
    with DatasetWriter.resume(tmp_path / "parts") as w:
        for ep in eps[2:]:
            w.add(ep)
    m = _manifest(tmp_path / "parts")
    assert m["fingerprint"] == whole["fingerprint"]
    assert m["streams"] == whole["streams"] and "mixed" not in m["pack"]
    # a dataset packed before there was a floor stays without one
    old = pack(eps[:1], tmp_path / "old", PackOptions(crf=48))
    assert options_from_manifest(old).min_psnr == 0.0 and "min_psnr" not in old["pack"]


def test_distributed_pack_is_the_same(tmp_path: Path) -> None:
    """Writers of other parts of a source take the first episode's choice from `prepare`."""
    eps = [_episode(i) for i in range(4)]
    whole = pack(eps, tmp_path / "whole", PackOptions(min_psnr=FLOOR))
    prepared = DatasetWriter(tmp_path / "probe", PackOptions(min_psnr=FLOOR)).prepare(eps[0])
    hashes = []
    for part in (eps[:1], eps[1:]):
        w = DatasetWriter(tmp_path / f"unit{len(part)}", PackOptions(min_psnr=FLOOR))
        w.preset(prepared)
        for ep in part:
            w.add(ep)
        hashes += [e["hash"] for e in w.close()["episodes"]]
    assert hashes == [e["hash"] for e in whole["episodes"]]


def test_renditions_have_the_floor_too(tmp_path: Path) -> None:
    eps = [_episode(i, (96, 120)) for i in range(2)]
    opts = PackOptions(min_psnr=FLOOR, renditions=("48x60",))
    m = pack(eps, tmp_path / "a", opts)
    small = resize_frames(eps[1].streams[CAM].data, "48x60", "stretch", StreamKind.CAMERA)
    got = GsxDataset(tmp_path / "a").read(1, f"{CAM}@48x60")
    assert min(psnr(a, b) for a, b in zip(got, small, strict=True)) >= FLOOR
    assert "crf" in m["streams"][CAM]["renditions"]["48x60"]
    # added later, from the stored frames
    pack(eps, tmp_path / "b", PackOptions(min_psnr=FLOOR))
    m = add_rendition(tmp_path / "b", "48x60")
    ds = GsxDataset(tmp_path / "b")
    small = resize_frames(ds.read(1, CAM), "48x60", "stretch", StreamKind.CAMERA)
    got = ds.read(1, f"{CAM}@48x60")
    assert min(psnr(a, b) for a, b in zip(got, small, strict=True)) >= FLOOR
    assert "crf" in m["streams"][CAM]["renditions"]["48x60"]


def test_tools_carry_the_floor(tmp_path: Path) -> None:
    from gripstream.edits import EpisodeEdits, load_edits

    eps = [_episode(i) for i in range(3)]
    src = pack(eps, tmp_path / "src", PackOptions(min_psnr=FLOOR, renditions=("32x40",)))
    crf = src["streams"][CAM]["crf"]
    assert fl.stream_quality(src, CAM) == (crf, FLOOR)
    assert fl.stream_quality(src, f"{CAM}@32x40")[1] == FLOOR
    part = subset(tmp_path / "src", tmp_path / "part", [1])
    assert part["streams"][CAM]["crf"] == crf and part["pack"]["min_psnr"] == FLOOR
    # a chunk cut in two is encoded again: it keeps the floor against what was stored
    load_edits(GsxDataset(tmp_path / "src")).set(0, EpisodeEdits(start=0.45))
    apply_edits(tmp_path / "src", tmp_path / "cut")
    stored = GsxDataset(tmp_path / "src").read(0, CAM, 5)
    got = GsxDataset(tmp_path / "cut").read(0, CAM)
    assert min(psnr(a, b) for a, b in zip(got, stored, strict=True)) >= FLOOR
    # merged with a pack without a floor, nothing is promised, and shared renditions stay
    other = [_episode(i) for i in range(5, 7)]
    pack(other, tmp_path / "other", PackOptions(crf=48, renditions=("32x40",)))
    both = merge([tmp_path / "part", tmp_path / "other"], tmp_path / "both")
    assert "min_psnr" not in both["pack"] and both["pack"]["mixed"]
    assert not {"crf", "worst_psnr"} & set(both["streams"][CAM])
    assert "32x40" in both["streams"][CAM]["renditions"]
    low = pack(other, tmp_path / "low", PackOptions(min_psnr=33, renditions=("32x40",)))
    both = merge([tmp_path / "part", tmp_path / "low"], tmp_path / "two")
    assert both["pack"]["min_psnr"] == 33
    worst = [m["streams"][CAM]["worst_psnr"] for m in (part, low)]
    assert both["streams"][CAM]["worst_psnr"] == min(worst)


def test_hardware_encoder_has_no_floor(tmp_path: Path) -> None:
    opts = PackOptions(codec="h264", min_psnr=FLOOR, encoder="jetson")
    with pytest.raises(ValueError, match="CPU encoder"):
        pack([_episode(0)], tmp_path / "x", opts)


def test_cli(aloha_dir: Path, tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from gripstream.cli import app

    run = CliRunner()
    out = tmp_path / "out"
    r = run.invoke(app, ["pack", str(aloha_dir), "-o", str(out), "--min-psnr", "34"])
    assert r.exit_code == 0, r.output
    text = " ".join(r.output.split())
    manifest = _manifest(out)
    assert manifest["pack"]["min_psnr"] == 34
    cams = {n: s for n, s in manifest["streams"].items() if s["kind"] == "camera"}
    assert len(cams) == 2
    # these small, noisy frames hold about 30 dB in 4:2:0 at any CRF, a little more or less
    # with every version of the encoder, so compare with the manifest and not with a number
    printed = [
        f"{n} crf {s['crf']} (worst frame {s['worst_psnr']:.1f} dB)" for n, s in cams.items()
    ]
    for output in (text, " ".join(run.invoke(app, ["info", str(out)]).output.split())):
        assert "quality floor 34 dB" in output
        assert all(line in output for line in printed)
    assert "at least 34 dB" in " ".join(run.invoke(app, ["log", str(out)]).output.split())

"""Encoding the same frames again gives the same bytes, which dataset fingerprints rely on."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("av")

from gripstream.video import CODECS, _options, _repeatable_params, encode_packets  # noqa: E402

# x264 used to give other bytes in a few percent of the runs only, and it is fast.
RUNS = {"h264": 100, "h265": 32, "av1": 32, "ffv1": 32}


def _panning(h: int, w: int, step: int, n: int = 12) -> np.ndarray:
    """A coarse random texture that moves over the whole frame, so that motion vectors point
    out of the frame on every side (`make_episode`'s blob hardly moves at the borders)."""
    rng = np.random.default_rng(h * 1000 + w)
    size = ((h + 80) // 4 + 1, (w + 80) // 4 + 1, 3)
    big = rng.integers(0, 256, size, dtype=np.uint8).repeat(4, 0).repeat(4, 1)
    at = [(40 + step * i, 40 + 3 * step * i) for i in range(n)]
    return np.stack([big[y : y + h, x : x + w] for y, x in at])


@pytest.mark.parametrize("codec", sorted(CODECS))
@pytest.mark.parametrize(
    "size",
    [(16, 16), (24, 32), (48, 64), (64, 48), (64, 64), (84, 84), (128, 64)]
    + [(96, 96), (224, 224), (240, 320)],
)
def test_same_frames_encode_to_the_same_bytes(codec: str, size: tuple[int, int]) -> None:
    def encode(frames: np.ndarray, seed: int) -> bytes:
        # Leave other data in freed memory: x264 and x265 used to read some of it.
        rng = np.random.default_rng(seed)
        junk = [rng.integers(0, 256, int(n), np.uint8) for n in rng.integers(100, 5000, 40)]
        del junk[::2]
        return encode_packets(frames, 30.0, codec, 23, 12, 1)

    with ThreadPoolExecutor(4) as pool:
        for step in (1, -1):
            frames = _panning(*size, step)
            outputs = set(pool.map(lambda i, f=frames: encode(f, i), range(RUNS[codec])))
            assert len(outputs) == 1, f"panning by {step}"


def test_x265_runs_without_a_thread_pool_in_chunks() -> None:
    """With pools, several x265 encoders in one process hang or crash now and then, as
    `test_same_frames_encode_to_the_same_bytes` did on ARM."""
    assert ":pools=none" in _options("libx265", 28, 30, 1, 96)["x265-params"]
    assert ":pools=4" in _options("libx265", 28, 30, 4, 96)["x265-params"]
    assert "pools" not in _options("libx265", 28, 30, 0, 96)["x265-params"]


def test_x265_settings_change_for_narrow_frames_only() -> None:
    assert _repeatable_params("libx265", 64)
    for width in (66, 96, 640):
        assert _repeatable_params("libx265", width) == ""

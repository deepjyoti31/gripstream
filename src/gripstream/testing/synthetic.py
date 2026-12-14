"""Synthetic robot episodes for tests and benchmarks: a moving blob camera plus joint streams."""

from __future__ import annotations

import numpy as np

from gripstream.schema import Episode, Stream, StreamKind


def make_episode(
    index: int = 0,
    *,
    num_frames: int = 50,
    fps: float = 30.0,
    image_size: tuple[int, int] = (64, 64),
    num_cameras: int = 1,
    state_dim: int = 7,
    action_dim: int = 7,
    seed: int | None = None,
) -> Episode:
    """Build a deterministic episode that looks enough like real data to exercise codecs."""
    rng = np.random.default_rng(index if seed is None else seed)
    t = np.arange(num_frames, dtype=np.float64) / fps

    # Smooth joint trajectories: sums of low-frequency sines, plus small noise.
    freqs = rng.uniform(0.1, 0.8, size=state_dim)
    phases = rng.uniform(0, 2 * np.pi, size=state_dim)
    state = np.sin(2 * np.pi * freqs * t[:, None] + phases).astype(np.float32)
    state += rng.normal(0, 0.01, size=state.shape).astype(np.float32)
    action = np.roll(state, -1, axis=0)[:, :action_dim].copy()
    action[-1] = state[-1, :action_dim]

    streams: dict[str, Stream] = {
        "observation.state": Stream("observation.state", StreamKind.STATE, state, t.copy()),
        "action": Stream("action", StreamKind.ACTION, action.astype(np.float32), t.copy()),
    }

    h, w = image_size
    yy, xx = np.mgrid[0:h, 0:w]
    for cam in range(num_cameras):
        frames = np.zeros((num_frames, h, w, 3), dtype=np.uint8)
        frames[..., 1] = 40  # dim green background
        cx = (w / 2 + (w / 3) * np.sin(2 * np.pi * 0.3 * t + cam)).astype(np.float32)
        cy = (h / 2 + (h / 3) * np.cos(2 * np.pi * 0.2 * t + cam)).astype(np.float32)
        r2 = (min(h, w) / 8) ** 2
        for i in range(num_frames):
            mask = (xx - cx[i]) ** 2 + (yy - cy[i]) ** 2 < r2
            frames[i][mask] = (220, 80, 60)
        name = f"observation.images.cam{cam}"
        streams[name] = Stream(name, StreamKind.CAMERA, frames, t.copy())

    return Episode(
        index=index, streams=streams, task="move the red blob", metadata={"synthetic": True}
    )

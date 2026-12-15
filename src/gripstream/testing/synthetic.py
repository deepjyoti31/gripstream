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
    depth_cameras: int = 0,
    point_cloud: int = 0,
) -> Episode:
    """Build a deterministic episode that looks enough like real data to exercise codecs.

    `depth_cameras` adds uint16 depth streams `observation.depth.cam<k>` (millimetres, same
    size as the cameras and registered to them: a tilted table about 1 m away with the blob
    0.4 m closer, and a band of invalid zeros on the left edge), with pinhole intrinsics in
    `metadata["intrinsics"]`. `point_cloud` adds a fixed-size cloud stream
    `observation.points.cloud` with that many (x, y, z, r, g, b) points.
    """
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

    metadata: dict[str, object] = {"synthetic": True}
    intrinsics: dict[str, dict[str, float]] = {}
    for cam in range(depth_cameras):
        f = float(max(h, w))
        intr = {"fx": f, "fy": f, "cx": (w - 1) / 2, "cy": (h - 1) / 2, "width": w, "height": h}
        table = 1000.0 + 300.0 * (yy / max(h - 1, 1)) + 50.0 * (xx / max(w - 1, 1))
        depth = np.empty((num_frames, h, w), dtype=np.uint16)
        bx = w / 2 + (w / 3) * np.sin(2 * np.pi * 0.3 * t + cam)
        by = h / 2 + (h / 3) * np.cos(2 * np.pi * 0.2 * t + cam)
        r2 = (min(h, w) / 8) ** 2
        noise = rng.integers(-2, 3, size=(num_frames, h, w))
        for i in range(num_frames):
            d = table + noise[i]
            d[(xx - bx[i]) ** 2 + (yy - by[i]) ** 2 < r2] -= 400.0
            d[:, : max(1, w // 16)] = 0  # invalid band, as at a stereo camera's left edge
            depth[i] = np.clip(np.rint(d), 0, 65535).astype(np.uint16)
        name = f"observation.depth.cam{cam}"
        streams[name] = Stream(name, StreamKind.DEPTH, depth, t.copy())
        intrinsics[name] = intr
    if intrinsics:
        metadata["intrinsics"] = intrinsics
        metadata["depth_units"] = {n: 0.001 for n in intrinsics}
    if point_cloud:
        xyz = rng.uniform(-0.5, 0.5, size=(point_cloud, 3)).astype(np.float32)
        drift = (0.1 * np.sin(2 * np.pi * 0.2 * t)).astype(np.float32)
        cloud = np.empty((num_frames, point_cloud, 6), dtype=np.float32)
        cloud[:, :, :3] = xyz[None] + drift[:, None, None]
        cloud[:, :, 3:] = rng.uniform(0, 1, size=(point_cloud, 3)).astype(np.float32)[None]
        streams["observation.points.cloud"] = Stream(
            "observation.points.cloud", StreamKind.POINTS, cloud, t.copy()
        )
    return Episode(index=index, streams=streams, task="move the red blob", metadata=metadata)

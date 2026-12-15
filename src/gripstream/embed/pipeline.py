"""Embed sampled frames of every episode of a packed dataset (`gripstream embed`).

Each camera of each episode contributes frames spread evenly over the episode, about one per
`every_s` seconds, at least `min_frames` and at most `max_frames`. The first and last frames
are always included. Frames of the next episode are decoded in a background thread while the
model embeds the current one.

On 4 CPU cores SigLIP 2 base embeds about 12 frames per second, so a dataset of 50 ALOHA
episodes with 4 cameras and 16 frames each takes about 5 minutes.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.embed.backends import Embedder
from gripstream.embed.store import EmbeddingIndex
from gripstream.schema import StreamKind


@dataclass
class EmbedConfig:
    cameras: list[str] | None = None  # default: every camera stream
    every_s: float = 1.0
    min_frames: int = 4
    max_frames: int = 16
    save_every_s: float = 60.0  # write the sidecar at least this often during long runs

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def frame_times(ts: npt.NDArray[np.float64], cfg: EmbedConfig) -> npt.NDArray[np.int64]:
    """Indices of the frames to embed from a stream with timestamps `ts`."""
    n = len(ts)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    dur = float(ts[-1] - ts[0])
    k = int(np.clip(round(dur / max(cfg.every_s, 1e-6)) + 1, cfg.min_frames, cfg.max_frames))
    k = min(k, n)
    want = np.linspace(ts[0], ts[-1], k)
    idx = np.clip(np.searchsorted(ts, want, side="left"), 0, n - 1)
    return np.unique(idx.astype(np.int64))


def camera_streams(manifest: dict[str, Any], cameras: Sequence[str] | None) -> list[str]:
    cams = [n for n, s in manifest["streams"].items() if s["kind"] == StreamKind.CAMERA.value]
    if not cams:
        raise ValueError("dataset has no camera stream to embed")
    if cameras is None:
        return cams
    bad = [c for c in cameras if c not in cams]
    if bad:
        raise ValueError(f"no camera {bad[0]!r}; cameras: {', '.join(cams)}")
    return list(cameras)


def _gather(ds: Any, pos: int, cams: list[str], cfg: EmbedConfig) -> dict[str, Any]:
    frames: list[Any] = []
    names: list[str] = []
    times: list[float] = []
    fracs: list[float] = []
    for cam in cams:
        if cam not in ds._episode_footer(pos)["streams"]:
            continue
        ts = np.asarray(ds.timestamps(pos, cam), dtype=np.float64)
        idx = frame_times(ts, cfg)
        if not len(idx):
            continue
        imgs = ds.read_indices(pos, cam, idx)
        span = max(float(ts[-1] - ts[0]), 1e-9)
        frames += list(imgs)
        names += [cam] * len(idx)
        times += [float(ts[i]) for i in idx]
        fracs += [float((ts[i] - ts[0]) / span) for i in idx]
    return {"frames": frames, "cameras": names, "t": times, "frac": fracs}


def embed_dataset(
    root: str | Path,
    embedder: Embedder,
    config: EmbedConfig | None = None,
    episodes: Sequence[int] | None = None,
    overwrite: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> EmbeddingIndex:
    """Embed episodes of a packed dataset into `embeddings.npz` and return the index.

    Only episodes that are missing from the sidecar or whose content hash changed are
    embedded (so `pack --append` followed by `embed` adds just the new episodes), unless
    `overwrite`. `progress(position, frames)` is called after each episode.
    """
    from gripstream.format.reader import GsxDataset

    cfg = config or EmbedConfig()
    ds = GsxDataset(root, cache_bytes=64 * 1024 * 1024)
    try:
        index = EmbeddingIndex.load(root)
        manifest = ds.manifest
        if index.model is not None and index.model != embedder.name:
            if not overwrite:
                raise ValueError(
                    f"{index.path} holds embeddings from {index.model}; embed again with "
                    f"that model, or pass overwrite to replace them with {embedder.name}"
                )
            index = EmbeddingIndex(root)
        cams = camera_streams(manifest, cfg.cameras)
        index.model = embedder.name
        index.dataset = str(manifest.get("name"))
        index.logit_scale = embedder.logit_scale
        index.logit_bias = embedder.logit_bias
        index.config = cfg.to_dict()
        index.drop([p for p in index.positions() if p >= ds.num_episodes])
        if episodes is None:
            todo = list(range(ds.num_episodes)) if overwrite else index.stale(manifest)
        else:
            todo = [p for p in episodes if overwrite or p in index.stale(manifest)]
            bad = [p for p in episodes if not 0 <= p < ds.num_episodes]
            if bad:
                raise ValueError(f"no episode {bad[0]}; dataset has {ds.num_episodes}")
        last_save = time.monotonic()
        dirty = False
        with ThreadPoolExecutor(1) as pool:
            ahead = pool.submit(_gather, ds, todo[0], cams, cfg) if todo else None
            for k, pos in enumerate(todo):
                assert ahead is not None
                got = ahead.result()
                ahead = (
                    pool.submit(_gather, ds, todo[k + 1], cams, cfg) if k + 1 < len(todo) else None
                )
                if got["frames"]:
                    vec = embedder.embed_images(got["frames"])
                    index.set_episode(
                        pos,
                        vec,
                        got["cameras"],
                        np.asarray(got["t"]),
                        np.asarray(got["frac"]),
                        manifest["episodes"][pos].get("hash"),
                    )
                    dirty = True
                if progress:
                    progress(pos, len(got["frames"]))
                if dirty and time.monotonic() - last_save > cfg.save_every_s:
                    index.sort()
                    index.save()
                    last_save, dirty = time.monotonic(), False
        if dirty or not index.path.exists():
            index.sort()
            index.save()
        return index
    finally:
        ds.close()

"""Export episodes to a Diffusion Policy style Zarr replay buffer.

Layout (Zarr format 2, Blosc zstd, readable by `diffusion_policy`'s `ReplayBuffer` with
zarr-python 2 or 3):

    out/
      data/<key>            every episode's steps concatenated along axis 0
      meta/episode_ends     int64 cumulative end row of each episode
      .zattrs               {"gripstream": stream map}

Keys follow the Diffusion Policy datasets: `action`, `state` for `observation.state`, the
camera name for cameras (`observation.images.img` -> `img`), and `<name>_depth` /
`<name>_points` for depth and point clouds. Steps sit on the common grid of
`gripstream.export.common`; the stream map holds the rate, tasks and original names so
`ZarrReader` reads the export back as it was.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from gripstream.export.common import (
    StreamPlan,
    iter_episodes,
    metadata_map,
    safe_key,
    short_name,
    source_fps,
)
from gripstream.ingest.base import EXPORT_MAP_KEY
from gripstream.schema import IMAGE_KINDS, Stream, StreamKind

CHUNK_BYTES = 2 << 20  # aim for about 2 MiB per chunk


def _zarr() -> tuple[Any, Any]:
    try:
        import numcodecs
        import zarr
    except ImportError as e:  # pragma: no cover
        raise ImportError("Zarr export needs zarr: pip install 'gripstream[zarr]'") from e
    return zarr, numcodecs


def _zarr_key(s: Stream, used: set[str]) -> str:
    if s.name == "action":
        key = "action"
    else:
        key = safe_key(short_name(s.name, s.kind))
        low = key.lower()
        if s.kind is StreamKind.DEPTH and "depth" not in low:
            key += "_depth"
        elif s.kind is StreamKind.POINTS and not any(w in low for w in ("point", "cloud", "pcd")):
            key += "_points"
    out, i = key, 1
    while out in used:
        i += 1
        out = f"{key}_{i}"
    return out


def _chunk_rows(shape: tuple[int, ...], itemsize: int, image: bool) -> int:
    row = max(1, int(np.prod(shape)) * itemsize)
    rows = max(1, CHUNK_BYTES // row)
    return 1 if image and row >= CHUNK_BYTES // 4 else min(rows, 1 << 16)


def _create(
    group: Any, key: str, shape: tuple[int, ...], dtype: Any, chunks: Any, comp: Any
) -> Any:
    if hasattr(group, "create_array"):  # zarr-python 3
        return group.create_array(key, shape=shape, chunks=chunks, dtype=dtype, compressors=comp)
    return group.zeros(key, shape=shape, chunks=chunks, dtype=dtype, compressor=comp)  # zarr 2


def export_zarr(
    source: Any,
    out: str | Path,
    fps: float | None = None,
    clevel: int = 5,
) -> dict[str, Any]:
    """Write `source` (a Reader, a `GsxDataset` or episodes) as a Zarr replay buffer.

    `out` must not exist or be an empty folder. `fps` sets the step grid (default: the first
    episode's anchor rate). Arrays use Blosc zstd at `clevel` with byte shuffle; images are
    chunked a frame (or a few small frames) at a time. Returns a summary.
    """
    zarr, numcodecs = _zarr()
    root_path = Path(out)
    if root_path.exists() and (not root_path.is_dir() or any(root_path.iterdir())):
        raise FileExistsError(f"{root_path} exists and is not an empty folder")
    comp = numcodecs.Blosc(cname="zstd", clevel=clevel, shuffle=numcodecs.Blosc.SHUFFLE)
    if int(str(zarr.__version__).split(".")[0]) >= 3:
        root = zarr.open_group(str(root_path), mode="w", zarr_format=2)
    else:  # pragma: no cover - zarr 2 writes format 2 by default
        root = zarr.open_group(str(root_path), mode="w")
    data_g = root.create_group("data")
    meta_g = root.create_group("meta")

    plan: StreamPlan | None = None
    arrays: dict[str, Any] = {}
    rate = 0.0
    tasks: list[str | None] = []
    intrinsics: list[dict[str, Any]] = []
    ends: list[int] = []
    total = 0
    for ep in iter_episodes(source):
        if plan is None:
            rate = float(fps) if fps else source_fps(ep)
            plan = StreamPlan(ep, _zarr_key)
            for name, p in plan.streams.items():
                dtype = np.dtype(p.dtype)
                image = p.kind in IMAGE_KINDS
                rows = _chunk_rows(p.shape, dtype.itemsize, image)
                arrays[name] = _create(data_g, p.key, (0, *p.shape), dtype, (rows, *p.shape), comp)
        n, data = plan.on_grid(ep, rate)
        for name, arr in arrays.items():
            arr.append(data[name], axis=0)
        total += n
        ends.append(total)
        tasks.append(ep.task)
        intrinsics.append(metadata_map(ep, "intrinsics"))
        del ep, data  # free this episode before the next one is decoded
    if plan is None:
        raise ValueError("no episodes to export")
    ends_arr = np.asarray(ends, dtype=np.int64)
    ea = _create(meta_g, "episode_ends", ends_arr.shape, np.int64, (max(1, len(ends)),), comp)
    if ends_arr.size:
        ea[:] = ends_arr
    root.attrs[EXPORT_MAP_KEY] = plan.export_map(rate, tasks, intrinsics).to_dict()
    return {
        "format": "zarr",
        "path": str(root_path),
        "episodes": len(ends),
        "steps": total,
        "fps": rate,
        "streams": {n: p.key for n, p in plan.streams.items()},
        "skipped": list(plan.skipped),
    }

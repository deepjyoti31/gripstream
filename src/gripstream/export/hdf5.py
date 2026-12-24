"""Export episodes to HDF5 in the robomimic or ALOHA layout.

robomimic (one file, `out` is the file path or a folder that gets `data.hdf5`):

    data/                       attrs: total, env_args (JSON)
      demo_<i>/                 attrs: num_samples, task
        actions                 (T, A)
        rewards, dones          (T,) from `next.reward` and `next.done`, else 0 and 1 at the end
        obs/<key>               cameras `<camera>_image` (T, H, W, 3) uint8, depth
                                `<camera>_depth` (T, H, W, 1), point clouds, low-dim vectors
        next_obs/<key>          obs shifted by one step: HDF5 virtual datasets, no extra bytes
        <key>                   any other stream

ALOHA (one file per episode, `out/episode_<i>.hdf5`, attrs sim, compress and task):

    action, observations/qpos, observations/qvel, observations/effort,
    observations/images/<camera>, observations/depth/<camera>, observations/points/<name>,
    observations/<key> for other observations, <key> for any other stream

Both layouts store the step grid with no timestamps (see `gripstream.export.common`) and embed
the stream map in the root attribute `gripstream`, so `HDF5Reader` reads an export back with
the original names, kinds and dtypes. Images are chunked one frame per chunk; with `gzip` the
frames are compressed on a thread pool and written as raw chunks.
"""

from __future__ import annotations

import json
import os
import zlib
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.export.common import (
    PlannedStream,
    StreamPlan,
    iter_episodes,
    safe_key,
    short_name,
    source_fps,
)
from gripstream.ingest.base import EXPORT_MAP_KEY
from gripstream.schema import IMAGE_KINDS, Stream, StreamKind

LAYOUTS = ("robomimic", "aloha")
COMPRESSIONS = ("gzip", "lzf", "none")
_ROBOMIMIC_RESERVED = {"actions", "rewards", "dones", "obs", "next_obs", "states"}
_ALOHA_RESERVED = {"action", "observations"}
_ALOHA_STATE = {
    "observation.state": "qpos",
    "observation.qvel": "qvel",
    "observation.effort": "effort",
}


def _h5py() -> Any:
    try:
        import h5py
    except ImportError as e:  # pragma: no cover
        raise ImportError("HDF5 export needs h5py: pip install 'gripstream[hdf5]'") from e
    return h5py


def _unique(key: str, used: Collection[str], reserved: Collection[str] = ()) -> str:
    out, i = key, 1
    while out in used or out in reserved:
        i += 1
        out = f"{key}_{i}"
    return out


def _robomimic_key(s: Stream, used: set[str]) -> str:
    if s.name == "action":
        return "actions"
    if s.name == "next.reward" and s.data.shape[1:] in ((), (1,)):
        return "rewards"
    if s.name == "next.done" and s.data.shape[1:] in ((), (1,)):
        return "dones"
    short = safe_key(short_name(s.name, s.kind))
    if s.kind is StreamKind.CAMERA:
        key = short if short.endswith("image") else f"{short}_image"
    elif s.kind is StreamKind.DEPTH:
        key = short if "depth" in short.lower() else f"{short}_depth"
    elif s.kind is StreamKind.POINTS:
        low = short.lower()
        key = short if ("point" in low or "cloud" in low or "pcd" in low) else f"{short}_points"
    elif s.name.startswith("observation.") or s.kind is StreamKind.STATE:
        key = short
    else:
        return _unique(safe_key(s.name), used, _ROBOMIMIC_RESERVED)
    return "obs/" + _unique(key, {u.removeprefix("obs/") for u in used if u.startswith("obs/")})


def _aloha_key(s: Stream, used: set[str]) -> str:
    if s.name == "action":
        return "action"
    if s.name in _ALOHA_STATE:
        return f"observations/{_ALOHA_STATE[s.name]}"
    short = safe_key(short_name(s.name, s.kind))
    group = {
        StreamKind.CAMERA: "observations/images",
        StreamKind.DEPTH: "observations/depth",
        StreamKind.POINTS: "observations/points",
    }.get(s.kind)
    if group is None and (s.name.startswith("observation.") or s.kind is StreamKind.STATE):
        reserved = {"qpos", "qvel", "effort", "images", "depth", "points"}
        inner = {u.removeprefix("observations/") for u in used if u.count("/") == 1}
        return "observations/" + _unique(short, inner, reserved)
    if group is None:
        return _unique(safe_key(s.name), used, _ALOHA_RESERVED)
    return f"{group}/{_unique(short, {u.rsplit('/', 1)[-1] for u in used if u.startswith(group)})}"


class _Writer:
    """Writes datasets with one compression setting; image frames go one per chunk."""

    def __init__(self, compression: str, level: int, workers: int) -> None:
        if compression not in COMPRESSIONS:
            raise ValueError(f"compression must be one of {COMPRESSIONS}")
        self.compression = compression
        self.level = level
        self.pool = ThreadPoolExecutor(max(1, workers)) if compression == "gzip" else None

    def write(self, group: Any, key: str, data: npt.NDArray[Any], image: bool) -> Any:
        if data.dtype == np.bool_ or self.compression == "none" or data.shape[0] == 0:
            return group.create_dataset(key, data=data)
        opts: dict[str, Any] = {"compression": self.compression}
        if self.compression == "gzip":
            opts["compression_opts"] = self.level
        if not image:
            return group.create_dataset(key, data=data, **opts)
        chunks = (1, *data.shape[1:])
        ds = group.create_dataset(key, shape=data.shape, dtype=data.dtype, chunks=chunks, **opts)
        if self.pool is None:  # lzf: let HDF5 run the filter
            ds[...] = data
            return ds
        level = self.level

        def pack(i: int) -> bytes:
            return zlib.compress(np.ascontiguousarray(data[i]).tobytes(), level)

        zeros = (0,) * (data.ndim - 1)
        for i, blob in enumerate(self.pool.map(pack, range(data.shape[0]))):
            ds.id.write_direct_chunk((i, *zeros), blob)
        return ds

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown()


def _stored(p: PlannedStream, data: npt.NDArray[Any], layout: str) -> npt.NDArray[Any]:
    """Samples as the layout stores them: depth gets a channel axis in robomimic, and
    rewards and dones are flat."""
    if layout == "robomimic" and p.kind is StreamKind.DEPTH:
        return np.expand_dims(data, -1)
    if p.key in ("rewards", "dones"):
        return np.ravel(data)
    return data


def _next_obs(h5py: Any, demo: Any, file_key: str, keys: list[str]) -> None:
    """next_obs/<key> as virtual datasets: obs rows 1..T-1, then the last row again."""
    for key in keys:
        src = demo[f"obs/{key}"]
        n = src.shape[0]
        if n == 0:
            demo.create_dataset(f"next_obs/{key}", shape=src.shape, dtype=src.dtype)
            continue
        layout = h5py.VirtualLayout(shape=src.shape, dtype=src.dtype)
        vs = h5py.VirtualSource(".", f"{file_key}/obs/{key}", shape=src.shape, dtype=src.dtype)
        if n > 1:
            layout[0 : n - 1] = vs[1:n]
        layout[n - 1 : n] = vs[n - 1 : n]
        demo.create_virtual_dataset(f"next_obs/{key}", layout)


def export_hdf5(
    source: Any,
    out: str | Path,
    layout: str = "robomimic",
    fps: float | None = None,
    compression: str = "gzip",
    level: int = 4,
    workers: int | None = None,
    next_obs: bool = True,
) -> dict[str, Any]:
    """Write `source` (a Reader, a `GsxDataset` or episodes) as HDF5 and return a summary.

    `layout` is `"robomimic"` (one file; `out` ending in `.hdf5`/`.h5` names it, otherwise
    `out/data.hdf5`) or `"aloha"` (`out/episode_<i>.hdf5`). `fps` sets the step grid (default:
    the first episode's anchor rate). `compression` is `"gzip"` (at `level`, frames compressed
    on `workers` threads), `"lzf"` or `"none"`. With `next_obs` (robomimic only) each demo gets
    `next_obs/` as virtual datasets over `obs/`, which robomimic's default config loads.
    """
    h5py = _h5py()
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    root = Path(out)
    if layout == "robomimic":
        path = root if root.suffix in (".hdf5", ".h5") else root / "data.hdf5"
        if path.exists():
            raise FileExistsError(f"{path} already exists")
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        path = root
        if root.exists() and any(root.glob("episode_*.hdf5")):
            raise FileExistsError(f"{root} already holds ALOHA episode files")
        root.mkdir(parents=True, exist_ok=True)
    writer = _Writer(compression, level, workers or os.cpu_count() or 1)
    key_of = _robomimic_key if layout == "robomimic" else _aloha_key

    plan: StreamPlan | None = None
    rate = 0.0
    tasks: list[str | None] = []
    cameras: list[dict[str, Any]] = []
    total = 0
    files: list[Path] = []
    rf: Any = None
    try:
        for i, ep in enumerate(iter_episodes(source)):
            if plan is None:
                rate = float(fps) if fps else source_fps(ep)
                plan = StreamPlan(ep, key_of)
                if layout == "aloha" and "action" not in plan.streams:
                    raise ValueError("the ALOHA layout needs an 'action' stream")
                if layout == "robomimic":
                    rf = h5py.File(path, "w")
                    rf.create_group("data")
            n, data = plan.on_grid(ep, rate)
            tasks.append(ep.task)
            cameras.append(plan.own_intrinsics(ep))
            if layout == "robomimic":
                g = rf["data"].create_group(f"demo_{i}")
                g.attrs["num_samples"] = n
                if ep.task:
                    g.attrs["task"] = ep.task
                _write_streams(writer, g, plan, data, layout)
                if "rewards" not in g:
                    g.create_dataset("rewards", data=np.zeros(n, dtype=np.float32))
                if "dones" not in g:
                    dones = np.zeros(n, dtype=np.int64)
                    dones[-1:] = 1
                    g.create_dataset("dones", data=dones)
                if next_obs and "obs" in g:
                    _next_obs(h5py, g, f"data/demo_{i}", sorted(g["obs"].keys()))
            else:
                fpath = root / f"episode_{i}.hdf5"
                with h5py.File(fpath, "w") as f:
                    f.attrs["sim"] = False
                    f.attrs["compress"] = False
                    if ep.task:
                        f.attrs["task"] = ep.task
                    _write_streams(writer, f, plan, data, layout)
                    f.attrs[EXPORT_MAP_KEY] = json.dumps(
                        _map(plan, rate, None, cameras[-1:], layout)
                    )
                files.append(fpath)
            total += n
            del ep, data  # free this episode before the next one is decoded
        if plan is None:
            raise ValueError("no episodes to export")
        if layout == "robomimic":
            env_name = next((t for t in tasks if t), None) or "gripstream"
            rf["data"].attrs["total"] = total
            rf["data"].attrs["env_args"] = json.dumps(
                {"env_name": env_name, "type": 2, "env_kwargs": {}}
            )
            rf.attrs[EXPORT_MAP_KEY] = json.dumps(_map(plan, rate, tasks, cameras, layout))
    finally:
        writer.close()
        if rf is not None:
            rf.close()
    assert plan is not None
    return {
        "format": "hdf5",
        "layout": layout,
        "path": str(path),
        "episodes": len(tasks),
        "steps": total,
        "fps": rate,
        "streams": {n: p.key for n, p in plan.streams.items()},
        "skipped": list(plan.skipped),
    }


def _map(
    plan: StreamPlan,
    rate: float,
    tasks: list[str | None] | None,
    cameras: list[dict[str, Any]],
    layout: str,
) -> Any:
    """The stream map of one file, for the episodes in it."""
    emap = plan.export_map(rate, tasks, cameras)
    emap.extra["layout"] = layout
    return emap.to_dict()


def _write_streams(
    writer: _Writer, group: Any, plan: StreamPlan, data: dict[str, npt.NDArray[Any]], layout: str
) -> None:
    for name, p in plan.streams.items():
        writer.write(group, p.key, _stored(p, data[name], layout), p.kind in IMAGE_KINDS)

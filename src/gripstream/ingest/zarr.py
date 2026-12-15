"""Zarr reader for diffusion-policy style replay buffers.

Layout (as written by `diffusion_policy.common.replay_buffer.ReplayBuffer`):

    root/
      data/<key>          one array per stream, all episodes concatenated along axis 0
      meta/episode_ends   int64 cumulative end index of each episode

A store can be a `.zarr` folder or a `.zarr.zip` file. Works with zarr-python 2 and 3.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.depth import as_depth
from gripstream.ingest.base import Reader
from gripstream.schema import Episode, Stream, StreamKind

# keys that diffusion-policy datasets use for actions and robot state
_ACTION_KEYS = {"action", "actions"}
_STATE_HINTS = ("state", "pos", "qpos", "qvel", "joint", "eef", "gripper", "keypoint", "robot")


def _zarr() -> Any:
    try:
        import zarr
    except ImportError as e:  # pragma: no cover
        raise ImportError("Zarr support needs zarr: pip install 'gripstream[zarr]'") from e
    return zarr


def _open_store(path: Path) -> tuple[Any, Any]:
    """Open a zarr folder or zip read-only. Returns (root group, store to close or None)."""
    zarr = _zarr()
    if path.is_file() and path.suffix == ".zip":
        storage = getattr(zarr, "storage", None)
        zip_store: Any = getattr(storage, "ZipStore", None) or zarr.ZipStore  # zarr 3, then 2
        store = zip_store(str(path), mode="r")
        return zarr.open_group(store=store, mode="r"), store
    return zarr.open_group(str(path), mode="r"), None


def is_zarr_replay_buffer(path: Path) -> bool:
    """True if `path` looks like a diffusion-policy replay buffer (folder or zip)."""
    if path.is_dir():
        return (path / "meta" / "episode_ends").exists() and (path / "data").is_dir()
    return path.is_file() and path.name.endswith(".zarr.zip")


def _is_image_shape(shape: tuple[int, ...]) -> bool:
    return len(shape) == 4 and shape[-1] in (1, 3, 4) and shape[1] >= 8 and shape[2] >= 8


def _default_kind(key: str, shape: tuple[int, ...]) -> StreamKind:
    low = key.lower()
    if "depth" in low:
        hw = shape[1:-1] if len(shape) == 4 and shape[-1] == 1 else shape[1:]
        if len(hw) == 2 and min(hw) >= 8:
            return StreamKind.DEPTH
    if ("point" in low or "cloud" in low) and len(shape) == 3 and 3 <= shape[-1] <= 9:
        return StreamKind.POINTS
    if _is_image_shape(shape):
        return StreamKind.CAMERA
    if key in _ACTION_KEYS:
        return StreamKind.ACTION
    if any(h in key for h in _STATE_HINTS):
        return StreamKind.STATE
    return StreamKind.OTHER


def _default_name(key: str, kind: StreamKind) -> str:
    if kind is StreamKind.ACTION:
        return "action"
    if kind is StreamKind.CAMERA:
        return f"observation.images.{key}"
    if kind is StreamKind.DEPTH:
        return f"observation.depth.{key}"
    if kind is StreamKind.POINTS:
        return f"observation.points.{key}"
    if key == "state":
        return "observation.state"
    return f"observation.{key}"


def to_uint8_frames(data: npt.NDArray[Any]) -> npt.NDArray[np.uint8]:
    """Camera arrays as (T, H, W, 3) uint8. Floats in [0, 1] are scaled; [0, 255] are cast."""
    if data.dtype != np.uint8:
        arr = np.asarray(data, dtype=np.float32)
        if arr.size and float(arr.max()) <= 1.0 + 1e-6:
            arr = arr * 255.0
        data = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    if data.shape[-1] == 1:
        data = np.repeat(data, 3, axis=-1)
    elif data.shape[-1] == 4:
        data = data[..., :3]
    return np.ascontiguousarray(data)


@dataclass
class ZarrReader(Reader):
    """Read a diffusion-policy style Zarr replay buffer.

    `streams` optionally maps output stream names to `{"key": <data key>, "kind": <kind>}`;
    by default every array under `data/` becomes a stream, with kinds guessed from names and
    shapes. Replay buffers carry no timestamps, so `fps` sets the sample rate (default 10,
    the rate of the diffusion-policy Push-T data).
    """

    path: Path
    fps: float = 10.0
    streams: dict[str, dict[str, str]] | None = None
    task: str | None = None
    _ends: npt.NDArray[np.int64] = field(init=False, repr=False)
    _plan: dict[str, tuple[str, StreamKind]] = field(init=False, repr=False)

    format_name = "zarr"

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        root, store = _open_store(self.path)
        try:
            if "meta" not in root or "episode_ends" not in root["meta"]:
                raise ValueError(f"{self.path}: no meta/episode_ends; not a replay buffer")
            self._ends = np.asarray(root["meta"]["episode_ends"][:], dtype=np.int64)
            data = root["data"]
            shapes = {k: tuple(int(d) for d in data[k].shape) for k in _array_keys(data)}
        finally:
            if store is not None:
                store.close()
        if self.streams is not None:
            self._plan = {
                name: (s["key"], StreamKind(s.get("kind", "other")))
                for name, s in self.streams.items()
            }
            missing = [k for k, _ in self._plan.values() if k not in shapes]
            if missing:
                raise KeyError(f"{self.path}: data has no arrays {missing}")
        else:
            self._plan = {}
            for key in sorted(shapes):
                kind = _default_kind(key, shapes[key])
                self._plan[_default_name(key, kind)] = (key, kind)
        total = int(self._ends[-1]) if self._ends.size else 0
        for name, (key, _) in self._plan.items():
            if shapes[key][0] < total:
                raise ValueError(f"{name}: {shapes[key][0]} rows but episode_ends ends at {total}")

    @classmethod
    def from_mapping_json(cls, path: Path, mapping: str | Path) -> ZarrReader:
        d = json.loads(Path(mapping).read_text())
        return cls(path, streams=d["streams"], fps=float(d.get("fps", 10.0)), task=d.get("task"))

    @property
    def name(self) -> str:
        n = self.path.name
        for suffix in (".zip", ".zarr"):
            n = n.removesuffix(suffix)
        return n

    @property
    def num_episodes(self) -> int:
        return int(self._ends.size)

    def read_episode(self, index: int) -> Episode:
        if not 0 <= index < self.num_episodes:
            raise IndexError(index)
        start = int(self._ends[index - 1]) if index > 0 else 0
        end = int(self._ends[index])
        t = np.arange(end - start, dtype=np.float64) / self.fps
        root, store = _open_store(self.path)
        try:
            data = root["data"]
            streams: dict[str, Stream] = {}
            for name, (key, kind) in self._plan.items():
                raw = np.asarray(data[key][start:end])
                if kind is StreamKind.CAMERA:
                    arr: npt.NDArray[Any] = to_uint8_frames(raw)
                elif kind is StreamKind.DEPTH:
                    arr = as_depth(raw)
                elif raw.dtype.kind == "f":
                    arr = raw.astype(np.float32, copy=False)
                else:
                    arr = raw
                streams[name] = Stream(name, kind, arr, t.copy())
        finally:
            if store is not None:
                store.close()
        return Episode(
            index=index,
            streams=streams,
            task=self.task,
            metadata={"source_rows": [start, end]},
        )


def _array_keys(group: Any) -> list[str]:
    if hasattr(group, "array_keys"):
        return sorted(group.array_keys())
    return sorted(k for k, _ in group.arrays())  # pragma: no cover

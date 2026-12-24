"""Reader interface shared by every source format."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.schema import DatasetSpec, Episode, StreamKind

# Key of the stream map that `gripstream export` embeds in HDF5, Zarr and RLDS exports.
EXPORT_MAP_KEY = "gripstream"


class Reader(ABC):
    """Reads one source dataset as a sequence of `Episode` objects.

    Readers are lazy: `read_episode` loads one episode at a time, so datasets larger than RAM
    can be packed episode by episode, and `open_episode` leaves the images of an episode to be
    read in windows, so an episode can be larger than RAM too.
    """

    format_name: str = "unknown"

    @property
    @abstractmethod
    def num_episodes(self) -> int: ...

    @abstractmethod
    def read_episode(self, index: int) -> Episode: ...

    def open_episode(self, index: int) -> Episode:
        """`read_episode` without its images: camera and depth streams may hold
        `gripstream.frames.Frames`, which read them in windows when asked. Readers that cannot do
        that return the whole episode."""
        return self.read_episode(index)

    @property
    def name(self) -> str:
        return "dataset"

    def __len__(self) -> int:
        return self.num_episodes

    def __iter__(self) -> Iterator[Episode]:
        for i in range(self.num_episodes):
            yield self.read_episode(i)

    def spec(self) -> DatasetSpec:
        """Dataset spec inferred from the first episode."""
        if self.num_episodes == 0:
            raise ValueError(f"{self.name}: no episodes found")
        spec = DatasetSpec.from_episode(self.name, self.open_episode(0), self.format_name)
        spec.num_episodes = self.num_episodes
        return spec


def rgb_channels(frames: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Camera frames (T, H, W, C) with the three channels a dataset stores: grey ones, with one
    channel or as (T, H, W), are repeated, and the alpha channel of RGBA ones is left out."""
    if frames.ndim == 3:
        frames = frames[..., None]
    if frames.shape[-1] == 1:
        return np.repeat(frames, 3, axis=-1)
    if frames.shape[-1] == 4:
        return np.ascontiguousarray(frames[..., :3])
    return frames


@dataclass
class ExportMap:
    """The stream map that `gripstream export` embeds in an HDF5, Zarr or RLDS export.

    It lists each original stream's name, kind, dtype and per-sample shape with the key it
    was written under, plus the step rate, per-episode tasks, column names, depth units and
    camera intrinsics. Readers that find one bring the export back with the same streams;
    other tools ignore it.

    `streams` has the intrinsics of the first episode. `episode_intrinsics` has, by position in
    the export and by stream, those of episodes of another camera (None: not known).
    """

    fps: float
    streams: dict[str, dict[str, Any]]
    tasks: list[str | None] | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    episode_intrinsics: dict[int, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def parse(cls, raw: object) -> ExportMap | None:
        """From the stored JSON (a str, bytes or an already decoded dict); None if absent."""
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode()
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                return None
        if not isinstance(raw, dict) or not isinstance(raw.get("streams"), dict):
            return None
        tasks, own = raw.get("tasks"), raw.get("episode_intrinsics")
        known = ("fps", "streams", "tasks", "episode_intrinsics")
        return cls(
            fps=float(raw.get("fps") or 0.0),
            streams={str(k): dict(v) for k, v in raw["streams"].items()},
            tasks=list(tasks) if isinstance(tasks, list) else None,
            extra={k: v for k, v in raw.items() if k not in known},
            episode_intrinsics={int(k): dict(v) for k, v in own.items()}
            if isinstance(own, dict)
            else {},
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"version": 1, "fps": self.fps, "streams": self.streams}
        if self.tasks is not None:
            out["tasks"] = self.tasks
        if self.episode_intrinsics:
            out["episode_intrinsics"] = {str(k): v for k, v in self.episode_intrinsics.items()}
        out.update(self.extra)
        return out

    def kind(self, name: str) -> StreamKind:
        return StreamKind(self.streams[name]["kind"])

    def by_key(self) -> dict[str, str]:
        """Export key (dataset path, array name or feature path) to stream name."""
        return {str(s["key"]): name for name, s in self.streams.items()}

    def restore(self, name: str, raw: Any) -> npt.NDArray[Any]:
        """Stored samples of `name` back in the stream's own per-sample shape and dtype."""
        spec = self.streams[name]
        arr = np.asarray(raw)
        shape = tuple(int(d) for d in spec.get("shape", arr.shape[1:]))
        arr = arr.reshape((arr.shape[0], *shape))
        dtype = np.dtype(spec.get("dtype", arr.dtype))
        return arr if arr.dtype == dtype else arr.astype(dtype)

    def task(self, index: int) -> str | None:
        if self.tasks is None or not 0 <= index < len(self.tasks):
            return None
        return self.tasks[index]

    def metadata(self, index: int = 0) -> dict[str, object]:
        """Metadata recorded in the map for the episode at `index` in the export: column names,
        depth units and intrinsics."""
        meta: dict[str, object] = {}
        for key, field_name in (
            ("names", "names"),
            ("depth_units", "depth_unit"),
            ("intrinsics", "intrinsics"),
        ):
            got = {n: s[field_name] for n, s in self.streams.items() if s.get(field_name)}
            if key == "intrinsics":
                got.update(self.episode_intrinsics.get(index, {}))
            if got:
                meta[key] = got
        return meta

"""Reader for plain folders of videos, with optional per-episode sidecar arrays.

Two layouts are recognised:

    flat:        root/<episode>.mp4             one camera per episode
                 root/<episode>.npz             optional sidecar (same stem)
                 root/<episode>.txt             optional task string
    per-episode: root/<episode>/<camera>.mp4    one file per camera
                 root/<episode>/data.npz        optional sidecar
                 root/<episode>/task.txt        optional task string

A sidecar `.npz` holds one array per stream, first axis = time. Its keys become stream names
(`action` and `action.*` are actions, `observation.*` and `state` are state, the rest
`other`). An optional `timestamps` array (seconds) applies to every sidecar array; without it
they are assumed to share the first camera's frame times.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.ingest.base import Reader
from gripstream.schema import Episode, Stream, StreamKind

VIDEO_SUFFIXES = (".mp4", ".mkv", ".mov", ".avi", ".webm")


def _videos_in(path: Path) -> list[Path]:
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)


def is_video_folder(path: Path) -> bool:
    if not path.is_dir():
        return False
    if _videos_in(path):
        return True
    subdirs = [p for p in path.iterdir() if p.is_dir()]
    return bool(subdirs) and all(_videos_in(d) for d in subdirs)


@dataclass
class _EpisodeFiles:
    name: str
    videos: dict[str, Path]  # camera -> file
    sidecar: Path | None
    task_file: Path | None


def _sidecar_kind(key: str) -> StreamKind:
    if key == "action" or key.startswith("action."):
        return StreamKind.ACTION
    if key == "state" or key.startswith("observation."):
        return StreamKind.STATE
    return StreamKind.OTHER


def _sidecar_name(key: str) -> str:
    return "observation.state" if key == "state" else key


@dataclass
class VideoFolderReader(Reader):
    """Read a folder of videos (see the module docstring for layouts).

    `camera` names the camera in the flat layout. `fps` overrides the frame times read from the
    video container with a uniform rate (useful for files with broken timestamps).
    """

    path: Path
    camera: str = "main"
    fps: float | None = None
    task: str | None = None
    _episodes: list[_EpisodeFiles] = field(default_factory=list, init=False, repr=False)

    format_name = "video"

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if not self.path.is_dir():
            raise FileNotFoundError(f"{self.path} is not a folder")
        flat = _videos_in(self.path)
        if flat:
            for v in flat:
                side = v.with_suffix(".npz")
                txt = v.with_suffix(".txt")
                self._episodes.append(
                    _EpisodeFiles(
                        v.stem,
                        {self.camera: v},
                        side if side.exists() else None,
                        txt if txt.exists() else None,
                    )
                )
        else:
            for d in sorted(p for p in self.path.iterdir() if p.is_dir()):
                vids = _videos_in(d)
                if not vids:
                    continue
                side = d / "data.npz"
                txt = d / "task.txt"
                self._episodes.append(
                    _EpisodeFiles(
                        d.name,
                        {v.stem: v for v in vids},
                        side if side.exists() else None,
                        txt if txt.exists() else None,
                    )
                )
        if not self._episodes:
            raise FileNotFoundError(f"no videos ({', '.join(VIDEO_SUFFIXES)}) under {self.path}")

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def num_episodes(self) -> int:
        return len(self._episodes)

    def read_episode(self, index: int) -> Episode:
        return self._read(index, whole=True)

    def open_episode(self, index: int) -> Episode:
        return self._read(index, whole=False)

    def _read(self, index: int, whole: bool) -> Episode:
        from gripstream.video import VideoFrames, decode_time_range

        ep = self._episodes[index]
        streams: dict[str, Stream] = {}
        first_ts: npt.NDArray[np.float64] | None = None
        for cam, file in ep.videos.items():
            frames: Any
            if whole:
                frames, ts = decode_time_range(file, 0.0, None)
            else:
                frames = VideoFrames(file)
                ts = frames.times
            if frames.shape[0] == 0:
                raise ValueError(f"{file}: no frames decoded")
            if self.fps is not None:
                ts = np.arange(frames.shape[0], dtype=np.float64) / self.fps
            else:
                ts = ts - ts[0]
            name = f"observation.images.{cam}"
            streams[name] = Stream(name, StreamKind.CAMERA, frames, ts)
            if first_ts is None:
                first_ts = ts
        if ep.sidecar is not None:
            streams.update(self._read_sidecar(ep.sidecar, first_ts))
        task = self.task
        if ep.task_file is not None:
            task = ep.task_file.read_text().strip() or task
        return Episode(
            index=index,
            streams=streams,
            task=task,
            metadata={"episode_name": ep.name, "videos": {k: str(v) for k, v in ep.videos.items()}},
        )

    @staticmethod
    def _read_sidecar(path: Path, camera_ts: npt.NDArray[np.float64] | None) -> dict[str, Stream]:
        out: dict[str, Stream] = {}
        with np.load(path, allow_pickle=False) as npz:
            arrays: dict[str, Any] = {k: npz[k] for k in npz.files}
        ts_all = arrays.pop("timestamps", None)
        for key, arr in arrays.items():
            data = np.asarray(arr)
            if data.ndim == 1:
                data = data.reshape(-1, 1)
            if data.dtype.kind == "f":
                data = data.astype(np.float32, copy=False)
            if ts_all is not None:
                ts = np.asarray(ts_all, dtype=np.float64)
            elif camera_ts is not None and camera_ts.shape[0] == data.shape[0]:
                ts = camera_ts.copy()
            else:
                raise ValueError(
                    f"{path}: {key!r} has {data.shape[0]} rows and there is no 'timestamps' array "
                    "or camera with the same length"
                )
            name = _sidecar_name(key)
            out[name] = Stream(name, _sidecar_kind(key), data, ts)
        return out

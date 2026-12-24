"""HDF5 readers: ALOHA (one file per episode), robomimic (one file, demos as groups) and a
generic mapping for custom layouts."""

from __future__ import annotations

import io
import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.depth import as_depth
from gripstream.frames import Frames
from gripstream.ingest.base import EXPORT_MAP_KEY, ExportMap, Reader, rgb_channels
from gripstream.schema import Episode, Stream, StreamKind
from gripstream.sensors import (
    audio_rate,
    even_times,
    guess_sensor,
    per_step_sensor,
    sensor_stream_name,
)


def _h5py() -> Any:
    try:
        import h5py
    except ImportError as e:  # pragma: no cover
        raise ImportError("HDF5 support needs h5py: pip install 'gripstream[hdf5]'") from e
    return h5py


def _natural_key(s: str) -> list[object]:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _uniform_timestamps(n: int, fps: float) -> npt.NDArray[np.float64]:
    return np.arange(n, dtype=np.float64) / fps


def _decode_jpeg_rows(rows: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Decode padded JPEG/PNG byte rows (ALOHA `compress=True`) into (T, H, W, 3) uint8."""
    try:
        from PIL import Image
    except ImportError as e:  # pragma: no cover
        raise ImportError("compressed HDF5 images need Pillow: pip install pillow") from e
    frames = [np.asarray(Image.open(io.BytesIO(r.tobytes())).convert("RGB")) for r in rows]
    return np.stack(frames)


# HDF5 decompresses whole chunks, which may hold more frames than a window: keep them for the
# windows that follow, up to this size.
CHUNK_CACHE_BYTES = 256 * 1024 * 1024


class HDF5Frames(Frames):
    """The images of one HDF5 dataset. Rows of encoded images (T, bytes) are decoded; `convert`
    turns the rows read into what the stream holds."""

    def __init__(
        self, ds: Any, convert: Callable[[npt.NDArray[Any]], npt.NDArray[Any]] | None = None
    ) -> None:
        self.file = str(ds.file.filename)
        self.path = str(ds.name)
        self.convert = convert or _pixels
        first = self.convert(ds[:1])
        super().__init__((int(ds.shape[0]), *first.shape[1:]), first.dtype)
        frame = int(np.prod(ds.shape[1:], dtype=np.int64)) * int(ds.dtype.itemsize)
        per_chunk = int(ds.chunks[0]) if ds.chunks else 1
        self._cache = min(CHUNK_CACHE_BYTES, per_chunk * frame) if per_chunk > 1 else 0

    def _open(self) -> Any:
        kw = {"rdcc_nbytes": self._cache, "rdcc_nslots": 100_003} if self._cache else {}
        return _h5py().File(self.file, "r", **kw)

    def read(self, start: int, stop: int) -> npt.NDArray[Any]:
        if start == stop:
            return np.empty((0, *self.shape[1:]), dtype=self.dtype)
        with self._open() as f:
            return self.convert(f[self.path][start:stop])

    def windows(self, size: int) -> Iterator[npt.NDArray[Any]]:
        with self._open() as f:
            ds = f[self.path]
            for start in range(0, len(self), size):
                yield self.convert(ds[start : start + size])


def _pixels(raw: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Camera rows as (T, H, W, 3) frames: rows of encoded images are decoded, and grey and RGBA
    images become RGB."""
    return _decode_jpeg_rows(raw) if raw.ndim == 2 else rgb_channels(np.asarray(raw))


def _images(
    ds: Any, whole: bool, convert: Callable[[npt.NDArray[Any]], npt.NDArray[Any]] | None = None
) -> Any:
    """The images of dataset `ds`: all of them as an array, or read in windows."""
    if whole or ds.shape[0] == 0:
        return (convert or _pixels)(ds[()])
    return HDF5Frames(ds, convert)


def _is_image(ds: Any) -> bool:
    return ds.dtype == np.uint8 and ds.ndim == 4 and ds.shape[-1] in (1, 3, 4)


def _is_depth(key: str, ds: Any) -> bool:
    """Depth images: keys named like depth, shaped (T, H, W) or (T, H, W, 1)."""
    if "depth" not in key.lower() or ds.dtype.kind not in "iuf":
        return False
    shape = tuple(ds.shape[1:-1]) if ds.ndim == 4 and ds.shape[-1] == 1 else tuple(ds.shape[1:])
    return len(shape) == 2 and min(shape) >= 8


def _is_points(key: str, ds: Any) -> bool:
    low = key.lower()
    named = "point" in low or "pcd" in low or "cloud" in low
    return named and ds.ndim == 3 and 3 <= ds.shape[-1] <= 9 and ds.dtype.kind == "f"


# --------------------------------------------------------------------------------------------
# Generic mapping
# --------------------------------------------------------------------------------------------


@dataclass
class StreamMapping:
    """Where one output stream lives inside an episode group."""

    path: str
    kind: StreamKind
    timestamps: str | None = None  # dataset path with per-sample timestamps in seconds
    sample_rate: float | None = None  # audio: samples per second


@dataclass
class HDF5Mapping:
    """Describes a custom HDF5 layout.

    `episodes` is either `"files"` (one episode per file, root group) or a group path whose
    children are episodes (for example `"data"` for robomimic-style files).
    """

    streams: dict[str, StreamMapping]
    episodes: str = "files"
    fps: float = 30.0
    task: str | None = None
    task_attr: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> HDF5Mapping:
        streams = {
            name: StreamMapping(
                path=s["path"],
                kind=StreamKind(s.get("kind", "other")),
                timestamps=s.get("timestamps"),
                sample_rate=float(s["sample_rate"]) if s.get("sample_rate") else None,
            )
            for name, s in d["streams"].items()
        }
        return cls(
            streams=streams,
            episodes=d.get("episodes", "files"),
            fps=float(d.get("fps", 30.0)),
            task=d.get("task"),
            task_attr=d.get("task_attr"),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> HDF5Mapping:
        return cls.from_dict(json.loads(Path(path).read_text()))


ALOHA_MAPPING_FPS = 50.0
ALOHA_JOINT_NAMES = tuple(
    f"{side}_{j}"
    for side in ("left", "right")
    for j in (
        "waist",
        "shoulder",
        "elbow",
        "forearm_roll",
        "wrist_angle",
        "wrist_rotate",
        "gripper",
    )
)
ROBOMIMIC_FPS = 20.0


@dataclass
class _EpisodeRef:
    file: Path
    group: str  # "/" for the file root


@dataclass
class HDF5Reader(Reader):
    """Read an HDF5 dataset.

    `path` is a single `.hdf5`/`.h5` file or a folder of them. `layout` is `"auto"`, `"aloha"`,
    `"robomimic"` or `"mapping"` (requires `mapping`). With `layout="auto"`, files written by
    `gripstream export` are read through their embedded stream map, which restores the
    original stream names, kinds, dtypes and rate.
    """

    path: Path
    layout: str = "auto"
    mapping: HDF5Mapping | None = None
    fps: float | None = None
    _refs: list[_EpisodeRef] = field(default_factory=list, init=False, repr=False)
    _export: ExportMap | None = field(default=None, init=False, repr=False)
    _last_map: tuple[str, ExportMap] | None = field(default=None, init=False, repr=False)

    format_name = "hdf5"

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if self.mapping is not None and self.layout == "auto":
            self.layout = "mapping"
        files = self._files()
        if not files:
            raise FileNotFoundError(f"no .hdf5/.h5 files under {self.path}")
        if self.layout == "auto":
            self._export = _export_map(files[0])
            stored = self._export.extra.get("layout") if self._export is not None else None
            self.layout = stored if stored in ("aloha", "robomimic") else self._detect(files[0])
        if self.layout == "mapping" and self.mapping is None:
            raise ValueError("layout='mapping' needs a mapping")
        self._refs = self._index(files)

    @property
    def name(self) -> str:
        return self.path.stem

    @property
    def num_episodes(self) -> int:
        return len(self._refs)

    # -- discovery ---------------------------------------------------------------------------

    def _files(self) -> list[Path]:
        if self.path.is_file():
            return [self.path]
        found = [p for p in self.path.rglob("*") if p.suffix in (".hdf5", ".h5")]
        return sorted(found, key=lambda p: _natural_key(str(p)))

    def _detect(self, file: Path) -> str:
        h5py = _h5py()
        with h5py.File(file, "r") as f:
            if "data" in f and any(k.startswith("demo") for k in f["data"].keys()):
                return "robomimic"
            if "observations" in f and "action" in f:
                return "aloha"
        raise ValueError(
            f"could not detect the HDF5 layout of {file}; pass layout='aloha'/'robomimic' "
            "or a mapping (see docs)"
        )

    def _episode_group_path(self) -> str:
        if self.layout == "robomimic":
            return "data"
        if self.layout == "mapping":
            assert self.mapping is not None
            return self.mapping.episodes
        return "files"

    def _index(self, files: list[Path]) -> list[_EpisodeRef]:
        where = self._episode_group_path()
        if where == "files":
            return [_EpisodeRef(f, "/") for f in files]
        h5py = _h5py()
        refs: list[_EpisodeRef] = []
        for file in files:
            with h5py.File(file, "r") as f:
                if where not in f:
                    continue
                for key in sorted(f[where].keys(), key=_natural_key):
                    refs.append(_EpisodeRef(file, f"{where}/{key}"))
        return refs

    # -- reading -----------------------------------------------------------------------------

    def read_episode(self, index: int) -> Episode:
        return self._read(index, whole=True)

    def open_episode(self, index: int) -> Episode:
        return self._read(index, whole=False)

    def _read(self, index: int, whole: bool) -> Episode:
        ref = self._refs[index]
        h5py = _h5py()
        with h5py.File(ref.file, "r") as f:
            g = f[ref.group]
            if self._export is not None:
                ep = self._read_exported(f, g, index, self._export, whole)
            elif self.layout == "aloha":
                ep = self._read_aloha(f, g, index, whole)
            elif self.layout == "robomimic":
                ep = self._read_robomimic(f, g, index, whole)
            else:
                ep = self._read_mapping(g, index, whole)
        ep.metadata.update({"source_file": str(ref.file), "source_group": ref.group})
        return ep

    def _read_exported(self, f: Any, g: Any, index: int, m: ExportMap, whole: bool) -> Episode:
        fps = self.fps or m.fps or (ROBOMIMIC_FPS if self.layout == "robomimic" else 50.0)
        streams: dict[str, Stream] = {}
        for name, spec in m.streams.items():
            key = str(spec["key"])
            if key not in g:
                raise KeyError(f"episode {index}: missing dataset {key!r} for stream {name!r}")
            kind = m.kind(name)
            data: Any
            if kind is StreamKind.CAMERA:
                data = _images(g[key], whole, lambda raw, n=name: m.restore(n, _pixels(raw)))  # type: ignore[misc]
            elif kind is StreamKind.DEPTH:
                data = _images(g[key], whole, lambda raw, n=name: m.restore(n, raw))  # type: ignore[misc]
            else:
                data = m.restore(name, g[key][()])
            streams[name] = Stream(name, kind, data, _uniform_timestamps(data.shape[0], fps))
        own = self._map_of(f)
        digits = re.search(r"\d+$", g.name)  # demo_<i>; an ALOHA file holds one episode
        number = int(digits[0]) if digits else 0
        task = _as_str(g.attrs.get("task"))
        if task is None:
            task = own.task(number)
        return Episode(index=index, streams=streams, task=task, metadata=own.metadata(number))

    def _map_of(self, f: Any) -> ExportMap:
        """The stream map of the file that an episode is in (an empty one if it has none), whose
        camera may be another one than in the first file. The last map is kept, because a robomimic
        file has many episodes."""
        last = self._last_map
        if last is None or last[0] != f.filename:
            own = ExportMap.parse(f.attrs.get(EXPORT_MAP_KEY)) or ExportMap(0.0, {})
            last = self._last_map = (f.filename, own)
        return last[1]

    def _read_aloha(self, f: Any, g: Any, index: int, whole: bool) -> Episode:
        fps = self.fps or ALOHA_MAPPING_FPS
        encoded = _decode_jpeg_rows if bool(f.attrs.get("compress", False)) else None
        action = np.asarray(g["action"][()], dtype=np.float32)
        t = _uniform_timestamps(action.shape[0], fps)
        streams: dict[str, Stream] = {"action": Stream("action", StreamKind.ACTION, action, t)}
        obs = g["observations"]
        for key in ("qpos", "qvel", "effort"):
            if key in obs:
                data = np.asarray(obs[key][()], dtype=np.float32)
                name = "observation.state" if key == "qpos" else f"observation.{key}"
                streams[name] = Stream(name, StreamKind.STATE, data, t.copy())
        if "images" in obs:
            for cam in sorted(obs["images"].keys()):
                frames = _images(obs["images"][cam], whole, encoded)
                name = f"observation.images.{cam}"
                streams[name] = Stream(name, StreamKind.CAMERA, frames, t.copy())
        task = f.attrs.get("task") or f.attrs.get("language_instruction")
        names = {
            n: list(ALOHA_JOINT_NAMES)
            for n in ("action", "observation.state", "observation.qvel", "observation.effort")
            if n in streams and streams[n].data.shape[1:] == (len(ALOHA_JOINT_NAMES),)
        }
        return Episode(index=index, streams=streams, task=_as_str(task), metadata={"names": names})

    def _read_robomimic(self, f: Any, g: Any, index: int, whole: bool) -> Episode:
        fps = self.fps or ROBOMIMIC_FPS
        action = np.asarray(g["actions"][()], dtype=np.float32)
        t = _uniform_timestamps(action.shape[0], fps)
        streams: dict[str, Stream] = {"action": Stream("action", StreamKind.ACTION, action, t)}
        rates: dict[str, float] = {}
        if "obs" in g:
            for key in sorted(g["obs"].keys()):
                ds = g["obs"][key]
                sensor = guess_sensor(key, tuple(ds.shape[1:]), _is_image(ds))
                if sensor is not None:
                    name = sensor_stream_name(key, sensor)
                    arr, ts, got = per_step_sensor(sensor, ds[()], t, 1.0 / fps)
                    if "sample_rate" in got:
                        rates[name] = float(got["sample_rate"])
                    streams[name] = Stream(name, sensor, arr, ts)
                elif _is_image(ds):
                    name = f"observation.images.{key}"
                    streams[name] = Stream(name, StreamKind.CAMERA, _images(ds, whole), t.copy())
                elif _is_depth(key, ds):
                    name = f"observation.depth.{key}"
                    depth = _images(ds, whole, as_depth)
                    streams[name] = Stream(name, StreamKind.DEPTH, depth, t.copy())
                elif _is_points(key, ds):
                    name = f"observation.points.{key}"
                    data = np.asarray(ds[()], dtype=np.float32)
                    streams[name] = Stream(name, StreamKind.POINTS, data, t.copy())
                else:
                    name = f"observation.{key}"
                    data = np.asarray(ds[()], dtype=np.float32)
                    streams[name] = Stream(name, StreamKind.STATE, data, t.copy())
        for extra in ("rewards", "dones"):
            if extra in g:
                data = np.asarray(g[extra][()], dtype=np.float32)
                streams[f"next.{extra[:-1]}"] = Stream(
                    f"next.{extra[:-1]}", StreamKind.OTHER, data, t.copy()
                )
        task = None
        if "data" in f and "env_args" in f["data"].attrs:
            try:
                task = json.loads(f["data"].attrs["env_args"]).get("env_name")
            except (ValueError, TypeError):
                task = None
        meta: dict[str, object] = {"demo": g.name.split("/")[-1]}
        if rates:
            meta["sample_rates"] = rates
        return Episode(index=index, streams=streams, task=task, metadata=meta)

    def _read_mapping(self, g: Any, index: int, whole: bool) -> Episode:
        m = self.mapping
        assert m is not None
        fps = self.fps or m.fps
        streams: dict[str, Stream] = {}
        rates: dict[str, float] = {}
        for name, sm in m.streams.items():
            if sm.path not in g:
                raise KeyError(f"episode {index}: missing dataset {sm.path!r} for stream {name!r}")
            data: Any
            if sm.kind is StreamKind.CAMERA:
                data = _images(g[sm.path], whole)
            elif sm.kind is StreamKind.DEPTH:
                data = _images(g[sm.path], whole, as_depth)
            elif sm.kind in (StreamKind.TACTILE, StreamKind.AUDIO):
                data = np.asarray(g[sm.path][()])  # as they are: lossless codecs per dtype
                if sm.kind is StreamKind.AUDIO and data.ndim == 1:
                    data = data.reshape(-1, 1)
            else:
                data = np.asarray(g[sm.path][()], dtype=np.float32)
            if sm.timestamps is not None:
                ts = np.asarray(g[sm.timestamps][()], dtype=np.float64)
                ts = ts - ts[0] if ts.size else ts
            elif sm.kind is StreamKind.AUDIO and sm.sample_rate:
                ts = even_times(data.shape[0], sm.sample_rate)
            elif sm.kind in (StreamKind.WRENCH, StreamKind.AUDIO) and data.ndim == 3:
                # K readings (or an audio window) per step
                steps = _uniform_timestamps(data.shape[0], fps)
                data, ts, extra = per_step_sensor(sm.kind, data, steps, 1.0 / fps, sm.sample_rate)
                rates.update({name: extra["sample_rate"]} if "sample_rate" in extra else {})
            else:
                ts = _uniform_timestamps(data.shape[0], fps)
            if sm.kind is StreamKind.AUDIO and name not in rates:
                rates[name] = float(sm.sample_rate or audio_rate(ts))
            streams[name] = Stream(name, sm.kind, data, ts)
        task = m.task
        if m.task_attr is not None and m.task_attr in g.attrs:
            task = _as_str(g.attrs[m.task_attr])
        meta: dict[str, object] = {"sample_rates": rates} if rates else {}
        return Episode(index=index, streams=streams, task=task, metadata=meta)


def _export_map(file: Path) -> ExportMap | None:
    """The stream map `gripstream export` stores in the root attributes, if any."""
    h5py = _h5py()
    with h5py.File(file, "r") as f:
        return ExportMap.parse(f.attrs.get(EXPORT_MAP_KEY))


def _as_str(v: object) -> str | None:
    if v is None:
        return None
    if isinstance(v, bytes):
        return v.decode()
    return str(v)

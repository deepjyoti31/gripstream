"""RLDS reader for TFDS datasets on disk (Open X-Embodiment and friends), without TensorFlow.

A TFDS dataset folder holds `features.json`, `dataset_info.json` and TFRecord shards named
`<name>-<split>.tfrecord-XXXXX-of-YYYYY`. Each record is one episode serialized as a
`tf.train.Example` whose keys are flattened feature paths (`steps/observation/image`, ...);
per-step values are concatenated in step order. This module parses TFRecord framing and the
`Example` protobuf directly, so it needs neither TensorFlow nor protobuf.
"""

from __future__ import annotations

import io
import json
import os
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.ingest.base import ExportMap, Reader
from gripstream.schema import Episode, Stream, StreamKind
from gripstream.sensors import guess_sensor, per_step_sensor, sensor_stream_name

# RLDS step fields that do not become streams: they only mark episode boundaries
_SKIP_STEP_FIELDS = {"is_first", "is_last"}
_RENAME = {"reward": "next.reward", "is_terminal": "next.done", "discount": "discount"}

# --------------------------------------------------------------------------------------------
# TFRecord framing and tf.train.Example decoding
# --------------------------------------------------------------------------------------------

_U64 = struct.Struct("<Q")


def index_tfrecord(path: Path) -> list[tuple[int, int]]:
    """(offset, length) of every record in a TFRecord file, reading only the headers."""
    out: list[tuple[int, int]] = []
    with open(path, "rb") as f:
        pos = 0
        while True:
            head = f.read(12)
            if not head:
                break
            if len(head) < 12:
                raise ValueError(f"{path}: truncated record header at byte {pos}")
            (length,) = _U64.unpack_from(head)
            out.append((pos + 12, length))
            pos += 12 + length + 4
            f.seek(pos)
    return out


def _varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, pos
        shift += 7


def _fields(buf: bytes) -> list[tuple[int, int, Any]]:
    """Decode one protobuf message level into (field number, wire type, value) triples."""
    out: list[tuple[int, int, Any]] = []
    pos, end = 0, len(buf)
    while pos < end:
        key, pos = _varint(buf, pos)
        num, wire = key >> 3, key & 7
        if wire == 0:
            val, pos = _varint(buf, pos)
            out.append((num, wire, val))
        elif wire == 2:
            ln, pos = _varint(buf, pos)
            out.append((num, wire, buf[pos : pos + ln]))
            pos += ln
        elif wire == 5:
            out.append((num, wire, buf[pos : pos + 4]))
            pos += 4
        elif wire == 1:
            out.append((num, wire, buf[pos : pos + 8]))
            pos += 8
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
    return out


def _signed64(v: int) -> int:
    return v - (1 << 64) if v >= 1 << 63 else v


def _decode_feature(buf: bytes) -> list[bytes] | npt.NDArray[Any]:
    for num, _, payload in _fields(buf):
        items = _fields(payload)
        if num == 1:  # BytesList
            return [bytes(v) for _, _, v in items]
        if num == 2:  # FloatList: packed (wire 2) or not (wire 5)
            return np.frombuffer(b"".join(v for _, _, v in items), dtype="<f4")
        if num == 3:  # Int64List: packed varints (wire 2) or repeated varints (wire 0)
            vals: list[int] = []
            for _, w, v in items:
                if w == 0:
                    vals.append(_signed64(v))
                else:
                    p = 0
                    while p < len(v):
                        x, p = _varint(v, p)
                        vals.append(_signed64(x))
            return np.asarray(vals, dtype=np.int64)
    return np.zeros(0, dtype=np.float32)


def parse_example(buf: bytes) -> dict[str, list[bytes] | npt.NDArray[Any]]:
    """Decode a serialized `tf.train.Example` into {key: bytes list or numpy array}."""
    out: dict[str, list[bytes] | npt.NDArray[Any]] = {}
    for num, _, features in _fields(buf):
        if num != 1:
            continue
        for fnum, _, entry in _fields(features):
            if fnum != 1:
                continue
            key, value = "", b""
            for enum_, _, v in _fields(entry):
                if enum_ == 1:
                    key = bytes(v).decode()
                elif enum_ == 2:
                    value = v
            out[key] = _decode_feature(value)
    return out


# --------------------------------------------------------------------------------------------
# features.json
# --------------------------------------------------------------------------------------------


@dataclass
class _Leaf:
    path: str  # flattened Example key, e.g. "steps/observation/image"
    kind: str  # "image", "tensor", "text"
    shape: tuple[int, ...]
    dtype: str
    encoding: str = "none"


def _leaves(feature: dict[str, Any], prefix: str = "") -> list[_Leaf]:
    if "featuresDict" in feature:
        out: list[_Leaf] = []
        for k, v in feature["featuresDict"].get("features", {}).items():
            out.extend(_leaves(v, f"{prefix}/{k}" if prefix else k))
        return out
    if "sequence" in feature:
        return _leaves(feature["sequence"]["feature"], prefix)
    cls = feature.get("pythonClassName", "").split(".")[-1]
    if "image" in feature:
        img = feature["image"]
        dims = tuple(int(d) for d in img["shape"]["dimensions"])
        return [_Leaf(prefix, "image", dims, img.get("dtype", "uint8"))]
    if "text" in feature or cls == "Text":
        return [_Leaf(prefix, "text", (), "string")]
    if "tensor" in feature:
        t = feature["tensor"]
        dims = tuple(int(d) for d in t.get("shape", {}).get("dimensions", []))
        if t["dtype"] == "string":  # RT-1 era datasets keep instructions as string tensors
            return [_Leaf(prefix, "text", dims, "string")]
        return [_Leaf(prefix, "tensor", dims, t["dtype"], t.get("encoding", "none"))]
    raise ValueError(f"unsupported TFDS feature at {prefix!r}: {cls}")


def _is_depth(step_path: str, leaf: _Leaf) -> bool:
    """Depth images: 16-bit image features, or image-shaped tensors named like depth."""
    last = step_path.split("/")[-1].lower()
    if leaf.kind == "image":
        return leaf.dtype == "uint16" or ("depth" in last and leaf.shape[-1:] == (1,))
    if leaf.kind != "tensor" or "depth" not in last:
        return False
    shape = leaf.shape[:-1] if leaf.shape[-1:] == (1,) else leaf.shape
    return len(shape) == 2 and min(shape) >= 8


def _is_points(step_path: str, leaf: _Leaf) -> bool:
    last = step_path.split("/")[-1].lower()
    return (
        leaf.kind == "tensor"
        and ("point" in last or "pcd" in last or "cloud" in last)
        and len(leaf.shape) == 2
        and 3 <= leaf.shape[1] <= 9
    )


def _stream_name(step_path: str, leaf: _Leaf) -> str | None:
    parts = step_path.split("/")
    last = parts[-1]
    if len(parts) == 1 and last in _SKIP_STEP_FIELDS:
        return None
    if len(parts) == 1 and last in _RENAME:
        return _RENAME[last]
    if parts[0] == "observation" and len(parts) > 1:
        if _is_depth(step_path, leaf):
            return "observation.depth." + ".".join(parts[1:])
        if _is_points(step_path, leaf):
            return "observation.points." + ".".join(parts[1:])
        if leaf.kind == "image":
            return "observation.images." + ".".join(parts[1:])
    return ".".join(parts)


def _stream_kind(name: str, leaf: _Leaf) -> StreamKind:
    if name.startswith("observation.depth."):
        return StreamKind.DEPTH
    if name.startswith("observation.points."):
        return StreamKind.POINTS
    if leaf.kind == "image":
        return StreamKind.CAMERA
    if name == "action" or name.startswith("action."):
        return StreamKind.ACTION
    if name.startswith("observation."):
        return StreamKind.STATE
    return StreamKind.OTHER


def _pil() -> Any:
    try:
        from PIL import Image
    except ImportError as e:  # pragma: no cover
        raise ImportError("RLDS images need Pillow: pip install 'gripstream[rlds]'") from e
    return Image


def _decode_images(rows: list[bytes]) -> npt.NDArray[np.uint8]:
    image = _pil()
    frames = [np.asarray(image.open(io.BytesIO(r)).convert("RGB")) for r in rows]
    return np.stack(frames) if frames else np.zeros((0, 0, 0, 3), dtype=np.uint8)


def _decode_depth_images(rows: list[bytes], dtype: str) -> npt.NDArray[Any]:
    """16-bit (or 8-bit) single-channel PNGs to (T, H, W) in the feature's dtype."""
    image = _pil()
    dt = np.dtype(dtype)
    frames = []
    for r in rows:
        arr = np.asarray(image.open(io.BytesIO(r)))
        frames.append((arr[..., 0] if arr.ndim == 3 else arr).astype(dt))
    return np.stack(frames) if frames else np.zeros((0, 0, 0), dtype=dt)


def _tensor(raw: list[bytes] | npt.NDArray[Any], leaf: _Leaf, n: int) -> npt.NDArray[Any]:
    dtype = np.dtype("bool" if leaf.dtype == "bool" else leaf.dtype)
    if isinstance(raw, list):  # encoding "bytes" or "zlib": one raw buffer per step
        bufs = [zlib.decompress(b) if leaf.encoding == "zlib" else b for b in raw]
        arr = np.frombuffer(b"".join(bufs), dtype=dtype)
    else:
        arr = raw.astype(dtype, copy=False)
    return arr.reshape((n, *leaf.shape))


# --------------------------------------------------------------------------------------------
# Reader
# --------------------------------------------------------------------------------------------


def find_tfds_dir(path: Path) -> Path | None:
    """The TFDS version folder at or under `path` (highest version wins), or None."""
    if (path / "features.json").exists() and (path / "dataset_info.json").exists():
        return path
    if path.is_dir():
        for pattern in ("*/features.json", "*/*/features.json"):  # <name>/<version>/
            cands = sorted(
                (p.parent for p in path.glob(pattern) if (p.parent / "dataset_info.json").exists()),
                key=lambda p: [int(x) if x.isdigit() else x for x in p.name.split(".")],
            )
            if cands:
                return cands[-1]
    return None


def remote_fs(url: str, storage_options: dict[str, Any] | None = None) -> tuple[Any, str]:
    """fsspec file system and path for `url`. Google Cloud Storage reads anonymously (public
    buckets such as `gs://gresearch/robotics`) unless credentials or options are given."""
    try:
        import fsspec
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "reading from a URL needs fsspec: pip install 'gripstream[remote]' (plus "
            "'gripstream[gcs]' or '[s3]' for buckets)"
        ) from e
    opts = dict(storage_options or {})
    protocol = url.split("://", 1)[0].lower()
    if (
        protocol in ("gs", "gcs")
        and not opts
        and not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    ):
        opts["token"] = "anon"
    fs, path = fsspec.core.url_to_fs(url, **opts)
    return fs, str(path)


def find_tfds_url(url: str, storage_options: dict[str, Any] | None = None) -> str | None:
    """Like `find_tfds_dir` for a URL: the version folder (highest wins), as a URL, or None."""
    fs, root = remote_fs(url, storage_options)
    root = root.rstrip("/")
    protocol = url.split("://", 1)[0]
    base = url.rstrip("/")

    def has(p: str) -> bool:
        try:
            return bool(fs.exists(f"{p}/features.json")) and bool(
                fs.exists(f"{p}/dataset_info.json")
            )
        except Exception:
            return False

    if has(root):
        return base
    for pattern in ("*/features.json", "*/*/features.json"):
        try:
            found = [str(p).rsplit("/", 1)[0] for p in fs.glob(f"{root}/{pattern}")]
        except Exception:  # HTTP(S) cannot list
            return None
        found = [p for p in found if has(p)]
        if found:
            found.sort(
                key=lambda p: [
                    int(x) if x.isdigit() else x for x in p.rsplit("/", 1)[-1].split(".")
                ]
            )
            rel = found[-1][len(root) :].lstrip("/")
            return f"{base}/{rel}" if protocol else found[-1]
    return None


@dataclass
class _RecordRef:
    file: Path
    offset: int
    length: int


@dataclass
class RLDSReader(Reader):
    """Read an RLDS (TFDS) dataset folder, one `Episode` per TFRecord record.

    RLDS stores no timestamps, so `fps` sets the step rate (look it up in the dataset card;
    Open X-Embodiment datasets range from 3 to 30 Hz; default 10).

    Sensor features are found by name and shape (`gripstream.sensors.guess_sensor`): tactile
    images (`digit_0`, `gelsight`, ...) become `observation.tactile.*`, force-torque features
    (`ee_forces_continuous`, `wrist_ft`, ...) become `observation.wrench.*` (K readings per step
    are unrolled over the step), and per-step microphone windows become one
    `observation.audio.*` track, stitched where consecutive windows overlap. `audio_rate`
    sets the audio sample rate when the window length does not say it. `split` picks the TFDS
    split. Folders written by `gripstream export` hold a `gripstream.json` stream map that
    restores the original names, kinds, dtypes and rate.
    """

    path: Path
    split: str = "train"
    fps: float | None = None
    audio_rate: float | None = None
    _dir: Path = field(init=False, repr=False)
    _export: ExportMap | None = field(default=None, init=False, repr=False)
    _info: dict[str, Any] = field(init=False, repr=False)
    _step_leaves: list[tuple[str, _Leaf]] = field(init=False, repr=False)
    _records: list[_RecordRef] = field(init=False, repr=False)
    storage_options: dict[str, Any] | None = None
    _fs: Any = field(default=None, init=False, repr=False)
    _root: str = field(default="", init=False, repr=False)
    _remote_files: list[str] = field(default_factory=list, init=False, repr=False)
    _remote_index: dict[int, list[tuple[int, int]]] = field(
        default_factory=dict, init=False, repr=False
    )
    _file_counts: list[int] = field(default_factory=list, init=False, repr=False)

    format_name = "rlds"

    def __post_init__(self) -> None:
        if isinstance(self.path, str) and "://" in self.path and not self.path.startswith("file:"):
            self._init_remote(self.path)
            return
        self.path = Path(self.path)
        found = find_tfds_dir(self.path)
        if found is None:
            raise FileNotFoundError(f"{self.path}: no features.json and dataset_info.json")
        self._dir = found
        self._info = json.loads((found / "dataset_info.json").read_text())
        map_file = found / "gripstream.json"
        self._setup(
            json.loads((found / "features.json").read_text()),
            map_file.read_text() if map_file.exists() else None,
            str(found),
        )
        files = sorted(found.glob(f"*-{self.split}.tfrecord*"))
        if not files:
            raise FileNotFoundError(
                f"{found}: no TFRecord files for split {self.split!r}; splits: {self._splits()}"
            )
        self._records = [_RecordRef(f, off, ln) for f in files for off, ln in index_tfrecord(f)]
        counts: dict[Path, int] = {}
        for r in self._records:
            counts[r.file] = counts.get(r.file, 0) + 1
        self._file_counts = [counts.get(f, 0) for f in files]

    def _splits(self) -> list[str]:
        return sorted({s["name"] for s in self._info.get("splits", [])})

    def _setup(self, features: dict[str, Any], export_map: str | None, where: str) -> None:
        if export_map is not None:
            self._export = ExportMap.parse(export_map)
        if self.fps is None:
            self.fps = (self._export.fps if self._export is not None else 0.0) or 10.0
        leaves = _leaves(features)
        self._step_leaves = [
            (lf.path.removeprefix("steps/"), lf) for lf in leaves if lf.path.startswith("steps/")
        ]
        if not self._step_leaves:
            raise ValueError(f"{where}: features.json has no 'steps'; is this an RLDS dataset?")

    def _init_remote(self, url: str) -> None:
        """Read the dataset straight from object storage or HTTP(S) through fsspec.

        File names and per-file episode counts come from `dataset_info.json` (TFDS records
        `shardLengths`), so nothing is listed or scanned up front; a file's record offsets are
        read from its record headers (ranged reads) the first time one of its episodes is
        needed. Each episode is then one ranged read.
        """
        fs, root = remote_fs(url, self.storage_options)
        found = find_tfds_url(url, self.storage_options)
        if found is None:
            raise FileNotFoundError(f"{url}: no features.json and dataset_info.json")
        root = fs._strip_protocol(found) if hasattr(fs, "_strip_protocol") else found
        self._fs, self._root = fs, str(root).rstrip("/")
        self._dir = Path(self._root)
        self._info = json.loads(fs.cat_file(f"{self._root}/dataset_info.json"))
        export_map = None
        if fs.exists(f"{self._root}/gripstream.json"):
            export_map = fs.cat_file(f"{self._root}/gripstream.json").decode()
        features = json.loads(fs.cat_file(f"{self._root}/features.json"))
        self._setup(features, export_map, url)
        split = next((s for s in self._info.get("splits", []) if s["name"] == self.split), None)
        name = str(self._info.get("name") or "")
        lengths = [int(x) for x in (split or {}).get("shardLengths", [])]
        if split is not None and lengths and name:
            n = len(lengths)
            fmt = str(self._info.get("fileFormat") or "tfrecord")
            self._remote_files = [
                f"{self._root}/{name}-{self.split}.{fmt}-{i:05d}-of-{n:05d}" for i in range(n)
            ]
            self._file_counts = lengths
        else:
            self._remote_files = sorted(
                str(p) for p in fs.glob(f"{self._root}/*-{self.split}.tfrecord*")
            )
            if not self._remote_files:
                raise FileNotFoundError(
                    f"{url}: no TFRecord files for split {self.split!r}; splits: {self._splits()}"
                )
            self._file_counts = [len(self._index_remote(i)) for i in range(len(self._remote_files))]
        self._records = []

    def _index_remote(self, file_index: int) -> list[tuple[int, int]]:
        cached = self._remote_index.get(file_index)
        if cached is not None:
            return cached
        path = self._remote_files[file_index]
        count = self._file_counts[file_index] if self._file_counts else None
        size = None if count is not None else int(self._fs.size(path))
        out: list[tuple[int, int]] = []
        pos = 0
        while (count is None or len(out) < count) and (size is None or pos < size):
            head = self._fs.cat_file(path, pos, pos + 12)
            if len(head) < 12:
                if not head and count is None:
                    break
                raise ValueError(f"{path}: truncated record header at byte {pos}")
            (length,) = _U64.unpack_from(head)
            out.append((pos + 12, length))
            pos += 12 + length + 4
        self._remote_index[file_index] = out
        return out

    def _locate(self, index: int) -> tuple[int, int]:
        """(file index, record index in that file) of episode `index`."""
        import bisect

        starts = self._file_starts()
        f = bisect.bisect_right(starts, index) - 1
        return f, index - starts[f]

    def _file_starts(self) -> list[int]:
        starts, total = [], 0
        for c in self._file_counts:
            starts.append(total)
            total += c
        return starts

    def unit_boundaries(self) -> list[int]:
        """Episode positions where a new TFRecord file starts (work units for distributed
        packing keep to whole files, so each worker reads a file front to back)."""
        return [s for s, c in zip(self._file_starts(), self._file_counts, strict=True) if c]

    @property
    def name(self) -> str:
        return str(self._info.get("name") or self._dir.parent.name)

    @property
    def num_episodes(self) -> int:
        if self._fs is not None:
            return int(sum(self._file_counts))
        return len(self._records)

    def _source_file(self, index: int) -> str:
        if self._fs is not None:
            return self._remote_files[self._locate(index)[0]]
        return str(self._records[index].file)

    def read_raw(self, index: int) -> dict[str, list[bytes] | npt.NDArray[Any]]:
        if self._fs is not None:
            if not 0 <= index < self.num_episodes:
                raise IndexError(index)
            f, k = self._locate(index)
            off, ln = self._index_remote(f)[k]
            return parse_example(self._fs.cat_file(self._remote_files[f], off, off + ln))
        ref = self._records[index]
        with open(ref.file, "rb") as fh:
            fh.seek(ref.offset)
            buf = fh.read(ref.length)
        return parse_example(buf)

    def read_episode(self, index: int) -> Episode:
        ex = self.read_raw(index)
        n = self._num_steps(ex)
        t = np.arange(n, dtype=np.float64) / float(self.fps or 10.0)
        streams: dict[str, Stream] = {}
        task: str | None = None
        m = self._export
        mapped = m.by_key() if m is not None else {}
        rates: dict[str, float] = {}
        for step_path, leaf in self._step_leaves:
            raw = ex.get(leaf.path)
            if raw is None:
                continue
            if leaf.kind == "text":
                texts = [b.decode("utf-8", "replace") for b in raw if isinstance(b, bytes)]
                if task is None:
                    task = next((s for s in texts if s), None)
                continue
            if m is not None:
                if leaf.path not in mapped:
                    continue
                name = mapped[leaf.path]
                kind = m.kind(name)
            else:
                parts = step_path.split("/")
                sensor = None
                if parts[0] == "observation" and len(parts) > 1:
                    sensor = guess_sensor(parts[-1], leaf.shape, leaf.kind == "image")
                if sensor is not None:
                    name = sensor_stream_name("/".join(parts[1:]), sensor)
                    if leaf.kind == "image":
                        assert isinstance(raw, list)
                        frames = _decode_images(raw)
                    else:
                        frames = _tensor(raw, leaf, n)
                    arr, ts, extra = per_step_sensor(
                        sensor, frames, t, 1.0 / float(self.fps or 10.0), self.audio_rate
                    )
                    if "sample_rate" in extra:
                        rates[name] = float(extra["sample_rate"])
                    streams[name] = Stream(name, sensor, arr, ts)
                    continue
                found_name = _stream_name(step_path, leaf)
                if found_name is None:
                    continue
                name, kind = found_name, _stream_kind(found_name, leaf)
            if m is not None:
                data: npt.NDArray[Any] = m.restore(name, self._decode_leaf(raw, leaf, kind, n))
            elif leaf.kind == "image" and kind is StreamKind.DEPTH:
                assert isinstance(raw, list)
                data = _decode_depth_images(raw, leaf.dtype)
            elif leaf.kind == "image":
                assert isinstance(raw, list)
                data = _decode_images(raw)
            elif kind is StreamKind.DEPTH:
                data = _tensor(raw, leaf, n)
                if data.ndim == 4:
                    data = data[..., 0]
                if data.dtype.kind == "f":
                    data = data.astype(np.float32, copy=False)
            elif kind is StreamKind.POINTS:
                data = _tensor(raw, leaf, n).astype(np.float32, copy=False)
            else:
                data = _tensor(raw, leaf, n)
                if data.dtype == np.bool_:
                    data = data.astype(np.uint8)
                elif data.dtype.kind == "f":
                    data = data.astype(np.float32, copy=False)
                if data.ndim == 1:
                    data = data.reshape(n, 1)
            if data.shape[0] != n:
                raise ValueError(f"episode {index}, {name}: {data.shape[0]} steps, expected {n}")
            streams[name] = Stream(name, kind, data, t.copy())
        metadata: dict[str, object] = {"source_file": self._source_file(index)}
        if rates:
            metadata["sample_rates"] = rates
        if m is not None:
            metadata.update(m.metadata(index))
        for key, raw in ex.items():
            if key.startswith("episode_metadata/"):
                short = key.removeprefix("episode_metadata/")
                if isinstance(raw, list):
                    metadata[short] = raw[0].decode("utf-8", "replace") if raw else ""
                elif raw.size == 1:
                    metadata[short] = raw.item()
        return Episode(index=index, streams=streams, task=task, metadata=metadata)

    @staticmethod
    def _decode_leaf(
        raw: list[bytes] | npt.NDArray[Any], leaf: _Leaf, kind: StreamKind, n: int
    ) -> npt.NDArray[Any]:
        """One feature's per-step values as an array, without renaming or dtype changes."""
        if leaf.kind == "image":
            assert isinstance(raw, list)
            if kind is StreamKind.CAMERA:
                return _decode_images(raw)
            return _decode_depth_images(raw, leaf.dtype)
        return _tensor(raw, leaf, n)

    def _num_steps(self, ex: dict[str, list[bytes] | npt.NDArray[Any]]) -> int:
        for marker in ("steps/is_first", "steps/is_last", "steps/reward"):
            if marker in ex:
                return len(ex[marker])
        for _, leaf in self._step_leaves:
            raw = ex.get(leaf.path)
            if raw is None:
                continue
            if leaf.kind in ("image", "text") or isinstance(raw, list):
                return len(raw)
            per = int(np.prod(leaf.shape)) if leaf.shape else 1
            return len(raw) // per
        return 0

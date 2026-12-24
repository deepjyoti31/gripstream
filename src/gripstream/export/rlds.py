"""Export episodes to an RLDS dataset in TFDS on-disk layout, without TensorFlow.

`out` becomes a TFDS dataset folder that `tfds.builder_from_directory(out)` loads:

    out/features.json            FeaturesDict {steps: Dataset({...}), episode_metadata: {...}}
    out/dataset_info.json        name, version, split shard lengths
    out/<name>-train.tfrecord-XXXXX-of-YYYYY   one tf.train.Example per episode
    out/gripstream.json          the stream map (TFDS ignores it)

Each step holds `is_first`, `is_last`, `is_terminal` (from `next.done`, else the last step),
`language_instruction` (the episode task), `action`, `reward` and `discount` when the source
has them, and `observation/<key>`: cameras as JPEG or PNG `Image` features, uint16 depth as
16-bit PNG images, other depth and point clouds as zlib-compressed `Tensor` features, and
low-dim streams as plain tensors (float64 and other types TFRecord cannot hold exactly go as
raw bytes). Steps sit on the common grid of `gripstream.export.common`.
"""

from __future__ import annotations

import io
import json
import os
import re
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.export.common import (
    PlannedStream,
    StreamPlan,
    iter_episodes,
    metadata_map,
    safe_key,
    short_name,
    source_fps,
)
from gripstream.export.tfrecord import TFRecordWriter, example_parts
from gripstream.schema import Stream, StreamKind

EXPORT_MAP_FILE = "gripstream.json"
IMAGE_FORMATS = ("jpeg", "png")
_TFDS = "tensorflow_datasets.core.features."
_FD = _TFDS + "features_dict.FeaturesDict"
_DATASET = _TFDS + "dataset_feature.Dataset"
_IMAGE = _TFDS + "image_feature.Image"
_TENSOR = _TFDS + "tensor_feature.Tensor"
_SCALAR = _TFDS + "scalar.Scalar"
_TEXT = _TFDS + "text_feature.Text"
_RESERVED = {
    "is_first",
    "is_last",
    "is_terminal",
    "reward",
    "discount",
    "observation",
    "action",
    "language_instruction",
}
_INT_DTYPES = {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "bool"}
_SCALAR_SHAPES = ((), (1,))


def _pil() -> Any:
    try:
        from PIL import Image
    except ImportError as e:  # pragma: no cover
        raise ImportError("RLDS export needs Pillow: pip install 'gripstream[rlds]'") from e
    return Image


def _rlds_key(s: Stream, used: set[str]) -> str:
    scalar = s.data.shape[1:] in _SCALAR_SHAPES
    if s.name == "action":
        return "steps/action"
    if s.name == "next.reward" and scalar and s.data.dtype == np.float32:
        return "steps/reward"
    if s.name == "discount" and scalar and s.data.dtype == np.float32:
        return "steps/discount"
    if s.name == "next.done" and scalar and _binary(s.data):
        return "steps/is_terminal"
    short = safe_key(short_name(s.name, s.kind))
    low = short.lower()
    if s.kind is StreamKind.DEPTH and "depth" not in low:
        short += "_depth"
    elif s.kind is StreamKind.POINTS and not any(w in low for w in ("point", "cloud", "pcd")):
        short += "_points"
    prefix = "steps/observation/"
    reserved: set[str] = set()
    observation = s.kind in (StreamKind.CAMERA, StreamKind.DEPTH, StreamKind.POINTS)
    if not observation and not s.name.startswith("observation."):
        prefix, reserved, short = "steps/", _RESERVED, safe_key(s.name)
    key, i = short, 1
    while prefix + key in used or key in reserved:
        i += 1
        key = f"{short}_{i}"
    return prefix + key


def _binary(data: npt.NDArray[Any]) -> bool:
    a = np.asarray(data)
    return bool(a.size == 0 or np.isin(a, (0, 1)).all())


def _storage(p: PlannedStream) -> str:
    """How a stream is stored: image (camera), png16 (uint16 depth), zlib, float, int, bytes."""
    if p.kind is StreamKind.CAMERA:
        return "image"
    if p.kind is StreamKind.DEPTH and p.dtype == "uint16":
        return "png16"
    if p.kind in (StreamKind.DEPTH, StreamKind.POINTS):
        return "zlib"
    if p.key == "steps/is_terminal":
        return "bool"
    if p.dtype == "float32":
        return "float"
    if p.dtype in _INT_DTYPES:
        return "int"
    return "bytes"


def _tensor_json(
    shape: tuple[int, ...], dtype: str, encoding: str, cls: str = _TENSOR
) -> dict[str, Any]:
    dims = {"dimensions": [str(d) for d in shape]} if shape else {}
    return {"pythonClassName": cls, "tensor": {"shape": dims, "dtype": dtype, "encoding": encoding}}


def _feature_json(p: PlannedStream, image_format: str) -> dict[str, Any]:
    how = _storage(p)
    if how == "image":
        return {
            "pythonClassName": _IMAGE,
            "image": {
                "shape": {"dimensions": [str(d) for d in p.shape]},
                "dtype": "uint8",
                "encodingFormat": image_format,
            },
        }
    if how == "png16":
        return {
            "pythonClassName": _IMAGE,
            "image": {
                "shape": {"dimensions": [str(d) for d in (*p.shape, 1)]},
                "dtype": "uint16",
                "encodingFormat": "png",
            },
        }
    if p.key in ("steps/reward", "steps/discount"):
        return _tensor_json((), "float32", "none", _SCALAR)
    if how == "bool":
        return _tensor_json((), "bool", "none")
    encoding = {"zlib": "zlib", "bytes": "bytes"}.get(how, "none")
    return _tensor_json(p.shape, p.dtype, encoding)


def _features_json(steps: dict[str, Any]) -> dict[str, Any]:
    """Nest {"steps/observation/x": feature} into TFDS FeaturesDicts."""
    tree: dict[str, Any] = {}
    for path, feat in steps.items():
        parts = path.removeprefix("steps/").split("/")
        node = tree
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = feat

    def fd(node: dict[str, Any]) -> dict[str, Any]:
        feats = {k: (fd(v) if "pythonClassName" not in v else v) for k, v in sorted(node.items())}
        return {"pythonClassName": _FD, "featuresDict": {"features": feats}}

    return {
        "pythonClassName": _FD,
        "featuresDict": {
            "features": {
                "steps": {
                    "pythonClassName": _DATASET,
                    "sequence": {"feature": fd(tree), "length": "-1"},
                },
                "episode_metadata": fd({"episode_index": _tensor_json((), "int64", "none")}),
            }
        },
    }


class _Encoder:
    def __init__(self, image_format: str, quality: int, workers: int) -> None:
        self.image_format = image_format
        self.quality = quality
        self.pool = ThreadPoolExecutor(max(1, workers))
        self.pil = _pil()

    def _image(self, frame: npt.NDArray[Any]) -> bytes:
        buf = io.BytesIO()
        arr = frame[..., 0] if frame.shape[-1:] == (1,) else frame
        img = self.pil.fromarray(np.ascontiguousarray(arr))
        if self.image_format == "jpeg":
            img.save(buf, format="JPEG", quality=self.quality)
        else:
            img.save(buf, format="PNG", compress_level=1)
        return buf.getvalue()

    @staticmethod
    def _png16(frame: npt.NDArray[Any]) -> bytes:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint16)).save(
            buf, format="PNG", compress_level=1
        )
        return buf.getvalue()

    def encode(self, p: PlannedStream, data: npt.NDArray[Any]) -> Any:
        how = _storage(p)
        if how == "image":
            return list(self.pool.map(self._image, data))
        if how == "png16":
            return list(self.pool.map(self._png16, data))
        if how == "zlib":
            le = np.ascontiguousarray(data, dtype=data.dtype.newbyteorder("<"))
            return list(self.pool.map(lambda row: zlib.compress(row.tobytes(), 6), le))
        if how == "bytes":
            le = np.ascontiguousarray(data, dtype=data.dtype.newbyteorder("<"))
            return [row.tobytes() for row in le]
        if how == "float":
            return np.asarray(data, dtype=np.float32).ravel()
        return np.asarray(data).astype(np.int64).ravel()  # int and bool

    def close(self) -> None:
        self.pool.shutdown()


def _dataset_name(name: str | None, out: Path) -> str:
    base = name or (out.parent.name if re.fullmatch(r"[\d.]+", out.name) else out.name)
    clean = re.sub(r"[^a-z0-9_]+", "_", base.lower()).strip("_")
    return clean or "gripstream_export"


def export_rlds(
    source: Any,
    out: str | Path,
    name: str | None = None,
    version: str = "1.0.0",
    fps: float | None = None,
    image_format: str = "jpeg",
    quality: int = 95,
    shard_bytes: int = 256 << 20,
    split: str = "train",
    workers: int | None = None,
) -> dict[str, Any]:
    """Write `source` (a Reader, a `GsxDataset` or episodes) as an RLDS TFDS folder.

    `out` must not exist or be an empty folder. `name` is the TFDS dataset name (default: from
    `out`), `fps` sets the step grid (default: the first episode's anchor rate; RLDS has no
    timestamps, so the rate goes into `gripstream.json`). Cameras are `"jpeg"` at `quality`
    (like Open X-Embodiment) or lossless `"png"`. Shards roll over at `shard_bytes`. Images
    and compressed tensors are encoded on `workers` threads. Returns a summary.
    """
    if image_format not in IMAGE_FORMATS:
        raise ValueError(f"image_format must be one of {IMAGE_FORMATS}")
    root = Path(out)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"{root} exists and is not an empty folder")
    root.mkdir(parents=True, exist_ok=True)
    ds_name = _dataset_name(name, root)
    enc = _Encoder(image_format, quality, workers or os.cpu_count() or 1)

    plan: StreamPlan | None = None
    rate = 0.0
    tasks: list[str | None] = []
    intrinsics: list[dict[str, Any]] = []
    shards: list[tuple[Path, int]] = []
    writer: TFRecordWriter | None = None
    total_bytes = 0
    steps = 0
    try:
        for ep in iter_episodes(source):
            if plan is None:
                rate = float(fps) if fps else source_fps(ep)
                plan = StreamPlan(ep, _rlds_key)
            n, data = plan.on_grid(ep, rate)
            first = np.zeros(n, dtype=np.int64)
            last = first.copy()
            first[:1] = 1
            last[-1:] = 1
            ex: dict[str, Any] = {
                "steps/is_first": first,
                "steps/is_last": last,
                "steps/language_instruction": [(ep.task or "").encode()] * n,
                "episode_metadata/episode_index": np.asarray([ep.index], dtype=np.int64),
            }
            if not any(p.key == "steps/is_terminal" for p in plan.streams.values()):
                ex["steps/is_terminal"] = last
            for sname, p in plan.streams.items():
                if p.key == "steps/is_terminal" and not _binary(data[sname]):
                    raise ValueError(f"episode {ep.index}: next.done holds values other than 0/1")
                ex[p.key] = enc.encode(p, data[sname])
            record = example_parts(ex)
            del ex
            if writer is None or writer.bytes >= shard_bytes:
                if writer is not None:
                    writer.close()
                    shards.append((writer.path, writer.records))
                writer = TFRecordWriter(root / f"{ds_name}-{split}.tfrecord-{len(shards):05d}")
            writer.write(record)
            total_bytes += record[1]
            del record
            tasks.append(ep.task)
            intrinsics.append(metadata_map(ep, "intrinsics"))
            steps += n
            del ep, data  # free this episode before the next one is decoded
        if writer is not None:
            writer.close()
            shards.append((writer.path, writer.records))
    finally:
        enc.close()
        if writer is not None:
            writer.close()
    if plan is None:
        raise ValueError("no episodes to export")
    lengths = []
    for path, count in shards:
        path.rename(path.with_name(f"{path.name}-of-{len(shards):05d}"))
        lengths.append(str(count))

    step_features = {
        "steps/is_first": _tensor_json((), "bool", "none"),
        "steps/is_last": _tensor_json((), "bool", "none"),
        "steps/is_terminal": _tensor_json((), "bool", "none"),
        "steps/language_instruction": {"pythonClassName": _TEXT, "text": {}},
    }
    for p in plan.streams.values():
        step_features[p.key] = _feature_json(p, image_format)
    (root / "features.json").write_text(json.dumps(_features_json(step_features), indent=2))
    info = {
        "name": ds_name,
        "version": version,
        "description": "Robot episodes exported by gripstream.",
        "fileFormat": "tfrecord",
        "releaseNotes": {version: "Exported by gripstream."},
        "splits": [
            {
                "name": split,
                "numBytes": str(total_bytes),
                "shardLengths": lengths,
                "filepathTemplate": "{DATASET}-{SPLIT}.{FILEFORMAT}-{SHARD_X_OF_Y}",
            }
        ],
    }
    (root / "dataset_info.json").write_text(json.dumps(info, indent=2))
    emap = plan.export_map(rate, tasks, intrinsics)
    (root / EXPORT_MAP_FILE).write_text(json.dumps(emap.to_dict(), indent=2))
    return {
        "format": "rlds",
        "path": str(root),
        "name": ds_name,
        "episodes": len(tasks),
        "steps": steps,
        "fps": rate,
        "shards": len(shards),
        "streams": {n: p.key for n, p in plan.streams.items()},
        "skipped": list(plan.skipped),
    }

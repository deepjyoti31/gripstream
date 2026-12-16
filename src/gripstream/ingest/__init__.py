"""Readers that turn source datasets into `gripstream.schema.Episode` objects."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gripstream.ingest.base import Reader

__all__ = ["FORMATS", "Reader", "detect_format", "open_dataset", "open_source"]

FORMATS = ("hdf5", "lerobot", "zarr", "ros", "rlds", "video")


def open_dataset(source: str | Path, fmt: str = "auto", **kwargs: object) -> Reader:
    """Open a source dataset with the right reader.

    `fmt` is `"auto"` or one of `FORMATS`. Extra keyword arguments go to the reader.
    """
    path = Path(source)
    if fmt == "auto":
        fmt = detect_format(source)
    if is_url(source) and fmt != "rlds":
        raise ValueError(f"{source}: only RLDS sources can be read from a URL (got {fmt!r})")
    if fmt == "rlds" and is_url(source):
        from gripstream.ingest.rlds import RLDSReader

        return RLDSReader(str(source), **kwargs)  # type: ignore[arg-type]
    if fmt == "hdf5":
        from gripstream.ingest.hdf5 import HDF5Reader

        return HDF5Reader(path, **kwargs)  # type: ignore[arg-type]
    if fmt == "lerobot":
        from gripstream.ingest.lerobot import LeRobotReader

        return LeRobotReader(source, **kwargs)  # type: ignore[arg-type]
    if fmt == "zarr":
        from gripstream.ingest.zarr import ZarrReader

        return ZarrReader(path, **kwargs)  # type: ignore[arg-type]
    if fmt == "ros":
        from gripstream.ingest.ros import ROSReader

        return ROSReader(path, **kwargs)  # type: ignore[arg-type]
    if fmt == "rlds":
        from gripstream.ingest.rlds import RLDSReader

        return RLDSReader(path, **kwargs)  # type: ignore[arg-type]
    if fmt == "video":
        from gripstream.ingest.video_folder import VideoFolderReader

        return VideoFolderReader(path, **kwargs)  # type: ignore[arg-type]
    raise ValueError(f"unknown format {fmt!r}; expected one of {', '.join(FORMATS)}")


def detect_format(source: str | Path) -> str:
    """Guess the source format from the path, without importing optional dependencies."""
    from gripstream.ingest.rlds import find_tfds_dir
    from gripstream.ingest.ros import find_recordings, is_ros_recording
    from gripstream.ingest.video_folder import is_video_folder
    from gripstream.ingest.zarr import is_zarr_replay_buffer

    if is_url(source):
        from gripstream.ingest.rlds import find_tfds_url

        if find_tfds_url(str(source)) is not None:
            return "rlds"
        raise ValueError(f"could not detect the format of {source}; pass fmt= (only rlds)")
    path = Path(source)
    if path.is_file():
        if path.suffix in (".hdf5", ".h5"):
            return "hdf5"
        if is_zarr_replay_buffer(path):
            return "zarr"
        if is_ros_recording(path):
            return "ros"
    if path.is_dir():
        if (path / "meta" / "info.json").exists():
            return "lerobot"
        if is_zarr_replay_buffer(path) or path.suffix == ".zarr":
            return "zarr"
        if is_ros_recording(path):
            return "ros"
        if find_tfds_dir(path) is not None:
            return "rlds"
        if any(p.suffix in (".hdf5", ".h5") for p in path.rglob("*")):
            return "hdf5"
        if find_recordings(path):
            return "ros"
        if is_video_folder(path):
            return "video"
    if not path.exists() and "/" in str(path) and str(path).count("/") == 1:
        return "lerobot"  # looks like a Hugging Face repo id
    raise ValueError(
        f"could not detect the format of {path}; pass fmt= one of {', '.join(FORMATS)}"
    )


def is_url(source: str | Path) -> bool:
    """Whether `source` is an fsspec URL (gs://, s3://, https://, ...) rather than a path."""
    return isinstance(source, str) and "://" in source and not source.startswith("file://")


def open_source(
    source: str,
    fmt: str = "auto",
    layout: str = "auto",
    mapping: str | Path | None = None,
    fps: float | None = None,
) -> Reader:
    """Open a source the way `gripstream pack` does: `layout` and `mapping` (a JSON file) pick
    HDF5 layouts and Zarr streams or ROS topics; `fps` overrides the sample rate."""
    kwargs: dict[str, Any] = {}
    mapping = Path(mapping) if mapping is not None else None
    if fmt == "auto" and (
        layout != "auto" or (mapping is not None and Path(source).suffix in (".hdf5", ".h5"))
    ):
        fmt = "hdf5"
    if fmt == "auto":
        fmt = detect_format(source)
    if fps is not None and fmt in ("hdf5", "zarr", "rlds", "video"):
        kwargs["fps"] = fps
    if fmt == "hdf5":
        from gripstream.ingest.hdf5 import HDF5Mapping

        kwargs["layout"] = layout
        if mapping is not None:
            kwargs["mapping"] = HDF5Mapping.from_json(mapping)
    elif mapping is not None:
        m = json.loads(mapping.read_text())
        if fmt == "zarr":
            kwargs["streams"] = m["streams"]
        elif fmt == "ros":
            kwargs["topics"] = m["topics"]
        else:
            raise ValueError(f"a mapping file is not used for {fmt} sources")
        if m.get("task"):
            kwargs["task"] = m["task"]
        if fmt == "zarr" and "fps" in m and fps is None:
            kwargs["fps"] = float(m["fps"])
    return open_dataset(source, fmt, **kwargs)

"""Readers that turn source datasets into `gripstream.schema.Episode` objects."""

from __future__ import annotations

from pathlib import Path

from gripstream.ingest.base import Reader

__all__ = ["FORMATS", "Reader", "detect_format", "open_dataset"]

FORMATS = ("hdf5", "lerobot", "zarr", "ros", "rlds", "video")


def open_dataset(source: str | Path, fmt: str = "auto", **kwargs: object) -> Reader:
    """Open a source dataset with the right reader.

    `fmt` is `"auto"` or one of `FORMATS`. Extra keyword arguments go to the reader.
    """
    path = Path(source)
    if fmt == "auto":
        fmt = detect_format(source)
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

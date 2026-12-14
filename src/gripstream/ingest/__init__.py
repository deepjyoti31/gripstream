"""Readers that turn source datasets into `gripstream.schema.Episode` objects."""

from __future__ import annotations

from pathlib import Path

from gripstream.ingest.base import Reader

__all__ = ["Reader", "open_dataset"]


def open_dataset(source: str | Path, fmt: str = "auto", **kwargs: object) -> Reader:
    """Open a source dataset with the right reader.

    `fmt` is `"auto"`, `"hdf5"` or `"lerobot"`. Extra keyword arguments go to the reader.
    """
    path = Path(source)
    if fmt == "auto":
        fmt = _detect_format(path)
    if fmt == "hdf5":
        from gripstream.ingest.hdf5 import HDF5Reader

        return HDF5Reader(path, **kwargs)  # type: ignore[arg-type]
    if fmt == "lerobot":
        from gripstream.ingest.lerobot import LeRobotReader

        return LeRobotReader(source, **kwargs)  # type: ignore[arg-type]
    raise ValueError(f"unknown format {fmt!r}; expected 'hdf5' or 'lerobot'")


def _detect_format(path: Path) -> str:
    if path.is_file() and path.suffix in (".hdf5", ".h5"):
        return "hdf5"
    if path.is_dir():
        if (path / "meta" / "info.json").exists():
            return "lerobot"
        if any(p.suffix in (".hdf5", ".h5") for p in path.rglob("*")):
            return "hdf5"
    if not path.exists() and "/" in str(path) and str(path).count("/") == 1:
        return "lerobot"  # looks like a Hugging Face repo id
    raise ValueError(f"could not detect the format of {path}; pass fmt='hdf5' or 'lerobot'")

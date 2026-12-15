"""Exporters that write gripstream episodes back out in other formats.

`export_lerobot` (LeRobot v3.0), `export_hdf5` (robomimic or ALOHA layout), `export_zarr`
(Diffusion Policy replay buffer) and `export_rlds` (RLDS in TFDS layout, without TensorFlow).
Each takes a Reader, a packed `GsxDataset` or an iterable of episodes; heavy dependencies are
imported when an exporter runs.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from gripstream.export.hdf5 import export_hdf5
from gripstream.export.lerobot import export_lerobot
from gripstream.export.rlds import export_rlds
from gripstream.export.zarr import export_zarr

__all__ = [
    "EXPORT_TARGETS",
    "export",
    "export_hdf5",
    "export_lerobot",
    "export_rlds",
    "export_zarr",
]

EXPORT_TARGETS = ("lerobot", "hdf5", "zarr", "rlds")


def export(source: Any, out: str | Path, to: str, **options: Any) -> dict[str, Any]:
    """Export `source` to `out` in format `to` (one of `EXPORT_TARGETS`).

    `options` go to the matching exporter. Returns that exporter's summary (for LeRobot, the
    written `info.json`).
    """
    runners: dict[str, Callable[..., dict[str, Any]]] = {
        "lerobot": export_lerobot,
        "hdf5": export_hdf5,
        "zarr": export_zarr,
        "rlds": export_rlds,
    }
    if to not in runners:
        raise ValueError(f"unknown export target {to!r}; expected one of {EXPORT_TARGETS}")
    return runners[to](source, out, **options)

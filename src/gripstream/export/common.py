"""Shared pieces of the exporters: episode sources, the step grid and the stream plan.

HDF5, Zarr, RLDS and LeRobot all store one row per step, so each episode is put on one step
grid: `t_k = t_0 + k / fps` over the anchor stream's span (the first camera, else `action`,
else the longest stream). Other streams are sampled by zero-order hold (the latest sample at
or before `t_k`); streams that already share the anchor's timestamps are copied as is.

The HDF5, Zarr and RLDS exporters also embed a stream map (`gripstream.ingest.base.ExportMap`)
so that gripstream's readers bring an export back with the original stream names, kinds,
dtypes and shapes.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.depth import same_unit
from gripstream.ingest.base import ExportMap
from gripstream.schema import Episode, Stream, StreamKind

GROUP_PREFIXES = {
    StreamKind.CAMERA: "observation.images.",
    StreamKind.DEPTH: "observation.depth.",
    StreamKind.POINTS: "observation.points.",
}


def iter_episodes(source: Any) -> Iterator[Episode]:
    """Episodes from a Reader, a GsxDataset or any iterable of Episode."""
    if hasattr(source, "episode") and hasattr(source, "num_episodes"):  # GsxDataset
        for i in range(int(source.num_episodes)):
            yield source.episode(i)
    else:
        yield from source


def anchor_stream(ep: Episode) -> Stream:
    """The stream whose timestamps set an episode's step grid."""
    cams = [s for s in ep.streams.values() if s.kind is StreamKind.CAMERA and s.num_samples]
    if cams:
        return cams[0]
    if "action" in ep.streams and ep.streams["action"].num_samples:
        return ep.streams["action"]
    return max(ep.streams.values(), key=lambda s: s.num_samples)


def resample_hold(
    ts: npt.NDArray[np.float64], data: npt.NDArray[Any], grid: npt.NDArray[np.float64]
) -> npt.NDArray[Any]:
    """Zero-order hold: for each grid time, the last sample at or before it (or the first)."""
    if ts.shape[0] == grid.shape[0] and np.allclose(ts, grid, atol=1e-6):
        return data
    idx = np.clip(np.searchsorted(ts, grid + 1e-6, side="right") - 1, 0, max(ts.shape[0] - 1, 0))
    if idx.shape[0] == ts.shape[0] and np.array_equal(idx, np.arange(ts.shape[0])):
        return data  # every sample maps to itself (timestamps jitter around the grid): no copy
    return data[idx]


def episode_grid(ep: Episode, fps: float) -> npt.NDArray[np.float64]:
    """Frame times (seconds from episode start) on the anchor stream's span at `fps`."""
    a = anchor_stream(ep)
    t0, t1 = float(a.timestamps[0]), float(a.timestamps[-1])
    n = int(round((t1 - t0) * fps)) + 1
    return t0 + np.arange(n, dtype=np.float64) / fps


def source_fps(ep: Episode, default: float = 10.0) -> float:
    """The anchor stream's rate (`default` if unknown): a whole number of hertz when within
    0.01% of one (timestamps stored as float32 measure 50 Hz as 50.00005), else rounded to a
    millionth of a hertz."""
    rate = anchor_stream(ep).rate_hz
    if rate <= 0:
        return default
    whole = round(rate)
    return float(whole) if whole and abs(rate - whole) <= 1e-4 * whole else round(rate, 6)


def metadata_map(ep: Episode, key: str) -> dict[str, Any]:
    raw = ep.metadata.get(key)
    return {str(k): v for k, v in raw.items()} if isinstance(raw, dict) else {}


def short_name(name: str, kind: StreamKind) -> str:
    """A stream name without its group prefix: `observation.images.top` -> `top`."""
    for prefix in (GROUP_PREFIXES.get(kind), "observation."):
        if prefix and name.startswith(prefix) and len(name) > len(prefix):
            return name[len(prefix) :]
    return name


def safe_key(text: str) -> str:
    """A key without separators that HDF5, Zarr or TFDS paths would split on."""
    return re.sub(r"[^0-9A-Za-z_\-]+", "_", text).strip("_") or "stream"


@dataclass
class PlannedStream:
    """One stream of the export: where it goes and how it is stored."""

    name: str
    kind: StreamKind
    key: str
    shape: tuple[int, ...]  # per sample, as gripstream holds it
    dtype: str
    info: dict[str, Any] = field(default_factory=dict)  # names, depth_unit, intrinsics


class StreamPlan:
    """The streams of an export, fixed by the first episode.

    `key_of(stream, used)` picks each stream's key in the target format; it gets the set of
    keys already taken. Later episodes must carry the same streams with the same per-sample
    shapes; their samples are cast to the first episode's dtypes.
    """

    def __init__(
        self,
        first: Episode,
        key_of: Callable[[Stream, set[str]], str | None],
        skip_kinds: tuple[StreamKind, ...] = (),
    ) -> None:
        self.streams: dict[str, PlannedStream] = {}
        self.skipped: list[str] = []
        names = metadata_map(first, "names")
        units = metadata_map(first, "depth_units")
        intrinsics = metadata_map(first, "intrinsics")
        used: set[str] = set()
        for name, s in first.streams.items():
            # audio has one sample per PCM sample, not per step: it does not fit a step grid
            skip = s.kind in skip_kinds or s.kind is StreamKind.AUDIO
            key = None if skip else key_of(s, used)
            if key is None:
                self.skipped.append(name)
                continue
            used.add(key)
            info: dict[str, Any] = {}
            if name in names:
                info["names"] = [str(x) for x in names[name]]
            if name in units:
                info["depth_unit"] = float(units[name])
            if intrinsics.get(name):
                info["intrinsics"] = dict(intrinsics[name])
            self.streams[name] = PlannedStream(
                name, s.kind, key, tuple(int(d) for d in s.data.shape[1:]), str(s.data.dtype), info
            )

    def on_grid(self, ep: Episode, fps: float) -> tuple[int, dict[str, npt.NDArray[Any]]]:
        """Episode `ep` on its step grid: (steps, {stream name: (steps, ...) array})."""
        missing = [n for n in self.streams if n not in ep.streams]
        if missing:
            raise ValueError(f"episode {ep.index}: missing streams {missing} found in episode 0")
        grid = episode_grid(ep, fps)
        units = metadata_map(ep, "depth_units")
        out: dict[str, npt.NDArray[Any]] = {}
        for name, p in self.streams.items():
            s = ep.streams[name]
            unit, first = units.get(name), p.info.get("depth_unit")
            if not same_unit(unit, first):  # only in datasets that 0.5.1 and older mixed
                raise ValueError(
                    f"episode {ep.index}, {name}: {unit:g} m per value, {first:g} in episode 0; "
                    "export the episodes in each unit on their own (gripstream subset)"
                )
            if tuple(s.data.shape[1:]) != p.shape:
                raise ValueError(
                    f"episode {ep.index}, {name}: sample shape {tuple(s.data.shape[1:])}, "
                    f"expected {p.shape} as in episode 0"
                )
            data = np.asarray(resample_hold(s.timestamps, s.data, grid))
            out[name] = data if str(data.dtype) == p.dtype else data.astype(p.dtype)
        return int(grid.shape[0]), out

    def own_intrinsics(self, ep: Episode) -> dict[str, Any]:
        """The camera intrinsics of episode `ep` that differ from those of the first episode,
        which `streams` has (None: not known)."""
        got = metadata_map(ep, "intrinsics")
        return {
            n: got[n]
            for n, p in self.streams.items()
            if n in got and got[n] != p.info.get("intrinsics")
        }

    def export_map(
        self,
        fps: float,
        tasks: list[str | None] | None = None,
        intrinsics: Sequence[dict[str, Any]] = (),
    ) -> ExportMap:
        """The stream map to embed. `tasks` and `intrinsics` (`own_intrinsics`) are those of the
        exported episodes, in order."""
        streams = {
            p.name: {
                "key": p.key,
                "kind": p.kind.value,
                "dtype": p.dtype,
                "shape": list(p.shape),
                **p.info,
            }
            for p in self.streams.values()
        }
        own = {i: v for i, v in enumerate(intrinsics) if v}
        return ExportMap(fps=float(fps), streams=streams, tasks=tasks, episode_intrinsics=own)

"""Episode edits: trims, cut sections and splits stored as time ranges in `edits.json`.

The review dashboard writes this sidecar; nothing in the shards changes. Every reader of
packed data honours it: the loaders (`GsxFrameDataset` and everything built on it), `export`
and `gripstream apply-edits`, which writes a clean copy with the edits applied. Reverting
every edit gives back the original view (and the original fingerprint).

One episode's edits, all in the time base of its stream timestamps (seconds):

    start   keep samples at or after this time (None: from the first sample)
    end     keep samples before this time (None: to the last sample)
    cuts    [[a, b], ...]: drop samples with a <= t < b
    splits  [t, ...]: a new episode starts at t

The kept time ranges, cut at every split point, become separate episodes ("pieces"). A cut
also separates the parts on its two sides: a training window must not span the gap where a
section was dropped. A piece is kept only if every stream has at least one sample in it; a
piece that some stream misses (shorter than that stream's sample period) is dropped and
reported by `EditPlan.dropped`.

Subtask boundaries marked in the dashboard are written as `labels.json` steps
(`gripstream.labels.sidecar`), not here.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "EDITS_FILE",
    "EditPlan",
    "EditedView",
    "Edits",
    "EpisodeEdits",
    "Piece",
    "load_edits",
    "piece_episode",
    "remap_edits",
    "stream_range",
]

EDITS_FILE = "edits.json"
EDITS_VERSION = 1
MAX_RANGES = 1000  # cuts or splits per episode


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _time(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{what} must be a finite number of seconds, got {v!r}")
    return float(v)


@dataclass
class EpisodeEdits:
    """The edits of one episode (see the module docstring)."""

    start: float | None = None
    end: float | None = None
    cuts: list[tuple[float, float]] = field(default_factory=list)
    splits: list[float] = field(default_factory=list)
    index: int | None = None  # source episode index, kept so the file reads on its own
    updated: str | None = None
    by: str | None = None  # who made the last change (team mode)

    def is_empty(self) -> bool:
        return self.start is None and self.end is None and not self.cuts and not self.splits

    def normalized(self) -> EpisodeEdits:
        """Checked copy: cuts sorted and merged where they overlap, splits sorted and unique."""
        start = None if self.start is None else _time(self.start, "start")
        end = None if self.end is None else _time(self.end, "end")
        if start is not None and end is not None and end <= start:
            raise ValueError(f"end ({end}) must be after start ({start})")
        if len(self.cuts) > MAX_RANGES or len(self.splits) > MAX_RANGES:
            raise ValueError(f"at most {MAX_RANGES} cuts and {MAX_RANGES} splits per episode")
        cuts: list[tuple[float, float]] = []
        for c in sorted((_time(a, "cut start"), _time(b, "cut end")) for a, b in self.cuts):
            if c[1] <= c[0]:
                raise ValueError(f"cut [{c[0]}, {c[1]}) is empty: its end must be after its start")
            if cuts and c[0] <= cuts[-1][1]:
                cuts[-1] = (cuts[-1][0], max(cuts[-1][1], c[1]))
            else:
                cuts.append(c)
        splits = sorted({_time(s, "split") for s in self.splits})
        return EpisodeEdits(start, end, cuts, splits, self.index, self.updated, self.by)

    def ranges(self) -> list[tuple[float, float]]:
        """Kept time ranges [a, b), one per piece, in order (infinite ends when untrimmed)."""
        e = self.normalized()
        keep = [(-math.inf if e.start is None else e.start, math.inf if e.end is None else e.end)]
        for a, b in e.cuts:
            nxt = []
            for lo, hi in keep:
                if b <= lo or a >= hi:
                    nxt.append((lo, hi))
                    continue
                if a > lo:
                    nxt.append((lo, a))
                if b < hi:
                    nxt.append((b, hi))
            keep = nxt
        out: list[tuple[float, float]] = []
        for lo, hi in keep:
            inner = [s for s in e.splits if lo < s < hi]
            bounds = [lo, *inner, hi]
            out.extend(zip(bounds[:-1], bounds[1:], strict=True))
        return out

    def to_json(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start": self.start,
            "end": self.end,
            "cuts": [[a, b] for a, b in self.cuts],
            "splits": list(self.splits),
            "updated": self.updated,
            "by": self.by,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> EpisodeEdits:
        """Parse and check one episode's edits (raises ValueError on bad input)."""
        if not isinstance(d, dict):
            raise ValueError("episode edits must be an object")
        cuts_raw = d.get("cuts") or []
        splits_raw = d.get("splits") or []
        if not isinstance(cuts_raw, list) or not isinstance(splits_raw, list):
            raise ValueError("cuts and splits must be lists")
        cuts = []
        for c in cuts_raw:
            if not isinstance(c, (list, tuple)) or len(c) != 2:
                raise ValueError(f"a cut is [start, end], got {c!r}")
            cuts.append((_time(c[0], "cut start"), _time(c[1], "cut end")))
        index = d.get("index")
        by = d.get("by")
        return cls(
            start=None if d.get("start") is None else _time(d["start"], "start"),
            end=None if d.get("end") is None else _time(d["end"], "end"),
            cuts=cuts,
            splits=[_time(s, "split") for s in splits_raw],
            index=index if isinstance(index, int) and not isinstance(index, bool) else None,
            updated=d.get("updated") if isinstance(d.get("updated"), str) else None,
            by=by if isinstance(by, str) else None,
        ).normalized()


class Edits:
    """All episode edits of one packed dataset; saves atomically after each change."""

    def __init__(self, root: str | Path, name: str | None = None) -> None:
        self.root = Path(root)
        self.path = self.root / EDITS_FILE
        self.name = name
        self.episodes: dict[int, EpisodeEdits] = {}

    @classmethod
    def load(cls, root: str | Path) -> Edits:
        """Read `edits.json` under `root`; an empty set when the file does not exist."""
        path = Path(root) / EDITS_FILE
        if not path.exists():
            return cls(root)
        return cls.from_json(json.loads(path.read_text()), root)

    @classmethod
    def from_json(cls, data: dict[str, Any], root: str | Path = ".") -> Edits:
        ed = cls(root)
        if not isinstance(data, dict) or data.get("format") != "gsx-edits":
            raise ValueError(f"{ed.path}: not a gripstream edits file")
        if int(data.get("version", 0)) > EDITS_VERSION:
            raise ValueError(f"{ed.path}: version {data['version']} is newer than this reader")
        ed.name = data.get("dataset")
        for k, v in (data.get("episodes") or {}).items():
            if str(k).isdigit():
                e = EpisodeEdits.from_json(v)
                if not e.is_empty():
                    ed.episodes[int(k)] = e
        return ed

    def get(self, pos: int) -> EpisodeEdits:
        return self.episodes.get(pos) or EpisodeEdits()

    def set(self, pos: int, edits: EpisodeEdits, save: bool = True) -> EpisodeEdits:
        """Store one episode's edits (empty edits revert the episode)."""
        e = edits.normalized()
        if e.is_empty():
            self.episodes.pop(pos, None)
        else:
            e.updated = _now()
            self.episodes[pos] = e
        if save:
            self.save()
        return e

    def is_empty(self) -> bool:
        return not self.episodes

    def to_json(self) -> dict[str, Any]:
        return {
            "format": "gsx-edits",
            "version": EDITS_VERSION,
            "updated": _now(),
            "dataset": self.name,
            "episodes": {str(k): self.episodes[k].to_json() for k in sorted(self.episodes)},
        }

    def save(self) -> None:
        """Write `edits.json`, or remove it when no episode has edits left."""
        if not self.episodes:
            self.path.unlink(missing_ok=True)
            return
        fd, tmp = tempfile.mkstemp(prefix=".edits-", suffix=".json", dir=self.root)
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(self.to_json(), f, indent=1)
                f.write("\n")
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


def load_edits(ds: Any) -> Edits:
    """Edits of a `GsxDataset` (local folder or the local cache of a remote one)."""
    store = getattr(ds, "store", None)
    if store is not None and getattr(store, "remote", False):
        try:
            if store.exists(EDITS_FILE):
                return Edits.from_json(json.loads(store.read_bytes(EDITS_FILE)), ds.root)
        except FileNotFoundError:
            pass
    return Edits.load(ds.root)


# -- plans -------------------------------------------------------------------------------------


@dataclass
class Piece:
    """One episode of the edited view: samples [lo, hi) of each stream of episode `pos`.

    `ranges` is None for an episode without edits (every sample of every stream).
    """

    pos: int
    part: int  # 0, 1, ... within its source episode
    t_start: float
    t_end: float
    ranges: dict[str, tuple[int, int]] | None
    length: int  # samples of the longest stream, like a manifest episode's "length"
    index: int = 0  # episode index in the edited view (set by EditPlan)

    @property
    def edited(self) -> bool:
        return self.ranges is not None

    def span(self, name: str, n: int) -> tuple[int, int]:
        """[lo, hi) of stream `name` (which has `n` samples in the source episode)."""
        return (0, n) if self.ranges is None else self.ranges[name]

    def to_json(self) -> dict[str, Any]:
        return {
            "pos": self.pos,
            "part": self.part,
            "t_start": None if math.isinf(self.t_start) else self.t_start,
            "t_end": None if math.isinf(self.t_end) else self.t_end,
            "length": self.length,
            "index": self.index,
        }


def stream_range(ts: np.ndarray[Any, Any], a: float, b: float) -> tuple[int, int]:
    """[lo, hi) of the samples with a <= t < b in sorted timestamps `ts`."""
    lo = 0 if math.isinf(a) else int(np.searchsorted(ts, a, side="left"))
    hi = int(ts.shape[0]) if math.isinf(b) else int(np.searchsorted(ts, b, side="left"))
    return lo, max(lo, hi)


class EditPlan:
    """The edited view of a dataset: its pieces in order, and the pieces that were dropped.

    `positions` restricts the view to those source episode positions (in that order).
    Episode indices follow `gripstream.tools.write_episodes`: the source index is kept
    unless indices would repeat (an episode was split), then pieces are numbered 0..N-1.
    """

    def __init__(
        self, ds: Any, edits: Edits | None = None, positions: Sequence[int] | None = None
    ) -> None:
        self.ds = ds
        self.edits = edits if edits is not None else load_edits(ds)
        self.positions = list(positions) if positions is not None else list(range(ds.num_episodes))
        self.pieces: list[Piece] = []
        self.dropped: list[dict[str, Any]] = []
        eps = ds.manifest["episodes"]
        streams = list(ds.manifest["streams"])
        # a piece's length counts frames as a manifest episode's does: audio (a sample per
        # PCM sample) only when it is all there is
        framed = [s for s in streams if ds.manifest["streams"][s]["kind"] != "audio"] or streams
        for pos in self.positions:
            info = eps[pos]
            e = self.edits.episodes.get(pos)
            if e is None or e.is_empty():
                self.pieces.append(
                    Piece(
                        pos, 0, -math.inf, math.inf, None, int(info["length"]), int(info["index"])
                    )
                )
                continue
            ts = {s: ds.timestamps(pos, s) for s in streams}
            part = 0
            for a, b in e.ranges():
                ranges = {s: stream_range(ts[s], a, b) for s in streams}
                empty = [s for s, (lo, hi) in ranges.items() if hi <= lo]
                if empty:
                    if any(hi > lo for lo, hi in ranges.values()):
                        self.dropped.append(
                            {"pos": pos, "t_start": a, "t_end": b, "missing": empty}
                        )
                    continue
                length = max(ranges[s][1] - ranges[s][0] for s in framed)
                self.pieces.append(Piece(pos, part, a, b, ranges, length, int(info["index"])))
                part += 1
        seen = [p.index for p in self.pieces]
        self.renumbered = len(set(seen)) != len(seen)
        if self.renumbered:
            for k, p in enumerate(self.pieces):
                p.index = k

    @property
    def edited(self) -> bool:
        """True when the view differs from the stored dataset."""
        return any(p.edited for p in self.pieces) or len(self.pieces) != len(self.positions)

    def __len__(self) -> int:
        return len(self.pieces)

    def fingerprint(self) -> str | None:
        """Fingerprint of the edited view: the dataset fingerprint when nothing is edited,
        else a hash of it and the kept pieces."""
        base = self.ds.manifest.get("fingerprint")
        if not self.edited or base is None:
            return None if base is None else str(base)
        h = hashlib.sha256(f"gsx-edited:{base}".encode())
        for p in self.pieces:
            h.update(json.dumps(p.to_json(), sort_keys=True).encode())
        return h.hexdigest()

    def summary(self) -> dict[str, Any]:
        return {
            "episodes": len(self.positions),
            "edited_episodes": sum(1 for p in self.positions if p in self.edits.episodes),
            "pieces": len(self.pieces),
            "frames": int(sum(p.length for p in self.pieces)),
            "dropped": self.dropped,
            "fingerprint": self.fingerprint(),
        }


def piece_episode(ds: Any, piece: Piece) -> Any:
    """Decode one piece into the in-memory `Episode` schema (for exporters)."""
    from gripstream.schema import Episode, Stream

    ep = ds.episode(piece.pos)
    if piece.ranges is None:
        return ep
    streams = {}
    for name, s in ep.streams.items():
        lo, hi = piece.ranges[name]
        streams[name] = Stream(name, s.kind, s.data[lo:hi], s.timestamps[lo:hi])
    return Episode(index=piece.index, streams=streams, task=ep.task, metadata=ep.metadata)


class EditedView:
    """A `GsxDataset`-like source of edited episodes (`num_episodes`, `episode(i)`), for the
    exporters and anything else that iterates over whole episodes."""

    def __init__(self, ds: Any, plan: EditPlan | None = None) -> None:
        self.ds = ds
        self.plan = plan if plan is not None else EditPlan(ds)
        self.manifest = ds.manifest
        self.root = ds.root

    @property
    def num_episodes(self) -> int:
        return len(self.plan.pieces)

    def episode(self, i: int) -> Any:
        return piece_episode(self.ds, self.plan.pieces[i])

    def __getattr__(self, name: str) -> Any:
        return getattr(self.ds, name)


def remap_edits(refs: Iterable[tuple[Path, int, int]], out: Path, name: str) -> None:
    """Carry edits to a copied dataset: `refs` holds (source root, source position, new
    index) in output order."""
    loaded: dict[Path, Edits] = {}
    dst = Edits(out, name)
    for new_pos, (src_root, pos, index) in enumerate(refs):
        if src_root not in loaded:
            loaded[src_root] = Edits.load(src_root)
        e = loaded[src_root].episodes.get(pos)
        if e is not None:
            dst.episodes[new_pos] = EpisodeEdits(
                e.start, e.end, list(e.cuts), list(e.splits), index, e.updated, e.by
            )
    dst.save()

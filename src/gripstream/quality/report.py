"""Run checks over a dataset and read or write the `quality.json` sidecar."""

from __future__ import annotations

import datetime as _dt
import json
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from gripstream import __version__
from gripstream.frames import FrameCountError
from gripstream.quality.checks import CHECKS, EpisodeResult, check_signals
from gripstream.quality.config import QualityConfig
from gripstream.quality.signals import EpisodeSignals, SignalTap, from_episode, from_gsx
from gripstream.schema import Episode

REPORT_FILE = "quality.json"
REPORT_VERSION = 1


class QualityCollector:
    """Collect signals episode by episode (for example while packing), then build a report."""

    def __init__(self, config: QualityConfig | None = None, video: bool = True) -> None:
        self.config = config or QualityConfig()
        self.video = video
        self.signals: list[EpisodeSignals] = []

    def add(self, episode: Episode) -> None:
        self.signals.append(from_episode(episode, len(self.signals), video=self.video))

    def tap(self, episode: Episode) -> SignalTap:
        """Collects the signals of an episode from the windows its images are read in (`watch`);
        hand it to `add_tap` afterwards, in the order of the episodes."""
        return SignalTap(episode, self.video)

    def add_tap(self, tap: SignalTap) -> None:
        self.signals.append(tap.signals(len(self.signals)))

    def add_signals(self, signals: EpisodeSignals) -> None:
        self.signals.append(signals)

    def results(self) -> list[EpisodeResult]:
        return check_signals(self.signals, self.config)

    def report(self, dataset: str = "dataset", source: str | None = None) -> dict[str, Any]:
        return build_report(self.results(), self.config, dataset, source, video=self.video)


def build_report(
    results: Sequence[EpisodeResult],
    config: QualityConfig,
    dataset: str = "dataset",
    source: str | None = None,
    video: bool = True,
) -> dict[str, Any]:
    status = Counter(r.status for r in results)
    flag_counts = Counter(f.check for r in results for f in r.flags)
    return {
        "format": "gsx-quality",
        "version": REPORT_VERSION,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "gripstream_version": __version__,
        "dataset": dataset,
        "source": source,
        "profile": config.profile,
        "video_checked": video,
        "checks": {k: {"severity": s, "description": d} for k, (s, d) in CHECKS.items()},
        "config": config.to_dict(),
        "summary": {
            "episodes": len(results),
            "pass": status.get("pass", 0),
            "warn": status.get("warn", 0),
            "fail": status.get("fail", 0),
            "flag_counts": dict(sorted(flag_counts.items())),
        },
        "episodes": {
            str(r.position): {
                "index": r.index,
                "length": r.length,
                "duration_s": r.duration_s,
                "task": r.task,
                "status": r.status,
                "score": r.score,
                "flags": [f.to_dict() for f in r.flags],
                "metrics": r.metrics,
            }
            for r in results
        },
    }


def check_dataset(
    source: Any,
    config: QualityConfig | None = None,
    *,
    video: bool = True,
    max_episodes: int | None = None,
    progress: Callable[[int], None] | None = None,
) -> list[EpisodeResult]:
    """Check a packed dataset (`GsxDataset` or its folder) or any `Reader`."""
    config = config or QualityConfig()
    collector = QualityCollector(config, video=video)
    for sig in iter_signals(source, video=video, max_episodes=max_episodes):
        collector.add_signals(sig)
        if progress:
            progress(len(collector.signals))
    return collector.results()


def iter_signals(
    source: Any, *, video: bool = True, max_episodes: int | None = None
) -> Iterable[EpisodeSignals]:
    if isinstance(source, str | Path) and is_packed(source):
        from gripstream.format import GsxDataset

        source = GsxDataset(source, cache_bytes=0)
    n = source.num_episodes if max_episodes is None else min(max_episodes, source.num_episodes)
    if hasattr(source, "manifest"):  # GsxDataset
        for i in range(n):
            yield from_gsx(source, i, video=video)
    else:
        for i in range(n):
            open_episode = getattr(source, "open_episode", source.read_episode)
            try:
                sig = from_episode(open_episode(i), i, video=video)
            except FrameCountError:  # a damaged video: take its frames as they come
                sig = from_episode(source.read_episode(i), i, video=video)
            yield sig


def is_packed(path: str | Path) -> bool:
    m = Path(path) / "manifest.json"
    if not m.is_file():
        return False
    try:
        return bool(json.loads(m.read_text()).get("format") == "gsx")
    except ValueError:
        return False


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    """Write a report; a folder path gets `quality.json` inside it."""
    p = Path(path)
    if p.is_dir():
        p = p / REPORT_FILE
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=1))
    tmp.replace(p)  # readers such as the dashboard never see a half-written file
    return p


def load_report(path: str | Path) -> dict[str, Any]:
    """Read `quality.json` from a dataset folder (or a report file path)."""
    p = Path(path)
    if p.is_dir():
        p = p / REPORT_FILE
    data: dict[str, Any] = json.loads(p.read_text())
    if data.get("format") != "gsx-quality":
        raise ValueError(f"{p}: not a gripstream quality report")
    return data

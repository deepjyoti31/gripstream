"""Machine labels stored next to the shards in `labels.json`.

`gripstream label` writes this file and the review dashboard shows it. Like the other sidecars
it keys episodes by their position in `manifest.json` (as a string) and never touches the
shards. Layout is documented in docs/FORMAT.md.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

LABELS_FILE = "labels.json"
LABELS_VERSION = 1


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


@dataclass
class Segment:
    """One step of an episode, in the time base of the episode's stream timestamps."""

    t_start: float
    t_end: float
    label: str


@dataclass
class EpisodeLabels:
    """Labels of one episode. `success` is the model's guess: True, False or None (unknown)."""

    index: int | None = None  # source episode index, kept so the file reads on its own
    caption: str = ""
    segments: list[Segment] = field(default_factory=list)
    segments_by: str | None = None  # "human" when a person marked or changed the steps
    success: bool | None = None
    success_p: float | None = None  # P(yes) when the backend exposes token probabilities
    success_answer: str = ""  # the raw answer the success guess was parsed from
    camera: str | None = None
    model: str | None = None
    seconds: float | None = None  # wall time spent labelling this episode
    created: str | None = None

    @property
    def steps_by_person(self) -> bool:
        """Whether the steps are somebody's work. Up to 0.5.1 only an episode without labels of
        a model said so, in `model`."""
        return "human" in (self.segments_by, self.model)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["segments"] = [asdict(s) for s in self.segments]
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> EpisodeLabels:
        segs = []
        for s in d.get("segments") or []:
            if isinstance(s, dict) and isinstance(s.get("t_start"), (int, float)):
                segs.append(
                    Segment(
                        t_start=float(s["t_start"]),
                        t_end=float(s.get("t_end") or s["t_start"]),
                        label=str(s.get("label") or ""),
                    )
                )
        success = d.get("success")
        sp: Any = d.get("success_p")
        secs: Any = d.get("seconds")
        index = d.get("index")
        return cls(
            index=index if isinstance(index, int) else None,
            caption=str(d.get("caption") or ""),
            segments=segs,
            segments_by="human" if d.get("segments_by") == "human" else None,
            success=success if isinstance(success, bool) else None,
            success_p=float(sp) if isinstance(sp, (int, float)) else None,
            success_answer=str(d.get("success_answer") or ""),
            camera=d.get("camera") if isinstance(d.get("camera"), str) else None,
            model=d.get("model") if isinstance(d.get("model"), str) else None,
            seconds=float(secs) if isinstance(secs, (int, float)) else None,
            created=d.get("created") if isinstance(d.get("created"), str) else None,
        )


class Labels:
    """All machine labels of one packed dataset; saves atomically after each change."""

    def __init__(self, root: str | Path, name: str | None = None) -> None:
        self.root = Path(root)
        self.path = self.root / LABELS_FILE
        self.name = name
        self.model: str | None = None
        self.config: dict[str, Any] = {}
        self.episodes: dict[int, EpisodeLabels] = {}

    @classmethod
    def load(cls, root: str | Path) -> Labels:
        """Read `labels.json` under `root`; an empty set when the file does not exist."""
        path = Path(root) / LABELS_FILE
        if not path.exists():
            return cls(root)
        return cls.from_json(json.loads(path.read_text()), root)

    @classmethod
    def from_json(cls, data: dict[str, Any], root: str | Path = ".") -> Labels:
        """Labels from the parsed contents of a `labels.json` (for files read over a URL)."""
        lab = cls(root)
        if data.get("format") != "gsx-labels":
            raise ValueError(f"{lab.path}: not a gripstream labels file")
        if int(data.get("version", 0)) > LABELS_VERSION:
            raise ValueError(f"{lab.path}: version {data['version']} is newer than this reader")
        lab.name = data.get("dataset")
        lab.model = data.get("model")
        lab.config = data.get("config") or {}
        lab.episodes = {
            int(k): EpisodeLabels.from_json(v)
            for k, v in (data.get("episodes") or {}).items()
            if str(k).isdigit() and isinstance(v, dict)
        }
        return lab

    def get(self, pos: int) -> EpisodeLabels | None:
        return self.episodes.get(pos)

    def set(self, pos: int, labels: EpisodeLabels, save: bool = True) -> None:
        if labels.created is None:
            labels.created = _now()
        self.episodes[pos] = labels
        if save:
            self.save()

    def to_json(self) -> dict[str, Any]:
        return {
            "format": "gsx-labels",
            "version": LABELS_VERSION,
            "updated": _now(),
            "dataset": self.name,
            "model": self.model,
            "config": self.config,
            "episodes": {str(k): self.episodes[k].to_json() for k in sorted(self.episodes)},
        }

    def save(self) -> None:
        fd, tmp = tempfile.mkstemp(prefix=".labels-", suffix=".json", dir=self.root)
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(self.to_json(), f, indent=1)
                f.write("\n")
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def select(self, success: bool | None = True) -> list[int]:
        """Episode positions whose success guess equals `success`, sorted."""
        return sorted(p for p, e in self.episodes.items() if e.success is success)

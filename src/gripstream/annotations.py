"""Human episode annotations stored next to the shards in `annotations.json`.

The review dashboard (`gripstream review`) writes this file; training code reads it to pick
episodes, for example `GsxTorchDataset(path, episodes=Annotations.load(path).select("good"))`.
Layout is documented in docs/FORMAT.md. Episodes are keyed by their position in the manifest,
the same number the loader's `episodes=` argument takes.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ANNOTATIONS_FILE = "annotations.json"
ANNOTATIONS_VERSION = 1
RATINGS = ("good", "bad")
# What one person may send. A file can hold more: the reviews of a whole team, put together.
MAX_TEXT = 10_000
MAX_TAGS = 64
MAX_MARKS = 1000


@dataclass
class Mark:
    """A labelled moment inside an episode, in seconds from the episode start."""

    t: float
    label: str = ""


@dataclass
class EpisodeAnnotation:
    """Annotation of one episode. `rating` is "good", "bad" or None (not reviewed)."""

    index: int | None = None  # source episode index, kept so the file reads on its own
    rating: str | None = None
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    marks: list[Mark] = field(default_factory=list)
    updated: str | None = None

    @property
    def is_empty(self) -> bool:
        return self.rating is None and not self.tags and not self.notes and not self.marks

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["marks"] = [asdict(m) for m in self.marks]
        return d

    @classmethod
    def from_json(
        cls, d: dict[str, Any], limits: bool = True, stored: EpisodeAnnotation | None = None
    ) -> EpisodeAnnotation:
        """Validate and normalise user input; raises ValueError on bad values. `limits=False`, for
        reading what is stored, takes any number of tags and marks and notes of any length.
        `stored` is what the input takes the place of: as much as there is now may stay."""
        have = stored or cls()
        max_tags = max(MAX_TAGS, len(have.tags))
        max_marks = max(MAX_MARKS, len(have.marks))
        rating = d.get("rating")
        if rating not in (None, *RATINGS):
            raise ValueError(f"rating must be one of {RATINGS} or null, got {rating!r}")
        tags_in = d.get("tags") or []
        if not isinstance(tags_in, list) or limits and len(tags_in) > max_tags:
            raise ValueError(f"tags must be a list of at most {max_tags} strings")
        tags: list[str] = []
        for t in tags_in:
            if not isinstance(t, str):
                raise ValueError("tags must be strings")
            t = " ".join(t.split())[:100]
            if t and t not in tags:
                tags.append(t)
        notes = d.get("notes") or ""
        if not isinstance(notes, str):
            raise ValueError("notes must be a string")
        marks_in = d.get("marks") or []
        if not isinstance(marks_in, list) or limits and len(marks_in) > max_marks:
            raise ValueError(f"marks must be a list of at most {max_marks} items")
        marks = []
        for m in marks_in:
            if not isinstance(m, dict) or not isinstance(m.get("t"), (int, float)):
                raise ValueError("each mark needs a numeric 't'")
            label = m.get("label") or ""
            if not isinstance(label, str):
                raise ValueError("mark labels must be strings")
            marks.append(Mark(t=float(m["t"]), label=label[:200]))
        marks.sort(key=lambda m: m.t)
        index = d.get("index")
        return cls(
            index=int(index) if isinstance(index, int) else None,
            rating=rating,
            tags=tags,
            notes=notes[: max(MAX_TEXT, len(have.notes))] if limits else notes,
            marks=marks,
            updated=d.get("updated") if isinstance(d.get("updated"), str) else None,
        )


class Annotations:
    """All annotations of one packed dataset. Thread-safe; saves atomically."""

    def __init__(self, root: str | Path, name: str | None = None) -> None:
        self.root = Path(root)
        self.path = self.root / ANNOTATIONS_FILE
        self.name = name
        self.episodes: dict[int, EpisodeAnnotation] = {}
        self._lock = threading.Lock()
        self._mtime: float | None = None

    @classmethod
    def load(cls, root: str | Path) -> Annotations:
        ann = cls(root)
        ann.reload()
        return ann

    def reload(self) -> None:
        """Read the file again (no-op if missing)."""
        with self._lock:
            self._reload_locked()

    def _reload_locked(self) -> None:
        if not self.path.exists():
            self.episodes, self._mtime = {}, None
            return
        data = json.loads(self.path.read_text())
        if data.get("format") != "gsx-annotations":
            raise ValueError(f"{self.path}: not a gripstream annotations file")
        if int(data.get("version", 0)) > ANNOTATIONS_VERSION:
            raise ValueError(f"{self.path}: version {data['version']} is newer than this reader")
        self.name = data.get("dataset", self.name)
        self.episodes = {
            int(k): EpisodeAnnotation.from_json(v, limits=False)
            for k, v in data.get("episodes", {}).items()
        }
        self._mtime = self.path.stat().st_mtime

    def refresh_if_changed(self) -> None:
        """Pick up edits made by another process since the last read or write."""
        with self._lock:
            mtime = self.path.stat().st_mtime if self.path.exists() else None
            if mtime != self._mtime:
                self._reload_locked()

    def get(self, pos: int) -> EpisodeAnnotation:
        return self.episodes.get(pos) or EpisodeAnnotation()

    def set(self, pos: int, ann: EpisodeAnnotation, save: bool = True) -> EpisodeAnnotation:
        """Replace one episode's annotation (an empty one removes it) and save."""
        with self._lock:
            ann.updated = datetime.now(timezone.utc).isoformat(timespec="seconds")
            if ann.is_empty:
                self.episodes.pop(pos, None)
            else:
                self.episodes[pos] = ann
            if save:
                self._save_locked()
        return ann

    def save(self) -> None:
        with self._lock:
            self._save_locked()

    def _save_locked(self) -> None:
        data = {
            "format": "gsx-annotations",
            "version": ANNOTATIONS_VERSION,
            "dataset": self.name,
            "episodes": {str(k): self.episodes[k].to_json() for k in sorted(self.episodes)},
        }
        fd, tmp = tempfile.mkstemp(prefix=".annotations-", suffix=".json", dir=self.root)
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=1)
                f.write("\n")
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        self._mtime = self.path.stat().st_mtime

    def tags(self) -> list[str]:
        """Every tag in use, sorted."""
        return sorted({t for a in self.episodes.values() for t in a.tags})

    def select(
        self,
        rating: str | None = None,
        *,
        tags: list[str] | None = None,
        exclude_bad: bool = False,
        num_episodes: int | None = None,
    ) -> list[int]:
        """Episode positions matching all filters, sorted.

        rating="good" keeps episodes rated good; tags keeps episodes carrying any of them;
        exclude_bad=True with `num_episodes` returns every episode except those rated bad
        (unreviewed episodes included).
        """
        if exclude_bad:
            if num_episodes is None:
                raise ValueError("exclude_bad needs num_episodes")
            pool = [p for p in range(num_episodes) if self.get(p).rating != "bad"]
        else:
            pool = sorted(self.episodes)
        out = []
        for p in pool:
            a = self.get(p)
            if rating is not None and a.rating != rating:
                continue
            if tags and not set(tags) & set(a.tags):
                continue
            out.append(p)
        return out

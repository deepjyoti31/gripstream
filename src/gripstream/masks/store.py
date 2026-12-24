"""The `masks/` sidecar: object masks per frame, run-length encoded, one file per episode.

    masks/index.json     labels (the class list, in order), model of the last run, and per
                         episode which cameras and objects have masks
    masks/<position>.json  one episode: per camera, per object, per frame a COCO RLE

A per-episode file keeps a dashboard edit cheap (one small file is rewritten) and lets the
loader read only the episodes it samples. Files are written to a temp file and renamed.
Label images (what the loader returns) number objects by their label's place in `labels`
plus one, so a class keeps its number across episodes; 0 is background.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.masks import rle
from gripstream.sidecars import MASKS_DIR

__all__ = ["MASKS_DIR", "EpisodeMasks", "Masks", "MaskObject"]

MASKS_VERSION = 1


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, separators=(",", ":"))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@dataclass
class MaskObject:
    """One tracked object in one camera of one episode.

    frames: `{frame: {"counts": RLE string, "score": float | None, "edited": bool}}`;
            a frame without an entry has an empty mask
    source: "model", "human" (drawn in the dashboard) or "model+human" (edited)
    prompt: how the model found it: `{"text": str}`, `{"points": [[x, y]], "labels": [1]}`
            or `{"box": [x0, y0, x1, y1]}`, with the `"frame"` it was given on
    """

    label: str
    frames: dict[int, dict[str, Any]] = field(default_factory=dict)
    source: str = "model"
    prompt: dict[str, Any] | None = None
    updated: str | None = None
    by: str | None = None

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "label": self.label,
            "source": self.source,
            "frames": {str(k): v for k, v in sorted(self.frames.items())},
        }
        for k in ("prompt", "updated", "by"):
            if getattr(self, k) is not None:
                d[k] = getattr(self, k)
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> MaskObject:
        return cls(
            label=str(d["label"]),
            frames={int(k): dict(v) for k, v in (d.get("frames") or {}).items()},
            source=str(d.get("source", "model")),
            prompt=d.get("prompt"),
            updated=d.get("updated"),
            by=d.get("by"),
        )


@dataclass
class EpisodeMasks:
    """Masks of one episode: `cameras[camera] = (size (H, W), {object id: MaskObject})`."""

    pos: int
    index: int | None = None
    sizes: dict[str, tuple[int, int]] = field(default_factory=dict)
    objects: dict[str, dict[int, MaskObject]] = field(default_factory=dict)

    def mask(self, camera: str, obj: int, frame: int) -> npt.NDArray[np.bool_]:
        h, w = self.sizes[camera]
        f = self.objects[camera][obj].frames.get(int(frame))
        if f is None:
            return np.zeros((h, w), bool)
        return rle.decode({"size": [h, w], "counts": f["counts"]})

    def set_mask(
        self,
        camera: str,
        obj: int,
        frame: int,
        mask: npt.NDArray[Any],
        *,
        score: float | None = None,
        edited: bool = False,
    ) -> None:
        m = np.asarray(mask, dtype=bool)
        size = self.sizes.setdefault(camera, (int(m.shape[0]), int(m.shape[1])))
        if tuple(m.shape) != tuple(size):
            raise ValueError(f"{camera}: mask shape {m.shape}, expected {size}")
        o = self.objects[camera][obj]
        if not m.any():
            o.frames.pop(int(frame), None)
            return
        entry: dict[str, Any] = {"counts": rle.encode(m)["counts"]}
        if score is not None:
            entry["score"] = round(float(score), 4)
        if edited:
            entry["edited"] = True
        o.frames[int(frame)] = entry

    def label_image(self, camera: str, frame: int, labels: list[str]) -> npt.NDArray[np.uint8]:
        """uint8 `(H, W)`: each pixel the 1-based place of its object's label in `labels`
        (later objects on top), 0 for background."""
        h, w = self.sizes[camera]
        out = np.zeros((h, w), np.uint8)
        for oid in sorted(self.objects.get(camera, {})):
            o = self.objects[camera][oid]
            f = o.frames.get(int(frame))
            if f is None or o.label not in labels:
                continue
            out[rle.decode({"size": [h, w], "counts": f["counts"]})] = labels.index(o.label) + 1
        return out

    def to_json(self) -> dict[str, Any]:
        return {
            "format": "gsx-masks-episode",
            "version": MASKS_VERSION,
            "index": self.index,
            "cameras": {
                cam: {
                    "size": list(self.sizes[cam]),
                    "objects": {str(k): o.to_json() for k, o in sorted(objs.items())},
                }
                for cam, objs in self.objects.items()
            },
        }

    @classmethod
    def from_json(cls, pos: int, d: dict[str, Any]) -> EpisodeMasks:
        e = cls(pos, d.get("index"))
        for cam, c in (d.get("cameras") or {}).items():
            e.sizes[cam] = (int(c["size"][0]), int(c["size"][1]))
            e.objects[cam] = {int(k): MaskObject.from_json(v) for k, v in c["objects"].items()}
        return e

    def summary(self) -> dict[str, Any]:
        return {
            cam: {
                "objects": {str(k): o.label for k, o in sorted(objs.items())},
                "frames": len({f for o in objs.values() for f in o.frames}),
            }
            for cam, objs in self.objects.items()
        }


class Masks:
    """The masks of a dataset. `Masks.load(root)` reads the index; episodes load on demand."""

    def __init__(self, root: str | Path, dataset: str | None = None) -> None:
        self.root = Path(root)
        self.dataset = dataset or self.root.name
        self.labels: list[str] = []
        self.model: dict[str, Any] | None = None
        self.index: dict[int, dict[str, Any]] = {}
        self._cache: dict[int, EpisodeMasks] = {}
        self._lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_lock")
        state["_cache"] = {}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    @property
    def folder(self) -> Path:
        return self.root / MASKS_DIR

    @classmethod
    def load(cls, root: str | Path) -> Masks:
        m = cls(root)
        p = m.folder / "index.json"
        if p.exists():
            d = json.loads(p.read_text())
            if d.get("format") != "gsx-masks":
                raise ValueError(f"{p} is not a gripstream masks index")
            m.dataset = d.get("dataset") or m.dataset
            m.labels = [str(x) for x in d.get("labels") or []]
            m.model = d.get("model")
            m.index = {int(k): v for k, v in (d.get("episodes") or {}).items()}
        return m

    def __contains__(self, pos: object) -> bool:
        return isinstance(pos, int) and pos in self.index

    def episode(self, pos: int, *, create: bool = False) -> EpisodeMasks | None:
        pos = int(pos)
        with self._lock:
            hit = self._cache.get(pos)
            if hit is not None:
                return hit
            p = self.folder / f"{pos}.json"
            if p.exists():
                e = EpisodeMasks.from_json(pos, json.loads(p.read_text()))
            elif create:
                e = EpisodeMasks(pos)
            else:
                return None
            self._cache[pos] = e
            return e

    def add_object(
        self, ep: EpisodeMasks, camera: str, label: str, size: tuple[int, int], **kw: Any
    ) -> int:
        """A new object id in `camera` of episode `ep` (also adds `label` to the labels)."""
        ep.sizes.setdefault(camera, (int(size[0]), int(size[1])))
        objs = ep.objects.setdefault(camera, {})
        oid = max(objs, default=0) + 1
        objs[oid] = MaskObject(label=label, updated=_now(), **kw)
        if label not in self.labels:
            self.labels.append(label)
        return oid

    def save_episode(self, ep: EpisodeMasks) -> None:
        """Write one episode file and the index."""
        with self._lock:
            path = self.folder / f"{ep.pos}.json"
            if ep.objects:
                _write_json(path, ep.to_json())
                self.index[ep.pos] = {"index": ep.index, "cameras": ep.summary(), "updated": _now()}
            else:
                path.unlink(missing_ok=True)
                self.index.pop(ep.pos, None)
            self._cache[ep.pos] = ep
            self._save_index()

    def _save_index(self) -> None:
        used = {
            o.label
            for e in self._cache.values()
            for objs in e.objects.values()
            for o in objs.values()
        }
        for info in self.index.values():
            for c in info.get("cameras", {}).values():
                used.update(c.get("objects", {}).values())
        self.labels = [lab for lab in self.labels if lab in used] + sorted(used - set(self.labels))
        _write_json(
            self.folder / "index.json",
            {
                "format": "gsx-masks",
                "version": MASKS_VERSION,
                "dataset": self.dataset,
                "updated": _now(),
                "labels": self.labels,
                "model": self.model,
                "episodes": {str(k): v for k, v in sorted(self.index.items())},
            },
        )

    def cameras(self) -> list[str]:
        return sorted({c for info in self.index.values() for c in info.get("cameras", {})})

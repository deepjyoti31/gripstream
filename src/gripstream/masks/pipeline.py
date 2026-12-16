"""`track_dataset`: run the tracker over episodes of a packed dataset into `masks/`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from gripstream.masks.store import Masks, _now
from gripstream.masks.track import Prompt, Tracker

__all__ = ["track_dataset"]


def track_dataset(
    root: str | Path,
    camera: str,
    prompts: Sequence[Prompt],
    *,
    episodes: Sequence[int] | None = None,
    tracker: Tracker | None = None,
    replace: bool = True,
    progress: Callable[[int], None] | None = None,
) -> Masks:
    """Track `prompts` through `camera` in every episode (or `episodes`) and save the masks.

    replace: drop this camera's earlier model objects with the same labels first (objects a
             person drew or edited are kept). Returns the updated `Masks`.
    """
    from gripstream.format.reader import GsxDataset
    from gripstream.schema import StreamKind

    root = Path(root)
    ds = GsxDataset(root, cache_bytes=0)
    meta = ds.manifest["streams"].get(camera)
    if meta is None or meta["kind"] != StreamKind.CAMERA.value:
        cams = [n for n, s in ds.manifest["streams"].items() if s["kind"] == "camera"]
        raise ValueError(f"{camera!r} is not a camera stream (cameras: {cams})")
    tracker = tracker or Tracker()
    masks = Masks.load(root)
    masks.dataset = str(ds.manifest.get("name", root.name))
    masks.model = {**tracker.describe(), "time": _now()}
    labels = {p.label for p in prompts}
    for pos in episodes if episodes is not None else range(ds.num_episodes):
        frames = ds.read(pos, camera)
        tracks = tracker.track(frames, prompts, progress)
        ep = masks.episode(pos, create=True)
        assert ep is not None
        ep.index = int(ds.manifest["episodes"][pos]["index"])
        if replace:
            objs = ep.objects.get(camera, {})
            for oid in [o for o, v in objs.items() if v.source == "model" and v.label in labels]:
                del objs[oid]
        size = (int(frames.shape[1]), int(frames.shape[2]))
        for t in tracks:
            if not t.masks:
                continue  # nothing found in this episode
            prompt = t.prompt.to_json() | {"frame": t.frame}
            if t.box is not None:
                prompt["box"], prompt["det_score"] = t.box, round(float(t.det_score or 0), 4)
            oid = masks.add_object(ep, camera, t.prompt.label, size, prompt=prompt)
            for f, m in t.masks.items():
                ep.set_mask(camera, oid, f, m, score=t.scores.get(f))
        masks.save_episode(ep)
    ds.close()
    return masks

"""The files next to `manifest.json` that are about the episodes of the dataset there.

Reviews, edits, labels and the like name episodes by their position, so they fit no other
dataset. A pack that replaces the dataset in a folder moves them out of the way (`set_aside`).
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

MASKS_DIR = "masks"  # the one sidecar that is a folder

# What the commands write next to the manifest; `docs/FORMAT.md` describes them.
SIDECARS = (
    "annotations.json",
    "reviews.json",
    "queues.json",
    "labels.json",
    "edits.json",
    MASKS_DIR,
    "quality.json",
    "embeddings.npz",
    "duplicates.json",
    "scores.json",
    "influence.json",
    "evals.json",
    "operators.json",
    "blur.json",
    "action_tokenizers.json",
)


def set_aside(root: str | Path) -> Path | None:
    """Move the sidecars in `root` to a new folder `replaced-<UTC time>` in it, and return that
    folder, or None if there are none. Nothing is deleted: ratings, edits and masks are work
    that people did by hand."""
    root = Path(root)
    found = [root / name for name in SIDECARS if (root / name).exists()]
    if not found:
        return None
    stamp = datetime.now(timezone.utc).strftime("replaced-%Y%m%dT%H%M%SZ")
    folder, k = root / stamp, 1
    while folder.exists():
        k += 1
        folder = root / f"{stamp}-{k}"
    folder.mkdir()
    for path in found:
        os.replace(path, folder / path.name)
    return folder


def moved_note(folder: Path) -> str:
    """What to tell the user about a folder `set_aside` returned."""
    names = ", ".join(sorted(p.name for p in folder.iterdir()))
    return f"{folder.parent} held another dataset; its {names} moved to {folder}"

"""Object boxes and masks per frame (`gripstream masks`): OWLv2 + SAM 2 tracking, stored as
COCO RLE in the `masks/` sidecar, edited in the review dashboard, returned by the loaders."""

from gripstream.masks import rle
from gripstream.masks.pipeline import track_dataset
from gripstream.masks.store import MASKS_DIR, EpisodeMasks, MaskObject, Masks
from gripstream.masks.track import Prompt, Track, Tracker

__all__ = [
    "MASKS_DIR",
    "EpisodeMasks",
    "MaskObject",
    "Masks",
    "Prompt",
    "Track",
    "Tracker",
    "rle",
    "track_dataset",
]

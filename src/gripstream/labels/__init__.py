"""Automatic episode labels from a vision-language model (`gripstream label`).

Captions, step segments with times and a success guess, written to the `labels.json`
sidecar that the review dashboard shows. See `pipeline.py` for how episodes are labelled
and `backends.py` for the model backends.
"""

from gripstream.labels.backends import (
    DEFAULT_MODEL,
    OpenAIBackend,
    TransformersBackend,
    VLMBackend,
)
from gripstream.labels.pipeline import LabelConfig, label_dataset, label_episode
from gripstream.labels.sidecar import LABELS_FILE, EpisodeLabels, Labels, Segment

__all__ = [
    "DEFAULT_MODEL",
    "LABELS_FILE",
    "EpisodeLabels",
    "LabelConfig",
    "Labels",
    "OpenAIBackend",
    "Segment",
    "TransformersBackend",
    "VLMBackend",
    "label_dataset",
    "label_episode",
]

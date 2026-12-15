"""Hugging Face Hub: `gripstream push` and `pull`, `gripstream info hf://...`, `hf://` streaming.

See `gripstream.hub.core` for how datasets are laid out in a repo and how streaming reads them.
Needs `pip install 'gripstream[hub]'`; nothing here imports `huggingface_hub` until it is used.
"""

from gripstream.hub.core import (
    CARD_MARKER,
    HubFileSystem,
    HubPath,
    PushResult,
    dataset_card,
    dataset_files,
    pin_url,
    pull,
    push,
    remote_manifest,
)

__all__ = [
    "CARD_MARKER",
    "HubFileSystem",
    "HubPath",
    "PushResult",
    "dataset_card",
    "dataset_files",
    "pin_url",
    "pull",
    "push",
    "remote_manifest",
]

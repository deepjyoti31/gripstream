"""Training inputs for vision-language-action models (M41).

- Action tokenizers (`gripstream.vla.action_tokens`): `BinTokenizer` (OpenVLA-style uniform
  bins) and `FastTokenizer` (DCT plus byte-pair encoding, as in pi0-FAST), fitted per dataset or
  per shared action layout and saved with the dataset (`action_tokenizers.json`).
- `ActionTokenDataset` and `VLAInputs` (`gripstream.vla.dataset`): add action tokens, or whole
  prompt-plus-action token sequences in the pi0-FAST or OpenVLA format, to every sample.
- Mixture recipes (`gripstream.vla.recipes`): Open X-Embodiment mixes (OpenVLA's "magic soup")
  as `MixtureDataset`s of packed datasets.
"""

from __future__ import annotations

from gripstream.vla.action_tokens import (
    ActionTokenizer,
    BinTokenizer,
    Bounds,
    FastTokenizer,
    action_chunks,
    chunks_from_dataset,
    evaluate,
    list_tokenizers,
    load_tokenizer,
    save_tokenizer,
)
from gripstream.vla.dataset import ActionTokenDataset, ByteTokenizer, VLAInputs
from gripstream.vla.recipes import RECIPES, recipe_mixture, recipe_weights

__all__ = [
    "RECIPES",
    "ActionTokenDataset",
    "ActionTokenizer",
    "BinTokenizer",
    "Bounds",
    "ByteTokenizer",
    "FastTokenizer",
    "VLAInputs",
    "action_chunks",
    "chunks_from_dataset",
    "evaluate",
    "list_tokenizers",
    "load_tokenizer",
    "recipe_mixture",
    "recipe_weights",
    "save_tokenizer",
]

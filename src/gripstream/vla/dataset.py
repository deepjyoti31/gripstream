"""Loader wrappers that add action tokens and whole VLA token sequences to every sample.

`ActionTokenDataset` adds `<key>_tokens` (int64, padded to a fixed length), `<key>_tokens_mask`
and `<key>_token_count` for policies that predict action tokens with their own text model.

`VLAInputs` builds the full sequence a vision-language-action model trains on, in one of two
published formats, with the action tokens mapped onto the end of the text vocabulary:

- "pi0fast" (pi0-FAST, as openpi builds it): `bos` + "Task: <instruction>, State: <state as
  256 bins>;\\n" (prefix, bidirectional attention) then "Action: " + FAST tokens + "|" + `eos`
  (suffix, causal, trained). FAST token t becomes text id `vocab - 1 - skip_tokens - t`.
- "openvla" (OpenVLA): `bos` + "In: What action should the robot take to <instruction>?\\nOut:"
  then the action bins + `eos` (trained). Bin b becomes text id `vocab - 1 - b`.

Samples gain `input_ids`, `attention_mask` (real tokens), `ar_mask` (True from the first
causal token on: the suffix for pi0fast, everything for openvla), `loss_mask` (tokens to
predict), `labels` (the id to predict at each position, -100 elsewhere; shift by one for
next-token loss) and `truncated`. Instructions come from the sample's `language` key (M21
`LanguageConfig`) or its `task`; every instruction the source can produce is tokenized once
up front, so workers only look them up.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from gripstream.vla.action_tokens import ActionTokenizer, Bounds

STYLES = ("pi0fast", "openvla")
IGNORE = -100


class _Wrapper:
    """Passes loader attributes (image keys, lengths, index, ...) through to the source."""

    source: Any

    def __len__(self) -> int:
        return len(self.source)

    def __getattr__(self, name: str) -> Any:
        if name == "source":  # not set yet (during unpickling)
            raise AttributeError(name)
        return getattr(self.source, name)


class ActionTokenDataset(_Wrapper):
    """Adds the tokens of each sample's action chunk.

    source: a dataset whose samples hold `key` as (T, D) (for example a `GsxFrameDataset`
        with `chunk_len=T`, or a `SharedSpaceDataset`), in the units the tokenizer was fitted
        on.
    max_tokens: padded length (default: the longest possible, T x D, which byte-pair
        encoding never exceeds).
    pad_id: id used for padding (masked out by `<key>_tokens_mask`).
    """

    def __init__(
        self,
        source: Any,
        tokenizer: ActionTokenizer,
        key: str = "action",
        max_tokens: int | None = None,
        pad_id: int = 0,
    ) -> None:
        self.source = source
        self.tokenizer = tokenizer
        self.key = key
        self.max_tokens = max_tokens
        self.pad_id = int(pad_id)

    def __getitem__(self, i: int) -> dict[str, Any]:
        item = dict(self.source[i])
        a = np.asarray(item[self.key], dtype=np.float64)
        if a.ndim == 1:
            a = a[None]
        ids = self.tokenizer.encode(a)[0]
        n = self.max_tokens or a.shape[0] * a.shape[1]
        out = np.full(n, self.pad_id, dtype=np.int64)
        mask = np.zeros(n, dtype=np.bool_)
        k = min(n, len(ids))
        out[:k], mask[:k] = ids[:k], True
        item[f"{self.key}_tokens"] = out
        item[f"{self.key}_tokens_mask"] = mask
        item[f"{self.key}_token_count"] = np.int64(len(ids))
        return item


class ByteTokenizer:
    """A byte-level text tokenizer with room for action tokens, for small models trained from
    scratch and for tests: 0 is padding, 1 `bos`, 2 `eos`, 3 to 258 the UTF-8 bytes, and the
    last `extra` ids are free for `VLAInputs` to put action tokens in."""

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2

    def __init__(self, extra: int = 1024 + 128) -> None:
        self.extra = int(extra)

    def __len__(self) -> int:
        return 259 + self.extra

    def __call__(self, text: str) -> list[int]:
        return [3 + b for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        return bytes(i - 3 for i in ids if 3 <= i < 259).decode("utf-8", "replace")


class _Text:
    """A Hugging Face tokenizer or a callable from text to ids, with bos, eos and vocab size."""

    def __init__(
        self,
        tok: Any,
        vocab_size: int | None,
        bos_id: int | None,
        eos_id: int | None,
        pad_id: int | None,
    ) -> None:
        self.tok = tok
        hf = hasattr(tok, "convert_tokens_to_ids")
        self.hf = hf
        self.vocab_size = int(vocab_size if vocab_size is not None else len(tok))
        self.bos_id = bos_id if bos_id is not None else getattr(tok, "bos_token_id", None)
        self.eos_id = eos_id if eos_id is not None else getattr(tok, "eos_token_id", None)
        pad = pad_id if pad_id is not None else getattr(tok, "pad_token_id", None)
        self.pad_id = int(pad if pad is not None else 0)
        self.cache: dict[str, list[int]] = {}

    def __call__(self, text: str) -> list[int]:
        got = self.cache.get(text)
        if got is None:
            if self.hf:
                got = list(self.tok.encode(text, add_special_tokens=False))
            else:
                got = [int(x) for x in self.tok(text)]
            if len(self.cache) < 100_000:
                self.cache[text] = got
        return got


class VLAInputs(_Wrapper):
    """Adds the token sequence a pi0-FAST- or OpenVLA-style model trains on to every sample.

    source: samples with the action chunk under `action_key` ((T, D) in the units the action
        tokenizer was fitted on), the instruction under `language_key` (or `task`), and for
        "pi0fast" the state under `state_key`.
    action_tokenizer: a `FastTokenizer` for "pi0fast", usually a `BinTokenizer` for "openvla"
        (any `ActionTokenizer` works with either).
    text_tokenizer: the language model's Hugging Face tokenizer, or a callable from text to a
        list of ids (then give `vocab_size`, `bos_id` and `eos_id`).
    max_length: sequence length; longer sequences are cut at the end (`truncated` is True).
    state_bounds: maps the state to [-1, 1] before it is written as 256 bins ("pi0fast");
        None means the state already is in [-1, 1] (for example a `SharedSpaceDataset` with
        `normalize="min_max"`). `Bounds.from_stats(norm_stats["observation.state"])` uses the
        1st and 99th percentiles, as openpi's quantile normalisation.
    skip_tokens: the last ids of the text vocabulary kept free ("pi0fast", openpi uses 128).
    """

    def __init__(
        self,
        source: Any,
        action_tokenizer: ActionTokenizer,
        text_tokenizer: Any,
        style: str = "pi0fast",
        max_length: int = 256,
        action_key: str = "action",
        state_key: str = "observation.state",
        language_key: str = "language",
        state_bounds: Bounds | None = None,
        state_bins: int = 256,
        skip_tokens: int = 128,
        vocab_size: int | None = None,
        bos_id: int | None = None,
        eos_id: int | None = None,
        pad_id: int | None = None,
    ) -> None:
        if style not in STYLES:
            raise ValueError(f"style must be one of {STYLES}")
        self.source = source
        self.tokenizer = action_tokenizer
        self.text = _Text(text_tokenizer, vocab_size, bos_id, eos_id, pad_id)
        self.style = style
        self.max_length = int(max_length)
        self.action_key = action_key
        self.state_key = state_key
        self.language_key = language_key
        self.state_bounds = state_bounds
        self.state_bins = int(state_bins)
        self.skip = int(skip_tokens) if style == "pi0fast" else 0
        top = self.text.vocab_size - 1 - self.skip
        need = action_tokenizer.vocab_size + self.skip
        free = getattr(text_tokenizer, "extra", None)  # ByteTokenizer says how many ids are free
        if top - (action_tokenizer.vocab_size - 1) < 0 or (free is not None and free < need):
            raise ValueError(
                f"the text vocabulary has no room for {action_tokenizer.vocab_size} action "
                f"tokens after {self.skip} skipped ids"
            )
        self._top = top
        self._pretokenize()

    # -- text ----------------------------------------------------------------------------------

    def _pretokenize(self) -> None:
        """Tokenize every instruction the source can produce (M21 language), once."""
        table = getattr(self.source, "language", None)
        texts: set[str] = set()
        if table is not None and hasattr(table, "all_instructions"):
            texts = set(table.all_instructions())
        else:
            ds = getattr(self.source, "ds", None)
            if ds is not None:
                texts = {str(e.get("task") or "") for e in ds.manifest["episodes"]}
        for t in sorted(texts):
            self._prompt_ids(t) if self.style == "openvla" else self.text(self._clean(t))
        self.text("Action: ")
        self.text("|")

    @staticmethod
    def _clean(text: str) -> str:
        return text.lower().strip().replace("_", " ").replace("\n", " ")

    def _instruction(self, item: Mapping[str, Any]) -> str:
        v = item.get(self.language_key)
        if v is None or v == "":
            v = item.get("task", "")
        return str(v)

    def _prompt_ids(self, instruction: str) -> list[int]:
        text = instruction.lower().strip().rstrip(".")
        return self.text(f"In: What action should the robot take to {text}?\nOut:")

    def _state_bins(self, state: Any) -> list[int]:
        s = np.asarray(state, dtype=np.float64)
        s = s.reshape(-1, s.shape[-1])[-1] if s.ndim > 1 else s.reshape(-1)
        if self.state_bounds is not None:
            s = self.state_bounds.normalize(s)
        edges = np.linspace(-1.0, 1.0, self.state_bins + 1)[:-1]
        bins = np.clip(np.digitize(s, edges) - 1, 0, self.state_bins - 1)
        return [int(b) for b in bins]

    # -- action ids in the text vocabulary -----------------------------------------------------

    def to_text_ids(self, action_tokens: list[int]) -> list[int]:
        return [self._top - int(t) for t in action_tokens]

    def from_text_ids(self, ids: list[int]) -> list[int]:
        lo = self._top - (self.tokenizer.vocab_size - 1)
        return [self._top - int(i) for i in ids if lo <= int(i) <= self._top]

    def decode_actions(self, generated: list[list[int]], horizon: int | None = None) -> Any:
        """Action chunks from generated text ids (prompt tokens and others are ignored)."""
        return self.tokenizer.decode([self.from_text_ids(g) for g in generated], horizon)

    # -- samples -------------------------------------------------------------------------------

    def sequence(self, item: Mapping[str, Any]) -> tuple[list[int], int, list[int]]:
        """(ids, prefix length, action token ids) of one sample, before padding."""
        a = np.asarray(item[self.action_key], dtype=np.float64)
        acts = self.tokenizer.encode(a if a.ndim > 1 else a[None])[0]
        bos = [self.text.bos_id] if self.text.bos_id is not None else []
        eos = [self.text.eos_id] if self.text.eos_id is not None else []
        instr = self._instruction(item)
        if self.style == "pi0fast":
            state = " ".join(str(b) for b in self._state_bins(item[self.state_key]))
            prefix = bos + self.text(f"Task: {self._clean(instr)}, State: {state};\n")
            suffix = self.text("Action: ") + self.to_text_ids(acts) + self.text("|") + eos
        else:
            prefix = bos + self._prompt_ids(instr)
            suffix = self.to_text_ids(acts) + eos
        return prefix + suffix, len(prefix), acts

    def __getitem__(self, i: int) -> dict[str, Any]:
        item = dict(self.source[i])
        ids, n_prefix, acts = self.sequence(item)
        n = self.max_length
        truncated = len(ids) > n
        ids = ids[:n]
        k = len(ids)
        input_ids = np.full(n, self.text.pad_id, dtype=np.int64)
        input_ids[:k] = ids
        attn = np.zeros(n, dtype=np.bool_)
        attn[:k] = True
        ar = np.zeros(n, dtype=np.bool_)
        ar[n_prefix if self.style == "pi0fast" else 0 : k] = True
        loss = np.zeros(n, dtype=np.bool_)
        loss[min(n_prefix, k) : k] = True
        if self.style == "pi0fast":  # openpi trains on "Action: " too; we train on what follows
            loss[min(n_prefix, k) : min(n_prefix + len(self.text("Action: ")), k)] = False
        labels = np.where(loss, input_ids, IGNORE).astype(np.int64)
        item.update(
            input_ids=input_ids,
            attention_mask=attn,
            ar_mask=ar,
            loss_mask=loss,
            labels=labels,
            truncated=np.bool_(truncated),
            action_token_count=np.int64(len(acts)),
        )
        return item

    def length_stats(self, samples: int = 256, seed: int = 0) -> dict[str, float]:
        """Sequence lengths over a random subset of samples, to choose `max_length`."""
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self), min(samples, len(self)), replace=False)
        lens = np.array([len(self.sequence(self.source[int(i)])[0]) for i in idx], np.float64)
        return {
            "mean": float(lens.mean()),
            "max": float(np.max(lens)),
            "p99": float(np.percentile(lens, 99)),
        }


__all__ = ["IGNORE", "STYLES", "ActionTokenDataset", "ByteTokenizer", "VLAInputs"]

"""Language instructions for every training sample, from task strings and `labels.json`.

Vision-language-action policies (SmolVLA, pi0, OpenVLA, Octo) condition each sample on a text
instruction. A packed dataset has up to three sources of text: the episode's task (from the
source dataset), and the caption and timed steps that `gripstream label` writes to
`labels.json`. `LanguageConfig` says how to turn them into one instruction per sample:

    from gripstream.loader import GsxTorchDataset
    from gripstream.loader.language import LanguageConfig

    ds = GsxTorchDataset(
        "data/so101_gsx",
        chunk_len=50,
        language=LanguageConfig(instruction=["{task}", "{step}"], weights=[0.7, 0.3]),
    )
    ds[0]["language"]   # "Pick up the cube and place it in the box", or the current step

Templates name fields in braces; a bare field name such as `"task"` means `"{task}"`:

| Field | Value |
| --- | --- |
| `task` | the episode's task text from the manifest |
| `caption` | the episode's caption from `labels.json` |
| `step` | the label of the `labels.json` step that holds the sample's time |
| `prev_step`, `next_step` | the labels of the steps before and after it |
| `steps` | every step label of the episode, joined with ", " |

A template applies to a sample only when all of its fields are non-empty there. Without
`weights` the first template that applies is used, so `("task", "caption", "step")` falls back
from the task to the caption to the step. With `weights`, each sample draws one of the
templates that apply, with those weights. `paraphrases` maps an instruction to alternative
wordings, drawn per sample along with the original. Draws are a hash of `seed`, the episode
and the frame, so a sample's instruction is the same in every epoch and worker, and
neighbouring frames of an episode draw independently.

Every sample gains `language` (the instruction), and with `subtask=True` (the default)
`subtask` (the current step label or ""), `subtask_index` (-1 outside any step) and
`subtask_progress` (0 to 1 through the step). With a `tokenizer`, `language_tokens` (int64,
`max_length`) and `language_mask` (bool, True on real tokens); with `embed`,
`language_embedding` (float32). Tokens and embeddings are computed once, when the dataset is
built, for every instruction the dataset can produce, so workers only look them up.
"""

from __future__ import annotations

import re
import string
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

FIELDS = ("task", "caption", "step", "prev_step", "next_step", "steps")
_MASK64 = (1 << 64) - 1
_WS = re.compile(r"\s+")


@dataclass
class LanguageConfig:
    """How each sample's instruction is built. See the module docstring for the fields.

    instruction: one template or several, in fallback order (without `weights`).
    weights: one weight per template: draw among the templates that apply instead of taking
        the first.
    paraphrases: `{instruction: [alternative wordings]}`; a sample whose instruction is a key
        draws uniformly from the instruction and its alternatives.
    default: the instruction when no template applies (for example an episode with no task
        and no labels).
    labels: where step and caption labels come from: None reads `labels.json` next to the
        dataset (when present), a path names a `labels.json` file or its folder, a `Labels`
        object is used as is, and False uses no labels.
    subtask: add `subtask`, `subtask_index` and `subtask_progress` to every sample.
    tokenizer: a Hugging Face tokenizer, or any callable from a string to a list of token ids.
    max_length: token sequence length; longer instructions are cut, shorter ones padded.
    padding_side: "right" (default) or "left".
    embed: a callable from a list of strings to an (N, D) array, or a mapping from string to
        vector, for policies with a frozen text encoder.
    seed: seed of the per-sample draws.
    key: name of the instruction key (`<key>_tokens`, `<key>_mask` and `<key>_embedding`
        follow it).
    imperative: rewrite step labels and captions as commands ("The robot picks up the cup"
        and "picks up the cup" become "pick up the cup"), since `gripstream label` describes
        what the robot does. A small rule set: it drops a leading "the robot" and turns
        third-person verbs at the start of the text and after "and" or "then" into their
        base form. Tasks are left as they are.
    """

    instruction: str | Sequence[str] = ("task", "caption", "step")
    weights: Sequence[float] | None = None
    paraphrases: Mapping[str, Sequence[str]] | None = None
    default: str = ""
    labels: Any = None
    subtask: bool = True
    tokenizer: Any = None
    max_length: int = 48
    padding_side: str = "right"
    embed: Callable[[list[str]], Any] | Mapping[str, Any] | None = None
    seed: int = 0
    key: str = "language"
    imperative: bool = False

    @classmethod
    def coerce(cls, value: LanguageConfig | str | Sequence[str] | bool) -> LanguageConfig:
        """A config from a config, one template, a list of templates or True (the default)."""
        if isinstance(value, LanguageConfig):
            return value
        if value is True:
            return cls()
        if isinstance(value, str):
            return cls(instruction=value)
        if isinstance(value, Sequence):
            return cls(instruction=tuple(value))
        raise TypeError(f"language must be a LanguageConfig, template or templates, not {value!r}")


@dataclass
class _Template:
    text: str
    fields: tuple[str, ...]

    @classmethod
    def parse(cls, text: str) -> _Template:
        if text in FIELDS:
            text = "{" + text + "}"
        names = []
        for _, name, spec, conv in string.Formatter().parse(text):
            if name is None:
                continue
            if name not in FIELDS or spec or conv:
                raise ValueError(
                    f"template {text!r}: unknown field {{{name}}}; use {', '.join(FIELDS)}"
                )
            names.append(name)
        if not names:
            raise ValueError(f"template {text!r} names no field; use {', '.join(FIELDS)}")
        return cls(text, tuple(dict.fromkeys(names)))

    def applies(self, values: Mapping[str, str]) -> bool:
        return all(values.get(f) for f in self.fields)

    def format(self, values: Mapping[str, str]) -> str:
        return clean(self.text.format(**{f: values.get(f, "") for f in FIELDS}))


def clean(text: str) -> str:
    """Collapse whitespace and trim."""
    return _WS.sub(" ", text).strip()


_SUBJECT = re.compile(
    r"^(?:the|a|an)\s+(?:robot(?:ic)?\s+)?(?:arm|robot|gripper|manipulator|hand)\s+", re.I
)
_NOT_VERBS = {"is", "was", "has", "its", "this", "his", "as", "us", "yes", "plus", "always"}
# words that follow a verb but rarely a plural noun ("places it", not "cups on")
_AFTER_VERB = {
    "it", "them", "the", "a", "an", "its", "up", "down", "back", "away", "each", "both",
    "another", "this", "that", "these", "those",
}  # fmt: skip


def _base_form(word: str) -> str:
    core = word.rstrip(".,;:!")
    if core != word:
        return _base_form(core) + word[len(core) :]
    low = word.lower()
    if len(low) < 4 or low in _NOT_VERBS or not low.endswith("s") or low.endswith("ss"):
        return word
    if low.endswith("ies"):
        return word[:-3] + "y"
    if low.endswith(("sses", "shes", "ches", "xes", "zes", "oes")):
        return word[:-2]
    return word[:-1]


def to_imperative(text: str) -> str:
    """ "The robot picks up the cup and places it in the bin" -> "pick up the cup and place it
    in the bin". Third-person verbs become base forms at the start, after "then", and after
    "and" or a comma when an object or particle follows (so "cups and plates" stays)."""
    text = clean(text)
    stripped = _SUBJECT.sub("", text)
    subject = stripped != text
    words = stripped.split(" ")
    if not words or not words[0]:
        return stripped
    out = list(words)
    out[0] = _base_form(words[0])
    for i in range(1, len(words)):
        prev = words[i - 1].lower()
        nxt = words[i + 1].lower().strip(",.;") if i + 1 < len(words) else None
        if prev == "then" or (
            (prev == "and" or prev.endswith(",")) and nxt is not None and nxt in _AFTER_VERB
        ):
            out[i] = _base_form(words[i])
    text = " ".join(out)
    return text[:1].lower() + text[1:] if subject else text


@dataclass
class EpisodeText:
    """The text sources of one episode: task, caption and the timed steps."""

    task: str = ""
    caption: str = ""
    starts: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    ends: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    steps: list[str] = field(default_factory=list)

    def step_at(self, t: float) -> int:
        """The step holding time `t`: the last one that starts at or before it (-1: none).

        A time before the first step belongs to the first step.
        """
        if not self.steps:
            return -1
        i = int(np.searchsorted(self.starts, t + 1e-9, side="right")) - 1
        return max(0, i)

    def values(self, si: int) -> dict[str, str]:
        n = len(self.steps)
        return {
            "task": self.task,
            "caption": self.caption,
            "step": self.steps[si] if 0 <= si < n else "",
            "prev_step": self.steps[si - 1] if 1 <= si < n else "",
            "next_step": self.steps[si + 1] if 0 <= si < n - 1 else "",
            "steps": ", ".join(self.steps),
        }

    def progress(self, si: int, t: float) -> float:
        if si < 0:
            return 0.0
        a, b = float(self.starts[si]), float(self.ends[si])
        return float(np.clip((t - a) / (b - a), 0.0, 1.0)) if b > a else 1.0


def _u01(seed: int, ep: int, frame: int, salt: int) -> float:
    """A uniform number in [0, 1) from integers (splitmix64), the same in every process."""
    x = (
        (seed & _MASK64) * 0x9E3779B97F4A7C15
        + (ep + 1) * 0xBF58476D1CE4E5B9
        + (frame + 1) * 0x94D049BB133111EB
        + salt * 0xD6E8FEB86659FD93
    ) & _MASK64
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & _MASK64
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & _MASK64
    x ^= x >> 31
    return x / 2.0**64


def _pick(u: float, weights: Sequence[float]) -> int:
    total = float(sum(weights))
    acc = 0.0
    for k, w in enumerate(weights):
        acc += w / total
        if u < acc:
            return k
    return len(weights) - 1


def load_labels(source: Any, ds: Any = None) -> Any:
    """The `Labels` a `LanguageConfig.labels` value points to (None when there are none)."""
    import json

    from gripstream.labels.sidecar import LABELS_FILE, Labels

    if source is False:
        return None
    if isinstance(source, Labels):
        return source
    if source is None:
        if ds is None:
            return None
        store = ds.store
        if not store.exists(LABELS_FILE):
            return None
        return Labels.from_json(json.loads(store.read_bytes(LABELS_FILE)), ds.root)
    path = Path(source)
    if path.is_dir():
        path = path / LABELS_FILE
    return Labels.from_json(json.loads(path.read_text()), path.parent)


def episode_texts(
    manifest: Mapping[str, Any], labels: Any = None, imperative: bool = False
) -> list[EpisodeText]:
    """One `EpisodeText` per manifest episode, from its task and its labels (if any)."""
    fix = to_imperative if imperative else clean
    out = []
    for pos, info in enumerate(manifest["episodes"]):
        e = EpisodeText(task=clean(str(info.get("task") or "")))
        lab = labels.get(pos) if labels is not None else None
        if lab is not None:
            e.caption = fix(lab.caption)
            segs = sorted(
                (s for s in lab.segments if clean(s.label)), key=lambda s: (s.t_start, s.t_end)
            )
            e.starts = np.array([s.t_start for s in segs], dtype=np.float64)
            e.ends = np.array([s.t_end for s in segs], dtype=np.float64)
            e.steps = [fix(s.label) for s in segs]
        out.append(e)
    return out


def tokenize_texts(
    tok: Any, texts: list[str], max_length: int, padding_side: str = "right"
) -> dict[str, tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]]:
    """{text: (token ids, mask)} padded or cut to `max_length`: a Hugging Face tokenizer, or
    any callable from a string to a list of token ids (padded with 0)."""
    n = int(max_length)
    if n <= 0:
        raise ValueError("max_length must be positive")
    if hasattr(tok, "pad_token_id"):  # a Hugging Face tokenizer
        ids_list = [list(x) for x in tok(texts)["input_ids"]]
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    else:
        ids_list = [list(tok(t)) for t in texts]
        pad = 0
    out: dict[str, tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]] = {}
    for text, ids in zip(texts, ids_list, strict=True):
        ids = ids[:n]
        arr = np.full(n, pad, dtype=np.int64)
        mask = np.zeros(n, dtype=np.bool_)
        if padding_side == "right":
            arr[: len(ids)], mask[: len(ids)] = ids, True
        elif ids:
            arr[-len(ids) :], mask[-len(ids) :] = ids, True
        arr.flags.writeable = mask.flags.writeable = False
        out[text] = (arr, mask)
    return out


class LanguageTable:
    """Instructions, subtasks, tokens and embeddings of every sample of one dataset.

    Built once from the manifest and labels; picklable, so loader workers get a copy.
    """

    def __init__(self, texts: Sequence[EpisodeText], config: LanguageConfig) -> None:
        self.config = config
        self.texts = list(texts)
        templates = (
            [config.instruction] if isinstance(config.instruction, str) else config.instruction
        )
        self.templates = [_Template.parse(t) for t in templates]
        if not self.templates:
            raise ValueError("language needs at least one instruction template")
        if config.weights is not None:
            if len(config.weights) != len(self.templates) or any(w < 0 for w in config.weights):
                raise ValueError("weights must be one non-negative number per template")
            if sum(config.weights) <= 0:
                raise ValueError("weights must not all be 0")
        if config.padding_side not in ("right", "left"):
            raise ValueError("padding_side must be 'right' or 'left'")
        self.paraphrases = {
            clean(k): [clean(v) for v in vs if clean(v)]
            for k, vs in (config.paraphrases or {}).items()
        }
        self.key = config.key
        self.tokens: dict[str, tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]] = {}
        self.embeddings: dict[str, npt.NDArray[np.float32]] = {}
        if config.tokenizer is not None or config.embed is not None:
            vocab = sorted(self.all_instructions())
            if config.tokenizer is not None:
                self.tokens = self._tokenize(vocab)
            if config.embed is not None:
                self.embeddings = self._embed(vocab)
        # keep no tokenizer, model or labels object: the table is pickled into every worker
        self.config = replace(config, tokenizer=None, embed=None, labels=None)

    @classmethod
    def for_dataset(cls, ds: Any, config: LanguageConfig) -> LanguageTable:
        """The table of a `GsxDataset` (local or remote): its manifest and `labels.json`."""
        labels = load_labels(config.labels, ds)
        return cls(episode_texts(ds.manifest, labels, config.imperative), config)

    # -- instructions --------------------------------------------------------------------------

    def _candidates(self, values: Mapping[str, str]) -> list[int]:
        return [k for k, t in enumerate(self.templates) if t.applies(values)]

    def instruction(self, ep: int, frame: int, t: float) -> tuple[str, int]:
        """(instruction, step index) of frame `frame` at time `t` of episode position `ep`."""
        e = self.texts[ep]
        si = e.step_at(t)
        values = e.values(si)
        cands = self._candidates(values)
        cfg = self.config
        if not cands:
            text = clean(cfg.default)
        elif cfg.weights is None:
            text = self.templates[cands[0]].format(values)
        else:
            w = [float(cfg.weights[k]) for k in cands]
            if sum(w) <= 0:
                text = self.templates[cands[0]].format(values)
            else:
                text = self.templates[cands[_pick(_u01(cfg.seed, ep, frame, 1), w)]].format(values)
        alts = self.paraphrases.get(text)
        if alts:
            options = [text, *alts]
            text = options[int(_u01(cfg.seed, ep, frame, 2) * len(options))]
        return text, si

    def all_instructions(self) -> set[str]:
        """Every instruction any sample can get (paraphrases and the default included)."""
        out: set[str] = set()
        for e in self.texts:
            for si in range(len(e.steps)) if e.steps else [-1]:
                values = e.values(si)
                cands = self._candidates(values)
                if not cands:
                    out.add(clean(self.config.default))
                    continue
                if self.config.weights is None:
                    cands = cands[:1]
                for k in cands:
                    out.add(self.templates[k].format(values))
        for text in list(out):
            out.update(self.paraphrases.get(text, []))
        return out

    def sample(self, ep: int, frame: int, t: float) -> dict[str, Any]:
        """The language keys of one sample."""
        text, si = self.instruction(ep, frame, t)
        out: dict[str, Any] = {self.key: text}
        if self.config.subtask:
            e = self.texts[ep]
            out["subtask"] = e.steps[si] if si >= 0 else ""
            out["subtask_index"] = np.int64(si)
            out["subtask_progress"] = np.float32(e.progress(si, t))
        if self.tokens:
            ids, mask = self.tokens[text]
            out[f"{self.key}_tokens"] = ids
            out[f"{self.key}_mask"] = mask
        if self.embeddings:
            out[f"{self.key}_embedding"] = self.embeddings[text]
        return out

    # -- tokens and embeddings -----------------------------------------------------------------

    def _tokenize(
        self, texts: list[str]
    ) -> dict[str, tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]]:
        return tokenize_texts(
            self.config.tokenizer, texts, self.config.max_length, self.config.padding_side
        )

    def _embed(self, texts: list[str]) -> dict[str, npt.NDArray[np.float32]]:
        embed = self.config.embed
        if isinstance(embed, Mapping):
            missing = [t for t in texts if t not in embed]
            if missing:
                raise KeyError(f"no embedding for {len(missing)} instructions, e.g. {missing[0]!r}")
            vecs = [np.asarray(embed[t], dtype=np.float32) for t in texts]
        else:
            assert embed is not None
            vecs = []
            for s in range(0, len(texts), 256):
                batch = np.asarray(embed(texts[s : s + 256]), dtype=np.float32)
                if batch.ndim != 2 or batch.shape[0] != len(texts[s : s + 256]):
                    raise ValueError(f"embed returned shape {batch.shape}; want (N, D)")
                vecs.extend(batch)
        shapes = {v.shape for v in vecs}
        if len(shapes) > 1:
            raise ValueError(f"embeddings have different shapes: {sorted(shapes)}")
        out: dict[str, npt.NDArray[np.float32]] = {}
        for t, v in zip(texts, vecs, strict=True):
            v = np.ascontiguousarray(v)
            v.flags.writeable = False
            out[t] = v
        return out

    # -- reporting -----------------------------------------------------------------------------

    def coverage(
        self,
        timestamps: Callable[[int], npt.NDArray[np.float64]] | None = None,
        positions: Iterable[int] | None = None,
    ) -> dict[str, Any]:
        """How many episodes have each text source, and (given the frame timestamps) how often
        each instruction is drawn over every frame."""
        pos = list(range(len(self.texts))) if positions is None else list(positions)
        report: dict[str, Any] = {
            "episodes": len(pos),
            "with_task": sum(1 for p in pos if self.texts[p].task),
            "with_caption": sum(1 for p in pos if self.texts[p].caption),
            "with_steps": sum(1 for p in pos if self.texts[p].steps),
            "possible_instructions": len(self.all_instructions()),
        }
        if timestamps is not None:
            counts: dict[str, int] = {}
            frames = 0
            for p in pos:
                ts = timestamps(p)
                for j, t in enumerate(ts.tolist()):
                    text, _ = self.instruction(p, j, t)
                    counts[text] = counts.get(text, 0) + 1
                frames += len(ts)
            report["frames"] = frames
            report["frames_with_default"] = counts.get(clean(self.config.default), 0)
            report["instructions"] = dict(sorted(counts.items(), key=lambda kv: -kv[1]))
        return report

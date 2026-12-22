"""Train on several packed datasets at once: weighted mixing, key mapping, padding, masks.

    from gripstream.loader import GsxFrameDataset, MixtureDataset, NumpyLoader

    pusht = GsxFrameDataset("data/pusht_gsx", chunk_len=16, normalize=True)
    aloha = GsxFrameDataset("data/aloha_gsx", chunk_len=16, normalize=True)
    mix = MixtureDataset(
        [pusht, aloha],
        weights=[0.7, 0.3],
        key_maps=[{}, {"observation.images.top": "observation.image"}],
        image_size=(96, 96),
    )
    loader = NumpyLoader(mix, batch_size=64)  # or make_dataloader(TorchMixtureDataset(...))

Each source keeps its own settings, so `normalize=True` on a source normalises its samples
with that source's own `norm_stats.json`. Every sample gains `dataset_index`.
"""

from __future__ import annotations

import fnmatch
import itertools
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.loader.sampling import BlockSampler, RandomSampler

_SUFFIXES = ("_is_pad",)
_META = ("episode_index", "frame_index", "timestamp", "task")


def _base(key: str) -> tuple[str, str]:
    for s in _SUFFIXES:
        if key.endswith(s):
            return key[: -len(s)], s
    return key, ""


def _map_key(key: str, mapping: Mapping[str, str | None]) -> str | None:
    """Rename a sample key; `*` patterns allowed, an exact match wins, None drops the key."""
    base, suffix = _base(key)
    if base in _META:
        return key
    if base in mapping:
        new = mapping[base]
        return None if new is None else new + suffix
    for pat, new in mapping.items():
        if "*" in pat and fnmatch.fnmatchcase(base, pat):
            return None if new is None else new + suffix
    return key


def _resize_nearest(
    arr: npt.NDArray[Any], size: tuple[int, int], axes: tuple[int, int]
) -> npt.NDArray[Any]:
    h, w = arr.shape[axes[0]], arr.shape[axes[1]]
    if (h, w) == size:
        return arr
    rows = np.minimum((np.arange(size[0]) + 0.5) * h / size[0], h - 1).astype(np.int64)
    cols = np.minimum((np.arange(size[1]) + 0.5) * w / size[1], w - 1).astype(np.int64)
    return np.ascontiguousarray(np.take(np.take(arr, rows, axis=axes[0]), cols, axis=axes[1]))


class _Spec:
    """Target shape and dtype of one output key, and how each source fills it."""

    def __init__(self, key: str) -> None:
        self.key = key
        self.shape: tuple[int, ...] = ()
        self.dtype: np.dtype[Any] = np.dtype(np.float32)
        self.image = False
        self.present: list[bool] = []
        self.widths: list[int] = []  # last-axis width per source (low-dim keys)
        self.padded = False


class MixtureDataset:
    """Several map-style datasets of numpy samples behind one index, with one sample schema.

    sources: `GsxFrameDataset`s (or other datasets of numpy dict samples).
    weights: sampling weight per source (normalised); used by `MixtureSampler`.
    key_maps: per source, `{source key: target key or None}`. Keys not listed keep their name;
        None drops a key; `*` wildcards are allowed (an exact entry wins). `<key>_is_pad`
        follows its key.
    image_size: (height, width) to resize every camera and depth key to (nearest
        neighbour). Needed when sources have images of different sizes under the same key.
    pad: pad state, action and other low-dim keys whose last axis differs between sources to
        the widest, with zeros, and add `<key>_mask` (True on real dimensions).

    A key that a source lacks is filled with zeros (and `<key>_is_pad` with True) and
    `<key>_present` is False for its samples. Text keys (such as `language` instructions) pass
    through unchanged, as "" for sources without them. Global index `offsets[d] + i` is sample
    `i` of source `d`. `__len__` is the total over sources; a `MixtureSampler` decides the mix.
    """

    def __init__(
        self,
        sources: Sequence[Any],
        weights: Sequence[float] | None = None,
        key_maps: Sequence[Mapping[str, str | None] | None] | None = None,
        image_size: tuple[int, int] | None = None,
        pad: bool = True,
    ) -> None:
        if not sources:
            raise ValueError("MixtureDataset needs at least one source")
        if any(getattr(s, "video_decode", "worker") == "device" for s in sources):
            raise ValueError("MixtureDataset sources must decode video in workers")
        self.sources = list(sources)
        w = np.asarray(weights if weights is not None else [1.0] * len(sources), dtype=np.float64)
        if w.shape != (len(sources),) or (w < 0).any() or w.sum() <= 0:
            raise ValueError("weights must be one non-negative number per source, not all 0")
        self.weights = w / w.sum()
        maps = list(key_maps) if key_maps is not None else [None] * len(sources)
        if len(maps) != len(sources):
            raise ValueError("key_maps needs one entry per source")
        self.key_maps: list[dict[str, str | None]] = [dict(m or {}) for m in maps]
        self.image_size = image_size
        self.pad = pad
        self.lengths = [len(s) for s in self.sources]
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)]).astype(np.int64)
        self.specs = self._build_specs()

    # -- schema ------------------------------------------------------------------------------

    def _image_axes(self, d: int, ndim: int) -> tuple[int, int]:
        layout = getattr(self.sources[d], "image_layout", "chw")
        return (ndim - 2, ndim - 1) if layout == "chw" else (ndim - 3, ndim - 2)

    def _is_camera(self, d: int, src_key: str) -> bool:
        kinds = getattr(self.sources[d], "kinds", {})
        kind = kinds.get(_base(src_key)[0])
        return kind is not None and str(getattr(kind, "value", kind)) in ("camera", "depth")

    def _mapped(self, d: int, item: Mapping[str, Any]) -> dict[str, tuple[str, Any]]:
        out: dict[str, tuple[str, Any]] = {}
        for k, v in item.items():
            new = _map_key(k, self.key_maps[d])
            if new is None:
                continue
            if new in out:
                raise ValueError(f"source {d}: keys {out[new][0]!r} and {k!r} both map to {new!r}")
            out[new] = (k, v)
        return out

    def _build_specs(self) -> dict[str, _Spec]:
        probes = [self._mapped(d, s[0]) for d, s in enumerate(self.sources)]
        specs: dict[str, _Spec] = {}
        # text keys (language instructions, subtasks) pass through; "" where a source lacks one
        self.text_keys = sorted(
            {k for p in probes for k, (_, v) in p.items() if isinstance(v, str)} - set(_META)
        )
        for keys in probes:
            for k in keys:
                if k not in specs and k not in _META and k not in self.text_keys:
                    specs[k] = _Spec(k)
        for k, spec in specs.items():
            shapes: list[tuple[int, ...]] = []
            dtypes = []
            for d, probe in enumerate(probes):
                spec.present.append(k in probe)
                if k not in probe:
                    spec.widths.append(0)
                    continue
                src_key, v = probe[k]
                arr = np.asarray(v)
                if self._is_camera(d, src_key):
                    spec.image = True
                    if self.image_size is not None:
                        axes = self._image_axes(d, arr.ndim)
                        arr = _resize_nearest(arr, self.image_size, axes)
                shapes.append(arr.shape)
                dtypes.append(arr.dtype)
                spec.widths.append(arr.shape[-1] if arr.ndim else 0)
            spec.dtype = np.result_type(*dtypes)
            if len(set(shapes)) == 1:
                spec.shape = shapes[0]
                continue
            lead = {s[:-1] for s in shapes}
            if spec.image or not self.pad or len(lead) != 1 or not all(shapes):
                hint = " (set image_size)" if spec.image else ""
                raise ValueError(f"key {k!r} has different shapes across sources: {shapes}{hint}")
            spec.shape = (*next(iter(lead)), max(s[-1] for s in shapes))
            spec.padded = True
        return specs

    @property
    def keys(self) -> list[str]:
        """Output keys of every sample, besides the metadata keys."""
        out = list(self.specs)
        out += [f"{k}_mask" for k, s in self.specs.items() if s.padded]
        out += [f"{k}_present" for k, s in self.specs.items() if not all(s.present)]
        return out

    @property
    def image_keys(self) -> tuple[str, ...]:
        """Output keys holding uint8 camera frames (see `gripstream.loader.scale_images`)."""
        return tuple(k for k, s in self.specs.items() if s.image and s.dtype == np.uint8)

    @property
    def batch_image_dtype(self) -> str:
        """What loaders hand the model by default: "float" unless every source asks uint8."""
        kinds = {getattr(s, "batch_image_dtype", "float") for s in self.sources}
        return "uint8" if kinds == {"uint8"} else "float"

    @property
    def norm_stats(self) -> list[dict[str, Any]]:
        """Each source's norm stats, to un-normalise predictions for a `dataset_index`."""
        return [getattr(s, "norm_stats", {}) for s in self.sources]

    # -- samples -----------------------------------------------------------------------------

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def locate(self, i: int) -> tuple[int, int]:
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        d = int(np.searchsorted(self.offsets, i, side="right") - 1)
        return d, int(i - self.offsets[d])

    def __getitem__(self, i: int) -> dict[str, Any]:
        d, j = self.locate(int(i))
        mapped = self._mapped(d, self.sources[d][j])
        item: dict[str, Any] = {"dataset_index": np.int64(d)}
        for k in _META:
            if k in mapped:
                item[k] = mapped[k][1]
        for k in self.text_keys:
            item[k] = mapped[k][1] if k in mapped else ""
        for k, spec in self.specs.items():
            if spec.present[d]:
                src_key, v = mapped[k]
                arr = np.asarray(v)
                if spec.image and self.image_size is not None:
                    arr = _resize_nearest(arr, self.image_size, self._image_axes(d, arr.ndim))
                arr = arr.astype(spec.dtype, copy=False)
                if spec.padded:
                    width = arr.shape[-1]
                    if width < spec.shape[-1]:
                        full = np.zeros(spec.shape, dtype=spec.dtype)
                        full[..., :width] = arr
                        arr = full
                    mask = np.zeros(spec.shape[-1], dtype=np.bool_)
                    mask[:width] = True
                    item[f"{k}_mask"] = mask
            else:
                fill = k.endswith("_is_pad")
                arr = np.full(spec.shape, fill, dtype=spec.dtype)
                if spec.padded:
                    item[f"{k}_mask"] = np.zeros(spec.shape[-1], dtype=np.bool_)
            item[k] = arr
            if not all(spec.present):
                item[f"{k}_present"] = np.bool_(spec.present[d])
        return item

    def default_sampler(
        self,
        shuffle: str | None,
        seed: int = 0,
        block_episodes: int = 8,
        num_replicas: int = 1,
        rank: int = 0,
    ) -> MixtureSampler:
        """The sampler `NumpyLoader` and `make_dataloader` use for this dataset."""
        if shuffle == "chunk":
            raise ValueError("shuffle='chunk' is not supported for mixtures; use 'block'")
        if shuffle == "interleave":  # the loaders' default; mixtures draw blocks per source
            shuffle = "block"
        if shuffle not in ("block", "global", None):
            raise ValueError("shuffle must be 'interleave', 'block', 'global' or None")
        return MixtureSampler(
            self,
            seed=seed,
            within="global" if shuffle == "global" else "block",
            block_episodes=block_episodes,
            num_replicas=num_replicas,
            rank=rank,
        )


class MixtureSampler:
    """Draws `num_samples` global indices per epoch with the mixture's weights.

    mode: "smooth" (default) picks sources by smooth weighted round-robin, then shuffles the
        picks inside windows of `window` samples: every window holds each source in proportion
        to its weight (to within one sample), so the ratio is exact over an epoch and close in
        every batch. "random" draws each pick independently (ratio exact only on average).
    within: how each source orders its own samples: "block" (cache-friendly, see
        `BlockSampler`) or "global". A source that runs out starts a new pass (next epoch of
        its own sampler), so small sources are repeated and large ones subsampled.
    num_samples: samples per epoch (default: the total length of all sources).

    `set_epoch` and `num_replicas`/`rank` work as in `BlockSampler`.
    """

    def __init__(
        self,
        dataset: MixtureDataset,
        num_samples: int | None = None,
        seed: int = 0,
        mode: str = "smooth",
        within: str = "block",
        block_episodes: int = 8,
        window: int = 256,
        num_replicas: int = 1,
        rank: int = 0,
    ) -> None:
        if mode not in ("smooth", "random"):
            raise ValueError("mode must be 'smooth' or 'random'")
        if within not in ("block", "global"):
            raise ValueError("within must be 'block' or 'global'")
        self.dataset = dataset
        self.num_samples = int(num_samples) if num_samples is not None else len(dataset)
        self.seed = seed
        self.mode = mode
        self.within = within
        self.block_episodes = block_episodes
        self.window = max(1, window)
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_samples // self.num_replicas

    def choices(self, rng: np.random.Generator) -> npt.NDArray[np.int64]:
        """Source of each sample of the epoch, before splitting across ranks."""
        return np.concatenate([np.zeros(0, np.int64), *self._windows(rng)])

    def _windows(self, rng: np.random.Generator) -> Iterator[npt.NDArray[np.int64]]:
        """`choices`, one window at a time."""
        w = self.dataset.weights
        credit = np.zeros(len(w))
        for s in range(0, self.num_samples, self.window):
            n = min(self.window, self.num_samples - s)
            if self.mode == "random":
                yield rng.choice(len(w), size=n, p=w).astype(np.int64)
                continue
            picks = np.empty(n, dtype=np.int64)
            for t in range(n):
                credit += w
                d = int(np.argmax(credit))
                credit[d] -= 1.0
                picks[t] = d
            rng.shuffle(picks)
            yield picks

    def _source_stream(self, d: int, epoch: int) -> Iterator[int]:
        src = self.dataset.sources[d]
        if len(src) == 0:
            return
        sampler: Any
        if self.within == "block" and hasattr(src, "index"):
            sampler = BlockSampler(src, self.block_episodes, seed=self.seed + 1000003 * (d + 1))
        else:
            sampler = RandomSampler(src, seed=self.seed + 1000003 * (d + 1))
        rounds = 0
        while True:  # pass k of source d in epoch e is the sampler's epoch e * 1009 + k
            sampler.set_epoch(epoch * 1009 + rounds)
            yield from sampler
            rounds += 1

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng((self.seed, self.epoch))
        streams = [self._source_stream(d, self.epoch) for d in range(len(self.dataset.sources))]
        offsets = self.dataset.offsets.tolist()
        order = (offsets[d] + next(streams[d]) for w in self._windows(rng) for d in w.tolist())
        per_rank = self.num_samples // self.num_replicas
        return itertools.islice(order, self.rank * per_rank, (self.rank + 1) * per_rank)

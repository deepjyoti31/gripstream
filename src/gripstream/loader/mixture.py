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

from gripstream.loader.sampling import (
    OPEN_SEGMENT_BYTES,
    BlockSampler,
    RandomSampler,
    Resumable,
    _check_rank,
    batched,
    cut_segments,
    in_turn,
    interleave_segments,
    lanes_after,
    resolve_run_chunks,
)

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
        self.scaled: list[bool] = []  # per source: uint8 frames that become float in [0, 1]
        self.present: list[bool] = []
        self.widths: list[int] = []  # last-axis width per source (low-dim keys)
        self.padded = False
        self.absent: npt.NDArray[Any] | None = None  # value for sources that lack the key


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
    `<key>_present` is False for its samples. Frames that one source gives as uint8 and another
    as float (`image_dtype="float"`, or a normalised camera) come out as float: the uint8 ones
    are scaled to [0, 1], as loaders scale a batch of them. Text keys (such as `language`
    instructions) pass through unchanged, as "" for sources without them. Global index
    `offsets[d] + i` is sample `i` of source `d`. `__len__` is the total over sources; a
    `MixtureInterleaveSampler` (the loaders' default) or a `MixtureSampler` decides the mix.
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
        self.yuv_streams: dict[str, tuple[int, int, int, int]] = {}
        self.specs = self._build_specs()

    def set_image_format(self, image_format: str) -> None:
        """Switch cameras between "rgb" and "yuv420", raw I420 planes that `make_dataloader`
        converts on the device (see `GsxFrameDataset`). A key is handed out as YUV only when
        every source that has it stores it as 4:2:0 video of one size and `image_size` asks for
        no other; other keys stay RGB. `yuv_streams` lists the ones that are not."""
        if image_format not in ("rgb", "yuv420"):
            raise ValueError("image_format must be 'rgb' or 'yuv420'")
        able = [s for s in self.sources if hasattr(s, "set_image_format")]
        for s in able:
            s.set_image_format("rgb")
        self.yuv_streams = {}
        self.specs = self._build_specs()
        layouts = {getattr(s, "image_layout", "chw") for s in self.sources}
        if image_format == "rgb" or len(layouts) > 1:
            return
        for s in able:
            s.set_image_format(image_format)
        stored: dict[str, set[Any]] = {}
        for d, s in enumerate(self.sources):
            yuv = getattr(s, "yuv_streams", None) or {}
            for cam in getattr(s, "image_keys", ()) or ():
                key = _map_key(cam, self.key_maps[d])
                if key in self.specs and self.specs[key].present[d]:
                    stored.setdefault(key, set()).add(yuv.get(cam))
        size = tuple(self.image_size) if self.image_size is not None else None
        for key, layout in stored.items():
            (first, *others) = layout
            if first is not None and not others and size in (None, first[2:]):
                self.yuv_streams[key] = first
        for d, s in enumerate(self.sources):
            if s in able:
                cams = getattr(s, "yuv_streams", {})
                maps = self.key_maps[d]
                s.set_image_format(
                    image_format, [c for c in cams if _map_key(c, maps) in self.yuv_streams]
                )
        self.specs = self._build_specs()

    @property
    def image_layout(self) -> str:
        """Layout of the camera keys (that of the first source)."""
        return str(getattr(self.sources[0], "image_layout", "chw"))

    def _read_from_cache(self) -> None:
        """Undo what an earlier interleaving loader set up in the sources' readers."""
        for s in self.sources:
            set_access = getattr(getattr(s, "ds", None), "set_video_access", None)
            if set_access is not None:
                set_access("cache")

    # -- schema ------------------------------------------------------------------------------

    def _image_axes(self, d: int, ndim: int) -> tuple[int, int]:
        layout = getattr(self.sources[d], "image_layout", "chw")
        return (ndim - 2, ndim - 1) if layout == "chw" else (ndim - 3, ndim - 2)

    def _kind(self, d: int, src_key: str) -> str | None:
        """The stream kind of a source's key; None for keys that hold no stream's samples,
        such as the pad mask next to one."""
        kind = getattr(self.sources[d], "kinds", {}).get(src_key)
        return None if kind is None else str(getattr(kind, "value", kind))

    def _is_camera(self, d: int, src_key: str) -> bool:
        return self._kind(d, src_key) in ("camera", "depth")

    def _is_frames(self, d: int, src_key: str) -> bool:
        """Whether uint8 values of a key are pixels: camera frames, or those of a tactile
        sensor."""
        frames = getattr(self.sources[d], "image_keys", ()) or ()
        return src_key in frames or self._kind(d, src_key) in ("camera", "tactile")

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
                spec.scaled.append(False)
                if k not in probe:
                    spec.widths.append(0)
                    continue
                src_key, v = probe[k]
                arr = np.asarray(v)
                if self._is_camera(d, src_key):
                    spec.image = True
                    if self.image_size is not None and k not in self.yuv_streams:
                        axes = self._image_axes(d, arr.ndim)
                        arr = _resize_nearest(arr, self.image_size, axes)
                shapes.append(arr.shape)
                dtypes.append(arr.dtype)
                spec.scaled[d] = arr.dtype == np.uint8 and self._is_frames(d, src_key)
                spec.widths.append(arr.shape[-1] if arr.ndim else 0)
            spec.dtype = np.result_type(*dtypes)
            if spec.dtype.kind != "f":  # every source gives them as uint8: loaders scale batches
                spec.scaled = [False] * len(spec.scaled)
            if len(set(shapes)) == 1:
                spec.shape = shapes[0]
                if k in self.yuv_streams and not all(spec.present):  # black in limited range
                    h, w = self.yuv_streams[k][:2]
                    spec.absent = np.full(spec.shape, 128, spec.dtype)
                    spec.absent[..., : h * w] = 16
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
                if spec.image and self.image_size is not None and k not in self.yuv_streams:
                    arr = _resize_nearest(arr, self.image_size, self._image_axes(d, arr.ndim))
                arr = arr.astype(spec.dtype, copy=False)
                if spec.scaled[d]:
                    arr = arr / spec.dtype.type(255)
                if spec.padded:
                    width = arr.shape[-1]
                    if width < spec.shape[-1]:
                        full = np.zeros(spec.shape, dtype=spec.dtype)
                        full[..., :width] = arr
                        arr = full
                    mask = np.zeros(spec.shape[-1], dtype=np.bool_)
                    mask[:width] = True
                    item[f"{k}_mask"] = mask
            elif spec.absent is not None:
                arr = spec.absent.copy()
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
        """The index sampler `NumpyLoader` and `make_dataloader` use for this dataset under
        `shuffle` "block", "global" or None ("interleave" needs whole batches: see
        `interleave_sampler`; here it gives "block")."""
        if shuffle == "chunk":
            raise ValueError("shuffle='chunk' is not supported for mixtures; use 'interleave'")
        if shuffle == "interleave":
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

    def interleave_sampler(
        self, batch_size: int, num_workers: int, **options: Any
    ) -> MixtureInterleaveSampler:
        """The batch sampler `NumpyLoader` and `make_dataloader` use for this dataset under
        `shuffle="interleave"`, their default."""
        return MixtureInterleaveSampler(self, batch_size, num_workers, **options)


def _pick_sources(
    weights: npt.NDArray[np.float64],
    num_samples: int,
    window: int,
    mode: str,
    rng: np.random.Generator,
    before: int = 0,
) -> Iterator[npt.NDArray[np.int64]]:
    """The source of each of `num_samples` samples, `window` at a time; see `MixtureSampler` for
    the modes. `before`: samples other workers draw ahead of these. The turns carry on from
    there, so the workers' picks add up to the weights however few each of them makes."""
    due = before * weights
    given = np.floor(due)
    rest = round(before - given.sum())
    given[np.argsort(given - due, kind="stable")[:rest]] += 1  # the largest remainders
    # plain floats: the same sums as numpy's, several times faster for a handful of sources
    credit, gain = (due - given).tolist(), weights.tolist()
    for start in range(0, num_samples, window):
        n = min(window, num_samples - start)
        if mode == "random":
            yield rng.choice(len(weights), size=n, p=weights).astype(np.int64)
            continue
        turns = []
        for _ in range(n):
            credit = [c + g for c, g in zip(credit, gain, strict=True)]
            d = credit.index(max(credit))
            credit[d] -= 1.0
            turns.append(d)
        picks = np.asarray(turns, dtype=np.int64)
        rng.shuffle(picks)
        yield picks


def _picks_after(
    windows: Iterator[npt.NDArray[np.int64]], skip: int, sources: int
) -> tuple[list[int], Iterator[npt.NDArray[np.int64]]]:
    """How many of the first `skip` picks fall on each source, and the picks after them."""
    taken = np.zeros(sources, dtype=np.int64)
    for picks in windows:
        taken += np.bincount(picks[:skip], minlength=sources)
        if skip < len(picks):
            return taken.tolist(), itertools.chain([picks[skip:]], windows)
        skip -= len(picks)
    return taken.tolist(), windows


class MixtureSampler(Resumable):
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
        if hasattr(dataset, "_read_from_cache"):
            dataset._read_from_cache()

    def settings(self) -> dict[str, Any]:
        return {
            "shuffle": "global" if self.within == "global" else "block",
            "seed": self.seed,
            "block_episodes": self.block_episodes,
            "num_replicas": self.num_replicas,
            "num_samples": self.num_samples,
            "mode": self.mode,
            "window": self.window,
        }

    def __len__(self) -> int:
        return self.num_samples // self.num_replicas

    def choices(self, rng: np.random.Generator) -> npt.NDArray[np.int64]:
        """Source of each sample of the epoch, before splitting across ranks."""
        return np.concatenate([np.zeros(0, np.int64), *self._windows(rng)])

    def _windows(self, rng: np.random.Generator) -> Iterator[npt.NDArray[np.int64]]:
        """`choices`, one window at a time."""
        return _pick_sources(self.dataset.weights, self.num_samples, self.window, self.mode, rng)

    def _source_stream(self, d: int, epoch: int, skip: int) -> Iterator[int]:
        """Samples of source `d` after its first `skip`, without end."""
        src = self.dataset.sources[d]
        if len(src) == 0:
            return
        sampler: Any
        if self.within == "block" and hasattr(src, "index"):
            sampler = BlockSampler(src, self.block_episodes, seed=self.seed + 1000003 * (d + 1))
        else:
            sampler = RandomSampler(src, seed=self.seed + 1000003 * (d + 1))
        rounds, skip = divmod(skip, len(src))
        while True:  # pass k of source d in epoch e is the sampler's epoch e * 1009 + k
            sampler.set_epoch(epoch * 1009 + rounds)
            sampler.skip(skip)
            yield from sampler
            rounds, skip = rounds + 1, 0

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng((self.seed, self.epoch))
        per_rank = self.num_samples // self.num_replicas
        skip = min(self._skip, per_rank)
        sources = range(len(self.dataset.sources))
        before = self.rank * per_rank + skip  # samples of the ranks before, and skipped ones
        taken, windows = _picks_after(self._windows(rng), before, len(sources))
        streams = [self._source_stream(d, self.epoch, taken[d]) for d in sources]
        offsets = self.dataset.offsets.tolist()
        order = (offsets[d] + next(streams[d]) for w in windows for d in w.tolist())
        return itertools.islice(order, per_rank - skip)


class MixtureInterleaveSampler(Resumable):
    """Batch sampler for mixtures that reads many video chunks side by side in every worker, as
    `InterleaveBatchSampler` does for one dataset.

    Every source is cut into segments of one or more video chunks, shuffled, and dealt to the
    workers of all ranks. A worker keeps segments of every source open and draws each sample
    from the next frame of a random open segment of the source whose turn it is, so every frame
    it decodes is used and no two workers decode the same chunk. Sources take turns by weight as in
    `MixtureSampler` (`mode`, `window`), in each worker on its own.

    A worker that has used up its share of a source starts the next pass over it, with a new
    order and another share: small sources are repeated and large ones subsampled.

    batch_size, num_workers: those of the loader (batch k goes to worker k % num_workers).
    open_segments: segments a worker keeps open over all sources, split by weight (at least one
        each). None (default) opens as many as fit in about 512 MB of decoder state, at least 8
        and at most 1024.
    run_chunks: video chunks per segment of every source. None (default) asks each source, as
        in `InterleaveBatchSampler`.
    num_samples: samples per epoch over all ranks (default: the total length of all sources).
        Every rank makes the same number of batches; what does not divide evenly is left out,
        and with `drop_last` so is the last short batch.

    It switches the sources' readers to forward-only decoders, like `InterleaveBatchSampler`.
    Call `set_epoch(n)` each epoch for a new order.
    """

    def __init__(
        self,
        dataset: MixtureDataset,
        batch_size: int,
        num_workers: int,
        open_segments: int | None = None,
        num_samples: int | None = None,
        seed: int = 0,
        drop_last: bool = True,
        mode: str = "smooth",
        window: int = 256,
        num_replicas: int = 1,
        rank: int = 0,
        run_chunks: int | None = None,
    ) -> None:
        if mode not in ("smooth", "random"):
            raise ValueError("mode must be 'smooth' or 'random'")
        _check_rank(num_replicas, rank)
        self.dataset = dataset
        self.batch_size = batch_size
        self.lanes = max(1, num_workers)
        self.num_samples = int(num_samples) if num_samples is not None else len(dataset)
        self.seed = seed
        self.drop_last = drop_last
        self.mode = mode
        self.window = max(1, window)
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.open_segments = self._split_open(open_segments)
        self._segments = []
        self.run_chunks: list[int] = []  # of every source
        for src, k in zip(dataset.sources, self.open_segments, strict=True):
            if hasattr(src, "index") and hasattr(src, "video_segment"):
                run = resolve_run_chunks(src, run_chunks)
                self._segments.append(cut_segments(src.index, None, src.video_segment()[0], run))
                self.run_chunks.append(run)
            else:  # any other dataset: every sample on its own
                self.run_chunks.append(1)
                each = np.arange(len(src), dtype=np.int64)
                self._segments.append((each, each + 1))
            if k and hasattr(src, "use_cursors"):
                src.use_cursors(max_open=k)

    def _split_open(self, total: int | None) -> list[int]:
        """Open segments per source, in proportion to the weights."""
        weights = self.dataset.weights
        if total is None:
            sizes = [getattr(s, "cursor_bytes", lambda: 0)() for s in self.dataset.sources]
            mean = float(np.dot(weights, sizes))  # decoder state of an average open segment
            total = 64 if mean <= 0 else int(min(1024, max(8, OPEN_SEGMENT_BYTES // mean)))
        return [max(1, round(total * w)) if w > 0 else 0 for w in weights.tolist()]

    def settings(self) -> dict[str, Any]:
        return {
            "shuffle": "interleave",
            "seed": self.seed,
            "batch_size": self.batch_size,
            "drop_last": self.drop_last,
            "num_workers": self.lanes,
            "num_replicas": self.num_replicas,
            "num_samples": self.num_samples,
            "mode": self.mode,
            "window": self.window,
            "open_segments": list(self.open_segments),
            "run_chunks": list(self.run_chunks),
        }

    def __len__(self) -> int:
        n = self.num_samples // self.num_replicas
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def _source_stream(self, d: int, epoch: int, lane: int) -> Iterator[int]:
        """Samples of source `d` for one worker, without end."""
        starts, stops = self._segments[d]
        lanes = self.lanes * self.num_replicas
        rng = np.random.default_rng((self.seed, epoch, 1, d, lane))
        for k in itertools.count():
            # the same order in every worker, so their shares of a pass do not overlap; the
            # shares move on by one each pass, so a source with few segments reaches them all
            order = np.random.default_rng((self.seed, epoch, 2, d, k)).permutation(len(starts))
            share = order[(lane + k) % lanes :: lanes].copy()
            yield from interleave_segments(starts, stops, share, self.open_segments[d], rng)

    def _lane(self, epoch: int, lane: int, before: int, count: int, skip: int) -> Iterator[int]:
        """The `count` samples of one worker (`lane` counts them over all ranks), as global
        indices, without the first `skip`. `before`: how many samples the workers before it
        take."""
        offsets = self.dataset.offsets.tolist()
        rng = np.random.default_rng((self.seed, epoch, 3, lane))
        picked = _pick_sources(self.dataset.weights, count, self.window, self.mode, rng, before)
        taken, windows = _picks_after(picked, skip, len(self._segments))
        streams = [
            itertools.islice(self._source_stream(d, epoch, lane), taken[d], None)
            for d in range(len(self._segments))
        ]
        for picks in windows:
            for d in picks.tolist():
                yield offsets[d] + next(streams[d])

    def __iter__(self) -> Iterator[list[int]]:
        batches, size = len(self), self.batch_size
        total = min(self.num_samples // self.num_replicas, batches * size)  # of this rank
        # batch b goes to worker b % lanes; only the last one can be short
        counts = [len(range(w, batches, self.lanes)) * size for w in range(self.lanes)]
        if batches:
            counts[(batches - 1) % self.lanes] -= batches * size - total
        firsts = [self.rank * total + sum(counts[:w]) for w in range(self.lanes)]
        first_lane = self.rank * self.lanes
        lanes = []
        for w, used in lanes_after([-(-c // size) for c in counts], self._skip):
            ids = self._lane(self.epoch, first_lane + w, firsts[w], counts[w], used * size)
            lanes.append(batched(ids, size, drop_last=False))
        return in_turn(lanes)

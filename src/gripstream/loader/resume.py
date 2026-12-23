"""Stop inside an epoch and carry on from the next batch.

`make_dataloader`, `NumpyLoader` and the loaders around them have `state_dict()` and
`load_state_dict()`::

    torch.save({"model": model.state_dict(), "loader": loader.state_dict()}, path)
    ...
    loader.load_state_dict(checkpoint["loader"])
    for epoch in range(loader.epoch, epochs):
        loader.set_epoch(epoch)
        for batch in loader:  # the first pass starts at the batch after the saved one
            ...

The state is the epoch, how many of its batches the training loop has been given (not the ones
prefetched for it), and what fixes the order: seed, shuffle settings, workers, ranks and dataset.
Loading it plans the epoch again and leaves the first batches out, without reading them. It holds
plain numbers and strings, so it can be saved as JSON, and it is the same on every rank, so the
state of rank 0 serves them all.
"""

from __future__ import annotations

import hashlib
import itertools
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

from gripstream.loader.sampling import ORDER_VERSION, FrameIndex, Resumable

_VERSION = 1  # of the fields of a state


def dataset_identity(dataset: Any) -> dict[str, Any]:
    """What tells a loader dataset from another: the fingerprint of its content, and which
    episodes (or pieces of edited ones) it gives samples of. Options that only change what a
    sample holds, such as `streams` or `image_size`, are left out."""
    sources = getattr(dataset, "sources", None)
    if sources is not None:  # a mixture
        weights = [float(w) for w in getattr(dataset, "weights", ())]
        return {"sources": [dataset_identity(s) for s in sources], "weights": weights}
    out: dict[str, Any] = {"samples": len(dataset)}
    manifest = getattr(getattr(dataset, "ds", None), "manifest", None)
    if isinstance(manifest, dict):
        out["fingerprint"] = manifest.get("fingerprint")
    index = getattr(dataset, "index", None)
    if isinstance(index, FrameIndex):
        h = hashlib.sha256()
        for part in (index.episodes, index.lengths, index.offsets):
            h.update(part.astype("<i8").tobytes())
        out["episodes"] = h.hexdigest()[:16]
    return out


def _differences(saved: Mapping[str, Any], own: Mapping[str, Any]) -> list[str]:
    keys = [*saved, *(k for k in own if k not in saved)]
    return [
        f"{k} was {saved.get(k)!r} and is {own.get(k)!r}"
        for k in keys
        if saved.get(k) != own.get(k)
    ]


class ResumableLoader:
    """Mixin of the loaders: counts the batches handed out, and saves and restores the place.

    A loader has the sampler that plans its batches (`_planner`), or wraps a loader that does
    (`_inner`). Every layer counts for itself, because an inner loader is read ahead of the
    training loop by the one around it.
    """

    dataset: Any
    __len__: Callable[[], int]
    _at: tuple[int, int] = (0, 0)  # (epoch, batches handed out) of the latest pass
    _start: tuple[int, int] | None = None  # (epoch, batch) the next pass starts at
    _shuffle_state: str | None = None  # of samplers with a random state, as that pass began
    _passes: int = 0
    _warn_unfinished = False  # the loaded epoch had batches left

    def _inner(self) -> Any:
        """The loader this one wraps, if any."""
        return None

    def _planner(self) -> tuple[Any, int, dict[str, Any]]:
        """The sampler, how many of its entries make a batch, and the settings it lacks."""
        inner = self._inner()
        if not isinstance(inner, ResumableLoader):
            raise TypeError(
                f"{type(self).__name__} cannot save its place: the loader it wraps "
                f"({type(inner).__name__}) is not one of gripstream's"
            )
        return inner._planner()

    @property
    def epoch(self) -> int:
        """The epoch set with `set_epoch`, or by `load_state_dict`."""
        inner = self._inner()
        if inner is not None and not isinstance(inner, ResumableLoader):
            return 0
        return int(getattr(self._planner()[0], "epoch", 0))

    # -- saving and loading ------------------------------------------------------------------

    def _order(self) -> dict[str, Any]:
        """What fixes the order of an epoch, apart from its number."""
        sampler, _, extra = self._planner()
        known = isinstance(sampler, Resumable)
        settings = sampler.settings() if known else {"shuffle": type(sampler).__name__}
        return {**settings, **extra}

    def _random_state(self) -> str | None:
        """The state of a sampler whose order depends on the passes before it."""
        inner = self._inner()
        if inner is not None and not isinstance(inner, ResumableLoader):
            return None
        state = getattr(self._planner()[0], "random_state", None)
        return None if state is None else str(state())

    def state_dict(self) -> dict[str, Any]:
        """Where the training loop is: load it into a loader made the same way, in a new
        process or this one, and its next pass gives the batches that are left of the epoch."""
        order, epoch = self._order(), self.epoch
        in_pass = self._at[0] == epoch  # else set_epoch() was called for a pass still to come
        state = {
            "version": _VERSION,
            "order_version": ORDER_VERSION,
            "epoch": epoch,
            "batches": self._at[1] if in_pass else 0,
            "order": order,
            "dataset": dataset_identity(self.dataset),
        }
        shuffle_state = (self._shuffle_state if in_pass else None) or self._random_state()
        if shuffle_state is not None:
            state["shuffle_state"] = shuffle_state
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Go to the place `state` was saved at. The next pass over the loader starts with the
        batch after the last one handed out, and the passes after it are whole.

        Raises ValueError if this loader does not make the same batches: another dataset,
        other episodes, seed, batch size or shuffle settings, another number of ranks, or, where
        batches depend on it ("interleave" and "chunk"), of workers.
        """
        for key, own in (("version", _VERSION), ("order_version", ORDER_VERSION)):
            if state.get(key) != own:
                raise ValueError(
                    f"cannot resume: the state was saved by another version of gripstream, which "
                    f"orders samples differently ({key} {state.get(key)!r}, this one has {own})"
                )
        problems = _differences(state["order"], self._order())
        own_data = dataset_identity(self.dataset)
        if state["dataset"] != own_data:
            problems.append("the dataset: " + ", ".join(_differences(state["dataset"], own_data)))
        if problems:
            raise ValueError("cannot resume, the loader is not the same: " + "; ".join(problems))
        place = (int(state["epoch"]), int(state["batches"]))
        if place[1] < 0:
            raise ValueError(f"cannot resume at batch {place[1]}")
        inner = self._inner()
        if inner is not None:
            inner.load_state_dict(state)
        else:
            sampler = self._planner()[0]
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(place[0])
            self._warn_unfinished = hasattr(sampler, "__len__") and 0 < place[1] < len(self)
            if state.get("shuffle_state") is not None:
                sampler.set_random_state(state["shuffle_state"])
        self._passes += 1  # a pass that is still open no longer counts
        self._at = self._start = place
        self._shuffle_state = None

    # -- counting ----------------------------------------------------------------------------

    def _begin(self) -> int:
        """A pass starts: the batch it starts at. A loader with a sampler has it skip the
        ones before (0 for a whole pass); a wrapper's inner loader does so itself."""
        epoch, start = self.epoch, 0
        inner = self._inner()
        if self._start is not None:
            saved_epoch, batch = self._start
            if saved_epoch == epoch:
                start = batch
            elif self._warn_unfinished:
                warnings.warn(
                    f"the loader was to resume epoch {saved_epoch} after batch {batch}, but "
                    f"set_epoch({epoch}) was called: starting epoch {epoch} from its first batch",
                    stacklevel=4,
                )
            self._start = None
        self._shuffle_state = self._random_state()
        self._at = (epoch, start)
        self._passes += 1
        if inner is None:
            sampler, per_batch, _ = self._planner()
            if isinstance(sampler, Resumable):
                sampler.skip(start * per_batch)
        return start

    def _counted(self, batches: Iterable[Any], start: int) -> Iterator[Any]:
        """`batches`, each counted as it is handed out."""
        mine, (epoch, _) = self._passes, self._at
        number = itertools.count(start + 1)

        def hand_out(batch: Any) -> Any:
            if mine == self._passes:  # not a pass that was left for a newer one
                self._at = (epoch, next(number))
            return batch

        return map(hand_out, batches)  # unlike a generator, it does not hold on to a batch

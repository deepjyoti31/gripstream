"""M60: stop inside an epoch and carry on from the next batch, with the batches an unbroken run
would have had."""

from __future__ import annotations

import itertools
import json
import sys
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.edits import Edits, EpisodeEdits
from gripstream.format import PackOptions, pack
from gripstream.loader import (
    BlockSampler,
    ChunkBatchSampler,
    GsxFrameDataset,
    InterleaveBatchSampler,
    MixtureDataset,
    MixtureInterleaveSampler,
    MixtureSampler,
    NumpyLoader,
    RandomSampler,
    SequentialSampler,
)
from gripstream.loader.sampling import FrameIndex, in_turn, lanes_after
from gripstream.testing import make_episode

pytest.importorskip("av")

SHUFFLES = ["interleave", "chunk", "block", "global", None]


class _Fake:
    """Just enough of a frame dataset for the samplers."""

    cache_bytes = 5000

    def __init__(self, lengths: list[int]) -> None:
        self.index = FrameIndex(lengths)

    def __len__(self) -> int:
        return len(self.index)

    def video_segment(self) -> tuple[int, int]:
        return 5, 1000


@pytest.fixture(scope="module")
def packed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("resume") / "ds"
    eps = [
        make_episode(i, num_frames=n, fps=10.0, image_size=(32, 48))
        for i, n in enumerate((23, 17, 31, 12, 20))
    ]
    pack(eps, out, PackOptions(codec="h264", profile="random_access"))
    return out


@pytest.fixture(scope="module")
def second(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("resume") / "other"
    eps = [make_episode(i, num_frames=14, fps=10.0, image_size=(32, 48)) for i in range(5, 8)]
    pack(eps, out, PackOptions(codec="h264", profile="random_access"))
    return out


def _same(a: Any, b: Any) -> None:
    """Two lists of batches are equal to the byte."""
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert x.keys() == y.keys()
        for k in x:
            if isinstance(x[k], list):
                assert x[k] == y[k], k
            else:
                p, q = np.asarray(x[k]), np.asarray(y[k])
                assert p.dtype == q.dtype and p.shape == q.shape, k
                assert p.tobytes() == q.tobytes(), k


def _copy(batches: Iterator[Any]) -> list[Any]:
    """Batches that outlive the shared memory they arrive in."""
    return [
        {k: v if isinstance(v, list) else np.asarray(v).copy() for k, v in b.items()}
        for b in batches
    ]


def _through_json(state: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(json.dumps(state))
    return out


def _check(make: Callable[[], Any], stop: int, epoch: int = 1) -> None:
    """Epochs `epoch` and the next one of `make()`, against a run that is stopped after `stop`
    batches of the first and carried on by another loader."""
    whole = make()
    passes = []
    for e in range(epoch + 2):
        whole.set_epoch(e)
        passes.append(_copy(iter(whole)))
    want = [passes[epoch], passes[epoch + 1]]
    assert len(want[0]) > stop

    first = make()
    for e in range(epoch):
        first.set_epoch(e)
        _copy(iter(first))
    first.set_epoch(epoch)
    _same(_copy(itertools.islice(first, stop)), want[0][:stop])
    state = _through_json(first.state_dict())
    assert (state["epoch"], state["batches"]) == (epoch, stop)

    second = make()
    second.load_state_dict(state)
    assert second.epoch == epoch
    assert _through_json(second.state_dict()) == state  # saving again before the first batch
    got = []
    for e in range(second.epoch, epoch + 2):
        second.set_epoch(e)
        got.append(_copy(iter(second)))
    _same(got[0], want[0][stop:])
    _same(got[1], want[1])
    for loader in (whole, first, second):
        getattr(loader, "close", lambda: None)()


# -- samplers ------------------------------------------------------------------------------------


def test_lanes_after_matches_dealing_in_turn() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        counts = rng.integers(0, 7, rng.integers(1, 6)).tolist()

        def lanes(at: list[tuple[int, int]], counts: list[int] = counts) -> list[list[int]]:
            return list(in_turn([iter([[w, b] for b in range(a, counts[w])]) for w, a in at]))

        full = lanes([(w, 0) for w in range(len(counts))])
        for skip in range(len(full) + 2):
            assert lanes(lanes_after(counts, skip)) == full[skip:]


@pytest.mark.parametrize("drop_last", [True, False])
@pytest.mark.parametrize("ranks", [1, 3])
def test_every_sampler_skips_to_the_rest(drop_last: bool, ranks: int) -> None:
    a, b = _Fake([40, 13, 55, 27, 33, 8]), _Fake([9, 21, 14])
    mix: Any = type("Mix", (), {"__len__": lambda self: 236})()
    mix.sources, mix.weights, mix.offsets = [a, b], np.array([0.7, 0.3]), np.array([0, 176, 220])
    rng = np.random.default_rng(1)
    for rank in range(ranks):
        kw: dict[str, Any] = {"num_replicas": ranks, "rank": rank}
        both = kw | {"seed": 3, "drop_last": drop_last}
        for s in (
            InterleaveBatchSampler(a, 6, 3, open_segments=4, run_chunks=2, **both),
            ChunkBatchSampler(a, 6, 3, **both),
            MixtureInterleaveSampler(mix, 6, 3, **both),
            MixtureInterleaveSampler(mix, 6, 2, mode="random", **both),
            BlockSampler(a, 2, batch_size=6, **both),
            RandomSampler(a, batch_size=6, **both),
            SequentialSampler(a, batch_size=6, drop_last=drop_last, **kw),
            MixtureSampler(mix, seed=3, **kw),
            MixtureSampler(mix, seed=3, within="global", mode="random", num_samples=600, **kw),
        ):
            s.set_epoch(2)
            full: list[Any] = list(s)
            for n in (
                0,
                1,
                len(full) - 1,
                len(full),
                len(full) + 5,
                *rng.integers(0, len(full), 4),
            ):
                s.skip(int(n))
                assert list(s) == full[int(n) :], (type(s).__name__, n)
            s.skip(3)
            s.set_epoch(2)  # the epoch it is at already
            assert list(s) == full[3:] == list(s)
            s.skip(0)
            assert list(s) == full
            s.skip(3)
            s.set_epoch(4)
            assert len(list(s)) == len(s)
            json.dumps(s.settings())
    with pytest.raises(ValueError, match="skip"):
        RandomSampler(a).skip(-1)


# -- loaders -------------------------------------------------------------------------------------


@pytest.mark.parametrize("shuffle", SHUFFLES)
def test_numpy_loader_gives_the_remaining_batches(packed: Path, shuffle: str | None) -> None:
    ds = GsxFrameDataset(packed, delta_timestamps={"observation.images.cam0": [-0.1, 0.0]})
    _check(lambda: NumpyLoader(ds, 8, shuffle, num_workers=0, drop_last=False), stop=5)


@pytest.mark.parametrize("shuffle", SHUFFLES)
def test_torch_loader_gives_the_remaining_batches(packed: Path, shuffle: str | None) -> None:
    pytest.importorskip("torch")
    from gripstream.loader import GsxTorchDataset, make_dataloader

    ds = GsxTorchDataset(packed, chunk_len=4)
    _check(lambda: make_dataloader(ds, 8, shuffle, num_workers=0, seed=5), stop=4)


def test_batches_prefetched_by_workers_do_not_count(packed: Path) -> None:
    """Workers are several batches ahead of the training loop when the state is saved."""
    torch = pytest.importorskip("torch")
    from gripstream.loader import GsxDataLoader, GsxTorchDataset, RingLoader, make_dataloader

    ds = GsxTorchDataset(packed, image_dtype="uint8", image_size=(160, 160))
    kinds = []
    as_float = {"image_dtype": "float"}  # scaled by a thread that reads ahead of the loop too
    on_cpu = {"device": "cpu", "shuffle": "global"}
    for kw in ({"shm_ring": True}, {"shm_ring": False}, as_float, on_cpu):

        def make(kw: dict[str, Any] = kw) -> Any:
            loader = make_dataloader(ds, 8, num_workers=2, **kw)  # type: ignore[call-overload]
            kinds.append(type(loader))
            return loader

        _check(make, stop=3)
    assert {RingLoader, GsxDataLoader} < set(kinds) and torch.get_num_threads()


def test_mixture(packed: Path, second: Path) -> None:
    pytest.importorskip("torch")
    from gripstream.loader import TorchMixtureDataset, make_dataloader

    sources = [GsxFrameDataset(packed), GsxFrameDataset(second)]
    mix = MixtureDataset(sources, weights=[0.6, 0.4])
    tmix = TorchMixtureDataset(sources, weights=[0.6, 0.4])
    for shuffle in ("interleave", "block", "global"):
        _check(lambda s=shuffle: NumpyLoader(mix, 8, s, num_workers=0), stop=7)  # type: ignore[misc]
    _check(lambda: make_dataloader(tmix, 8, num_workers=2), stop=7)


@pytest.mark.parametrize("shuffle", SHUFFLES)
def test_the_state_of_one_rank_serves_all(packed: Path, shuffle: str | None) -> None:
    ds = GsxFrameDataset(packed, streams=["action"])

    def loader(rank: int) -> NumpyLoader:
        return NumpyLoader(
            ds, 6, shuffle, num_workers=0, drop_last=False, num_replicas=2, rank=rank
        )

    ranks = [loader(0), loader(1)]
    whole = [_copy(iter(r)) for r in ranks]
    list(itertools.islice(ranks[0], 4))
    state = ranks[0].state_dict()
    for rank in (0, 1):
        again = loader(rank)
        again.load_state_dict(state)
        _same(_copy(iter(again)), whole[rank][4:])


def test_skipped_samples_are_not_read(packed: Path) -> None:
    class Counting(GsxFrameDataset):
        read = 0

        def __getitem__(self, i: int) -> dict[str, Any]:
            Counting.read += 1
            return super().__getitem__(i)

    ds = Counting(packed)
    for shuffle in SHUFFLES:
        loader = NumpyLoader(ds, 8, shuffle, num_workers=0)
        list(itertools.islice(loader, 9))
        again = NumpyLoader(ds, 8, shuffle, num_workers=0)
        again.load_state_dict(loader.state_dict())
        Counting.read = 0
        next(iter(again))
        assert Counting.read == 8, shuffle


def test_a_loader_that_is_not_the_same_is_refused(packed: Path, second: Path) -> None:
    ds = GsxFrameDataset(packed, streams=["action"])

    def loader(data: Any = ds, batch: int = 8, workers: int = 2, **kw: Any) -> NumpyLoader:
        return NumpyLoader(data, batch, num_workers=workers, **kw)

    state = loader().state_dict()
    loader().load_state_dict(state)
    cut = Edits(packed)
    cut.set(0, EpisodeEdits(start=0.45), save=False)
    for other, why in (
        (loader(GsxFrameDataset(second, streams=["action"])), "fingerprint"),
        (loader(GsxFrameDataset(packed, streams=["action"], episodes=[0, 1, 2])), "samples"),
        (loader(GsxFrameDataset(packed, streams=["action"], episodes=[1, 0, 2, 3, 4])), "episodes"),
        (loader(GsxFrameDataset(packed, streams=["action"], edits=cut)), "samples"),
        (loader(MixtureDataset([ds, ds])), "sources"),
        (loader(seed=1), "seed was 0 and is 1"),
        (loader(batch=4), "batch_size was 8 and is 4"),
        (loader(drop_last=False), "drop_last"),
        (loader(workers=3), "num_workers was 2 and is 3"),
        (loader(num_replicas=2, rank=0), "num_replicas was 1 and is 2"),
        (loader(shuffle="block"), "shuffle was 'interleave' and is 'block'"),
        (loader(open_segments=2), "open_segments"),
    ):
        with pytest.raises(ValueError, match=why):
            other.load_state_dict(state)
        assert other.state_dict()["batches"] == 0
    with pytest.raises(ValueError, match="another version"):
        loader().load_state_dict(state | {"order_version": 0})
    # these orders do not depend on the workers
    for shuffle in ("block", "global", None):
        loader(shuffle=shuffle, workers=0).load_state_dict(loader(shuffle=shuffle).state_dict())


def test_where_the_loop_is(packed: Path) -> None:
    ds = GsxFrameDataset(packed, streams=["action"])
    loader = NumpyLoader(ds, 8, num_workers=0)
    n = len(loader)
    place = lambda: (loader.state_dict()["epoch"], loader.state_dict()["batches"])  # noqa: E731
    assert place() == (0, 0)
    old = iter(loader)
    next(old)
    assert place() == (0, 1)
    assert sum(1 for _ in loader) == n and place() == (0, n)
    assert len(list(loader.batch_indices())) == n
    next(old)  # a pass that was left for a newer one does not count
    assert place() == (0, n)
    end = loader.state_dict()
    loader.set_epoch(3)
    assert place() == (3, 0)

    # the end of an epoch: nothing left of it, then the next one
    loader.load_state_dict(end)
    assert list(loader) == [] and sum(1 for _ in loader) == n

    # going to another epoch than the saved one starts it from the beginning, and says so
    list(itertools.islice(loader, 2))
    state = loader.state_dict()
    loader.load_state_dict(state)
    loader.set_epoch(1)
    with pytest.warns(UserWarning, match="resume epoch 0 after batch 2"):
        assert sum(1 for _ in loader) == n
    loader.load_state_dict(end)
    loader.set_epoch(1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # epoch 0 was finished: nothing to say
        assert sum(1 for _ in loader) == n


def test_a_sampler_of_ones_own(packed: Path) -> None:
    ds = GsxFrameDataset(packed, streams=["action"])

    def loader() -> NumpyLoader:
        return NumpyLoader(ds, 4, num_workers=0, sampler=list(range(0, 60, 2)))

    whole = _copy(iter(loader()))
    first = loader()
    list(itertools.islice(first, 3))
    again = loader()
    again.load_state_dict(first.state_dict())
    _same(_copy(iter(again)), whole[3:])


def test_device_loader_needs_a_loader_of_ours(packed: Path) -> None:
    torch = pytest.importorskip("torch")
    from gripstream.loader import DeviceLoader, GsxTorchDataset

    ds = GsxTorchDataset(packed, streams=["action"])
    plain = DeviceLoader(torch.utils.data.DataLoader(ds, 8), ds, "cpu")
    assert len(list(plain)) == len(plain)
    with pytest.raises(TypeError, match="cannot save its place"):
        plain.state_dict()


# -- torch's random numbers -----------------------------------------------------------------------


def test_global_shuffle_passes_over_epochs(packed: Path) -> None:
    """In one process "global" draws every epoch's order after the one before."""
    pytest.importorskip("torch")
    from gripstream.loader import GsxTorchDataset, make_dataloader

    ds = GsxTorchDataset(packed, streams=["action"])
    make = lambda: make_dataloader(ds, 8, "global", num_workers=0)  # noqa: E731
    whole, orders, states = make(), [], []
    for epoch in range(4):
        whole.set_epoch(epoch)
        orders.append(_copy(iter(whole)))
        states.append(whole.state_dict())
    again = make()
    again.load_state_dict(states[0])  # saved at the end of epoch 0
    again.set_epoch(1)
    assert _through_json(again.state_dict())["batches"] == 0
    _same(_copy(iter(again)), orders[1])
    again.load_state_dict(states[1])
    again.set_epoch(3)
    third = again.state_dict()
    _same(_copy(iter(again)), orders[3])
    again.load_state_dict(third)
    _same(_copy(iter(again)), orders[3])


@pytest.mark.parametrize("workers", [0, 1])
def test_loading_leaves_the_global_generator_alone(packed: Path, workers: int) -> None:
    """Otherwise a resumed run would train with other noise than an unbroken one."""
    torch = pytest.importorskip("torch")
    from gripstream.loader import GsxTorchDataset, make_dataloader

    ds = GsxTorchDataset(packed, streams=["action"])
    for shuffle in SHUFFLES if workers == 0 else ["interleave"]:
        loader = make_dataloader(ds, 8, shuffle, num_workers=workers)
        torch.manual_seed(0)
        before = torch.get_rng_state()
        for _ in range(2):
            assert len(list(loader)) == len(loader)
        assert torch.equal(torch.get_rng_state(), before)


def test_jax_prefetch_does_not_count(packed: Path) -> None:
    pytest.importorskip("jax")
    from gripstream.loader.jax import prefetch_to_device

    ds = GsxFrameDataset(packed, streams=["action"])
    whole = _copy(prefetch_to_device(NumpyLoader(ds, 8, num_workers=0)))
    batches = prefetch_to_device(NumpyLoader(ds, 8, num_workers=0), size=3)
    _same(_copy(itertools.islice(batches, 4)), whole[:4])
    state = batches.state_dict()
    assert state["batches"] == 4
    loader = NumpyLoader(ds, 8, num_workers=0)
    loader.load_state_dict(state)
    rest = prefetch_to_device(loader, size=3)
    _same(_copy(rest), whole[4:])
    assert rest.state_dict()["batches"] == len(whole)
    with pytest.raises(TypeError, match="no state"):
        prefetch_to_device(iter(whole)).state_dict()


# -- training ------------------------------------------------------------------------------------


@pytest.mark.parametrize("shuffle", ["global", "interleave"])
def test_a_stopped_run_repeats_the_loss_curve(packed: Path, tmp_path: Path, shuffle: str) -> None:
    """The examples' `save_resume` and `load_resume`, over the end of an epoch."""
    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    try:
        from data import load, load_resume, open_log, save_resume
    finally:
        sys.path.pop(0)

    def run(steps: int, stop: int | None, name: str) -> list[float]:
        """Steps up to `stop` (a crash), or all of them; carries on from a checkpoint."""
        delta = {"observation.state": [0.0], "action": [0.0, 0.1]}
        batches, _, _ = load(f"gsx:{packed}", delta, 8, 0, seed=2, shuffle=shuffle)
        torch.manual_seed(0)
        model = torch.nn.Linear(7, 14)
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        parts = {"model": model, "optimizer": opt, "batches": batches}
        ckpt, first = tmp_path / f"{name}.resume", 1
        if ckpt.exists():
            first = load_resume(ckpt, parts) + 1
        log = open_log(tmp_path / f"{name}.jsonl", first)
        for step in range(first, (stop or steps) + 1):
            b = next(batches)
            x = b["observation.state"].flatten(1).float()
            y = b["action"].flatten(1).float()
            loss = ((model(x + 0.1 * torch.randn_like(x)) - y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            log.write(json.dumps({"step": step, "loss": float(loss.detach())}) + "\n")
            if step % 5 == 0:
                log.flush()
                save_resume(ckpt, step, parts)
        log.close()
        lines = [json.loads(x) for x in (tmp_path / f"{name}.jsonl").read_text().splitlines()]
        assert [x["step"] for x in lines] == list(range(1, len(lines) + 1))
        return [x["loss"] for x in lines]

    whole = run(32, None, "whole")  # an epoch has 12 batches
    run(32, 8, "cut")
    run(32, 23, "cut")
    assert run(32, None, "cut") == whole

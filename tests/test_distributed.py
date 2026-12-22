"""Splitting data across ranks for multi-GPU training, and a real 2-process DDP run on CPU."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.loader.distributed import dist_info, resolve_replicas, set_epoch
from gripstream.loader.sampling import (
    BlockSampler,
    ChunkBatchSampler,
    FrameIndex,
    RandomSampler,
    SequentialSampler,
    segment_batches,
)

LENGTHS = [23, 7, 41, 12, 30, 5, 18, 26, 9]  # uneven on purpose


class _Fake:
    """Just enough of a frame dataset for the samplers."""

    def __init__(self, lengths: list[int] = LENGTHS) -> None:
        self.index = FrameIndex(lengths)
        self.cache_bytes = 10_000
        self.video_decode = "worker"
        self.device_cache_bytes = 50_000

    def __len__(self) -> int:
        return len(self.index)

    def video_segment(self) -> tuple[int, int]:
        return 5, 1000


@pytest.fixture
def no_dist_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(k, raising=False)


def test_dist_info_reads_torchrun_env(monkeypatch: pytest.MonkeyPatch, no_dist_env: None) -> None:
    assert dist_info().world_size == 1 and dist_info().is_main
    assert resolve_replicas(None, None) == (1, 0)
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "1")
    info = dist_info()
    assert (info.rank, info.world_size, info.local_rank) == (3, 4, 1)
    assert info.distributed and not info.is_main
    assert resolve_replicas(None, None) == (4, 3)
    assert resolve_replicas(8, None) == (8, 3)  # explicit size wins, rank from the env
    assert resolve_replicas(1, 0) == (1, 0)  # explicit values opt out of splitting
    with pytest.raises(ValueError):
        resolve_replicas(2, 2)


@pytest.mark.parametrize("world", [2, 3, 4])
def test_index_samplers_split_evenly(world: int) -> None:
    ds = _Fake()
    n = len(ds)
    for make in (
        lambda r: BlockSampler(ds, 2, seed=5, num_replicas=world, rank=r),
        lambda r: RandomSampler(ds, seed=5, num_replicas=world, rank=r),
        lambda r: SequentialSampler(ds, num_replicas=world, rank=r, drop_last=True),
    ):
        parts = []
        for r in range(world):
            s = make(r)
            s.set_epoch(2)
            got = list(s)
            assert len(got) == len(s) == n // world
            parts.append(set(got))
        union = set().union(*parts)
        assert sum(len(p) for p in parts) == len(union)  # disjoint
        assert len(union) == n - n % world


def _batch_counts(parts: list[list[int]], batch_size: int) -> set[int]:
    return {-(-len(p) // batch_size) for p in parts}


@pytest.mark.parametrize("world", [2, 3, 4, 8])
@pytest.mark.parametrize("batch_size", [1, 4, 7])
def test_without_drop_last_every_sample_is_used_exactly_once(world: int, batch_size: int) -> None:
    """The M28 bar: across the ranks of one epoch every sample appears once, and every rank
    makes the same number of batches."""
    for n_total in (len(_Fake()), 64, 65, 97):
        lengths = [n_total // 3, n_total // 3, n_total - 2 * (n_total // 3)]
        ds = _Fake(lengths)
        n = len(ds)
        makers = (
            lambda r, ds=ds: BlockSampler(ds, 2, 5, world, r, batch_size, drop_last=False),
            lambda r, ds=ds: RandomSampler(ds, 5, world, r, batch_size, drop_last=False),
            lambda r, ds=ds: SequentialSampler(ds, world, r, batch_size),
        )
        per_rank = -(-n // world)
        rounds = -(-per_rank // batch_size)  # batches per rank
        tail = n - world * (rounds - 1) * batch_size  # samples in the last round
        for make in makers:
            parts = [list(make(r)) for r in range(world)]
            assert len(_batch_counts(parts, batch_size)) == 1
            flat = [i for p in parts for i in p]
            assert set(flat) == set(range(n))
            extra = len(flat) - n  # repeats only when the last round has fewer samples than ranks
            assert extra == (0 if tail >= world else world - tail), (n, world, batch_size)


def test_sequential_slices_are_contiguous() -> None:
    ds = _Fake()
    parts = [list(SequentialSampler(ds, 3, r, batch_size=4)) for r in range(3)]
    assert [i for p in parts for i in p] == list(range(len(ds)))


def test_random_sampler_changes_with_epoch_and_agrees_across_ranks() -> None:
    ds = _Fake()
    a = RandomSampler(ds, seed=1, num_replicas=2, rank=0)
    b = RandomSampler(ds, seed=1, num_replicas=2, rank=1)
    e0 = list(a)
    a.set_epoch(1)
    assert list(a) != e0
    b.set_epoch(1)
    assert not set(a) & set(b)


@pytest.mark.parametrize("drop_last", [True, False])
@pytest.mark.parametrize("lanes", [1, 3])
def test_chunk_sampler_count_matches_batches(drop_last: bool, lanes: int) -> None:
    ds = _Fake()
    for seed in range(4):
        for epoch in range(3):
            s = ChunkBatchSampler(ds, 4, lanes, pool_segments=2, seed=seed, drop_last=drop_last)
            s.set_epoch(epoch)
            assert len(s) == len(list(s))
            rng = np.random.default_rng((seed, epoch))
            ref = segment_batches(ds.index, None, 5, 2, lanes, 4, rng, drop_last)
            assert list(s) == list(ref)


@pytest.mark.parametrize("world", [2, 3, 4])
@pytest.mark.parametrize("drop_last", [True, False])
def test_chunk_sampler_gives_every_rank_the_same_batch_count(world: int, drop_last: bool) -> None:
    ds = _Fake()
    for epoch in range(5):
        per_rank = []
        for r in range(world):
            s = ChunkBatchSampler(
                ds, 4, 2, pool_segments=3, seed=7, drop_last=drop_last, num_replicas=world, rank=r
            )
            s.set_epoch(epoch)
            batches = list(s)
            assert len(batches) == len(s)
            per_rank.append(batches)
        assert len({len(b) for b in per_rank}) == 1, [len(b) for b in per_rank]
        flat = [i for batches in per_rank for b in batches for i in b]
        assert len(flat) == len(set(flat))  # no sample twice, within or across ranks
        if not drop_last:
            assert set(flat) == set(range(len(ds)))  # every sample exactly once
        assert all(b for batches in per_rank for b in batches)


def test_chunk_sampler_needs_an_episode_per_rank() -> None:
    with pytest.raises(ValueError, match="episodes"):
        ChunkBatchSampler(_Fake([10, 10]), 4, 1, num_replicas=3, rank=0)


def test_chunk_sampler_device_mode_uses_one_lane() -> None:
    ds = _Fake()
    ds.video_decode = "device"
    s = ChunkBatchSampler(ds, 4, num_workers=4)
    assert s.lanes == 1
    assert s.pool_segments == int(ds.device_cache_bytes * 0.8) // 1000


@pytest.fixture
def packed(tmp_path: Path) -> Path:
    from gripstream.format import PackOptions, pack
    from gripstream.testing import make_episode

    root = tmp_path / "gsx"
    eps = [
        make_episode(i, num_frames=n, fps=10.0, image_size=(32, 32))
        for i, n in enumerate([24, 9, 31, 15, 20])
    ]
    pack(eps, root, PackOptions(profile="random_access"))
    return root


def test_loaders_split_under_torchrun_env(
    packed: Path, monkeypatch: pytest.MonkeyPatch, no_dist_env: None
) -> None:
    pytest.importorskip("torch")
    from gripstream.loader import GsxFrameDataset, GsxTorchDataset, NumpyLoader, make_dataloader

    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    ds = GsxTorchDataset(packed)
    for shuffle in ("block", "global", None):
        dl = make_dataloader(ds, batch_size=4, shuffle=shuffle, num_workers=0)
        assert (dl.sampler.num_replicas, dl.sampler.rank) == (2, 1), shuffle
    dl = make_dataloader(ds, batch_size=4, shuffle="chunk", num_workers=0)
    assert (dl.batch_sampler.num_replicas, dl.batch_sampler.rank) == (2, 1)
    one = make_dataloader(ds, batch_size=4, shuffle="global", num_workers=0, num_replicas=1)
    assert len(one.sampler) == len(ds)

    nds = GsxFrameDataset(packed)
    for shuffle in ("block", "global", None):
        nl = NumpyLoader(nds, batch_size=4, shuffle=shuffle, num_workers=0)
        assert (nl.sampler.num_replicas, nl.sampler.rank) == (2, 1)  # type: ignore[union-attr]


def test_set_epoch_reaches_the_sampler(packed: Path, no_dist_env: None) -> None:
    pytest.importorskip("torch")
    from gripstream.loader import GsxTorchDataset, make_dataloader

    ds = GsxTorchDataset(packed)
    for shuffle, attr in (("block", "sampler"), ("chunk", "batch_sampler")):
        dl = make_dataloader(ds, batch_size=4, shuffle=shuffle, num_workers=0)
        set_epoch(dl, 3)
        assert getattr(dl, attr).epoch == 3
    dl = make_dataloader(ds, batch_size=4, shuffle="block", num_workers=0, device="cpu")
    set_epoch(dl, 4)
    assert dl.sampler.epoch == 4


DDP_SCRIPT = textwrap.dedent(
    """
    import hashlib, json, sys
    import torch
    from torch.nn.parallel import DistributedDataParallel as DDP
    from gripstream.loader import (
        GsxTorchDataset, destroy_distributed, init_distributed, make_dataloader, set_epoch,
    )


    def main():
        root, out = sys.argv[1], sys.argv[2]
        info = init_distributed(timeout_s=60)
        result = {"rank": info.rank, "world": info.world_size}
        configs = (
            ("chunk", "chunk", "device", False),
            ("global", "global", "worker", True),
            ("block", "block", "worker", False),
        )
        for name, shuffle, decode, drop_last in configs:
            ds = GsxTorchDataset(root, chunk_len=4, video_decode=decode)
            kw = {"device": "cpu"} if decode == "device" else {}
            loader = make_dataloader(
                ds, batch_size=4, shuffle=shuffle, num_workers=0, seed=3, drop_last=drop_last, **kw
            )
            torch.manual_seed(0)
            model = DDP(torch.nn.Linear(8, 28))
            opt = torch.optim.SGD(model.parameters(), lr=0.1)
            seen, steps = [], 0
            for epoch in range(2):
                set_epoch(loader, epoch)
                for b in loader:
                    img = b["observation.images.cam0"].mean(dim=(1, 2, 3))[:, None]
                    x = torch.cat([b["observation.state"], img], dim=1)
                    loss = ((model(x) - b["action"].flatten(1)) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    steps += 1
                    seen += [f"{epoch}:{e}:{f}" for e, f in zip(b["episode_index"].tolist(),
                                                                b["frame_index"].tolist())]
            digest = hashlib.sha256()
            for t in model.module.state_dict().values():
                digest.update(t.detach().numpy().tobytes())
            result[name] = {"steps": steps, "seen": seen, "params": digest.hexdigest()}
        with open(f"{out}/rank{info.rank}.json", "w") as f:
            json.dump(result, f)
        destroy_distributed()


    if __name__ == "__main__":
        main()
    """
)


def test_torchrun_ddp_on_cpu(packed: Path, tmp_path: Path) -> None:
    """Two processes under torchrun with the gloo backend: each loader splits the data on its
    own, both ranks take the same number of steps (or DDP would hang), the weights stay in
    sync, no sample goes to both ranks, and with drop_last=False every sample is used exactly
    once per epoch. Covers the chunk sampler with device-side decoding, block and global."""
    pytest.importorskip("torch")
    script = tmp_path / "ddp_train.py"
    script.write_text(DDP_SCRIPT)
    out = tmp_path / "out"
    out.mkdir()
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "2"]
    r = subprocess.run(
        [*cmd, str(script), str(packed), str(out)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    ranks: list[dict[str, Any]] = [json.loads((out / f"rank{i}.json").read_text()) for i in (0, 1)]
    assert [x["world"] for x in ranks] == [2, 2]
    total = 24 + 9 + 31 + 15 + 20
    for name, exact in (("chunk", True), ("global", False), ("block", True)):
        a, b = ranks[0][name], ranks[1][name]
        assert a["steps"] == b["steps"] > 0
        assert a["params"] == b["params"]  # DDP kept the replicas identical
        for epoch in ("0:", "1:"):
            seen = [s for s in a["seen"] + b["seen"] if s.startswith(epoch)]
            assert len(seen) == len(set(seen)), name  # no sample twice in an epoch
            if exact:
                assert len(seen) == total, name  # every sample exactly once

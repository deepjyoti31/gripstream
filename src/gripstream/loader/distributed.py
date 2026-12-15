"""Multi-GPU and multi-node training helpers: who am I, and splitting data across ranks.

`dist_info()` and `resolve_replicas()` need no framework. `init_distributed()` and
`destroy_distributed()` import PyTorch when called.

Launch with `torchrun` (one process per GPU)::

    torchrun --nproc-per-node 8 train.py

Every loader in `gripstream.loader` then splits its samples across the processes on its own:
`make_dataloader` and `NumpyLoader` read the rank and world size from `torch.distributed` (or
from torchrun's environment variables) when `num_replicas` and `rank` are left unset.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DistInfo:
    """This process's place in a distributed run.

    rank: global process index, 0 to `world_size - 1`.
    world_size: number of processes in the run.
    local_rank: process index on this machine (the GPU to use).
    local_world_size: processes on this machine.
    """

    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    local_world_size: int = 1

    @property
    def is_main(self) -> bool:
        """True on rank 0, the process that should log and save."""
        return self.rank == 0

    @property
    def distributed(self) -> bool:
        return self.world_size > 1


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "")
    return int(value) if value.strip().lstrip("-").isdigit() else default


def dist_info() -> DistInfo:
    """Rank and world size of this process.

    Taken from `torch.distributed` when a process group is running, else from the variables
    `torchrun` sets (`RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `LOCAL_WORLD_SIZE`), else a single
    process. PyTorch is only consulted if it is already imported.
    """
    rank = _env_int("RANK", 0)
    world = _env_int("WORLD_SIZE", 1)
    local_rank = _env_int("LOCAL_RANK", 0)
    local_world = _env_int("LOCAL_WORLD_SIZE", world if world > 1 else 1)
    torch = sys.modules.get("torch")
    if torch is not None:
        dist: Any = getattr(torch, "distributed", None)
        if dist is not None and dist.is_available() and dist.is_initialized():
            rank, world = int(dist.get_rank()), int(dist.get_world_size())
    return DistInfo(rank, world, local_rank, local_world)


def resolve_replicas(num_replicas: int | None, rank: int | None) -> tuple[int, int]:
    """(num_replicas, rank) for a sampler: given values win, unset ones come from
    `dist_info()`. A single process, or `num_replicas=1`, gives (1, 0)."""
    if num_replicas is None or rank is None:
        info = dist_info()
        num_replicas = info.world_size if num_replicas is None else num_replicas
        if rank is None:
            rank = 0 if num_replicas == 1 else info.rank
    if num_replicas < 1 or not 0 <= rank < num_replicas:
        raise ValueError(f"need num_replicas >= 1 and 0 <= rank < num_replicas, got {rank}")
    return num_replicas, rank


def init_distributed(backend: str | None = None, timeout_s: float | None = None) -> DistInfo:
    """Start the `torch.distributed` process group when launched by `torchrun`.

    Picks "nccl" when CUDA is available, else "gloo" (CPU), and makes `cuda:<local_rank>` the
    current device. Does nothing in a single-process run or when a group already exists.
    Returns `dist_info()`.
    """
    import datetime
    import inspect

    import torch
    import torch.distributed as dist

    info = dist_info()
    if not info.distributed or not dist.is_available() or dist.is_initialized():
        return info
    cuda = torch.cuda.is_available()
    if backend is None:
        backend = "nccl" if cuda else "gloo"
    kwargs: dict[str, Any] = {}
    if timeout_s is not None:
        kwargs["timeout"] = datetime.timedelta(seconds=timeout_s)
    if cuda and backend == "nccl":
        device = torch.device("cuda", info.local_rank % torch.cuda.device_count())
        torch.cuda.set_device(device)
        if "device_id" in inspect.signature(dist.init_process_group).parameters:
            kwargs["device_id"] = device  # binds NCCL to this GPU up front (torch >= 2.3)
    dist.init_process_group(backend=backend, **kwargs)
    return dist_info()


def destroy_distributed() -> None:
    """Tear down the process group started by `init_distributed`, if any."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    dist: Any = torch.distributed
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def set_epoch(loader: Any, epoch: int) -> None:
    """Reshuffle for a new epoch: calls `set_epoch` on the loader itself or on its sampler and
    batch sampler, whichever have it. Works for `make_dataloader`'s DataLoader, `NumpyLoader`
    and `DeviceLoader`. Every rank must pass the same epoch."""
    if hasattr(loader, "set_epoch"):
        loader.set_epoch(epoch)
        return
    seen: set[int] = set()
    for attr in ("sampler", "batch_sampler"):
        s = getattr(loader, attr, None)
        while s is not None and id(s) not in seen:
            seen.add(id(s))
            if hasattr(s, "set_epoch"):
                s.set_epoch(epoch)
                break
            s = getattr(s, "sampler", None)  # torch's BatchSampler wraps our sampler

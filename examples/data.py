"""Batches for the training examples, from a packed gripstream dataset or, for comparison
runs, from LeRobot's own `LeRobotDataset`.

    gsx:PATH        a folder written by `gripstream pack` (needs gripstream[torch,video])
    lerobot:PATH    a local LeRobot v3 dataset folder (needs lerobot)

Both give the same keys and layout, so the policies cannot tell them apart.

Under `torchrun` every helper here works per process: `load` gives each rank its own share of
the samples, `ddp` wraps a model for DistributedDataParallel and `rank_mean` averages a number
over ranks for logging. `save_resume` and `load_resume` stop a run and carry on where it was,
in the middle of an epoch too.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

import torch


class Batches(Iterator[dict[str, Any]]):
    """Endless batches of a loader, reshuffled every epoch. `state_dict` is the place in the
    data after the last batch given; empty for LeRobot's loader, which starts over."""

    def __init__(self, loader: Any) -> None:
        self.loader = loader
        self.epoch = 0
        self._pass: Iterator[dict[str, Any]] | None = None

    def __next__(self) -> dict[str, Any]:
        from gripstream.loader.distributed import set_epoch

        while True:
            if self._pass is None:
                set_epoch(self.loader, self.epoch)
                self._pass = iter(self.loader)
            batch = next(self._pass, None)
            if batch is not None:
                return batch
            self._pass = None
            self.epoch += 1

    def state_dict(self) -> dict[str, Any]:
        return self.loader.state_dict() if hasattr(self.loader, "state_dict") else {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state:
            self.loader.load_state_dict(state)
            self.epoch = self.loader.epoch
            self._pass = None


def save_resume(path: Path, step: int, parts: dict[str, Any]) -> None:
    """Write what a restarted run needs to carry on after `step`: the state of every part (model,
    optimiser, batches, ...) and the random state of every rank. All ranks must call it."""
    rng: Any = [torch.get_rng_state()]
    if torch.cuda.is_available():
        rng.append(torch.cuda.get_rng_state())
    ranks, main = [rng], True
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        ranks = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(ranks, rng)
        main = torch.distributed.get_rank() == 0
    if main:
        tmp = path.with_name(path.name + ".tmp")
        states = {k: v.state_dict() for k, v in parts.items()}
        torch.save({"step": step, "rng": ranks, "parts": states}, tmp)
        tmp.replace(path)


def load_resume(path: Path, parts: dict[str, Any]) -> int:
    """Put every part back as `save_resume` found it; returns the step it was called after."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    for name, part in parts.items():
        part.load_state_dict(saved["parts"][name])
    rank = 0
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
    rng = saved["rng"][rank]
    torch.set_rng_state(rng[0])
    if len(rng) > 1 and torch.cuda.is_available():
        torch.cuda.set_rng_state(rng[1])
    return int(saved["step"])


def open_log(path: Path, first: int) -> IO[str]:
    """The JSON lines log of a run that starts at step `first`. Lines an earlier run wrote for
    steps that are done again are dropped."""
    kept = []
    if first > 1 and path.exists():
        for line in path.read_text().splitlines(keepends=True):
            if line.endswith("\n") and json.loads(line)["step"] < first:
                kept.append(line)
    log = path.open("w")
    log.writelines(kept)
    return log


def load(
    source: str,
    delta: dict[str, list[float]],
    batch_size: int,
    num_workers: int = 2,
    seed: int = 0,
    episodes: list[int] | None = None,
    device: str | None = None,
    video_decode: str = "worker",
    shuffle: str = "global",
) -> tuple[Batches, dict[str, tuple[list[float], list[float]]], float]:
    """(endless `Batches`, {stream: (min, max)}, fps) for `source`.

    delta: LeRobot-style `{stream: [seconds offsets]}`; offsets are in frames / fps, and the
        caller builds them from `fps` (use `probe_fps` first).
    device, video_decode: for `gsx:` sources, batches arrive on `device`, prefetched by a
        background thread; `video_decode="device"` also decodes the cameras there (NVDEC).
    shuffle: sample order for `gsx:` sources ("global" matches LeRobot's loader;
        "interleave" is gripstream's default, see `make_dataloader`).
    Under torchrun each rank gets its own share of the samples.
    """
    kind, _, path = source.partition(":")
    if kind == "gsx":
        from gripstream.loader.torch import GsxTorchDataset, make_dataloader

        ds = GsxTorchDataset(
            path,
            delta_timestamps=delta,
            streams=list(delta),
            episodes=episodes,
            video_decode=video_decode,
        )
        # workers send uint8 frames; they become float in [0, 1] on `device` (or on the CPU
        # after collation when no device is given)
        dl: Any = make_dataloader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            seed=seed,
            device=device,
        )
        stats = json.loads((Path(path) / "norm_stats.json").read_text())
        mm = {k: (v["min"], v["max"]) for k, v in stats.items()}
        return Batches(dl), mm, probe_fps(source)
    if kind == "lerobot":
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        info = json.loads((Path(path) / "meta" / "info.json").read_text())
        repo = f"local/{Path(path).name}"
        lds = LeRobotDataset(repo, root=path, delta_timestamps=delta, episodes=episodes)
        gen = torch.Generator().manual_seed(seed)
        sampler = None
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            sampler = torch.utils.data.DistributedSampler(lds, seed=seed, drop_last=True)
        dl = torch.utils.data.DataLoader(
            lds,
            batch_size=batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            generator=gen,
            num_workers=num_workers,
            drop_last=True,
            persistent_workers=num_workers > 0,
            multiprocessing_context="spawn" if num_workers > 0 else None,
        )
        mm = {
            k: (v["min"], v["max"]) for k, v in lds.meta.stats.items() if k in delta and "min" in v
        }
        mm = {k: (_flat(lo), _flat(hi)) for k, (lo, hi) in mm.items()}
        return Batches(dl), mm, float(info["fps"])
    raise ValueError(f"unknown source {source!r}: use gsx:PATH or lerobot:PATH")


def save_preprocessor(
    source: str, delta: dict[str, list[float]], checkpoint: Path, n_action_steps: int | None = None
) -> Path | None:
    """Write `<checkpoint>.preprocessor.json`: the loader settings of this run as a
    `gripstream.deploy.Preprocessor`, so the policy runs on a robot with the same inputs."""
    kind, _, path = source.partition(":")
    if kind != "gsx":
        return None
    from gripstream.deploy import Preprocessor

    pre = Preprocessor.from_dataset(
        path, delta_timestamps=delta, streams=list(delta), n_action_steps=n_action_steps
    )
    return pre.save(checkpoint.with_suffix(".preprocessor.json"))


def _flat(x: Any) -> list[float]:
    return [float(v) for v in torch.as_tensor(x).flatten()]


def probe_fps(source: str) -> float:
    kind, _, path = source.partition(":")
    if kind == "gsx":
        m = json.loads((Path(path) / "manifest.json").read_text())
        s = m["streams"]
        fps = float(s["action" if "action" in s else next(iter(s))]["rate_hz"])
        return float(round(fps)) if abs(fps - round(fps)) < 1e-3 else fps
    if kind == "lerobot":
        return float(json.loads((Path(path) / "meta" / "info.json").read_text())["fps"])
    raise ValueError(f"unknown source {source!r}: use gsx:PATH or lerobot:PATH")


def camera_key(source: str, wanted: str | None = None) -> str:
    """The camera stream to train on: `wanted`, else the first camera."""
    kind, _, path = source.partition(":")
    if kind == "gsx":
        m = json.loads((Path(path) / "manifest.json").read_text())
        cams = [k for k, s in m["streams"].items() if s["kind"] == "camera"]
    else:
        info = json.loads((Path(path) / "meta" / "info.json").read_text())
        cams = [k for k, f in info["features"].items() if f["dtype"] in ("image", "video")]
    if wanted:
        if wanted not in cams:
            raise ValueError(f"no camera {wanted!r}; cameras: {cams}")
        return wanted
    if not cams:
        raise ValueError("dataset has no camera")
    return cams[0]


def ddp(model: torch.nn.Module, device: str) -> torch.nn.Module:
    """`model` wrapped in DistributedDataParallel when a process group is running, else as is."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return model
    ids = [torch.device(device).index] if device.startswith("cuda") else None
    return torch.nn.parallel.DistributedDataParallel(model, device_ids=ids)


def rank_mean(value: float, device: str) -> float:
    """Mean of `value` over all ranks (the value itself in a single process)."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return value
    t = torch.tensor([value], dtype=torch.float64, device=device)
    torch.distributed.all_reduce(t)
    return float(t.item()) / torch.distributed.get_world_size()


class LossOf(torch.nn.Module):
    """Makes `policy.loss(batch)` the module's forward, so DistributedDataParallel (which hooks
    `forward`) synchronises its gradients."""

    def __init__(self, policy: torch.nn.Module) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, batch: dict[str, Any]) -> Any:
        return self.policy.loss(batch)  # type: ignore[operator]

"""Batches for the training examples, from a packed gripstream dataset or, for comparison
runs, from LeRobot's own `LeRobotDataset`.

    gsx:PATH        a folder written by `gripstream pack` (needs gripstream[torch,video])
    lerobot:PATH    a local LeRobot v3 dataset folder (needs lerobot)

Both give the same keys and layout, so the policies cannot tell them apart.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch


def _loop(dl: Any) -> Iterator[dict[str, Any]]:
    """Endless batches; reshuffles every epoch."""
    epoch = 0
    while True:
        sampler = getattr(dl, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        yield from dl
        epoch += 1


def load(
    source: str,
    delta: dict[str, list[float]],
    batch_size: int,
    num_workers: int = 2,
    seed: int = 0,
    episodes: list[int] | None = None,
) -> tuple[Iterator[dict[str, Any]], dict[str, tuple[list[float], list[float]]], float]:
    """(endless batch iterator, {stream: (min, max)}, fps) for `source`.

    delta: LeRobot-style `{stream: [seconds offsets]}`; offsets are in frames / fps, and the
        caller builds them from `fps` (use `probe_fps` first).
    """
    kind, _, path = source.partition(":")
    if kind == "gsx":
        from gripstream.loader.torch import GsxTorchDataset, make_dataloader

        ds = GsxTorchDataset(path, delta_timestamps=delta, streams=list(delta), episodes=episodes)
        dl = make_dataloader(
            ds, batch_size=batch_size, shuffle="global", num_workers=num_workers, seed=seed
        )
        stats = json.loads((Path(path) / "norm_stats.json").read_text())
        mm = {k: (v["min"], v["max"]) for k, v in stats.items()}
        return _loop(dl), mm, probe_fps(source)
    if kind == "lerobot":
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        info = json.loads((Path(path) / "meta" / "info.json").read_text())
        repo = f"local/{Path(path).name}"
        lds = LeRobotDataset(repo, root=path, delta_timestamps=delta, episodes=episodes)
        gen = torch.Generator().manual_seed(seed)
        dl = torch.utils.data.DataLoader(
            lds,
            batch_size=batch_size,
            shuffle=True,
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
        return _loop(dl), mm, float(info["fps"])
    raise ValueError(f"unknown source {source!r}: use gsx:PATH or lerobot:PATH")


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

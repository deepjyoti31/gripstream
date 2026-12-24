"""A small behaviour-cloning probe policy, trained on the dataset itself, for influence scores.

`gripstream influence` needs a policy whose held-out loss the episodes affect. When you do not
bring your own (see `gripstream.influence.target`), it trains this probe: a small CNN on one
camera (downscaled, 32x32 by default) plus the robot state, predicting the next `horizon`
actions, with mean-squared error on standardised actions. It trains in a minute or two on a
CPU, and bad demonstrations (wrong, late or noisy actions) disagree with the rest of the data
in the same way for the probe as for a large policy, which is what influence measures.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.influence.core import (
    CheckpointScores,
    adam_preconditioner,
    loss_term,
    standardize,
    tracin,
)


@dataclass
class ProbeConfig:
    horizon: int = 8  # actions predicted per sample
    image_size: int = 32  # camera frames are resized to this square (0: no camera)
    camera: str | None = None  # default: the first camera stream
    hidden: int = 256
    steps: int = 1500
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    checkpoints: int = 3  # evenly spaced through training, the last at the end
    samples_per_episode: int = 64  # samples whose gradient stands for an episode
    heldout_samples: int = 4096
    max_frames_per_episode: int | None = None  # subsample long episodes when loading
    seed: int = 0
    threads: int = 0  # torch CPU threads (0: default)


Scale = tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]  # mean and spread per column


@dataclass
class ProbeData:
    """Every sample of the dataset in memory: inputs and standardised action targets."""

    pos: npt.NDArray[np.int64]  # episode position of each sample
    state: npt.NDArray[np.float32]  # (N, D) standardised
    target: npt.NDArray[np.float32]  # (N, horizon * A) standardised
    image: npt.NDArray[np.uint8] | None  # (N, 3, S, S)
    camera: str | None = None
    state_streams: list[str] = field(default_factory=list)
    action_stream: str = "action"
    state_scale: Scale | None = None  # what `state` and `target` were standardised with
    target_scale: Scale | None = None

    def indices(self, positions: Iterable[int]) -> npt.NDArray[np.int64]:
        keep = np.isin(self.pos, np.fromiter(positions, dtype=np.int64))
        return np.nonzero(keep)[0]


def _resize(frames: npt.NDArray[np.uint8], size: int) -> npt.NDArray[np.uint8]:
    import torch
    import torch.nn.functional as F

    out = []
    for i in range(0, len(frames), 256):
        x = torch.from_numpy(np.ascontiguousarray(frames[i : i + 256])).permute(0, 3, 1, 2)
        y = F.interpolate(x.float(), size=(size, size), mode="bilinear", antialias=True)
        out.append(y.round().clamp(0, 255).to(torch.uint8).numpy())
    return np.concatenate(out) if out else np.zeros((0, 3, size, size), np.uint8)


def load_probe_data(
    root: str | Path,
    cfg: ProbeConfig,
    positions: Sequence[int] | None = None,
    like: ProbeData | None = None,
) -> ProbeData:
    """Read state, actions and (optionally) one camera of every episode into memory.

    `like` is the data the probe is trained on, when `root` is another dataset to test it with:
    the same streams are read (where `root` has them) and standardised with the mean and spread
    of `like`, since a probe is only right on the scale it was trained on.
    """
    from gripstream.format.reader import GsxDataset

    ds = GsxDataset(root)
    streams = ds.manifest["streams"]
    action: str | None = like.action_stream if like is not None else "action"
    if streams.get(action, {}).get("kind") != "action":
        action = next((n for n, s in streams.items() if s["kind"] == "action"), None)
    if action is None:
        raise ValueError(f"{root}: no action stream to predict")
    states = [n for n, s in sorted(streams.items()) if s["kind"] == "state"]
    if like is not None and set(like.state_streams) <= set(states):
        states = list(like.state_streams)
    cam = None
    if cfg.image_size:
        cams = [n for n, s in streams.items() if s["kind"] == "camera"]
        if like is not None and like.camera in cams:
            cams = [like.camera]
        cam = cfg.camera or (cams[0] if cams else None)
        if cam is not None and cam not in streams:
            raise ValueError(f"{root}: no camera stream {cam!r}")
    if not states and cam is None:
        raise ValueError(f"{root}: needs a state stream or a camera")
    rng = np.random.default_rng(cfg.seed)
    pos_l, st_l, tg_l, im_l = [], [], [], []
    for p in positions if positions is not None else range(ds.num_episodes):
        act = ds.read(p, action).astype(np.float32)
        act = act.reshape(act.shape[0], -1)
        n = act.shape[0]
        if n == 0:
            continue
        rows: npt.NDArray[np.int64] = np.arange(n, dtype=np.int64)
        if cfg.max_frames_per_episode and n > cfg.max_frames_per_episode:
            rows = np.sort(rng.choice(n, cfg.max_frames_per_episode, replace=False))
        idx = np.minimum(rows[:, None] + np.arange(cfg.horizon)[None, :], n - 1)
        tg_l.append(act[idx].reshape(len(rows), -1))
        t_act = ds.timestamps(p, action)[rows]
        if states:
            cols = []
            for s in states:
                v = ds.read(p, s).astype(np.float32)
                v = v.reshape(v.shape[0], -1)
                j = np.clip(np.searchsorted(ds.timestamps(p, s), t_act - 1e-6), 0, len(v) - 1)
                cols.append(v[j])
            st_l.append(np.concatenate(cols, axis=1))
        else:
            st_l.append(np.zeros((len(rows), 0), np.float32))
        if cam is not None:
            ts = ds.timestamps(p, cam)
            j = np.clip(np.searchsorted(ts, t_act - 1e-6), 0, len(ts) - 1)
            frames = ds.read(p, cam)
            im_l.append(_resize(frames[j], cfg.image_size))
        pos_l.append(np.full(len(rows), p, np.int64))
    if not pos_l:
        raise ValueError(f"{root}: no samples")
    state = np.concatenate(st_l)
    target = np.concatenate(tg_l)
    if like is None:
        state_scale, target_scale = _scale_of(state), _scale_of(target)
    else:
        state_scale = _same_columns(root, "state", state, like.state_scale)
        target_scale = _same_columns(root, "action", target, like.target_scale)
        if like.image is not None and cam is None:
            raise ValueError(f"{root}: no camera, but the probe is trained with {like.camera}")
    return ProbeData(
        pos=np.concatenate(pos_l),
        state=((state - state_scale[0]) / state_scale[1]).astype(np.float32),
        target=((target - target_scale[0]) / target_scale[1]).astype(np.float32),
        image=np.concatenate(im_l) if im_l else None,
        camera=cam,
        state_streams=states,
        action_stream=action,
        state_scale=state_scale,
        target_scale=target_scale,
    )


def _scale_of(x: npt.NDArray[np.float32]) -> Scale:
    sd = x.std(0, keepdims=True)
    # A column that never changes has no scale. Its spread of 1 keeps the values another dataset
    # has there as they are, instead of a thousand times larger.
    sd = np.where(sd > 1e-6, np.maximum(sd, 1e-3), 1.0).astype(np.float32)
    return x.mean(0, keepdims=True), sd


def _same_columns(
    root: str | Path, what: str, x: npt.NDArray[np.float32], scale: Scale | None
) -> Scale:
    if scale is None:
        raise ValueError("the training data must come from load_probe_data")
    got, want = x.shape[1], scale[0].shape[1]
    if got != want:
        raise ValueError(f"{root}: {got} {what} values per sample, {want} in the training data")
    return scale


def make_probe(data: ProbeData, cfg: ProbeConfig) -> Any:
    import torch
    from torch import nn

    class Probe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            feat = 0
            self.cnn: nn.Module | None = None
            if data.image is not None:
                self.cnn = nn.Sequential(
                    nn.Conv2d(3, 16, 5, stride=2, padding=2),
                    nn.ReLU(),
                    nn.Conv2d(16, 32, 3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(32, 32, 3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d(4),
                    nn.Flatten(),
                )
                feat = 32 * 16
            d = data.state.shape[1] + feat
            self.mlp = nn.Sequential(
                nn.Linear(d, cfg.hidden),
                nn.ReLU(),
                nn.Linear(cfg.hidden, cfg.hidden),
                nn.ReLU(),
                nn.Linear(cfg.hidden, data.target.shape[1]),
            )

        def forward(self, state: Any, image: Any = None) -> Any:
            parts = [state]
            if self.cnn is not None:
                parts.append(self.cnn(image.float() / 255.0 - 0.5))
            return self.mlp(torch.cat(parts, dim=1))

    torch.manual_seed(cfg.seed)
    return Probe()


def _batch(data: ProbeData, idx: npt.NDArray[np.int64]) -> dict[str, Any]:
    import torch

    b = {
        "state": torch.from_numpy(data.state[idx]),
        "target": torch.from_numpy(data.target[idx]),
    }
    if data.image is not None:
        b["image"] = torch.from_numpy(data.image[idx])
    return b


def probe_loss(model: Any, batch: dict[str, Any]) -> Any:
    pred = model(batch["state"], batch.get("image"))
    return ((pred - batch["target"]) ** 2).mean()


def train_probe(
    data: ProbeData, train_idx: npt.NDArray[np.int64], cfg: ProbeConfig
) -> tuple[Any, list[dict[str, Any]], list[float], list[Any]]:
    """Train from scratch on the samples `train_idx`; returns (model, checkpoint state dicts,
    learning rate at each checkpoint, Adam preconditioner at each checkpoint)."""
    import copy

    import torch

    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    model = make_probe(data, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed)
    k = max(1, cfg.checkpoints)
    marks = {int(round(cfg.steps * (i + 1) / k)) for i in range(k)}
    ckpts: list[dict[str, Any]] = []
    lrs: list[float] = []
    pres: list[Any] = []
    model.train()
    for step in range(1, cfg.steps + 1):
        idx = train_idx[rng.integers(0, len(train_idx), min(cfg.batch_size, len(train_idx)))]
        loss = probe_loss(model, _batch(data, idx))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in marks:
            ckpts.append(copy.deepcopy(model.state_dict()))
            lrs.append(float(opt.param_groups[0]["lr"]))
            pres.append(adam_preconditioner(model, opt))
    return model, ckpts, lrs, pres


def heldout_loss(model: Any, data: ProbeData, idx: npt.NDArray[np.int64]) -> float:
    import torch

    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(idx), 1024):
            part = idx[i : i + 1024]
            total += float(probe_loss(model, _batch(data, part))) * len(part)
            n += len(part)
    return total / max(n, 1)


def episode_batches(
    data: ProbeData, positions: Iterable[int], cfg: ProbeConfig
) -> Iterator[tuple[int, dict[str, Any]]]:
    rng = np.random.default_rng(cfg.seed + 1)
    for p in positions:
        idx = data.indices([p])
        if len(idx) > cfg.samples_per_episode:
            idx = np.sort(rng.choice(idx, cfg.samples_per_episode, replace=False))
        if len(idx):
            yield p, _batch(data, idx)


def heldout_batches(data: ProbeData, idx: npt.NDArray[np.int64], cfg: ProbeConfig) -> list[Any]:
    rng = np.random.default_rng(cfg.seed + 2)
    if len(idx) > cfg.heldout_samples:
        idx = np.sort(rng.choice(idx, cfg.heldout_samples, replace=False))
    return [_batch(data, idx[i : i + 512]) for i in range(0, len(idx), 512)]


@dataclass
class FoldResult:
    train: list[int]
    heldout: list[int]
    raw: dict[int, float]
    loss_raw: dict[int, float]
    checkpoints: list[CheckpointScores]
    heldout_loss: float
    final_loss: dict[int, float]
    model: Any = None
    weights: list[float] = field(default_factory=list)
    oof_loss: dict[int, float] = field(default_factory=dict)


def score_fold(
    data: ProbeData,
    train: Sequence[int],
    heldout: Sequence[int],
    cfg: ProbeConfig,
    method: str = "combined",
    heldout_data: ProbeData | None = None,
    precondition: bool = False,
) -> FoldResult:
    """Train the probe on `train` episodes and score them against the `heldout` episodes
    (of `heldout_data` when given, else of `data`). `precondition` uses Adam's update
    direction instead of the plain gradient (an SGD view)."""
    import torch

    hd = heldout_data or data
    tr_idx = data.indices(train)
    ho_idx = hd.indices(heldout)
    if not len(tr_idx) or not len(ho_idx):
        raise ValueError("empty training or held-out set")
    model, ckpts, lrs, pres = train_probe(data, tr_idx, cfg)
    raw, per = tracin(
        model,
        ckpts,
        probe_loss,
        lambda: episode_batches(data, train, cfg),
        lambda: heldout_batches(hd, ho_idx, cfg),
        weights=lrs,
        method="cosine" if method == "cosine" else "tracin",
        preconditioners=pres if precondition else None,
    )
    loss_raw: dict[int, float] = {}
    if method in ("combined", "loss"):
        loss_raw = loss_term(
            model, ckpts, lrs, probe_loss, lambda: episode_batches(data, train, cfg)
        )
    model.load_state_dict(ckpts[-1])
    model.eval()
    final_loss = {}
    with torch.no_grad():
        for p in train:
            idx = data.indices([p])
            if len(idx):
                final_loss[p] = float(probe_loss(model, _batch(data, idx)))
    oof_loss = {}
    if heldout_data is None and method in ("combined", "loss"):
        # out-of-fold loss: the held-out episodes are scored by their own fold
        with torch.no_grad():
            for p in heldout:
                idx = data.indices([p])
                if len(idx):
                    oof_loss[p] = float(probe_loss(model, _batch(data, idx)))
    return FoldResult(
        list(train),
        list(heldout),
        raw,
        loss_raw,
        per,
        heldout_loss(model, hd, ho_idx),
        final_loss,
        model,
        lrs,
        oof_loss,
    )


def confirm_groups(
    data: ProbeData,
    fold: FoldResult,
    groups: dict[str, list[int]],
    cfg: ProbeConfig,
    heldout_data: ProbeData | None = None,
) -> list[dict[str, Any]]:
    """Leave-group-out retraining: the held-out loss after training without each group."""
    hd = heldout_data or data
    ho_idx = hd.indices(fold.heldout)
    base_model, *_ = train_probe(data, data.indices(fold.train), cfg)
    base = heldout_loss(base_model, hd, ho_idx)
    out = []
    for name, group in groups.items():
        gone = set(group)
        keep = [p for p in fold.train if p not in gone]
        model, *_ = train_probe(data, data.indices(keep), cfg)
        loss = heldout_loss(model, hd, ho_idx)
        out.append(
            {
                "group": name,
                "positions": sorted(gone),
                "heldout_loss_all": base,
                "heldout_loss_without": loss,
                "delta": loss - base,
            }
        )
    return out


def folds_of(positions: Sequence[int], k: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(np.asarray(positions)))
    return [sorted(int(p) for p in order[i::k]) for i in range(k)]


def score_dataset(
    root: str | Path,
    cfg: ProbeConfig | None = None,
    *,
    method: str = "combined",
    folds: int = 2,
    heldout: Sequence[int] | None = None,
    heldout_root: str | Path | None = None,
    confirm: int = 0,
    confirm_random: int = 3,
    precondition: bool = False,
    progress: Any = None,
) -> dict[str, Any]:
    """Influence of every episode of a packed dataset, with the built-in probe policy.

    Without `heldout`/`heldout_root`, episodes are split into `folds` folds: the probe is
    trained on all folds but one and scored against the one left out, so every episode gets a
    score from a model that did not see its held-out set. `heldout` (positions of this
    dataset) or `heldout_root` (another dataset, e.g. a clean validation set) score every
    other episode against that set instead. `confirm` > 0 retrains the probe without the
    `confirm` lowest-scored episodes of the first fold, and without `confirm_random` random
    groups of the same size, and reports each held-out loss.
    Returns the `influence.json` content (see `gripstream.influence.sidecar`).
    """
    from gripstream.influence.core import METHODS
    from gripstream.influence.target import build_report

    if method not in (*METHODS, "combined", "loss"):
        raise ValueError("method must be combined, tracin, cosine or loss")
    cfg = cfg or ProbeConfig()
    say = progress or (lambda msg: None)
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    n = len(manifest["episodes"])
    say(f"loading {n} episodes")
    data = load_probe_data(root, cfg)
    hd = None
    if heldout_root is not None:
        hd = load_probe_data(heldout_root, cfg, like=data)
        m2 = json.loads((Path(heldout_root) / "manifest.json").read_text())
        plan = [(list(range(n)), list(range(len(m2["episodes"]))))]
    elif heldout is not None:
        ho = sorted(set(int(p) for p in heldout))
        plan = [([p for p in range(n) if p not in set(ho)], ho)]
    else:
        parts = folds_of(range(n), max(2, folds), cfg.seed)
        plan = [
            ([p for j, f in enumerate(parts) if j != i for p in f], parts[i])
            for i in range(len(parts))
        ]
    results: list[FoldResult] = []
    for i, (train, ho) in enumerate(plan):
        say(f"fold {i + 1}/{len(plan)}: training the probe on {len(train)} episodes")
        results.append(score_fold(data, train, ho, cfg, method, hd, precondition))
    zt: dict[int, float] = {}
    zs: dict[int, float] = {}
    zo: dict[int, float] = {}
    selfl: dict[int, float] = {}
    fold_of: dict[int, int] = {}
    for i, fr in enumerate(results):  # standardise per fold: each fold is its own model
        zt.update(standardize(fr.raw))
        zs.update(standardize(fr.loss_raw))
        selfl.update(fr.final_loss)
        fold_of.update({p: i for p in fr.raw})
    if heldout_root is None and heldout is None:
        # cross-fitted folds score every episode once out of fold as well
        for fr in results:
            zo.update(standardize(fr.oof_loss))
    confirmation: list[dict[str, Any]] = []
    if confirm > 0:
        fr = results[0]
        one = build_report(
            root,
            method,
            standardize(fr.raw),
            standardize(fr.loss_raw),
            model={},
            heldout={},
            folds=[],
            fold_of={},
            standardized=True,
            oof_raw={p: v for p, v in zo.items() if p in fr.raw},
        )["episodes"]
        mine = sorted((int(p) for p in one), key=lambda p: one[str(p)]["score"])
        size = min(confirm, max(1, len(mine) // 2))
        rng = np.random.default_rng(cfg.seed + 7)
        groups = {"lowest": mine[:size]}
        for r in range(confirm_random):
            groups[f"random-{r + 1}"] = [int(x) for x in rng.choice(mine, size, replace=False)]
        say(f"confirming: retraining without {len(groups)} groups of {size} episodes")
        confirmation = confirm_groups(data, fr, groups, cfg, hd)
    if heldout_root is not None:
        ho_info: dict[str, Any] = {"kind": "dataset", "path": str(heldout_root)}
    elif heldout is not None:
        ho_info = {"kind": "positions", "positions": sorted(set(int(p) for p in heldout))}
    else:
        ho_info = {"kind": "folds", "folds": len(plan)}
    return build_report(
        root,
        method,
        zt,
        zs,
        model={
            "kind": "probe",
            "config": dict(cfg.__dict__),
            "camera": data.camera,
            "state_streams": data.state_streams,
            "action_stream": data.action_stream,
            "precondition": "adam" if precondition else None,
        },
        heldout=ho_info,
        folds=[
            {
                "train": len(fr.train),
                "heldout": len(fr.heldout),
                "heldout_loss": fr.heldout_loss,
                "checkpoint_heldout_loss": [c.heldout_loss for c in fr.checkpoints],
                "checkpoint_weights": fr.weights,
            }
            for fr in results
        ],
        fold_of=fold_of,
        final_loss=selfl,
        confirmation=confirmation,
        standardized=True,
        oof_raw=zo,
    )


__all__ = [
    "FoldResult",
    "ProbeConfig",
    "ProbeData",
    "confirm_groups",
    "load_probe_data",
    "score_dataset",
    "score_fold",
    "train_probe",
]

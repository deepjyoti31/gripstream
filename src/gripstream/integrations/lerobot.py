"""Feed LeRobot policies (ACT, Diffusion Policy, ...) from a packed gripstream dataset.

Batches from `GsxTorchDataset` already use LeRobot's conventions: stream names are LeRobot
keys, images reach the policy as float32 CHW in [0, 1] (`dataset()` scales in the workers,
`dataloader()` scales whole batches after the workers), and offsets from
`delta_timestamps` come with `<key>_is_pad` masks. What a LeRobot policy still needs is its
features, the normalisation stats and delta timestamps that match its config; this module
builds those from the manifest, so a policy can train on gripstream data without a `LeRobotDataset`:

    from gripstream.integrations.lerobot import LeRobotAdapter
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    adapter = LeRobotAdapter("data/pusht_gsx")
    cfg = adapter.configure(DiffusionConfig(device="cpu"))
    policy = get_policy_class(cfg.type)(cfg)
    pre, post = make_pre_post_processors(cfg, dataset_stats=adapter.stats())
    for batch in adapter.dataloader(cfg, batch_size=64):
        loss, _ = policy.forward(pre(batch))

`lerobot` is imported only by `configure()` and `policy_features()`; the rest needs torch.
Tested with lerobot 0.7.1.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.schema import StreamKind

# ImageNet channel stats: what LeRobot uses for camera normalisation when asked to.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
OBS_ENV_STATE = "observation.environment_state"


_NOT_FEATURES = tuple(
    k.value for k in (StreamKind.DEPTH, StreamKind.POINTS, StreamKind.TACTILE, StreamKind.AUDIO)
)


def feature_specs(
    manifest: dict[str, Any], image_size: Any = None
) -> dict[str, tuple[str, tuple[int, ...]]]:
    """LeRobot feature type and shape per stream: ("VISUAL", (C, H, W)), ("STATE", (D,)), ...

    Mirrors LeRobot's `dataset_to_policy_features`: cameras are VISUAL (channel first),
    `observation.environment_state` is ENV, other `observation.*` streams are STATE and
    `action*` streams are ACTION. Streams with other names are left out, and so are depth,
    point cloud, tactile and audio streams, which LeRobot policies do not take (the loader
    gives tactile frames as images and audio as windows of samples, not state vectors).
    `image_size` (height, width) gives cameras that size, as the loader's `image_size` does.
    """
    from gripstream.renditions import parse_size

    size = parse_size(image_size) if image_size is not None else None
    out: dict[str, tuple[str, tuple[int, ...]]] = {}
    for key, s in manifest["streams"].items():
        shape = tuple(int(x) for x in s["shape"])
        if s["kind"] in _NOT_FEATURES:
            continue
        if s["kind"] == StreamKind.CAMERA.value:
            h, w = size or shape[:2]
            c = shape[2] if len(shape) > 2 else 1
            out[key] = ("VISUAL", (c, h, w))
        elif key == OBS_ENV_STATE:
            out[key] = ("ENV", shape)
        elif key.startswith("observation"):
            out[key] = ("STATE", shape)
        elif key.startswith("action"):
            out[key] = ("ACTION", shape)
    return out


def delta_timestamps(
    config: Any, fps: float, features: dict[str, tuple[str, tuple[int, ...]]]
) -> dict[str, list[float]]:
    """LeRobot's `resolve_delta_timestamps` for a policy config, from frame offsets to seconds."""
    out: dict[str, list[float]] = {}
    obs = getattr(config, "observation_delta_indices", None)
    act = getattr(config, "action_delta_indices", None)
    rew = getattr(config, "reward_delta_indices", None)
    for key, (ftype, _) in features.items():
        idx = act if ftype == "ACTION" else obs
        if key == "next.reward":
            idx = rew
        if idx is not None:
            out[key] = [i / fps for i in idx]
    return out


class LeRobotAdapter:
    """Features, stats, delta timestamps and a DataLoader for one packed dataset."""

    def __init__(
        self,
        root: str | Path,
        rename_map: dict[str, str] | None = None,
        image_size: Any = None,
        resize_mode: str = "stretch",
    ) -> None:
        self.root = Path(root)
        self.manifest: dict[str, Any] = json.loads((self.root / "manifest.json").read_text())
        stats_path = self.root / "norm_stats.json"
        self.norm_stats: dict[str, Any] = (
            json.loads(stats_path.read_text()) if stats_path.exists() else {}
        )
        self.rename_map = dict(rename_map or {})
        self.image_size = image_size
        self.resize_mode = resize_mode
        self.specs = feature_specs(self.manifest, image_size)

    @property
    def fps(self) -> float:
        """Rate of the action stream (or the first stream), which delta indices count in."""
        streams = self.manifest["streams"]
        key = "action" if "action" in streams else next(iter(streams))
        fps = float(streams[key]["rate_hz"])
        return float(round(fps)) if abs(fps - round(fps)) < 1e-3 else fps  # 9.999998 -> 10

    def _key(self, stream: str) -> str:
        return self.rename_map.get(stream, stream)

    def policy_features(self) -> dict[str, Any]:
        """`{key: PolicyFeature}` for every stream a LeRobot policy can use."""
        from lerobot.configs.types import FeatureType, PolicyFeature

        return {
            self._key(k): PolicyFeature(type=FeatureType[t], shape=shape)
            for k, (t, shape) in self.specs.items()
        }

    def configure(self, config: Any, cameras: Sequence[str] | None = None) -> Any:
        """Fill a LeRobot policy config's input and output features from this dataset.

        cameras: which camera streams to give the policy (default: all).
        """
        feats = self.policy_features()
        if cameras is not None:
            keep = {self._key(c) for c in cameras}
            feats = {k: f for k, f in feats.items() if f.type.value != "VISUAL" or k in keep}
        config.output_features = {k: f for k, f in feats.items() if f.type.value == "ACTION"}
        config.input_features = {k: f for k, f in feats.items() if f.type.value != "ACTION"}
        return config

    def stats(self, as_tensors: bool = True) -> dict[str, dict[str, Any]]:
        """Normalisation stats in LeRobot's layout (`mean`, `std`, `min`, `max`, `q01`, `q99`).

        Low-dim stats come from norm_stats.json. Cameras get ImageNet mean and std with shape
        (C, 1, 1), and min 0 and max 1 (images are in [0, 1]).
        """
        out: dict[str, dict[str, Any]] = {}
        for k, (ftype, shape) in self.specs.items():
            d: dict[str, np.ndarray[Any, Any]]
            if ftype == "VISUAL":
                c = shape[0]
                mean = np.array(IMAGENET_MEAN[:c] if c == 3 else [0.5] * c, np.float32)
                std = np.array(IMAGENET_STD[:c] if c == 3 else [0.25] * c, np.float32)
                d = {
                    "mean": mean.reshape(c, 1, 1),
                    "std": std.reshape(c, 1, 1),
                    "min": np.zeros((c, 1, 1), np.float32),
                    "max": np.ones((c, 1, 1), np.float32),
                }
            elif k in self.norm_stats:
                s = self.norm_stats[k]
                d = {
                    "mean": np.asarray(s["mean"], np.float32),
                    "std": np.asarray(s["std"], np.float32),
                    "min": np.asarray(s["min"], np.float32),
                    "max": np.asarray(s["max"], np.float32),
                }
                if "p01" in s and "p99" in s:
                    d["q01"] = np.asarray(s["p01"], np.float32)
                    d["q99"] = np.asarray(s["p99"], np.float32)
            else:
                continue
            out[self._key(k)] = d
        if as_tensors:
            import torch

            return {k: {n: torch.from_numpy(v) for n, v in d.items()} for k, d in out.items()}
        return out

    def delta_timestamps(self, config: Any) -> dict[str, list[float]]:
        """Seconds offsets per stream for the policy's observation and action windows."""
        specs = self.specs
        used = {*getattr(config, "input_features", {}), *getattr(config, "output_features", {})}
        if used:
            specs = {k: v for k, v in specs.items() if self._key(k) in used}
        return delta_timestamps(config, self.fps, specs)

    def dataset(self, config: Any, language: Any = None, **kwargs: Any) -> Any:
        """A `GsxTorchDataset` that yields what the configured policy reads.

        language: build each sample's `task` from the dataset's task and `labels.json`
            instead of the task alone (a `LanguageConfig` or templates, as for
            `GsxFrameDataset`). Language-conditioned policies such as SmolVLA and pi0 read
            their instruction from `task`; the original task stays in `dataset_task`.
        """
        from gripstream.loader.torch import GsxTorchDataset

        delta: dict[str, Sequence[float]] = dict(self.delta_timestamps(config))
        used = {*getattr(config, "input_features", {}), *getattr(config, "output_features", {})}
        streams = [k for k in self.specs if not used or self._key(k) in used]
        kwargs.setdefault("image_dtype", "float")  # LeRobot policies read float images
        # (dataloader() passes None: uint8 from the workers, scaled after collation)
        inner = GsxTorchDataset(
            self.root,
            delta_timestamps=delta,
            streams=streams,
            image_size=self.image_size,
            resize_mode=self.resize_mode,
            language=language,
            **kwargs,
        )
        task_key = inner.language.key if inner.language is not None else None
        return _Renamed(inner, self.rename_map, task_key)

    def dataloader(
        self,
        config: Any,
        batch_size: int = 64,
        shuffle: str | None = "interleave",
        num_workers: int = 4,
        seed: int = 0,
        dataset_kwargs: dict[str, Any] | None = None,
        language: Any = None,
        **kwargs: Any,
    ) -> Any:
        """`make_dataloader` over `dataset(config, language)`, with its default shuffle: a batch
        spans many episodes and every decoded frame is used. `shuffle="global"` draws uniformly, as
        LeRobot's own loader does, and is several times slower on large cameras, since every
        sample decodes its way into a video chunk. Workers send uint8 frames and batches are
        scaled to float32 in [0, 1] after them (on the device with `device=`), unless
        `dataset_kwargs` sets `image_dtype`."""
        from gripstream.loader.torch import make_dataloader

        dkw = {"image_dtype": None, **(dataset_kwargs or {})}
        ds = self.dataset(config, language=language, **dkw)
        return make_dataloader(
            ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, seed=seed, **kwargs
        )

    def vla_dataset(
        self,
        config: Any,
        text_tokenizer: Any,
        style: str = "pi0fast",
        action_tokenizer: Any = "action",
        language: Any = None,
        max_length: int = 256,
        vla_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """`dataset(config, language)` plus the token sequence of a pi0-FAST- or OpenVLA-style
        model (`gripstream.vla.VLAInputs`): `input_ids`, `attention_mask`, `ar_mask`,
        `loss_mask` and `labels` next to the images, state and action the policy reads.

        action_tokenizer: a fitted `ActionTokenizer`, or the name it was saved under with this
            dataset (`gripstream tokenizer fit`). Its chunk length must match the config's
            action chunk.
        The state is written as 256 bins after mapping its 1st and 99th percentiles (from
        norm_stats.json) to -1 and 1, as openpi's quantile normalisation.
        """
        from gripstream.vla import Bounds, VLAInputs, load_tokenizer

        tok = (
            load_tokenizer(self.root, action_tokenizer)
            if isinstance(action_tokenizer, str)
            else action_tokenizer
        )
        ds = self.dataset(config, language=language, **kwargs)
        state = "observation.state"
        bounds = Bounds.from_stats(self.norm_stats[state]) if state in self.norm_stats else None
        vkw: dict[str, Any] = {"state_key": self._key(state), "state_bounds": bounds}
        vkw.update(vla_kwargs or {})
        return VLAInputs(
            ds,
            tok,
            text_tokenizer,
            style=style,
            max_length=max_length,
            action_key=self._key("action"),
            language_key="task",
            **vkw,
        )


class _Renamed:
    """Wraps a GsxTorchDataset and renames keys of every item (and their `_is_pad` masks).

    Whatever tells a loader about sample keys (`image_keys`, `yuv_streams`, `sample_key`) uses
    the new names, since batches do."""

    def __init__(self, inner: Any, rename_map: dict[str, str], task_key: str | None = None) -> None:
        self.inner = inner
        self.rename_map = rename_map
        self.task_key = task_key

    def __len__(self) -> int:
        return len(self.inner)

    def sample_key(self, stream: str) -> str:
        """What samples call a stream (see `DeviceFrameDecoder`)."""
        return self.rename_map.get(stream, stream)

    @property
    def image_keys(self) -> tuple[str, ...]:
        return tuple(self.sample_key(k) for k in self.inner.image_keys)

    @property
    def yuv_streams(self) -> dict[str, tuple[int, int, int, int]]:
        """Cameras samples hold as raw I420 planes (see `GsxFrameDataset`)."""
        return {self.sample_key(k): v for k, v in self.inner.yuv_streams.items()}

    def set_image_format(self, image_format: str, streams: Sequence[str] | None = None) -> None:
        """`GsxFrameDataset.set_image_format`, with cameras under the names samples use."""
        if streams is not None:
            streams = [k for k in self.inner.image_keys if self.sample_key(k) in streams]
        self.inner.set_image_format(image_format, streams)

    def __getattr__(self, name: str) -> Any:
        if name in ("inner", "task_key"):  # not set yet (during unpickling)
            raise AttributeError(name)
        return getattr(self.inner, name)

    def __getitem__(self, i: int) -> dict[str, Any]:
        item: dict[str, Any] = self.inner[i]
        if self.task_key is not None:
            item["dataset_task"] = item["task"]
            item["task"] = item[self.task_key]
        if not self.rename_map:
            return item
        out: dict[str, Any] = {}
        for k, v in item.items():
            base, pad = (k[: -len("_is_pad")], "_is_pad") if k.endswith("_is_pad") else (k, "")
            out[self.sample_key(base) + pad] = v
        return out

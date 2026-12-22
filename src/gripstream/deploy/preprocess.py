"""Deploy-time preprocessing: the training loader's transforms, applied to live observations.

A policy trained on gripstream samples expects its inputs exactly as `GsxFrameDataset` built
them: camera size, layout and dtype, normalisation, observation history with pad masks, and
language tokens. `Preprocessor` records those settings from a training dataset (or from a
saved `preprocessor.json` next to a checkpoint) and applies them to one observation per
control step, then turns the policy's normalised action chunks back into robot actions:

    pre = Preprocessor.from_dataset("data/pusht_gsx", delta_timestamps=delta, normalize=True)
    pre.save("checkpoints/run1")                 # writes checkpoints/run1/preprocessor.json

    pre = Preprocessor.load("checkpoints/run1")  # on the robot: NumPy only
    pre.reset()
    while running:
        obs = {"observation.image": frame_hwc_uint8, "observation.state": joints}
        action = pre.act(obs, policy_fn)         # policy_fn(batch of inputs) -> action chunk

It needs NumPy alone. Camera resizing uses PyAV when it is installed (the same filter as
packing) and a NumPy area filter otherwise; `as_torch()` gives tensors when PyTorch is there.
Inputs are C-contiguous with fixed shapes, so they feed ONNX Runtime or TensorRT engines
directly (`input_spec()` lists them).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.deploy.actions import ActionQueue
from gripstream.depth import depth_in_metres
from gripstream.normalize import Normalizer, clean_stats
from gripstream.renditions import resize_backend as resize_backend_of
from gripstream.renditions import resize_frames
from gripstream.schema import StreamKind

SPEC_FORMAT = "gripstream.preprocessor"
SPEC_VERSION = 1
FILENAME = "preprocessor.json"
_INV_255 = np.float32(255.0)


def _spec_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.suffix == ".json" else p / FILENAME


def _jsonable(stats: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v.tolist() for k, v in clean_stats(stats).items()}


class _History:
    """Recent samples of one stream, with their times, for nearest-in-time lookups."""

    def __init__(self) -> None:
        self.times: list[float] = []
        self.values: list[npt.NDArray[Any]] = []
        self.first: float | None = None

    def add(self, t: float, v: npt.NDArray[Any]) -> None:
        if self.times and t < self.times[-1]:
            raise ValueError(f"timestamps must not go backwards ({t} after {self.times[-1]})")
        if self.first is None:
            self.first = t
        self.times.append(t)
        self.values.append(v)

    def prune(self, oldest_query: float) -> None:
        # a sample can go once the next one is no later than every future query
        k = 0
        while k + 1 < len(self.times) and self.times[k + 1] <= oldest_query:
            k += 1
        if k:
            del self.times[:k], self.values[:k]

    def lookup(
        self, query: npt.NDArray[np.float64], tolerance: float
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
        """Nearest sample per query time (as `nearest_indices`), padded before the first."""
        ts = np.asarray(self.times, dtype=np.float64)
        n = ts.shape[0]
        pos = np.searchsorted(ts, query)
        lo = np.clip(pos - 1, 0, n - 1)
        hi = np.clip(pos, 0, n - 1)
        idx = np.where(np.abs(ts[hi] - query) < np.abs(ts[lo] - query), hi, lo).astype(np.int64)
        assert self.first is not None
        return idx, query < self.first - tolerance


class Preprocessor:
    """Training-time input transforms for live observations, and action post-processing.

    Build one with `from_dataset` or `from_loader` (same settings as the training loader),
    or `load` a saved one. Then per control step call `prepare(obs)` (or `act(obs, policy)`).
    See the module docstring for an example.

    The spec is a JSON-friendly dict: stream layout, observation offsets, image size and
    mode, dtype and layout, normalisation modes with their stats, action chunk handling and
    language tokens. Nothing in it needs the dataset at run time.

    resize_backend: camera resize filter ("auto", "pyav", "opencv" or "numpy"; see
        `gripstream.renditions.resize_frames`). "auto" uses PyAV, the filter packing used, when
        it is installed. OpenCV is within about 70 dB PSNR of it and often faster on ARM.
    threads: convert this many camera frames at once in a thread pool (useful with OpenCV,
        which releases the GIL; PyAV does not).
    """

    def __init__(
        self, spec: Mapping[str, Any], resize_backend: str = "auto", threads: int = 1
    ) -> None:
        if spec.get("format") != SPEC_FORMAT:
            raise ValueError("not a gripstream preprocessor spec")
        if int(spec.get("version", 0)) > SPEC_VERSION:
            raise ValueError(f"preprocessor spec version {spec['version']} is newer than this")
        self.spec = json.loads(json.dumps(spec))  # a private, JSON-clean copy
        s = self.spec
        self.streams: dict[str, dict[str, Any]] = s["streams"]
        self.inputs = [k for k, m in self.streams.items() if m["kind"] != "action"]
        self.kinds = {k: StreamKind(m["kind"]) for k, m in self.streams.items()}
        self.offsets = {
            k: np.asarray(m["offsets"], dtype=np.float64)
            for k, m in self.streams.items()
            if m.get("offsets") is not None and k in self.inputs
        }
        for k, off in self.offsets.items():
            if off.size and off.max() > float(s["tolerance"]):
                raise ValueError(f"{k}: offsets {off.tolist()} look ahead; live inputs cannot")
        self.tolerance = float(s["tolerance"])
        self.fps = float(s["fps"])
        self.image_size = tuple(s["image_size"]) if s.get("image_size") else None
        self.resize_mode = s.get("resize_mode", "stretch")
        self.image_dtype = s.get("image_dtype", "float")
        self.image_layout = s.get("image_layout", "chw")
        axis = -3 if self.image_layout == "chw" else -1
        self.norm: dict[str, Normalizer] = {
            k: Normalizer(
                v["mode"], v["stats"], axis if self.kinds[k] is StreamKind.CAMERA else None
            )
            for k, v in (s.get("normalize") or {}).items()
        }
        a = s.get("action") or {}
        self.action_stream: str | None = a.get("stream")
        self.queue = ActionQueue(
            a.get("n_action_steps"), a.get("start", 0), a.get("mode", "queue"), a.get("coeff", 0.01)
        )
        lang = s.get("language")
        self.language: dict[str, Any] | None = lang
        self._tokens = {
            t: (np.asarray(v[0], np.int64), np.asarray(v[1], np.bool_))
            for t, v in ((lang or {}).get("tokens") or {}).items()
        }
        self._emb = {
            t: np.asarray(v, np.float32) for t, v in ((lang or {}).get("embeddings") or {}).items()
        }
        self.tokenizer: Any = None
        self.instruction: str | None = (lang or {}).get("instruction")
        self.resize_backend = resize_backend_of(resize_backend)
        self.threads = max(1, int(threads))
        self._pool: Any = None
        self.reset()

    # -- building ------------------------------------------------------------------------------

    @classmethod
    def from_dataset(
        cls,
        root: str | Path,
        n_action_steps: int | None = None,
        chunk_mode: str = "queue",
        ensemble_coeff: float = 0.01,
        instruction: str | None = None,
        resize_backend: str = "auto",
        threads: int = 1,
        **loader_kwargs: Any,
    ) -> Preprocessor:
        """From a packed dataset and the training loader's arguments (`delta_timestamps`,
        `chunk_len`, `streams`, `image_size`, `resize_mode`, `image_dtype`, `image_layout`,
        `normalize`, `norm_stats`, `language`, ...; see `GsxFrameDataset`).

        n_action_steps: actions to run from each predicted chunk (default: the whole chunk
            from the current step on). chunk_mode, ensemble_coeff: see `ActionQueue`.
        instruction: the instruction to use when `prepare` is given none.
        resize_backend, threads: see the class.
        """
        from gripstream.loader.frames import GsxFrameDataset

        ds = GsxFrameDataset(root, **loader_kwargs)
        return cls.from_loader(
            ds, n_action_steps, chunk_mode, ensemble_coeff, instruction, resize_backend, threads
        )

    @classmethod
    def from_loader(
        cls,
        ds: Any,
        n_action_steps: int | None = None,
        chunk_mode: str = "queue",
        ensemble_coeff: float = 0.01,
        instruction: str | None = None,
        resize_backend: str = "auto",
        threads: int = 1,
    ) -> Preprocessor:
        """From a training dataset (`GsxFrameDataset` or `GsxTorchDataset`) as configured."""
        if getattr(ds, "point_clouds", None):
            raise NotImplementedError("point clouds built by the loader are not supported yet")
        meta = ds.ds.manifest["streams"]
        audio = [n for n in ds.streams if meta[n]["kind"] == StreamKind.AUDIO.value]
        if audio:
            raise NotImplementedError(
                f"audio windows built by the loader are not supported yet ({audio}); "
                "load the training dataset with streams=[...] without them"
            )
        streams: dict[str, Any] = {}
        for name in ds.streams:
            m = meta[name]
            off = ds.delta.get(name)
            streams[name] = {
                "kind": m["kind"],
                "shape": list(m["shape"]),
                "dtype": m.get("dtype"),
                "rate_hz": float(m["rate_hz"]),
                "offsets": None if off is None else [float(x) for x in off],
                "depth_unit": m.get("depth_unit"),
                "names": m.get("names"),
            }
            if m["kind"] == StreamKind.TACTILE.value:
                # uint8 tactile frames are scaled per item, not per batch (they are not
                # camera keys), so follow the items' dtype
                streams[name]["scale"] = ds.image_dtype == "float"
        norm = {}
        for name, mode in ds.norm_modes.items():
            stats = ds.stats_override.get(name) or ds.ds.norm_stats.get(name)
            norm[name] = {"mode": mode, "stats": _jsonable(stats)}
        action: dict[str, Any] = {"mode": chunk_mode, "coeff": float(ensemble_coeff)}
        if "action" in ds.streams:
            action["stream"] = "action"
            off = ds.delta.get("action")
            if off is not None:
                fut = np.flatnonzero(off >= -ds.tolerance)
                action["start"] = int(fut[0]) if fut.size else len(off)
                action["horizon"] = len(off)
            else:
                action["start"] = 0
                action["horizon"] = ds.chunk_len or 1
            action["n_action_steps"] = n_action_steps
        lang = None
        if ds.language is not None:
            t = ds.language
            lang = {
                "key": t.key,
                "default": t.config.default,
                "subtask": bool(t.config.subtask),
                "max_length": int(t.config.max_length),
                "padding_side": t.config.padding_side,
                "tokens": {k: [v[0].tolist(), v[1].tolist()] for k, v in t.tokens.items()},
                "embeddings": {k: v.tolist() for k, v in t.embeddings.items()},
                "instruction": instruction,
            }
        anchor_rate = float(meta[ds.anchor]["rate_hz"]) or 1.0
        man = ds.ds.manifest
        spec = {
            "format": SPEC_FORMAT,
            "version": SPEC_VERSION,
            "streams": streams,
            "anchor": ds.anchor,
            "fps": anchor_rate,
            "tolerance": float(ds.tolerance),
            "image_size": list(ds.image_size) if ds.image_size is not None else None,
            "resize_mode": ds.resize_mode,
            # what the training loaders hand the model (uint8 items are scaled per batch)
            "image_dtype": ds.batch_image_dtype,
            "image_layout": ds.image_layout,
            "normalize": norm,
            "action": action,
            "language": lang,
            "dataset": {"fingerprint": man.get("fingerprint"), "name": man.get("name")},
        }
        return cls(spec, resize_backend, threads)

    def save(self, path: str | Path) -> Path:
        """Write the spec as JSON: to `path` if it ends in .json, else `path/preprocessor.json`."""
        p = _spec_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.spec, indent=1) + "\n")
        return p

    @classmethod
    def load(cls, path: str | Path, resize_backend: str = "auto", threads: int = 1) -> Preprocessor:
        """Read a spec written by `save` (a .json file or a folder holding preprocessor.json)."""
        return cls(json.loads(_spec_path(path).read_text()), resize_backend, threads)

    # -- per step ------------------------------------------------------------------------------

    def reset(self) -> None:
        """Start a new episode: clear the observation history and pending actions."""
        self._hist: dict[str, _History] = {k: _History() for k in self.inputs}
        self._step = 0
        self._t: float | None = None
        self.queue.reset()

    def convert(self, name: str, value: Any) -> npt.NDArray[Any]:
        """One raw sample of a stream as the model sees it (before history stacking).

        Cameras: `(H, W, C)` uint8 RGB at any size (resized to the training size). Depth:
        `(H, W)` in the stream's sensor units (or float metres). State: a vector.
        """
        kind = self.kinds[name]
        arr = np.asarray(value)
        if kind is StreamKind.CAMERA:
            if arr.dtype != np.uint8:
                raise TypeError(f"{name}: camera frames are uint8 RGB (H, W, C), got {arr.dtype}")
            if self.image_size is not None:
                arr = resize_frames(
                    arr, self.image_size, self.resize_mode, kind, self.resize_backend
                )
            if self.image_layout == "chw":
                arr = np.moveaxis(arr, -1, -3)
            arr = np.ascontiguousarray(arr)
            if self.image_dtype != "float":
                return arr
            arr = arr.astype(np.float32) / _INV_255
            return self.norm[name](arr) if name in self.norm else arr
        if kind is StreamKind.DEPTH:
            if self.image_size is not None:
                arr = resize_frames(arr, self.image_size, self.resize_mode, kind)
            m = depth_in_metres(arr, self.streams[name].get("depth_unit"))
            return np.ascontiguousarray(
                m[..., None, :, :] if self.image_layout == "chw" else m[..., None]
            )
        if kind is StreamKind.POINTS:
            pts: npt.NDArray[Any] = np.nan_to_num(np.asarray(arr, dtype=np.float32), copy=False)
            return pts
        if kind is StreamKind.TACTILE:  # as `GsxFrameDataset.convert`
            info = self.streams[name]
            arr = arr.astype(info["dtype"]) if info.get("dtype") else arr
            if len(info["shape"]) == 2:  # stored (H, W): one channel is added
                arr = arr[..., None]
            if self.image_layout == "chw":
                arr = np.moveaxis(arr, -1, -3)
            arr = np.ascontiguousarray(arr)
            if arr.dtype == np.uint8:
                return arr.astype(np.float32) / _INV_255 if info.get("scale") else arr
            return arr.astype(np.float32)
        dtype = self.streams[name].get("dtype")
        arr = arr.astype(dtype) if dtype else arr
        if name in self.norm:
            arr = self.norm[name](arr)
        return np.ascontiguousarray(arr)

    def observe(self, obs: Mapping[str, Any], timestamp: float | None = None) -> None:
        """Record one step's observations (every input stream the policy reads, or a subset
        for sensors that arrive on their own clock; see `add`)."""
        t = self._next_time(timestamp)
        names = [n for n in obs if n in self._hist]
        if self.threads > 1 and len(names) > 1:
            if self._pool is None:
                from concurrent.futures import ThreadPoolExecutor

                self._pool = ThreadPoolExecutor(self.threads, thread_name_prefix="gs-prep")
            values = list(self._pool.map(lambda n: self.convert(n, obs[n]), names))
            for n, v in zip(names, values, strict=True):
                self._hist[n].add(t, v)
            return
        for name in names:
            self.add(name, obs[name], t)

    def add(self, name: str, value: Any, timestamp: float) -> None:
        """Record one sample of one stream at its own time (for asynchronous sensors)."""
        if name not in self._hist:
            raise KeyError(f"{name!r} is not an input of this policy; inputs: {self.inputs}")
        self._hist[name].add(float(timestamp), self.convert(name, value))

    def _next_time(self, timestamp: float | None) -> float:
        if timestamp is None:
            timestamp = self._step / self.fps
        self._t = float(timestamp)
        self._step += 1
        return self._t

    def inputs_now(self, instruction: str | None = None, task: str | None = None) -> dict[str, Any]:
        """The model inputs at the latest observed time, as one training sample."""
        if self._t is None:
            raise RuntimeError("no observation yet: call observe() first")
        t0 = self._t
        item: dict[str, Any] = {
            "frame_index": np.int64(self._step - 1),
            "timestamp": np.float32(t0),
        }
        text = self._language(item, instruction)
        item["task"] = task if task is not None else (text or "")
        for name in self.inputs:
            h = self._hist[name]
            if not h.times:
                raise KeyError(f"no observation of {name!r} yet")
            off = self.offsets.get(name)
            if off is None:
                item[name] = h.values[-1]
                h.prune(t0)
                continue
            q = t0 + off
            idx, pad = h.lookup(q, self.tolerance)
            item[name] = np.stack([h.values[i] for i in idx.tolist()])
            item[f"{name}_is_pad"] = pad
            h.prune(float(np.min(q)))
        return item

    def _language(self, item: dict[str, Any], instruction: str | None) -> str | None:
        lang = self.language
        if lang is None:
            return None
        from gripstream.loader.language import clean, tokenize_texts

        text = instruction if instruction is not None else self.instruction
        if text is None:
            text = lang.get("default") or ""
        text = clean(text)
        key = lang["key"]
        item[key] = text
        if self._tokens or self.tokenizer is not None:
            if text not in self._tokens:
                if self.tokenizer is None:
                    raise KeyError(
                        f"instruction {text!r} was not seen in training; set .tokenizer to "
                        "tokenize new instructions"
                    )
                self._tokens.update(
                    tokenize_texts(self.tokenizer, [text], lang["max_length"], lang["padding_side"])
                )
            item[f"{key}_tokens"], item[f"{key}_mask"] = self._tokens[text]
        if self._emb:
            if text not in self._emb:
                raise KeyError(f"no embedding for instruction {text!r}")
            item[f"{key}_embedding"] = self._emb[text]
        return text

    def prepare(
        self,
        obs: Mapping[str, Any],
        timestamp: float | None = None,
        instruction: str | None = None,
        task: str | None = None,
    ) -> dict[str, Any]:
        """`observe(obs, timestamp)` then `inputs_now()`: one step's model inputs.

        timestamp: seconds since the episode started (default: steps / fps).
        instruction: the language instruction (default: the one given when building).
        """
        self.observe(obs, timestamp)
        return self.inputs_now(instruction, task)

    __call__ = prepare

    # -- actions -------------------------------------------------------------------------------

    def postprocess(self, actions: Any) -> npt.NDArray[np.float32]:
        """Policy output (normalised as in training) back to robot units, as float32 NumPy."""
        if hasattr(actions, "detach"):
            actions = actions.detach().cpu().numpy()
        a = np.asarray(actions, dtype=np.float32)
        n = self.norm.get(self.action_stream or "")
        return n.inverse(a) if n is not None else a

    def act(
        self,
        obs: Mapping[str, Any],
        policy: Callable[[dict[str, Any]], Any],
        timestamp: float | None = None,
        instruction: str | None = None,
        batch: bool = True,
    ) -> npt.NDArray[np.float32]:
        """One control step: record `obs`, query `policy` when a new chunk is due, and return
        this step's action in robot units.

        policy: called with the inputs (with a leading batch axis of 1 when `batch`) and
            returns an action chunk `(horizon, A)` or `(1, horizon, A)`, normalised as the
            training actions were (a single `(A,)` action also works).
        """
        self.observe(obs, timestamp)
        if self.queue.needs_chunk:
            inputs = self.inputs_now(instruction)
            out = self.postprocess(policy(self.batched(inputs) if batch else inputs))
            if out.ndim == 1:
                out = out[None]
            self.queue.push(out)
        return self.queue.pop()

    # -- output formats ------------------------------------------------------------------------

    @staticmethod
    def batched(item: Mapping[str, Any]) -> dict[str, Any]:
        """Add a leading batch axis of 1 to every array (strings become one-item lists)."""
        return {
            k: [v] if isinstance(v, str) else np.ascontiguousarray(np.asarray(v)[None])
            for k, v in item.items()
        }

    @staticmethod
    def as_torch(item: Mapping[str, Any], device: Any = None) -> dict[str, Any]:
        """Arrays as torch tensors (on `device`), as the training loader gives them."""
        import torch

        out: dict[str, Any] = {}
        for k, v in item.items():
            if isinstance(v, np.ndarray | np.generic):
                t = torch.from_numpy(np.array(v, copy=True))
                out[k] = t.to(device) if device is not None else t
            else:
                out[k] = v
        return out

    def input_spec(self, batch: int | None = 1) -> dict[str, tuple[tuple[int, ...], str]]:
        """`{key: (shape, dtype)}` of every array input, for building ONNX or TensorRT engines
        with fixed shapes. `batch=None` leaves the batch axis out."""
        lead: tuple[int, ...] = () if batch is None else (int(batch),)
        out: dict[str, tuple[tuple[int, ...], str]] = {}
        for name in self.inputs:
            m = self.streams[name]
            kind = self.kinds[name]
            shape = tuple(int(x) for x in m["shape"])
            if kind in (StreamKind.CAMERA, StreamKind.DEPTH):
                h, w = self.image_size or shape[:2]
                c = (shape[2] if len(shape) > 2 else 1) if kind is StreamKind.CAMERA else 1
                shape = (c, h, w) if self.image_layout == "chw" else (h, w, c)
                if kind is StreamKind.CAMERA and self.image_dtype != "float":
                    dtype = "uint8"
                else:
                    dtype = "float32"
            elif kind is StreamKind.TACTILE:
                h, w = shape[:2]
                c = shape[2] if len(shape) > 2 else 1
                shape = (c, h, w) if self.image_layout == "chw" else (h, w, c)
                uint8 = m.get("dtype") == "uint8" and not m.get("scale")
                dtype = "uint8" if uint8 else "float32"
            elif kind is StreamKind.POINTS or name in self.norm:
                dtype = "float32"
            else:
                dtype = m.get("dtype") or "float32"
            off = self.offsets.get(name)
            if off is not None:
                shape = (len(off), *shape)
                out[f"{name}_is_pad"] = ((*lead, len(off)), "bool")
            out[name] = ((*lead, *shape), dtype)
        if self.language is not None:
            key = self.language["key"]
            if self._tokens:
                n = int(self.language["max_length"])
                out[f"{key}_tokens"] = ((*lead, n), "int64")
                out[f"{key}_mask"] = ((*lead, n), "bool")
            if self._emb:
                d = next(iter(self._emb.values())).shape
                out[f"{key}_embedding"] = ((*lead, *d), "float32")
        return out

    def describe(self) -> str:
        """A short human-readable summary of the transforms."""
        lines = []
        for name in self.inputs:
            m = self.streams[name]
            bits = [m["kind"], "x".join(str(x) for x in m["shape"])]
            if self.kinds[name] is StreamKind.CAMERA and self.image_size:
                bits.append(f"-> {self.image_size[0]}x{self.image_size[1]} {self.resize_mode}")
            if name in self.norm:
                bits.append(self.norm[name].mode)
            if name in self.offsets:
                bits.append(f"history {len(self.offsets[name])}")
            lines.append(f"{name}: {', '.join(bits)}")
        a = self.spec.get("action") or {}
        if a.get("stream"):
            mode = self.norm[a["stream"]].mode if a["stream"] in self.norm else "identity"
            lines.append(
                f"{a['stream']}: chunk {a.get('horizon')} from {a.get('start', 0)}, "
                f"run {a.get('n_action_steps') or 'all'} ({a.get('mode')}), {mode}"
            )
        if self.language is not None:
            lines.append(f"language: key {self.language['key']!r}")
        return "\n".join(lines)


def replay_inputs(
    pre: Preprocessor,
    episode: Mapping[str, tuple[Sequence[float], Any]],
    instruction: str | Callable[[int, float], str] | None = None,
    task: str | None = None,
) -> list[dict[str, Any]]:
    """Feed one recorded episode through `pre` step by step, as a robot would, and return the
    inputs at every anchor sample (to compare with the training loader's samples).

    episode: `{stream: (timestamps, samples)}` in source units (cameras as uint8 HWC frames).
        Each stream's samples are recorded at their own times; inputs are built at the times
        of the preprocessor's anchor stream (or the first stream given).
    instruction: one instruction, or a function of (frame, time) giving it per step.
    task: the `task` string of every step (default: the instruction).
    """
    pre.reset()
    anchor = pre.spec.get("anchor")
    if anchor not in episode:
        anchor = next(iter(episode))
    times = np.asarray(episode[anchor][0], dtype=np.float64)
    cursors = dict.fromkeys(episode, 0)
    out: list[dict[str, Any]] = []
    for j, t0 in enumerate(times.tolist()):
        for name, (ts, data) in episode.items():
            if name not in pre._hist:
                continue
            ts_arr = np.asarray(ts, dtype=np.float64)
            k = cursors[name]
            while k < ts_arr.shape[0] and ts_arr[k] <= t0 + 1e-9:
                pre.add(name, data[k], float(ts_arr[k]))
                k += 1
            cursors[name] = k
        pre._t, pre._step = float(t0), j + 1
        text = instruction(j, t0) if callable(instruction) else instruction
        out.append(pre.inputs_now(text, task))
    return out

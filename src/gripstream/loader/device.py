"""Decode camera frames on the training device and keep batches ready there (PyTorch).

With `GsxFrameDataset(..., video_decode="device")`, loader workers only read low-dim data and
return camera frame references. `DeviceLoader` wraps the loader: a background thread takes
each batch, decodes the referenced video chunks on the GPU with NVDEC (through PyAV's CUDA
decoding, frames never leave GPU memory), converts them to RGB there and moves the other
tensors over, while the training step runs.

On a CPU device, or when the GPU cannot decode a stream, the same path decodes in software,
so the samples are the same everywhere (to within rounding of the YUV to RGB conversion,
PSNR above 45 dB against the worker path).

With `image_size`, a stored rendition of that size is decoded when the dataset has one, as in
the workers. Otherwise full frames are decoded and resized on the device with the filter the
workers use (an area average when shrinking, linear interpolation when growing), which
agrees with the worker path to within rounding on natural images.

Decoding and the YUV to RGB conversion are enqueued on the device's default CUDA stream (the
stream FFmpeg copies decoded frames on); batches handed to a training loop on any other
stream are synchronised with an event.
"""

from __future__ import annotations

import atexit
import queue
import threading
import warnings
import weakref
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from gripstream.format.reader import _LRU, CameraChunks
from gripstream.loader.distributed import set_epoch as _set_epoch
from gripstream.loader.frames import scale_images
from gripstream.loader.resume import ResumableLoader
from gripstream.renditions import geometry
from gripstream.schema import StreamKind
from gripstream.video import PacketDecoder, decode_frames

Batch = dict[str, Any]

# BT.601 YUV to RGB in 16.16 fixed point: (luma scale, V->R, U->G, V->G, U->B). Integer maths
# gives the same result on CPU and GPU; truncating (not rounding) matches swscale best.
_LIMITED = (76309, 104597, 25675, 53279, 132201)  # "tv" range: Y in 16..235, UV in 16..240
_FULL = (65536, 91881, 22554, 46802, 116130)  # "pc" (JPEG) range


def yuv420_to_rgb(
    y: torch.Tensor, u: torch.Tensor, v: torch.Tensor, full_range: bool = False
) -> torch.Tensor:
    """BT.601 YUV 4:2:0 planes to RGB, on whatever device the planes are on.

    y: (N, H, W) uint8; u, v: (N, H/2, W/2) uint8. Returns (N, 3, H, W) uint8. Chroma is
    upsampled by repetition, as FFmpeg's swscale does for same-size conversions.
    """
    cy, crv, cgu, cgv, cbu = _FULL if full_range else _LIMITED
    yy = y.to(torch.int32)
    if not full_range:
        yy = yy - 16
    yy = yy * cy
    uu = u.to(torch.int32) - 128
    vv = v.to(torch.int32) - 128
    h, w = y.shape[-2], y.shape[-1]

    def up(c: torch.Tensor) -> torch.Tensor:
        c = c.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
        return c[..., :h, :w]

    r = yy + up(crv * vv)
    g = yy - up(cgu * uu + cgv * vv)
    b = yy + up(cbu * uu)
    rgb = torch.stack([r, g, b], dim=-3) >> 16
    return rgb.clamp_(0, 255).to(torch.uint8)


def yuv_frames_to_rgb(
    x: torch.Tensor, spec: tuple[int, int, int, int], layout: str = "chw"
) -> torch.Tensor:
    """Raw I420 frames (from `GsxFrameDataset(image_format="yuv420")`) to RGB uint8 on
    whatever device `x` is on.

    x: (..., H*W*3/2) uint8, each frame its coded size's Y plane, then U, then V.
    spec: (coded height, coded width, height, width), as in the dataset's `yuv_streams`.
    Returns (..., 3, height, width) for the "chw" layout, (..., height, width, 3) for "hwc".
    """
    ch, cw, h, w = spec
    lead = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1])
    n_y, n_c = ch * cw, (ch // 2) * (cw // 2)
    y = flat[:, :n_y].reshape(-1, ch, cw)
    u = flat[:, n_y : n_y + n_c].reshape(-1, ch // 2, cw // 2)
    v = flat[:, n_y + n_c : n_y + 2 * n_c].reshape(-1, ch // 2, cw // 2)
    rgb = yuv420_to_rgb(y, u, v)[:, :, :h, :w]
    if layout == "hwc":
        rgb = rgb.permute(0, 2, 3, 1)
    return rgb.reshape(*lead, *rgb.shape[1:]).contiguous()


def convert_yuv(
    batch: Batch, yuv_streams: dict[str, tuple[int, int, int, int]], layout: str = "chw"
) -> Batch:
    """Turn every I420 camera key of a batch into RGB uint8 (`yuv_frames_to_rgb`)."""
    for k, spec in yuv_streams.items():
        v = batch.get(k)
        if isinstance(v, np.ndarray):
            v = torch.from_numpy(v)
        if isinstance(v, torch.Tensor):
            batch[k] = yuv_frames_to_rgb(v, spec, layout)
    return batch


class YuvCollate:
    """Collate function that converts I420 camera keys to RGB after collating (for loaders
    without a device), then scales `scale_keys` to float32 in [0, 1]."""

    def __init__(
        self,
        collate_fn: Any,
        yuv_streams: dict[str, tuple[int, int, int, int]],
        layout: str = "chw",
        scale_keys: tuple[str, ...] = (),
    ) -> None:
        self.collate_fn = collate_fn
        self.yuv_streams = dict(yuv_streams)
        self.layout = layout
        self.scale_keys = tuple(scale_keys)

    def __call__(self, items: Any) -> Any:
        batch = self.collate_fn(items)
        if not isinstance(batch, dict):
            return batch
        batch = convert_yuv(batch, self.yuv_streams, self.layout)
        return scale_images(batch, self.scale_keys) if self.scale_keys else batch


def _axis_weights(n_in: int, n_out: int, device: torch.device) -> torch.Tensor:
    """(n_out, n_in) resampling matrix for one image axis: the exact area average of the
    covered source pixels when shrinking (as swscale's AREA filter), linear interpolation
    between pixel centres when growing."""
    if n_out == n_in:
        return torch.eye(n_in, device=device)
    i = torch.arange(n_out, dtype=torch.float64)
    j = torch.arange(n_in, dtype=torch.float64)
    if n_out < n_in:
        s = n_in / n_out
        lo, hi = (i * s)[:, None], ((i + 1) * s)[:, None]
        w = (torch.minimum(hi, j[None] + 1) - torch.maximum(lo, j[None])).clamp(min=0) / s
    else:
        x = ((i + 0.5) * n_in / n_out - 0.5).clamp(0, n_in - 1)
        j0 = x.floor().to(torch.int64)
        j1 = (j0 + 1).clamp(max=n_in - 1)
        frac = x - j0
        w = torch.zeros(n_out, n_in, dtype=torch.float64)
        rows = torch.arange(n_out)
        w.index_put_((rows, j0), 1 - frac, accumulate=True)
        w.index_put_((rows, j1), frac, accumulate=True)
    return w.to(device=device, dtype=torch.float32)


def resize_images(
    images: torch.Tensor,
    size: Any,
    mode: str = "stretch",
    weights: dict[tuple[int, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Resize (N, C, H, W) uint8 images to `size` by `mode` ("stretch", "pad" or "crop") on
    their device, the way `gripstream.renditions.resize_frames` resizes camera frames.

    weights: optional cache of axis matrices, reused across calls.
    """
    h, w = int(images.shape[-2]), int(images.shape[-1])
    g = geometry((h, w), size, mode)
    top, bottom, left, right = g.crop
    if g.size == (h, w) and (top, bottom, left, right) == (0, h, 0, w):
        return images
    cache = weights if weights is not None else {}

    def axis(n_in: int, n_out: int) -> torch.Tensor:
        m = cache.get((n_in, n_out))
        if m is None or m.device != images.device:
            m = cache[(n_in, n_out)] = _axis_weights(n_in, n_out, images.device)
        return m

    src = images[..., top:bottom, left:right].to(torch.float32)
    sh, sw = g.scaled
    scaled = axis(bottom - top, sh) @ src @ axis(right - left, sw).T
    scaled = scaled.round_().clamp_(0, 255).to(torch.uint8)
    if g.scaled == g.size:
        return scaled
    out = torch.zeros((*images.shape[:-2], *g.size), dtype=torch.uint8, device=images.device)
    oy, ox = g.offset
    out[..., oy : oy + sh, ox : ox + sw] = scaled
    return out


@dataclass
class _Chunk:
    """Decoded frames of one video chunk on the device: YUV planes, or RGB."""

    planes: tuple[torch.Tensor, ...]  # (y, u, v) or (rgb,) with rgb (F, 3, H, W)
    full_range: bool
    complete: bool

    @property
    def yuv(self) -> bool:
        return len(self.planes) == 3

    @property
    def frames(self) -> int:
        return int(self.planes[0].shape[0])

    @property
    def nbytes(self) -> int:
        return sum(int(p.numel()) * p.element_size() for p in self.planes)


class DeviceFrameDecoder:
    """Turns camera frame references from a `video_decode="device"` dataset into images on
    `device`.

    Chunks are decoded `threads` at a time and kept in a cache of `cache_bytes` (default:
    the dataset's `device_cache_bytes`) of device memory, as YUV planes. Like the CPU
    reader, the first read of a chunk decodes only up to the frame it needs and a second
    miss decodes the whole chunk. The dataset's `image_size` is honoured as in the workers:
    a matching stored rendition is decoded, else full frames are resized on the device.
    `hw_fallbacks` lists streams that the GPU could not decode (they were decoded in
    software instead), `stats` counts work done.
    """

    def __init__(
        self,
        dataset: Any,
        device: str | torch.device = "cuda",
        cache_bytes: int | None = None,
        threads: int = 2,
    ) -> None:
        if getattr(dataset, "video_decode", None) != "device":
            raise ValueError("the dataset must be made with video_decode='device'")
        self.dataset = dataset
        self.ds = dataset.ds
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        # cameras go by the key that batches hold them under, which a wrapper may have renamed
        key_of: Any = getattr(dataset, "sample_key", str)
        cams = {key_of(s): s for s in dataset.streams if dataset.kinds[s] is StreamKind.CAMERA}
        self.cameras = list(cams)
        meta = self.ds.manifest["streams"]
        renditions: dict[str, str] = getattr(dataset, "_src", {})
        resized: set[str] = getattr(dataset, "_resize", set())
        self.image_size = getattr(dataset, "image_size", None)
        self.resize_mode = getattr(dataset, "resize_mode", "stretch")
        # the stored stream each camera is read from: itself or a rendition ("cam@224x224")
        self.source = {k: renditions.get(s, s) for k, s in cams.items()}
        self.resized = {k for k, s in cams.items() if s in resized}
        self.decoded: dict[str, tuple[int, int]] = {}
        for s in self.cameras:
            base, _, key = self.source[s].partition("@")
            shape = meta[base]["renditions"][key]["shape"] if key else meta[base]["shape"]
            self.decoded[s] = (int(shape[0]), int(shape[1]))
        self.sizes: dict[str, tuple[int, int]] = dict(self.decoded)
        if self.image_size is not None:
            th, tw = self.image_size
            self.sizes.update({s: (int(th), int(tw)) for s in self.resized})
        self._weights: dict[tuple[int, int], torch.Tensor] = {}
        self.cache = _LRU(dataset.device_cache_bytes if cache_bytes is None else cache_bytes)
        hw = f"cuda:{device.index}" if device.type == "cuda" else None
        self.decoder = PacketDecoder(threads=1, hw_device=hw)
        self.threads = max(1, threads)
        self._pool = ThreadPoolExecutor(self.threads) if self.threads > 1 else None
        self._layouts: dict[tuple[int, str], CameraChunks] = {}
        self._warned: set[str] = set()
        self.stats = {"chunks_decoded": 0, "frames_decoded": 0, "frames_served": 0}

    @property
    def hw_fallbacks(self) -> dict[str, str]:
        return dict(self.decoder.hw_fallbacks)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    def _layout(self, ep: int, name: str) -> CameraChunks:
        key = (ep, name)
        lay = self._layouts.get(key)
        if lay is None:
            lay = self._layouts[key] = self.ds.camera_chunks(ep, self.source[name])
        return lay

    # -- decoding chunks ---------------------------------------------------------------------

    def _default_stream(self) -> Any:
        if self.device.type != "cuda":
            return _NullContext()
        return torch.cuda.stream(torch.cuda.default_stream(self.device))

    def _decode_chunk(self, name: str, ep: int, ci: int, need: int) -> _Chunk:
        lay = self._layout(ep, name)
        raw = self.ds.read_chunk(ep, self.source[name], ci)
        count = int(lay.counts[ci])
        h, w = int(lay.shape[0]), int(lay.shape[1])
        if lay.container != "packets":  # format v0: one small video file per chunk
            rgb = decode_frames(raw)[:count, :h, :w]
            return self._rgb_chunk(rgb, complete=True)
        need = min(need, count)
        frames = self.decoder.decode(raw, lay.codec, lay.coded_size, need)
        self.stats["chunks_decoded"] += 1
        self.stats["frames_decoded"] += len(frames)
        complete = need >= count
        fmt = frames[0].format.name
        full = int(getattr(frames[0], "color_range", 0) or 0) == 2  # AVCOL_RANGE_JPEG
        if fmt == "cuda":
            return self._cuda_chunk(frames, full, complete)
        if fmt == "yuv420p":
            ys, us, vs = [], [], []
            for f in frames:
                y, u, v = (_plane(p) for p in f.planes[:3])
                ys.append(y)
                us.append(u)
                vs.append(v)
            planes = tuple(torch.from_numpy(np.stack(p)) for p in (ys, us, vs))
            with self._default_stream():
                planes = tuple(p.to(self.device) for p in planes)
            return _Chunk(planes, full, complete)
        rgb = np.stack([f.to_ndarray(format="rgb24") for f in frames])
        return self._rgb_chunk(rgb, complete)

    def _rgb_chunk(self, rgb: npt.NDArray[np.uint8], complete: bool) -> _Chunk:
        t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(0, 3, 1, 2)
        with self._default_stream():
            t = t.contiguous().to(self.device)
        return _Chunk((t,), False, complete)

    def _cuda_chunk(self, frames: list[Any], full: bool, complete: bool) -> _Chunk:
        from torch.utils.dlpack import from_dlpack

        # FFmpeg copies each decoded picture out of NVDEC on the default (legacy) stream of
        # the primary context; copying the planes on that same stream orders the reads after
        # those writes without a host sync. The stacked copies are ours; the AVFrames go back
        # to FFmpeg's pool once these views are dropped.
        with torch.cuda.device(self.device), self._default_stream():
            y = torch.stack([from_dlpack(f.planes[0].__dlpack__()) for f in frames])
            uv = torch.stack([from_dlpack(f.planes[1].__dlpack__()) for f in frames])
            u = uv[..., 0].contiguous()
            v = uv[..., 1].contiguous()
        return _Chunk((y, u, v), full, complete)

    def _chunks(
        self, name: str, needs: dict[tuple[int, int], int]
    ) -> dict[tuple[int, int], _Chunk]:
        """Decoded chunks for {(episode, chunk): frames needed}, from cache or decoded now."""
        out: dict[tuple[int, int], _Chunk] = {}
        todo: list[tuple[tuple[int, int], int]] = []
        for key, need in needs.items():
            cached: _Chunk | None = self.cache.get((name, *key))
            if cached is not None and (cached.complete or cached.frames >= need):
                out[key] = cached
            else:  # a second miss on a chunk decodes all of it
                todo.append((key, 1 << 30 if cached is not None else need))

        def run(item: tuple[tuple[int, int], int]) -> _Chunk:
            (ep, ci), need = item
            return self._decode_chunk(name, ep, ci, need)

        if self._pool is not None and len(todo) > 1:
            done = list(self._pool.map(run, todo))
        else:
            done = [run(t) for t in todo]
        for (key, _), chunk in zip(todo, done, strict=True):
            self.cache.put((name, *key), chunk)
            out[key] = chunk
        if self.device.type == "cuda" and len(self._warned) < len(self.decoder.hw_fallbacks):
            for label, why in self.hw_fallbacks.items():
                if label not in self._warned:
                    self._warned.add(label)
                    warnings.warn(
                        f"{name}: the GPU cannot decode {label}, decoding it on the CPU in the "
                        f"training process instead ({why})",
                        RuntimeWarning,
                        stacklevel=3,
                    )
        return out

    # -- public ------------------------------------------------------------------------------

    def decode(self, name: str, refs: Any) -> torch.Tensor:
        """Images for frame references `refs` (..., 2) of camera `name`, on the device.

        Returns (..., 3, H, W) (or (..., H, W, 3) for `image_layout="hwc"`), uint8 or float32
        in [0, 1] following the dataset's `image_dtype`.
        """
        arr = refs.numpy() if isinstance(refs, torch.Tensor) else np.asarray(refs)
        arr = arr.astype(np.int64, copy=False)
        lead = arr.shape[:-1]
        h, w = self.sizes[name]
        dh, dw = self.decoded[name]
        flat = arr.reshape(-1, 2)
        if flat.shape[0] == 0:
            return self._finish(torch.zeros((0, 3, h, w), dtype=torch.uint8), lead, h, w)
        uniq, inverse = np.unique(flat, axis=0, return_inverse=True)
        eps, frames = uniq[:, 0], uniq[:, 1]
        chunk_of = np.empty(len(uniq), dtype=np.int64)
        offset = np.empty(len(uniq), dtype=np.int64)
        for episode in np.unique(eps).tolist():
            m = eps == episode
            lay = self._layout(int(episode), name)
            located = lay.locate(frames[m])
            chunk_of[m] = located
            offset[m] = frames[m] - lay.starts[located]
        needs: dict[tuple[int, int], int] = {}
        for ep, ci, off in zip(eps.tolist(), chunk_of.tolist(), offset.tolist(), strict=True):
            needs[(ep, ci)] = max(needs.get((ep, ci), 0), off + 1)
        chunks = self._chunks(name, needs)
        with self._default_stream():
            images = self._gather(chunks, eps, chunk_of, offset, dh, dw)
            if name in self.resized:
                images = resize_images(images, self.image_size, self.resize_mode, self._weights)
            inv = torch.as_tensor(np.asarray(inverse).reshape(-1), device=self.device)
            images = images.index_select(0, inv)
            self.stats["frames_served"] += int(flat.shape[0])
            return self._finish(images, lead, h, w)

    def _gather(
        self,
        chunks: dict[tuple[int, int], _Chunk],
        eps: npt.NDArray[np.int64],
        chunk_of: npt.NDArray[np.int64],
        offset: npt.NDArray[np.int64],
        h: int,
        w: int,
    ) -> torch.Tensor:
        """RGB (U, 3, h, w) uint8 for the unique references, in their order."""
        groups: dict[tuple[int, int], list[int]] = {}
        for i, key in enumerate(zip(eps.tolist(), chunk_of.tolist(), strict=True)):
            groups.setdefault(key, []).append(i)
        parts: list[torch.Tensor] = []
        order: list[int] = []
        # Convert YUV chunks that share a colour range together, in one kernel launch each.
        yuv: dict[bool, list[tuple[torch.Tensor, ...]]] = {}
        yuv_rows: dict[bool, list[int]] = {}
        for key, rows in groups.items():
            c = chunks[key]
            idx = torch.as_tensor(offset[rows], device=self.device)
            if c.yuv:
                yuv.setdefault(c.full_range, []).append(
                    tuple(p.index_select(0, idx) for p in c.planes)
                )
                yuv_rows.setdefault(c.full_range, []).extend(rows)
            else:
                parts.append(c.planes[0].index_select(0, idx)[:, :, :h, :w])
                order.extend(rows)
        for full, planes in yuv.items():
            y, u, v = (torch.cat([p[i] for p in planes]) for i in range(3))
            parts.append(yuv420_to_rgb(y, u, v, full)[:, :, :h, :w])
            order.extend(yuv_rows[full])
        out = torch.cat(parts) if len(parts) > 1 else parts[0]
        if order != list(range(len(order))):
            perm = np.empty(len(order), dtype=np.int64)
            perm[np.asarray(order)] = np.arange(len(order))
            out = out.index_select(0, torch.as_tensor(perm, device=self.device))
        return out

    def _finish(self, images: torch.Tensor, lead: tuple[int, ...], h: int, w: int) -> torch.Tensor:
        images = images.to(self.device).reshape(*lead, 3, h, w)
        if self.dataset.image_layout == "hwc":
            images = images.movedim(-3, -1)
        images = images.contiguous()
        if self.dataset.image_dtype == "float":
            images = images.to(torch.float32).div_(255.0)
        return images

    def __call__(self, batch: Batch) -> Batch:
        """Decode every camera key of a batch; other keys are returned unchanged."""
        return {k: self.decode(k, v) if k in self.sizes else v for k, v in batch.items()}


_LOADERS: weakref.WeakSet[DeviceLoader] = weakref.WeakSet()  # those that started a thread


@atexit.register
def _stop_threads() -> None:
    """Python kills daemon threads as it exits, and one that is inside torch then takes the whole
    process down with it (SIGABRT), so a script that stops inside an epoch would seem to fail."""
    for loader in list(_LOADERS):
        loader._join(timeout=10.0)


class DeviceLoader(ResumableLoader):
    """Puts every batch of `loader` on `device`, decoding camera frame references there.

    loader: a `make_dataloader` DataLoader (or `NumpyLoader`, whose numpy batches become
        tensors) over `dataset`. If `dataset` (default `loader.dataset`) was made with
        `video_decode="device"`, its cameras are decoded by a `DeviceFrameDecoder`; otherwise
        batches are only moved.
    prefetch: batches prepared ahead by a background thread (0: in the calling thread).
    decode_threads, cache_bytes: passed to `DeviceFrameDecoder`.
    scale_keys: uint8 camera keys turned into float32 in [0, 1] once on the device (see
        `make_dataloader`'s `image_dtype`).
    pin_memory: hand out batches of a CPU `device` in pinned memory, for a training loop that
        moves them to a GPU itself.

    Camera keys the dataset hands out as raw I420 planes (`yuv_streams`, from
    `image_format="yuv420"`) are converted to RGB on the device first.

    Iterate it like the loader; `len`, `set_epoch`, `sampler` and `batch_sampler` are
    forwarded. Tensors arrive ready on the current CUDA stream. `state_dict` and
    `load_state_dict` save and restore the place in an epoch, not counting the batches prepared
    ahead (see `gripstream.loader.resume`).
    """

    def __init__(
        self,
        loader: Any,
        dataset: Any = None,
        device: str | torch.device = "cuda",
        prefetch: int = 2,
        decode_threads: int = 2,
        cache_bytes: int | None = None,
        scale_keys: tuple[str, ...] = (),
        pin_memory: bool = False,
    ) -> None:
        self.loader = loader
        self.scale_keys = tuple(scale_keys)
        self.pin_memory = pin_memory
        self.dataset = dataset if dataset is not None else getattr(loader, "dataset", None)
        # I420 camera keys (`image_format="yuv420"`) become RGB here, before scaling
        self.yuv_streams: dict[str, tuple[int, int, int, int]] = dict(
            getattr(self.dataset, "yuv_streams", None) or {}
        )
        self.image_layout = getattr(self.dataset, "image_layout", "chw")
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.prefetch = max(0, prefetch)
        self.decoder: DeviceFrameDecoder | None = None
        if getattr(self.dataset, "video_decode", "worker") == "device":
            self.decoder = DeviceFrameDecoder(self.dataset, device, cache_bytes, decode_threads)
        self._thread: threading.Thread | None = None
        self._stop: threading.Event | None = None

    # -- forwarded loader API ----------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.loader)

    def set_epoch(self, epoch: int) -> None:
        _set_epoch(self.loader, epoch)

    @property
    def sampler(self) -> Any:
        return getattr(self.loader, "sampler", None)

    @property
    def batch_sampler(self) -> Any:
        return getattr(self.loader, "batch_sampler", None)

    def _inner(self) -> Any:
        return self.loader

    # -- moving batches ----------------------------------------------------------------------

    def to_device(self, batch: Batch) -> Batch:
        """Decode cameras and move every array or tensor of one batch to the device."""
        out: Batch = {}
        for k, v in batch.items():
            if self.decoder is not None and k in self.decoder.sizes:
                out[k] = self.decoder.decode(k, v)
            elif isinstance(v, torch.Tensor):
                out[k] = v.to(self.device, non_blocking=True)
            elif isinstance(v, np.ndarray):
                out[k] = torch.from_numpy(np.ascontiguousarray(v)).to(self.device)
            else:
                out[k] = v
        if self.yuv_streams:
            out = convert_yuv(out, self.yuv_streams, self.image_layout)
        if self.scale_keys:
            out = scale_images(out, self.scale_keys)
        if self.pin_memory and self.device.type == "cpu":
            out = {k: v.pin_memory() if isinstance(v, torch.Tensor) else v for k, v in out.items()}
        return out

    def __iter__(self) -> Iterator[Batch]:
        if self.prefetch == 0:
            start = self._begin()
            return self._counted(map(self.to_device, self.loader), start)
        return self._threaded()

    def _threaded(self) -> Iterator[Batch]:
        self._join()  # a loop left early: let its thread let go of the loader first
        yield from self._counted(self._from_thread(), self._begin())

    def _from_thread(self) -> Iterator[Batch]:
        cuda = self.device.type == "cuda"
        q: queue.Queue[Any] = queue.Queue(maxsize=self.prefetch)
        stop = threading.Event()
        end = object()

        def put(item: Any) -> bool:
            while not stop.is_set():
                try:
                    q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def produce() -> None:
            try:
                if cuda:
                    # The current CUDA device is per thread: without this, a DataLoader
                    # iterator made here would pin memory through GPU 0 on every rank.
                    torch.cuda.set_device(self.device)
                for batch in self.loader:
                    out = self.to_device(batch)
                    event = None
                    if cuda:
                        event = torch.cuda.current_stream(self.device).record_event()
                    if not put((out, event)):
                        return
                put(end)
            except BaseException as e:  # noqa: BLE001  handed to the consumer
                put(e)

        thread = threading.Thread(target=produce, name="gripstream-device-loader", daemon=True)
        self._thread, self._stop = thread, stop
        _LOADERS.add(self)
        thread.start()
        try:
            while True:
                item = q.get()
                if item is end:
                    return
                if isinstance(item, BaseException):
                    raise item
                out, event = item
                if event is not None:
                    stream = torch.cuda.current_stream(self.device)
                    stream.wait_event(event)
                    if stream != torch.cuda.default_stream(self.device):
                        for v in out.values():
                            if isinstance(v, torch.Tensor) and v.is_cuda:
                                v.record_stream(stream)
                yield out
        finally:
            stop.set()

    def _join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            assert self._stop is not None
            self._stop.set()
            self._thread.join(timeout)
            self._thread = None

    def close(self) -> None:
        """Stop the background thread and the decode threads."""
        self._join()
        if self.decoder is not None:
            self.decoder.close()


def _plane(plane: Any) -> npt.NDArray[np.uint8]:
    """A software frame plane as an (height, width) uint8 array (drops line padding)."""
    rows = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)
    return rows[: plane.height, : plane.width]


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None

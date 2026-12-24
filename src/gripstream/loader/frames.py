"""Framework-free frame dataset over a packed .gsx dataset: samples are dicts of numpy arrays.

`GsxFrameDataset` builds every sample; the PyTorch, NumPy and JAX loaders only change how
samples are batched and where the arrays end up, so all of them return the same values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.depth import Intrinsics, PointCloudSpec, depth_in_metres, depth_to_cloud
from gripstream.edits import EditPlan, Edits, Piece, load_edits
from gripstream.format.reader import GsxDataset
from gripstream.format.writer import PROFILE_GOP_SECONDS
from gripstream.loader.language import LanguageConfig, LanguageTable
from gripstream.loader.sampling import FrameIndex, nearest_indices
from gripstream.normalize import Normalizer, resolve_modes
from gripstream.renditions import MODES, parse_size, resize_frames, size_key
from gripstream.schema import IMAGE_KINDS, LOWDIM_KINDS, StreamKind
from gripstream.sensors import WindowResampler, pcm_to_float, same_rate

_INV_255 = np.float32(255.0)
_MAX_ALIGNED = 65536  # streams remembered as sharing (or not) the anchor's timestamps
MAX_REDECODED = 0.2  # frames an interleaved epoch may decode again, as a share of its frames


class GsxFrameDataset:
    """Map-style dataset: one item per frame of the anchor stream, as numpy arrays.

    delta_timestamps: LeRobot-style `{stream: [seconds offsets]}`. Each listed stream returns
        `len(offsets)` samples stacked on a new first axis, plus `<stream>_is_pad`.
    chunk_len: shortcut for action chunking: `action` returns the next `chunk_len` samples
        (`action_is_pad` marks samples past the episode end). Ignored for streams already in
        `delta_timestamps`.
    streams: which streams to load (default: all).
    image_dtype: None (default) keeps camera frames uint8 in every item, while
        `make_dataloader` and `NumpyLoader` still hand the model float32 in [0, 1] by
        scaling whole batches: on the device with `make_dataloader(device=...)` (workers
        then send a quarter of the bytes and do no conversion work), otherwise on the CPU
        after the workers (see `image_keys` and `scale_images`). "uint8" gives
        uint8 everywhere, loaders included: scale in the model. "float" gives float32 in
        [0, 1] straight from the dataset (LeRobot's convention), at about 2.4x the worker
        CPU per sample.
    image_layout: "chw" (PyTorch convention, default) or "hwc" (JAX and TensorFlow convention).
    normalize: True subtracts the mean and divides by the std from norm_stats.json for state
        and action streams. A `{stream: mode}` mapping picks a mode per stream instead:
        "mean_std", "min_max" (to [-1, 1]), "quantiles" (1st and 99th percentiles to [-1, 1])
        or "identity", with LeRobot's formulas (see `gripstream.normalize`); cameras can be
        normalised too (per channel, after scaling to [0, 1]; their items are then float32),
        given their stats in `norm_stats`.
    norm_stats: `{stream: {"mean": ..., "std": ..., ...}}` used instead of the dataset's
        norm_stats.json for the streams it names (for example the stats a pretrained policy
        was trained with). LeRobot's layout (`q01`, `q99`, tensors) is accepted.
    episodes: restrict to these episode positions (for train/val splits).
    root: a local folder or a remote URL (`s3://`, `gs://`, `https://`, `hf://`); `remote`
        keyword arguments (`cache_dir`, `block_size`, `readahead`, `storage_options`) go to
        `GsxDataset`.
    video_decode: "worker" (default) decodes camera frames in the loader workers.
        "device" leaves them encoded: each camera key holds frame references, int64
        `[episode, frame]` pairs (shape `(2,)`, or `(len(offsets), 2)` with
        `delta_timestamps`), and `DeviceLoader` (or `make_dataloader(device=...)`) decodes
        them in the training process, with NVDEC on NVIDIA GPUs. Images come out the same,
        to within video decoder rounding (PSNR above 45 dB), `image_size` included (a stored
        rendition is decoded there, or full frames are resized on the device). Depth streams
        and point clouds are still read in the workers.
    device_cache_bytes: decoded-frame cache of the device decoder, in device memory
        (default 1 GiB); also sizes the GOP pool of `shuffle="chunk"` in device mode.
    point_clouds: `{name: PointCloudSpec}` builds a fixed-size point cloud per sample from a
        depth stream (and optionally a registered camera for colour): `name` holds
        `(num_points, 3 or 6)` float32 and `<name>_valid` marks real (not repeated) points.
        With the depth stream in `delta_timestamps`, both gain a leading time axis and
        `<name>_is_pad` is added.
    image_size: (height, width) or "224x224" to resize every camera and depth stream to.
        A stored rendition of that size and `resize_mode` is read when the dataset has one
        (see `gripstream.renditions`); otherwise full frames are decoded and resized the same
        way (area filter for cameras, nearest-neighbour for depth). Point clouds always use
        full-resolution depth.
    resize_mode: "stretch", "pad" or "crop": how frames fit `image_size`.
    use_renditions: False always resizes full frames (for comparisons).
    language: add a text instruction to every sample, from the episode task and the
        `labels.json` caption and steps: a `LanguageConfig`, one template such as "{step}",
        a list of templates (first that applies wins) or True for the default
        ("task", "caption", "step"). See `gripstream.loader.language`.
    edits: True (default) honours the dataset's `edits.json` (trims, cut sections and
        splits made in the review dashboard, see `gripstream.edits`): every kept piece is an
        episode of its own, no sample comes from a cut range, and windows (`delta_timestamps`,
        `chunk_len`) pad at piece ends as they do at episode ends. `frame_index` counts from
        the piece start and `episode_index` is the index `gripstream apply-edits` gives the
        piece; timestamps stay those of the source. False reads the stored episodes as they
        are; an `Edits` object applies those edits instead. `episodes` still names source
        positions (all pieces of each).
    masks: True (or a list of camera names) adds `<camera>_mask` for every loaded camera
        with object masks in the dataset's `masks/` sidecar (see `gripstream.masks`): a
        uint8 `(H, W)` label image (resized with nearest-neighbour to `image_size`), each
        pixel the 1-based place of its object's label in `mask_labels`, 0 for background
        and for frames or episodes without masks. With the camera in `delta_timestamps` it
        gains the same time axis. Local datasets only.

    image_format: "rgb" (default) or "yuv420": camera streams stored as 4:2:0 video, at their
        stored size or a stored rendition's (no resize in the workers, no camera
        `normalize`), come out as the decoder's raw I420 planes, a flat uint8 array of
        `H*W*3/2` bytes (`(T, H*W*3/2)` with `delta_timestamps`): half the bytes of RGB and
        no colour conversion in the workers. `yuv_streams` lists them; `make_dataloader`
        with a device converts them to RGB there (`yuv_frames_to_rgb`), so the model sees
        the same images (to within rounding, PSNR above 45 dB). Other cameras stay RGB.

    Depth streams come out as float32 metres with invalid pixels set to 0, `(1, H, W)` for the
    "chw" layout or `(H, W, 1)` for "hwc". Point cloud streams (kind `points`) come out as
    stored, `(N, C)` float32, with NaN replaced by 0.
    """

    def __init__(
        self,
        root: str | Path,
        delta_timestamps: dict[str, Sequence[float]] | None = None,
        chunk_len: int | None = None,
        streams: Sequence[str] | None = None,
        image_dtype: str | None = None,
        normalize: bool | Mapping[str, str] = False,
        episodes: Sequence[int] | None = None,
        anchor: str | None = None,
        cache_bytes: int = 512 * 1024 * 1024,
        image_layout: str = "chw",
        video_decode: str = "worker",
        device_cache_bytes: int = 1024 * 1024 * 1024,
        point_clouds: Mapping[str, PointCloudSpec] | None = None,
        image_size: Any = None,
        resize_mode: str = "stretch",
        use_renditions: bool = True,
        language: Any = None,
        norm_stats: Mapping[str, Mapping[str, Any]] | None = None,
        edits: Any = True,
        masks: Any = False,
        audio_window: float | None = None,
        image_format: str = "rgb",
        **remote: Any,
    ) -> None:
        self.ds = GsxDataset(root, cache_bytes=cache_bytes, **remote)
        self.cache_bytes = cache_bytes
        self.streams = list(streams) if streams is not None else self.ds.stream_names
        meta = self.ds.manifest["streams"]
        missing = [s for s in self.streams if s not in meta]
        if missing:
            raise KeyError(f"unknown streams {missing}; available: {list(meta)}")
        self.kinds = {s: StreamKind(meta[s]["kind"]) for s in self.streams}
        self.delta = {
            k: np.asarray(v, dtype=np.float64) for k, v in (delta_timestamps or {}).items()
        }
        if chunk_len is not None and "action" in self.streams and "action" not in self.delta:
            self.chunk_len: int | None = int(chunk_len)
        else:
            self.chunk_len = None
        if image_dtype not in (None, "float", "uint8"):
            raise ValueError("image_dtype must be None, 'float' or 'uint8'")
        if image_layout not in ("chw", "hwc"):
            raise ValueError("image_layout must be 'chw' or 'hwc'")
        if video_decode not in ("worker", "device"):
            raise ValueError("video_decode must be 'worker' or 'device'")
        self.image_dtype = image_dtype or "uint8"  # what items hold
        # what loaders hand the model by default (see `make_dataloader`'s image_dtype)
        self.batch_image_dtype = image_dtype or "float"
        self.image_layout = image_layout
        self.video_decode = video_decode
        self.device_cache_bytes = int(device_cache_bytes)
        self.normalize = normalize
        self.anchor = anchor or next(
            (s for s in ("action", "observation.state") if s in meta),
            next(
                (s for s in meta if StreamKind(meta[s]["kind"]) in LOWDIM_KINDS),
                next(iter(meta)),
            ),
        )
        self.image_size = parse_size(image_size) if image_size is not None else None
        self.resize_mode = resize_mode
        if resize_mode not in MODES:
            raise ValueError(f"resize_mode must be one of {MODES}")
        self._src: dict[str, str] = {}  # stream -> stored rendition to read instead
        self._resize: set[str] = set()  # streams resized after decoding
        if self.image_size is not None:
            key = size_key(self.image_size)
            for s in self.streams:
                if self.kinds[s] not in IMAGE_KINDS:
                    continue
                r = (meta[s].get("renditions") or {}).get(key)
                if use_renditions and r is not None and r.get("mode") == resize_mode:
                    self._src[s] = f"{s}@{key}"
                else:
                    self._resize.add(s)
        self.depth_units = {
            s: float(meta[s]["depth_unit"]) if meta[s].get("depth_unit") is not None else None
            for s in meta
            if StreamKind(meta[s]["kind"]) is StreamKind.DEPTH
        }
        self.point_clouds: dict[str, PointCloudSpec] = {}
        for pc_name, spec in (point_clouds or {}).items():
            if isinstance(spec, Mapping):
                spec = PointCloudSpec(**spec)
            if pc_name in meta:
                raise ValueError(f"point cloud name {pc_name!r} is already a stream")
            if spec.depth not in self.depth_units:
                raise KeyError(f"point cloud {pc_name!r}: {spec.depth!r} is not a depth stream")
            if spec.rgb is not None and spec.rgb not in meta:
                raise KeyError(f"point cloud {pc_name!r}: no camera stream {spec.rgb!r}")
            self.point_clouds[pc_name] = spec
        self.plan: EditPlan | None = None
        if edits is not None and edits is not False:
            ed = edits if isinstance(edits, Edits) else load_edits(self.ds)
            if not ed.is_empty():
                plan = EditPlan(self.ds, ed, episodes)
                if plan.edited:
                    self.plan = plan
        if self.plan is None:
            self.index = FrameIndex(self.ds.stream_lengths(self.anchor), episodes)
        else:
            # one sample per anchor frame of each piece (a piece's own length counts its
            # longest stream, which may have more samples than the anchor)
            pieces = self.plan.pieces
            full = self.ds.stream_lengths(self.anchor)
            lengths = [
                full[p.pos]
                if p.ranges is None
                else p.ranges[self.anchor][1] - p.ranges[self.anchor][0]
                for p in pieces
            ]
            begins = [0 if p.ranges is None else p.ranges[self.anchor][0] for p in pieces]
            self.index = FrameIndex.from_pieces([p.pos for p in pieces], lengths, begins)
        self._check_intrinsics()
        rates = [
            float(meta[s]["rate_hz"])
            for s in meta
            if float(meta[s]["rate_hz"]) > 0 and meta[s]["kind"] != StreamKind.AUDIO.value
        ]
        anchor_rate = float(meta[self.anchor]["rate_hz"]) or 10.0
        self.audio_window = float(audio_window) if audio_window is not None else 1.0 / anchor_rate
        self._audio_n: dict[str, int] = {}
        self._audio_rate: dict[str, float] = {}  # of the windows: the first episode's
        self._resamplers: dict[tuple[str, float], WindowResampler] = {}
        for s in self.streams:
            if self.kinds[s] is StreamKind.AUDIO:
                if s in self.delta:
                    raise ValueError(f"{s!r} is audio: use audio_window, not delta_timestamps")
                sr = float(meta[s].get("sample_rate") or meta[s]["rate_hz"] or 1.0)
                self._audio_n[s] = max(1, int(round(self.audio_window * sr)))
                self._audio_rate[s] = sr
        self.tolerance = 0.5 / max(rates) if rates else 1e-4
        self._aligned: dict[tuple[Any, ...], bool] = {}
        self._tactile_2d = {  # tactile frames stored as (H, W): one channel is added
            s: len(meta[s]["shape"]) == 2
            for s in self.streams
            if self.kinds[s] is StreamKind.TACTILE
        }
        self.language: LanguageTable | None = None
        if language is not None and language is not False:
            self.language = LanguageTable.for_dataset(self.ds, LanguageConfig.coerce(language))
        self.masks: Any = None
        self.mask_labels: list[str] = []
        self.mask_cameras: list[str] = []
        if masks is not None and masks is not False:
            from gripstream.masks.store import Masks

            if self.ds.remote:
                raise ValueError("masks= needs a local dataset")
            self.masks = Masks.load(self.ds.root)
            cams = [s for s in self.streams if self.kinds[s] is StreamKind.CAMERA]
            if masks is not True:
                bad = [c for c in masks if c not in cams]
                if bad:
                    raise KeyError(f"masks: {bad} are not loaded camera streams")
                cams = list(masks)
            have = set(self.masks.cameras())
            self.mask_cameras = [c for c in cams if c in have or masks is not True]
            self.mask_labels = list(self.masks.labels)
        self.stats_override = {k: dict(v) for k, v in (norm_stats or {}).items()}
        self.norm_modes = self._norm_modes(normalize)
        self._norm: dict[str, Normalizer] = {}
        for name, mode in self.norm_modes.items():
            stats = self.stats_override.get(name) or self.ds.norm_stats.get(name)
            if stats is None:
                raise KeyError(f"normalize: no stats for {name!r}; pass norm_stats={{...}}")
            cam = self.kinds[name] is StreamKind.CAMERA
            axis = (-3 if image_layout == "chw" else -1) if cam else None
            self._norm[name] = Normalizer(mode, stats, axis)
        self.yuv_streams: dict[str, tuple[int, int, int, int]] = {}
        self.set_image_format(image_format)

    def set_image_format(self, image_format: str, streams: Sequence[str] | None = None) -> None:
        """Switch camera output between "rgb" and "yuv420" (see the class docs); loaders call
        this before their workers start. `streams` limits "yuv420" to these cameras."""
        if image_format not in ("rgb", "yuv420"):
            raise ValueError("image_format must be 'rgb' or 'yuv420'")
        self.image_format = image_format
        self.yuv_streams = {}
        if image_format == "rgb" or self.image_dtype == "float" or self.video_decode == "device":
            return
        for s in self.streams:
            if self.kinds[s] is not StreamKind.CAMERA or s in self._resize or s in self._norm:
                continue
            if streams is not None and s not in streams:
                continue
            src = self._src.get(s, s)
            coded = self.ds.stream_yuv_shape(src)
            if coded is None:
                continue
            h, w = self.ds._stream(0, src).shape[:2]
            self.yuv_streams[s] = (int(coded[0]), int(coded[1]), int(h), int(w))

    def _norm_modes(self, normalize: Any) -> dict[str, str]:
        stats = {*self.ds.norm_stats, *self.stats_override}
        lowdim = [
            s
            for s in self.streams
            if self.kinds[s] in (StreamKind.STATE, StreamKind.ACTION)
            and (normalize is not True or s in stats)
        ]
        cams = [s for s in self.streams if self.kinds[s] is StreamKind.CAMERA]
        modes = resolve_modes(normalize, lowdim, cams)
        if self.image_dtype != "float" and any(s in cams for s in modes):
            if self.batch_image_dtype != "float":
                raise ValueError("normalising cameras needs image_dtype='float' or None")
            # normalised frames are float per item; the batch scaling skips non-uint8 values
            self.image_dtype = "float"
        if self.video_decode == "device" and any(s in cams for s in modes):
            raise ValueError("normalising cameras is not supported with video_decode='device'")
        return modes

    @property
    def image_keys(self) -> tuple[str, ...]:
        """Sample keys that hold camera frames (uint8 unless `image_dtype="float"`); the keys
        `scale_images` turns into float32 in [0, 1]."""
        return tuple(s for s in self.streams if self.kinds[s] is StreamKind.CAMERA)

    def __len__(self) -> int:
        return len(self.index)

    @property
    def norm_stats(self) -> dict[str, Any]:
        return self.ds.norm_stats

    def cursor_bytes(self) -> int:
        """Memory one open segment holds under `shuffle="interleave"`: a forward-only decoder
        per loaded camera, each about six decoded frames plus fixed overhead (measured: 2.7 MB
        for a 480x640 H.264 stream). AV1 counts four times that: a dav1d context holds
        about twice the memory, and many of them side by side decode slower (on ALOHA, 8 open
        segments ran 249 samples/s, 23 ran 183)."""
        meta = self.ds.manifest["streams"]
        pack = self.ds.manifest.get("pack", {})
        # copied video (`PackOptions.copy_video`) is in the codec of its source, mostly AV1
        frames = 24 if pack.get("codec") == "av1" or pack.get("copy_video") else 6
        total = 0
        for s in self.streams:
            if self.kinds[s] is not StreamKind.CAMERA:
                continue
            h, w = meta[s]["shape"][:2]
            if self.image_size is not None and s in self._src:
                h, w = self.image_size
            total += frames * int(h) * int(w) * 3 // 2 + 256 * 1024
        return total

    def _camera_windows(self) -> list[tuple[int, int, int, int]]:
        """(frames before, frames after, frames across, frames per video chunk) of the window
        each camera stream is read with; before and after count from the sample's own frame."""
        meta = self.ds.manifest["streams"]
        offsets = {s: self.delta.get(s) for s in self.streams if self.kinds[s] is StreamKind.CAMERA}
        windows = list(offsets.items())
        windows += [(p.rgb, self.delta.get(p.depth)) for p in self.point_clouds.values() if p.rgb]
        out = []
        for name, d in windows:
            rate = float(meta[name]["rate_hz"]) or 1.0
            lo, hi = (float(np.min(d)), float(np.max(d))) if d is not None and d.size else (0, 0)
            before, after, across = (
                int(np.ceil(x * rate - 1e-3)) for x in (max(0.0, -lo), max(0.0, hi), hi - lo)
            )
            out.append((before, after, across, max(1, round(self._gop_seconds() * rate))))
        return out

    def chunks_per_run(self) -> int:
        """Consecutive video chunks that `shuffle="interleave"` reads as one segment.

        A segment that starts at a chunk reads its frames once. When samples also hold camera
        frames from before or after their own (`delta_timestamps`), its first samples need the
        chunk before it and its last ones the start of the next, which other segments decode
        too. Segments are made long enough to keep that under `MAX_REDECODED` of the frames."""
        again = 0.0  # chunks a segment decodes that are not its own
        for before, after, _, chunk in self._camera_windows():
            again = max(again, -(-before // chunk) + after / chunk)
        return max(1, int(np.ceil(again / MAX_REDECODED - 1e-9)))

    def use_cursors(self, max_open: int = 32) -> None:
        """Read camera chunks with forward-only decoders, `max_open` segments side by side
        (what `shuffle="interleave"` sets up; see `GsxDataset.set_video_access`). Each keeps
        just enough recent frames for this dataset's camera `delta_timestamps` windows."""
        keep, open_chunks = 2, 0
        for _, _, across, chunk in self._camera_windows():
            keep = max(keep, across + 2)
            # the chunks a window touches at once, and one that was just finished
            open_chunks += max(2, 1 - (-across // chunk))
        self.ds.set_video_access(
            "cursor", keep=keep, max_cursors=max_open * max(2, open_chunks) + 8
        )

    def _gop_seconds(self) -> float:
        pack = self.ds.manifest.get("pack", {})
        return float(pack.get("gop_seconds") or PROFILE_GOP_SECONDS.get(pack.get("profile"), 1.0))

    def video_segment(self) -> tuple[int, int]:
        """(anchor frames per camera GOP, decoded bytes of one GOP over the loaded cameras)."""
        gop_s = self._gop_seconds()
        meta = self.ds.manifest["streams"]
        anchor_rate = float(meta[self.anchor]["rate_hz"]) or 1.0
        seg_bytes = 0
        for s in self.streams:
            if self.kinds[s] in IMAGE_KINDS:
                h, w = meta[s]["shape"][:2]
                if self.image_size is not None and s in self._src:
                    h, w = self.image_size
                frames = max(1, round(gop_s * (float(meta[s]["rate_hz"]) or anchor_rate)))
                per = 2 if self.kinds[s] is StreamKind.DEPTH else 3 / 2  # gray16 or yuv420p
                seg_bytes += int(int(h) * int(w) * per) * frames
        return max(1, round(gop_s * anchor_rate)), seg_bytes

    def convert(self, name: str, arr: npt.NDArray[Any], ep: int | None = None) -> npt.NDArray[Any]:
        """Turn raw stream samples (of episode `ep`, whose depth unit counts) into model inputs:
        size, image layout and dtype, normalisation."""
        kind = self.kinds[name]
        if name in self.yuv_streams:
            return arr  # raw I420 planes, converted to RGB on the device
        if name in self._resize:
            arr = resize_frames(arr, self.image_size, self.resize_mode, kind)
        if kind is StreamKind.CAMERA:
            if self.image_layout == "chw":
                arr = np.moveaxis(arr, -1, -3)
            if self.image_dtype == "float":
                out: npt.NDArray[Any] = arr.astype(np.float32) / _INV_255
                return self._norm[name](out) if name in self._norm else out
            return arr  # a strided view is fine: collation copies it once into the batch
        if kind is StreamKind.DEPTH:
            unit = self.depth_units.get(name) if ep is None else self.ds.depth_unit(ep, name)
            m = depth_in_metres(arr, unit)
            return np.ascontiguousarray(
                m[..., None, :, :] if self.image_layout == "chw" else m[..., None]
            )
        if kind is StreamKind.POINTS:
            return np.nan_to_num(np.asarray(arr, dtype=np.float32), copy=False)
        if kind is StreamKind.AUDIO:
            return pcm_to_float(arr)
        if kind is StreamKind.TACTILE:
            if self._tactile_2d.get(name, False):
                arr = arr[..., None]
            if self.image_layout == "chw":
                arr = np.moveaxis(arr, -1, -3)
            arr = np.ascontiguousarray(arr)
            if arr.dtype == np.uint8:
                return arr.astype(np.float32) / _INV_255 if self.image_dtype == "float" else arr
            return arr.astype(np.float32)
        if name in self._norm:
            arr = self._norm[name](arr)
        return np.ascontiguousarray(arr)

    def _ts(self, piece: Piece | None, ep: int, name: str) -> tuple[npt.NDArray[np.float64], int]:
        """Timestamps of a stream inside the episode or piece, and the piece's first sample."""
        ts = self.ds.timestamps(ep, name)
        if piece is None or piece.ranges is None:
            return ts, 0
        lo, hi = piece.ranges[name]
        return ts[lo:hi], lo

    def _is_aligned(
        self,
        key: tuple[Any, ...],
        ts: npt.NDArray[np.float64],
        anchor_ts: npt.NDArray[np.float64],
    ) -> bool:
        """True when a stream shares the anchor's timestamps, so sample j is frame j."""
        hit = self._aligned.get(key)
        if hit is None:
            hit = ts.shape == anchor_ts.shape and bool(np.array_equal(ts, anchor_ts))
            if len(self._aligned) >= _MAX_ALIGNED:
                self._aligned.clear()
            self._aligned[key] = hit
        return hit

    def __getitem__(self, i: int) -> dict[str, Any]:
        k, frame = self.index.locate_piece(int(i))
        ep = int(self.index.episodes[k])
        piece = self.plan.pieces[k] if self.plan is not None else None
        anchor_ts, _ = self._ts(piece, ep, self.anchor)
        t0 = float(anchor_ts[min(frame, anchor_ts.shape[0] - 1)])
        info = self.ds.manifest["episodes"][ep]  # not `ds.episodes`, which copies the list
        item: dict[str, Any] = {
            "episode_index": np.int64(piece.index if piece is not None else info["index"]),
            "frame_index": np.int64(frame),
            "timestamp": np.float32(t0),
            "task": info.get("task") or "",
        }
        if self.language is not None:
            item.update(self.language.sample(ep, frame, t0))
        for name in self.streams:
            ts, lo = self._ts(piece, ep, name)
            refs = self.video_decode == "device" and self.kinds[name] is StreamKind.CAMERA
            if name in self._audio_n:
                self._add_audio(item, ep, ts, lo, t0, name)
            elif name in self.delta:
                idx, pad = nearest_indices(ts, t0 + self.delta[name], self.tolerance)
                idx = idx + lo
                if refs:
                    item[name] = np.stack([np.full_like(idx, ep), idx], axis=-1)
                else:
                    src = self._src.get(name, name)
                    yuv = name in self.yuv_streams
                    raw = self.ds.read_indices(ep, src, idx, yuv=yuv)
                    item[name] = self.convert(name, raw, ep)
                item[f"{name}_is_pad"] = pad
                if name in self.mask_cameras:
                    item[f"{name}_mask"] = np.stack([self._mask(ep, name, int(x)) for x in idx])
            else:
                key = (ep, -1 if piece is None else piece.part, name)
                if self._is_aligned(key, ts, anchor_ts):
                    j = frame
                else:
                    (j,), _ = nearest_indices(ts, np.array([t0]), self.tolerance)
                    j = int(j)
                n = ts.shape[0]
                j += lo
                if refs:
                    item[name] = np.array([ep, j], dtype=np.int64)
                elif name == "action" and self.chunk_len is not None:
                    block = self.ds.read(ep, name, j, min(j + self.chunk_len, lo + n))
                    j -= lo
                    pad = np.arange(j, j + self.chunk_len) >= n
                    if block.shape[0] < self.chunk_len:  # repeat the last action past the end
                        fill = np.repeat(block[-1:], self.chunk_len - block.shape[0], axis=0)
                        block = np.concatenate([block, fill])
                    item[name] = self.convert(name, block)
                    item[f"{name}_is_pad"] = pad
                else:
                    src = self._src.get(name, name)
                    yuv = name in self.yuv_streams
                    raw = self.ds.read(ep, src, j, j + 1, yuv=yuv)[0]
                    item[name] = self.convert(name, raw, ep)
                if name in self.mask_cameras:
                    item[f"{name}_mask"] = self._mask(ep, name, j)
        for pc_name, spec in self.point_clouds.items():
            self._add_cloud(item, int(i), ep, piece, t0, pc_name, spec)
        return item

    def _mask(self, ep: int, name: str, frame: int) -> npt.NDArray[np.uint8]:
        """The label image of camera `name` at stored frame `frame` of episode `ep`."""
        e = self.masks.episode(ep) if self.masks is not None else None
        if e is not None and name in e.sizes:
            out = e.label_image(name, frame, self.mask_labels)
        else:
            h, w = self.ds.manifest["streams"][name]["shape"][:2]
            out = np.zeros((int(h), int(w)), np.uint8)
        if self.image_size is not None:
            out = resize_frames(out, self.image_size, self.resize_mode, StreamKind.DEPTH)
        return np.ascontiguousarray(out)

    def _add_audio(
        self,
        item: dict[str, Any],
        ep: int,
        ts: npt.NDArray[np.float64],
        lo: int,
        t0: float,
        name: str,
    ) -> None:
        """The `audio_window` seconds of audio that end at the sample nearest `t0`: `name` is
        (samples, channels) float32 and `<name>_is_pad` marks samples before the start. Audio at
        another rate than the first episode's is resampled to that."""
        n_win, want = self._audio_n[name], self._audio_rate[name]
        (j,), _ = nearest_indices(ts, np.array([t0]), 0.0)
        end = int(j) + 1
        rate = self.ds.sample_rate(ep, name)
        if not same_rate(rate, want):
            to_want = self._resamplers.get((name, rate))
            if to_want is None:
                to_want = self._resamplers[name, rate] = WindowResampler(n_win, want, rate)
            past = self.ds.read(ep, name, lo + max(end - to_want.history, 0), lo + end)
            item[name], item[f"{name}_is_pad"] = to_want(self.convert(name, past))
            return
        start = end - n_win
        got = self.convert(name, self.ds.read(ep, name, lo + max(start, 0), lo + end))
        pad = np.zeros(n_win, dtype=bool)
        if start < 0:
            pad[:-start] = True
            fill = np.zeros((-start, *got.shape[1:]), dtype=got.dtype)  # silence
            got = np.concatenate([fill, got])
        item[name] = got
        item[f"{name}_is_pad"] = pad

    def _frame_at(
        self, ep: int, piece: Piece | None, name: str, t: npt.NDArray[np.float64]
    ) -> tuple[Any, Any]:
        """Samples of `name` nearest to times `t`, and which of them fall outside the episode."""
        ts, lo = self._ts(piece, ep, name)
        idx, pad = nearest_indices(ts, t, self.tolerance)
        return self.ds.read_indices(ep, name, idx + lo), pad

    def _check_intrinsics(self) -> None:
        """Every episode that is loaded needs intrinsics for the clouds whose spec has none."""
        for name, spec in self.point_clouds.items():
            if spec._intr is not None:
                continue
            episodes = np.unique(self.index.episodes).tolist()
            bad = [ep for ep in episodes if self.ds.intrinsics(ep, spec.depth) is None]
            if bad:
                shown = ", ".join(map(str, bad[:5])) + (", ..." if len(bad) > 5 else "")
                skip = " or leave these episodes out" if len(bad) < len(episodes) else ""
                raise ValueError(
                    f"point cloud {name!r}: the manifest has no intrinsics of {spec.depth!r} for "
                    f"{len(bad)} of {len(episodes)} episodes ({shown}); "
                    f"pass PointCloudSpec(intrinsics=(fx, fy, cx, cy)){skip}"
                )

    def _add_cloud(
        self,
        item: dict[str, Any],
        i: int,
        ep: int,
        piece: Piece | None,
        t0: float,
        name: str,
        spec: PointCloudSpec,
    ) -> None:
        intr = spec._intr or Intrinsics.from_any(self.ds.intrinsics(ep, spec.depth))
        offsets = self.delta.get(spec.depth)
        times = t0 + (offsets if offsets is not None else np.zeros(1))
        depth, pad = self._frame_at(ep, piece, spec.depth, times)
        rgb = self._frame_at(ep, piece, spec.rgb, times)[0] if spec.rgb is not None else None
        unit = self.ds.depth_unit(ep, spec.depth)
        rng = np.random.default_rng([spec.seed, i])
        clouds, valid = [], []
        for k in range(depth.shape[0]):
            cloud, is_fill = depth_to_cloud(
                depth_in_metres(depth[k], unit, np.float64),
                spec,
                intr,
                None if rgb is None else rgb[k],
                rng,
            )
            clouds.append(cloud)
            valid.append(~is_fill)
        if offsets is None:
            item[name], item[f"{name}_valid"] = clouds[0], valid[0]
        else:
            item[name], item[f"{name}_valid"] = np.stack(clouds), np.stack(valid)
            item[f"{name}_is_pad"] = pad


def scale_images(batch: dict[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    """Turn uint8 camera frames under `keys` into float32 in [0, 1], in place of the batch's
    values (a new dict is returned). Works on numpy arrays, torch tensors and JAX arrays, so
    the scaling runs wherever the batch already is (best: on the accelerator); values that are
    not uint8 are left alone, and so is a batch that is not a dict."""
    if not isinstance(batch, Mapping):
        return batch
    out = dict(batch)
    for k in keys:
        v = out.get(k)
        if v is None or str(getattr(v, "dtype", "")).removeprefix("torch.") != "uint8":
            continue
        if hasattr(v, "div_"):  # torch
            out[k] = v.float().div_(255.0)
        elif isinstance(v, np.ndarray):
            f = v.astype(np.float32)
            f /= _INV_255  # the same division as torch's, so both give identical floats
            out[k] = f
        else:  # JAX and other array libraries
            out[k] = v.astype("float32") / 255.0
    return out


class ScaledCollate:
    """A collate function that also scales uint8 camera frames under `keys` to float32 in
    [0, 1]; picklable, so it runs in loader workers."""

    def __init__(self, collate_fn: Any, keys: Sequence[str]) -> None:
        self.collate_fn = collate_fn
        self.keys = tuple(keys)

    def __call__(self, items: Sequence[Any]) -> Any:
        return scale_images(self.collate_fn(items), self.keys)


def collate(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Stack a list of samples into a batch: arrays gain a leading axis, strings become lists."""
    out: dict[str, Any] = {}
    for key, first in items[0].items():
        if isinstance(first, str):
            out[key] = [it[key] for it in items]
        else:
            out[key] = np.stack([np.asarray(it[key]) for it in items])
    return out

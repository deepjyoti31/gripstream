"""Export episodes to a LeRobot v3.0 dataset folder.

Works from any source gripstream can read (a `Reader`, a packed `GsxDataset`, or a plain
list of `Episode`). LeRobot needs every feature on one frame grid at one integer fps, so each
episode is put on the grid `t_k = k / fps` of its anchor stream (the first camera, else
`action`, else the longest stream); other streams are sampled by zero-order hold (the latest
sample at or before `t_k`). Streams that already share the anchor's timestamps are copied as is.

Layout written (the same as LeRobot 0.4 and later):

    meta/info.json, meta/stats.json, meta/tasks.parquet
    meta/episodes/chunk-000/file-000.parquet
    data/chunk-XXX/file-YYY.parquet
    videos/<camera>/chunk-XXX/file-YYY.mp4
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.export.common import anchor_stream as _anchor
from gripstream.export.common import episode_grid, resample_hold
from gripstream.export.common import iter_episodes as _iter_episodes
from gripstream.schema import Episode, Stream, StreamKind
from gripstream.stats import StatsAccumulator

LEROBOT_RESERVED = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
CHUNKS_SIZE = 1000
_VIDEO_ENCODERS = {"h264": ("libx264", "h264"), "av1": ("libsvtav1", "av1")}


def _pa() -> Any:
    try:
        import pyarrow as pa
        import pyarrow.parquet  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError("LeRobot export needs pyarrow: pip install 'gripstream[lerobot]'") from e
    return pa


def _feature_dtype(arr: npt.NDArray[Any]) -> str:
    if arr.dtype == np.bool_:
        return "bool"
    if arr.dtype.kind in "iu":
        return "int64"
    return "float32"


def _even(frames: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Pad odd heights and widths by one edge row or column (yuv420p needs even sizes)."""
    _, h, w, _ = frames.shape
    if h % 2 or w % 2:
        frames = np.pad(frames, ((0, 0), (0, h % 2), (0, w % 2), (0, 0)), mode="edge")
    return frames


class _VideoFile:
    """One growing MP4 per camera and file index; frame i gets pts i."""

    def __init__(self, path: Path, fps: int, width: int, height: int, codec: str, crf: int):
        from gripstream.video import _av

        av = _av()

        encoder, _ = _VIDEO_ENCODERS[codec]
        path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(path), mode="w")
        rate = Fraction(fps)
        self.stream = self.container.add_stream(encoder, rate=rate)
        cctx = self.stream.codec_context
        cctx.width, cctx.height, cctx.pix_fmt = width, height, "yuv420p"
        self.stream.time_base = Fraction(1, fps)
        gop = max(2, fps)  # one keyframe a second keeps seeking cheap
        opts = {"crf": str(crf), "g": str(gop)}
        if encoder == "libx264":
            opts.update({"preset": "veryfast", "bf": "0"})
        else:
            opts.update({"preset": "8"})
        cctx.options = opts
        self.frames = 0
        self.av = av

    def add(self, frames: npt.NDArray[np.uint8]) -> None:
        for img in frames:
            frame = self.av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24")
            frame.pts = self.frames
            self.frames += 1
            for packet in self.stream.encode(frame):
                self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


@dataclass
class _ImageStats:
    """Per-channel stats over sampled frames, in [0, 1], shaped (3, 1, 1) like LeRobot's."""

    n: int = 0
    total: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))
    total_sq: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))
    lo: npt.NDArray[np.float64] = field(default_factory=lambda: np.full(3, np.inf))
    hi: npt.NDArray[np.float64] = field(default_factory=lambda: np.full(3, -np.inf))
    samples: list[npt.NDArray[np.float64]] = field(default_factory=list)

    def add(self, frames: npt.NDArray[np.uint8]) -> None:
        step = max(1, frames.shape[0] // 20)
        px = frames[::step, ::4, ::4].reshape(-1, 3).astype(np.float64) / 255.0
        self.n += px.shape[0]
        self.total += px.sum(0)
        self.total_sq += (px**2).sum(0)
        self.lo = np.minimum(self.lo, px.min(0))
        self.hi = np.maximum(self.hi, px.max(0))
        self.samples.append(px[:: max(1, px.shape[0] // 2000)])

    def compute(self, count: int) -> dict[str, Any]:
        mean = self.total / max(self.n, 1)
        std = np.sqrt(np.maximum(self.total_sq / max(self.n, 1) - mean**2, 0))
        s = np.concatenate(self.samples) if self.samples else np.zeros((1, 3))

        def c(v: npt.NDArray[np.float64]) -> list[list[list[float]]]:
            return [[[float(x)]] for x in v]

        return {
            "mean": c(mean),
            "std": c(std),
            "min": c(self.lo),
            "max": c(self.hi),
            "q01": c(np.percentile(s, 1, axis=0)),
            "q99": c(np.percentile(s, 99, axis=0)),
            "count": [count],
        }


# depth and point clouds have no LeRobot feature; audio has one sample per PCM sample, not
# per frame, so it does not fit the frame grid (as in the other exporters)
SKIPPED_KINDS = (StreamKind.DEPTH, StreamKind.POINTS, StreamKind.AUDIO)


def export_lerobot(
    source: Any,
    out: str | Path,
    fps: float | None = None,
    codec: str = "h264",
    crf: int = 18,
    robot_type: str | None = None,
    episodes_per_file: int = 100,
    default_task: str = "",
    skipped: list[str] | None = None,
) -> dict[str, Any]:
    """Write `source` as a LeRobot v3.0 dataset under `out` and return its `info.json`.

    `fps` defaults to the first episode's anchor rate, rounded to an integer. `codec` is
    `"h264"` (fast) or `"av1"` (LeRobot's own default, smaller). Data and video files roll
    over every `episodes_per_file` episodes. Depth and point cloud streams are left out
    (LeRobot stores video as 8-bit colour), and so is audio (a sample per PCM sample does not
    fit the frame grid); their names are appended to `skipped` if given.
    """
    pa = _pa()
    import pyarrow.parquet as pq

    if codec not in _VIDEO_ENCODERS:
        raise ValueError(f"codec must be one of {sorted(_VIDEO_ENCODERS)}")
    root = Path(out)
    if (root / "meta" / "info.json").exists():
        raise FileExistsError(f"{root} already holds a dataset")
    (root / "meta").mkdir(parents=True, exist_ok=True)

    features: dict[str, dict[str, Any]] = {}
    cams: list[str] = []
    tasks: dict[str, int] = {}
    ep_rows: list[dict[str, Any]] = []
    stats = StatsAccumulator()
    img_stats: dict[str, _ImageStats] = {}
    videos: dict[str, _VideoFile] = {}
    tables: list[Any] = []
    file_index = 0
    eps_in_file = 0
    total = 0
    rate = 0

    def flush(final: bool = False) -> None:
        nonlocal tables, file_index, eps_in_file
        if tables:
            chunk = file_index // CHUNKS_SIZE
            path = (
                root
                / "data"
                / f"chunk-{chunk:03d}"
                / f"file-{file_index % CHUNKS_SIZE:03d}.parquet"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.concat_tables(tables), path)
        for v in videos.values():
            v.close()
        videos.clear()
        tables = []
        if not final:
            file_index += 1
            eps_in_file = 0

    for out_index, ep in enumerate(_iter_episodes(source)):
        if rate == 0:
            rate = int(round(fps if fps else _anchor(ep).rate_hz or 30.0))
        grid = episode_grid(ep, rate)
        n = grid.shape[0]
        names = [
            k
            for k, s in ep.streams.items()
            if k not in LEROBOT_RESERVED and s.kind not in SKIPPED_KINDS
        ]
        if not features and skipped is not None:
            skipped.extend(k for k, s in ep.streams.items() if s.kind in SKIPPED_KINDS)
        if not features:
            for name in names:
                s = ep.streams[name]
                if s.kind is StreamKind.CAMERA:
                    h, w = s.data.shape[1:3]
                    h, w = h + h % 2, w + w % 2
                    cams.append(name)
                    features[name] = {
                        "dtype": "video",
                        "shape": [h, w, 3],
                        "names": ["height", "width", "channels"],
                        "info": {
                            "video.height": h,
                            "video.width": w,
                            "video.codec": _VIDEO_ENCODERS[codec][1],
                            "video.pix_fmt": "yuv420p",
                            "video.is_depth_map": False,
                            "video.fps": rate,
                            "video.channels": 3,
                            "has_audio": False,
                        },
                    }
                    img_stats[name] = _ImageStats()
                else:
                    shape = list(s.data.shape[1:]) or [1]
                    features[name] = {
                        "dtype": _feature_dtype(s.data),
                        "shape": shape,
                        "names": None,
                    }
        missing = [k for k in features if k not in ep.streams]
        if missing:
            raise ValueError(f"episode {ep.index}: missing streams {missing} found in episode 0")

        task = ep.task or default_task
        task_index = tasks.setdefault(task, len(tasks))
        cols: dict[str, Any] = {}
        held: dict[str, Stream] = {}
        for name in features:
            s = ep.streams[name]
            data = resample_hold(s.timestamps, s.data, grid)
            held[name] = Stream(name, s.kind, data, grid - grid[0])
            if s.kind is StreamKind.CAMERA:
                continue
            dt = features[name]["dtype"]
            if features[name]["shape"] == [1]:
                cols[name] = pa.array(np.asarray(data).reshape(n).astype(dt))
            else:
                cols[name] = pa.array(np.asarray(data).astype(dt).tolist())
        ts = (np.arange(n) / rate).astype(np.float32)
        cols["timestamp"] = pa.array(ts)
        cols["frame_index"] = pa.array(np.arange(n, dtype=np.int64))
        cols["episode_index"] = pa.array(np.full(n, out_index, dtype=np.int64))
        cols["index"] = pa.array(np.arange(total, total + n, dtype=np.int64))
        cols["task_index"] = pa.array(np.full(n, task_index, dtype=np.int64))
        tables.append(pa.table(cols))
        stats.add(Episode(ep.index, held))

        row: dict[str, Any] = {
            "episode_index": out_index,
            "tasks": [task],
            "length": n,
            "data/chunk_index": file_index // CHUNKS_SIZE,
            "data/file_index": file_index % CHUNKS_SIZE,
            "dataset_from_index": total,
            "dataset_to_index": total + n,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        for cam in cams:
            frames = _even(np.asarray(held[cam].data, dtype=np.uint8))
            if cam not in videos:
                chunk = file_index // CHUNKS_SIZE
                vpath = (
                    root
                    / "videos"
                    / cam
                    / f"chunk-{chunk:03d}"
                    / f"file-{file_index % CHUNKS_SIZE:03d}.mp4"
                )
                h, w = frames.shape[1:3]
                videos[cam] = _VideoFile(vpath, rate, w, h, codec, crf)
            start = videos[cam].frames / rate
            videos[cam].add(frames)
            img_stats[cam].add(frames)
            row[f"videos/{cam}/chunk_index"] = file_index // CHUNKS_SIZE
            row[f"videos/{cam}/file_index"] = file_index % CHUNKS_SIZE
            row[f"videos/{cam}/from_timestamp"] = start
            row[f"videos/{cam}/to_timestamp"] = start + n / rate
        ep_rows.append(row)
        total += n
        eps_in_file += 1
        del ep, held, cols  # free this episode before the next one is decoded
        if eps_in_file >= episodes_per_file:
            flush()
    flush(final=True)
    if not ep_rows:
        raise ValueError("no episodes to export")

    ep_path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(ep_rows), ep_path)
    _write_tasks(pa, pq, root / "meta" / "tasks.parquet", tasks)

    stats_out: dict[str, Any] = {}
    for name, st in stats.compute().items():
        st = dict(st)
        st["q01"], st["q99"] = st.pop("p01"), st.pop("p99")
        st["count"] = [st["count"]]
        stats_out[name] = st
    for cam, ist in img_stats.items():
        stats_out[cam] = ist.compute(total)
    (root / "meta" / "stats.json").write_text(json.dumps(stats_out, indent=2))

    for k, dt in (
        ("timestamp", "float32"),
        ("frame_index", "int64"),
        ("episode_index", "int64"),
        ("index", "int64"),
        ("task_index", "int64"),
    ):
        features[k] = {"dtype": dt, "shape": [1], "names": None}
    info = {
        "codebase_version": "v3.0",
        "robot_type": robot_type,
        "total_episodes": len(ep_rows),
        "total_frames": total,
        "total_tasks": len(tasks),
        "chunks_size": CHUNKS_SIZE,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 500,
        "fps": rate,
        "splits": {"train": f"0:{len(ep_rows)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": (
            "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4" if cams else None
        ),
        "features": features,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    return info


def _write_tasks(pa: Any, pq: Any, path: Path, tasks: dict[str, int]) -> None:
    """tasks.parquet as pandas writes it: task strings as the index, one task_index column."""
    names = sorted(tasks, key=lambda t: tasks[t])
    table = pa.table(
        {
            "task_index": pa.array([tasks[t] for t in names], pa.int64()),
            "__index_level_0__": pa.array(names, pa.string()),
        }
    )
    pandas_meta = {
        "index_columns": ["__index_level_0__"],
        "column_indexes": [],
        "columns": [
            {
                "name": "task_index",
                "field_name": "task_index",
                "pandas_type": "int64",
                "numpy_type": "int64",
                "metadata": None,
            },
            {
                "name": None,
                "field_name": "__index_level_0__",
                "pandas_type": "unicode",
                "numpy_type": "object",
                "metadata": None,
            },
        ],
        "creator": {"library": "gripstream"},
        "pandas_version": "2.2.0",
    }
    table = table.replace_schema_metadata({b"pandas": json.dumps(pandas_meta).encode()})
    pq.write_table(table, path)

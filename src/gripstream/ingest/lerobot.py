"""LeRobot dataset reader (codebase versions v2.0, v2.1 and v3.0).

Reads a local dataset folder, or a Hugging Face repo id (downloaded with huggingface_hub).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.ingest.base import Reader
from gripstream.schema import Episode, Stream, StreamKind

_SKIP_COLUMNS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def _pq() -> Any:
    try:
        import pyarrow.parquet as pq
    except ImportError as e:  # pragma: no cover
        raise ImportError("LeRobot support needs pyarrow: pip install 'gripstream[lerobot]'") from e
    return pq


def _resolve_root(source: str | Path, revision: str | None) -> Path:
    p = Path(source)
    if p.exists():
        return p
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:  # pragma: no cover
        raise FileNotFoundError(
            f"{source} is not a local folder; install huggingface_hub to download repo ids"
        ) from e
    return Path(snapshot_download(repo_id=str(source), repo_type="dataset", revision=revision))


def _kind(name: str, feature: dict[str, Any]) -> StreamKind:
    if feature.get("dtype") in ("video", "image"):
        return StreamKind.CAMERA
    if name == "action" or name.startswith("action."):
        return StreamKind.ACTION
    if name.startswith("observation"):
        return StreamKind.STATE
    return StreamKind.OTHER


def _column(table: Any, name: str) -> npt.NDArray[Any]:
    col = table.column(name).combine_chunks()
    try:
        flat = col.flatten() if hasattr(col, "flatten") else col
        values = np.asarray(flat.to_numpy(zero_copy_only=False))
        return values.reshape(len(col), -1) if len(values) != len(col) else values
    except Exception:  # noqa: BLE001  list types of uneven length, fall back to python
        return np.asarray(col.to_pylist())


@dataclass
class _EpisodeInfo:
    index: int
    length: int
    tasks: list[str]
    data_file: Path
    row_from: int | None = None  # v3: rows inside a shared parquet file
    row_to: int | None = None
    videos: dict[str, tuple[Path, float, float | None]] = field(default_factory=dict)


@dataclass
class LeRobotReader(Reader):
    """Read a LeRobot dataset as `Episode` objects.

    Image features stored as PNG bytes in parquet are decoded with Pillow; video features are
    decoded from MP4 with PyAV.
    """

    source: str | Path
    revision: str | None = None
    root: Path = field(init=False)
    info: dict[str, Any] = field(init=False, repr=False)
    _episodes: list[_EpisodeInfo] = field(default_factory=list, init=False, repr=False)
    _task_names: dict[int, str] | None = field(default=None, init=False, repr=False)

    format_name = "lerobot"

    def __post_init__(self) -> None:
        self.root = _resolve_root(self.source, self.revision)
        info_path = self.root / "meta" / "info.json"
        if not info_path.exists():
            raise FileNotFoundError(f"{info_path} not found; is this a LeRobot v2/v3 dataset?")
        self.info = json.loads(info_path.read_text())
        version = str(self.info.get("codebase_version", "v2.0"))
        if version.startswith("v3"):
            self._episodes = self._index_v3()
        elif version.startswith("v2"):
            self._episodes = self._index_v2()
        else:
            raise ValueError(f"unsupported LeRobot codebase_version {version}")

    @property
    def version(self) -> str:
        return str(self.info.get("codebase_version"))

    @property
    def fps(self) -> float:
        return float(self.info["fps"])

    @property
    def name(self) -> str:
        return str(self.source).rstrip("/").split("/")[-1]

    @property
    def features(self) -> dict[str, dict[str, Any]]:
        return dict(self.info.get("features", {}))

    @property
    def video_keys(self) -> list[str]:
        return [k for k, f in self.features.items() if f.get("dtype") == "video"]

    @property
    def num_episodes(self) -> int:
        return len(self._episodes)

    def dim_names(self, feature: str) -> list[str] | None:
        """Per-dimension names of a low-dim feature from info.json, if it lists them."""
        feat = self.features.get(feature, {})
        if feat.get("dtype") in ("video", "image"):
            return None
        names = feat.get("names")
        if isinstance(names, dict) and len(names) == 1:  # v2 style: {"motors": [...]}
            names = next(iter(names.values()))
        if isinstance(names, list) and all(isinstance(n, str) for n in names):
            shape = feat.get("shape") or [len(names)]
            return list(names) if len(names) == int(np.prod(shape)) else None
        return None

    # -- indexing ----------------------------------------------------------------------------

    def _index_v2(self) -> list[_EpisodeInfo]:
        chunks_size = int(self.info.get("chunks_size", 1000))
        tasks_by_index: dict[int, str] = {}
        tasks_file = self.root / "meta" / "tasks.jsonl"
        if tasks_file.exists():
            for line in tasks_file.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    tasks_by_index[int(row["task_index"])] = row["task"]
        eps: list[_EpisodeInfo] = []
        for line in (self.root / "meta" / "episodes.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            idx = int(row["episode_index"])
            chunk = idx // chunks_size
            data_file = self.root / self.info["data_path"].format(
                episode_chunk=chunk, episode_index=idx
            )
            videos: dict[str, tuple[Path, float, float | None]] = {}
            for key in self.video_keys:
                vp = self.root / self.info["video_path"].format(
                    episode_chunk=chunk, video_key=key, episode_index=idx
                )
                videos[key] = (vp, 0.0, None)
            tasks = row.get("tasks") or []
            eps.append(_EpisodeInfo(idx, int(row["length"]), list(tasks), data_file, videos=videos))
        eps.sort(key=lambda e: e.index)
        return eps

    def _index_v3(self) -> list[_EpisodeInfo]:
        pq = _pq()
        files = sorted((self.root / "meta" / "episodes").rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no episode metadata under {self.root / 'meta' / 'episodes'}")
        rows: list[dict[str, Any]] = []
        for f in files:
            rows.extend(pq.read_table(f).to_pylist())
        eps: list[_EpisodeInfo] = []
        for row in rows:
            idx = int(row["episode_index"])
            data_file = self.root / self.info["data_path"].format(
                chunk_index=int(row["data/chunk_index"]), file_index=int(row["data/file_index"])
            )
            videos: dict[str, tuple[Path, float, float | None]] = {}
            for key in self.video_keys:
                vp = self.root / self.info["video_path"].format(
                    video_key=key,
                    chunk_index=int(row[f"videos/{key}/chunk_index"]),
                    file_index=int(row[f"videos/{key}/file_index"]),
                )
                videos[key] = (
                    vp,
                    float(row[f"videos/{key}/from_timestamp"]),
                    float(row[f"videos/{key}/to_timestamp"]),
                )
            eps.append(
                _EpisodeInfo(
                    idx,
                    int(row["length"]),
                    list(row.get("tasks") or []),
                    data_file,
                    row_from=int(row["dataset_from_index"]),
                    row_to=int(row["dataset_to_index"]),
                    videos=videos,
                )
            )
        eps.sort(key=lambda e: e.index)
        return eps

    def _tasks_by_index(self) -> dict[int, str]:
        """task_index -> task string from meta/tasks.parquet (v3) or meta/tasks.jsonl (v2)."""
        if self._task_names is None:
            names: dict[int, str] = {}
            pq_file = self.root / "meta" / "tasks.parquet"
            jsonl = self.root / "meta" / "tasks.jsonl"
            if pq_file.exists():
                table = _pq().read_table(pq_file)
                # LeRobot writes the task string as the pandas index of this table
                col = next(
                    (c for c in ("task", "__index_level_0__") if c in table.column_names), None
                )
                if col is not None and "task_index" in table.column_names:
                    for i, t in zip(
                        table.column("task_index").to_pylist(),
                        table.column(col).to_pylist(),
                        strict=True,
                    ):
                        names[int(i)] = str(t)
            elif jsonl.exists():
                for line in jsonl.read_text().splitlines():
                    if line.strip():
                        row = json.loads(line)
                        names[int(row["task_index"])] = str(row["task"])
            self._task_names = names
        return self._task_names

    # -- reading -----------------------------------------------------------------------------

    def _read_table(self, ep: _EpisodeInfo) -> Any:
        pq = _pq()
        import pyarrow.compute as pc

        table = pq.read_table(ep.data_file)
        if "episode_index" in table.column_names:
            table = table.filter(pc.equal(table["episode_index"], ep.index))
        return table

    def read_episode(self, index: int) -> Episode:
        from gripstream.video import decode_time_range

        ep = self._episodes[index]
        table = self._read_table(ep)
        n = table.num_rows
        if "timestamp" in table.column_names:
            ts = np.asarray(table.column("timestamp").to_numpy(), dtype=np.float64)
            ts = ts - ts[0] if n else ts
        else:
            ts = np.arange(n, dtype=np.float64) / self.fps

        # decode every camera at once: FFmpeg releases the GIL, so this scales with cores
        decoded: dict[str, Any] = {}
        videos = [k for k in self.video_keys if k not in _SKIP_COLUMNS]
        if videos:
            from concurrent.futures import ThreadPoolExecutor

            def _decode(key: str) -> npt.NDArray[np.uint8]:
                path, start, end = ep.videos[key]
                if end is None:  # v2: one file per episode
                    end = start + n / self.fps
                frames, _ = decode_time_range(path, start, end, expected=n)
                return frames

            with ThreadPoolExecutor(len(videos)) as pool:
                decoded = dict(zip(videos, pool.map(_decode, videos), strict=True))

        streams: dict[str, Stream] = {}
        for name, feat in self.features.items():
            if name in _SKIP_COLUMNS:
                continue
            kind = _kind(name, feat)
            if feat.get("dtype") == "video":
                frames = decoded[name]
                if frames.shape[0] != n:
                    frames = _fit_length(frames, n, name, ep.index)
                streams[name] = Stream(name, kind, frames, ts.copy())
            elif feat.get("dtype") == "image":
                if name not in table.column_names:
                    continue
                streams[name] = Stream(name, kind, _decode_images(table.column(name)), ts.copy())
            elif name in table.column_names:
                data = _column(table, name)
                dtype = np.float32 if data.dtype.kind == "f" else data.dtype
                streams[name] = Stream(name, kind, np.asarray(data, dtype=dtype), ts.copy())

        if not ep.tasks and "task_index" in table.column_names:
            # some datasets leave "tasks" out of the episode metadata; the frames still carry
            # task_index, which meta/tasks.parquet (or tasks.jsonl) maps to the task string
            names = self._tasks_by_index()
            seen = dict.fromkeys(int(i) for i in table.column("task_index").to_pylist())
            ep.tasks = [names[i] for i in seen if i in names]
        task = ep.tasks[0] if ep.tasks else None
        return Episode(
            index=ep.index,
            streams=streams,
            task=task,
            metadata={
                "lerobot_version": self.version,
                "tasks": ep.tasks,
                "names": {n: self.dim_names(n) for n in streams if self.dim_names(n)},
            },
        )


def _fit_length(
    frames: npt.NDArray[np.uint8], n: int, name: str, episode: int
) -> npt.NDArray[np.uint8]:
    """Tolerate off-by-one frame counts at file boundaries; refuse larger gaps."""
    diff = frames.shape[0] - n
    if abs(diff) > 2 or frames.shape[0] == 0:
        raise ValueError(
            f"episode {episode}, {name}: decoded {frames.shape[0]} frames, expected {n}"
        )
    if diff > 0:
        return frames[:n]
    pad = np.repeat(frames[-1:], -diff, axis=0)
    return np.concatenate([frames, pad])


def _decode_images(col: Any) -> npt.NDArray[np.uint8]:
    from io import BytesIO

    from PIL import Image

    out = []
    for item in col.to_pylist():
        raw = item["bytes"] if isinstance(item, dict) else item
        out.append(np.asarray(Image.open(BytesIO(raw)).convert("RGB")))
    return np.stack(out)

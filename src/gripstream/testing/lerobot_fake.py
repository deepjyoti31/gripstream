"""Write small synthetic datasets in LeRobot v2.1 or v3.0 layout, for tests and benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.testing.synthetic import make_episode
from gripstream.video import encode_frames


def write_fake_lerobot(
    root: str | Path,
    version: str = "v2.1",
    num_episodes: int = 3,
    num_frames: int = 20,
    fps: int = 10,
    image_size: tuple[int, int] = (32, 32),
) -> Path:
    """Create a dataset with one video camera, `observation.state` and `action` (dim 4)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    cam = "observation.images.top"
    h, w = image_size
    episodes = [
        make_episode(
            i, num_frames=num_frames + i, fps=fps, image_size=image_size, state_dim=4, action_dim=4
        )
        for i in range(num_episodes)
    ]
    joints = ["joint_0", "joint_1", "joint_2", "gripper"]
    # v3 lists names directly; v2 datasets usually wrap them as {"motors": [...]}
    names: object = joints if version.startswith("v3") else {"motors": joints}
    features = {
        "observation.state": {"dtype": "float32", "shape": [4], "names": names},
        "action": {"dtype": "float32", "shape": [4], "names": names},
        cam: {"dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channel"]},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }

    def table_for(ep_idx: int, offset: int) -> pa.Table:
        ep = episodes[ep_idx]
        n = ep.streams["action"].num_samples
        return pa.table(
            {
                "observation.state": pa.array(list(ep.streams["observation.state"].data)),
                "action": pa.array(list(ep.streams["action"].data)),
                "timestamp": pa.array(np.arange(n, dtype=np.float32) / fps),
                "frame_index": pa.array(np.arange(n)),
                "episode_index": pa.array(np.full(n, ep_idx)),
                "index": pa.array(np.arange(offset, offset + n)),
                "task_index": pa.array(np.zeros(n, dtype=np.int64)),
            }
        )

    total = sum(e.streams["action"].num_samples for e in episodes)
    if version.startswith("v2"):
        info: dict[str, Any] = {
            "codebase_version": version,
            "fps": fps,
            "total_episodes": num_episodes,
            "total_frames": total,
            "chunks_size": 1000,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": (
                "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
            ),
            "features": features,
        }
        offset = 0
        lines = []
        for i, ep in enumerate(episodes):
            n = ep.streams["action"].num_samples
            data = root / info["data_path"].format(episode_chunk=0, episode_index=i)
            data.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table_for(i, offset), data)
            vid = root / info["video_path"].format(episode_chunk=0, video_key=cam, episode_index=i)
            vid.parent.mkdir(parents=True, exist_ok=True)
            vid.write_bytes(
                encode_frames(
                    np.asarray(ep.streams["observation.images.cam0"].data, dtype=np.uint8),
                    fps,
                    crf=18,
                )
            )
            lines.append(json.dumps({"episode_index": i, "tasks": [ep.task], "length": n}))
            offset += n
        (root / "meta" / "episodes.jsonl").write_text("\n".join(lines) + "\n")
        (root / "meta" / "tasks.jsonl").write_text(
            json.dumps({"task_index": 0, "task": episodes[0].task}) + "\n"
        )
    elif version.startswith("v3"):
        info = {
            "codebase_version": version,
            "fps": fps,
            "total_episodes": num_episodes,
            "total_frames": total,
            "chunks_size": 1000,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": features,
        }
        tables, frames, rows = [], [], []
        offset, t0 = 0, 0.0
        for i, ep in enumerate(episodes):
            n = ep.streams["action"].num_samples
            tables.append(table_for(i, offset))
            frames.append(np.asarray(ep.streams["observation.images.cam0"].data, dtype=np.uint8))
            rows.append(
                {
                    "episode_index": i,
                    "tasks": [ep.task],
                    "length": n,
                    "data/chunk_index": 0,
                    "data/file_index": 0,
                    "dataset_from_index": offset,
                    "dataset_to_index": offset + n,
                    f"videos/{cam}/chunk_index": 0,
                    f"videos/{cam}/file_index": 0,
                    f"videos/{cam}/from_timestamp": t0,
                    f"videos/{cam}/to_timestamp": t0 + n / fps,
                }
            )
            offset += n
            t0 += n / fps
        data = root / info["data_path"].format(chunk_index=0, file_index=0)
        data.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.concat_tables(tables), data)
        vid = root / info["video_path"].format(video_key=cam, chunk_index=0, file_index=0)
        vid.parent.mkdir(parents=True, exist_ok=True)
        vid.write_bytes(encode_frames(np.concatenate(frames), fps, crf=18, gop=fps))
        ep_meta = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
        ep_meta.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), ep_meta)
        pq.write_table(
            pa.table({"task_index": [0], "__index_level_0__": [episodes[0].task]}),
            root / "meta" / "tasks.parquet",
        )
    else:
        raise ValueError(f"unsupported version {version}")
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    return root

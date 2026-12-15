"""Write a small RLDS dataset in TFDS on-disk layout without TensorFlow, for tests."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.export.tfrecord import encode_example, write_tfrecord
from gripstream.testing.synthetic import make_episode

_TFDS = "tensorflow_datasets.core.features."
_FD = _TFDS + "features_dict.FeaturesDict"
_TEXT = _TFDS + "text_feature.Text"
_DATASET = _TFDS + "dataset_feature.Dataset"
_IMAGE = _TFDS + "image_feature.Image"
_TENSOR = _TFDS + "tensor_feature.Tensor"

# -- dataset -----------------------------------------------------------------------------------


def _tensor(shape: list[int], dtype: str) -> dict[str, Any]:
    return {
        "pythonClassName": _TENSOR,
        "tensor": {
            "shape": {"dimensions": [str(d) for d in shape]},
            "dtype": dtype,
            "encoding": "none",
        },
    }


def write_fake_rlds(
    root: str | Path,
    num_episodes: int = 3,
    num_frames: int = 10,
    image_size: tuple[int, int] = (16, 16),
    shards: int = 2,
    depth: bool = False,
) -> Path:
    """An Open X-Embodiment style dataset (`<root>/fake_rlds/1.0.0/`), PNG images, 7-dim
    state and action, a language instruction and reward/terminal flags.

    With `depth`, adds `observation/depth` (16-bit PNG Image feature, millimetres, as in
    ManiSkill) and `observation/wrist_depth` (float32 metres tensor `(H, W, 1)`, as in
    Stanford RoboCook), both from `make_episode(..., depth_cameras=1)`."""
    from PIL import Image

    out = Path(root) / "fake_rlds" / "1.0.0"
    out.mkdir(parents=True, exist_ok=True)
    h, w = image_size
    step_features = {
        "observation": {
            "pythonClassName": _FD,
            "featuresDict": {
                "features": {
                    "image": {
                        "pythonClassName": _IMAGE,
                        "image": {
                            "shape": {"dimensions": [str(h), str(w), "3"]},
                            "dtype": "uint8",
                            "encodingFormat": "png",
                        },
                    },
                    "state": _tensor([7], "float32"),
                    **(
                        {
                            "depth": {
                                "pythonClassName": _IMAGE,
                                "image": {
                                    "shape": {"dimensions": [str(h), str(w), "1"]},
                                    "dtype": "uint16",
                                    "encodingFormat": "png",
                                },
                            },
                            "wrist_depth": _tensor([h, w, 1], "float32"),
                        }
                        if depth
                        else {}
                    ),
                }
            },
        },
        "action": _tensor([7], "float32"),
        "reward": _tensor([], "float32"),
        "is_first": _tensor([], "bool"),
        "is_last": _tensor([], "bool"),
        "is_terminal": _tensor([], "bool"),
        "language_instruction": {
            "pythonClassName": _TEXT,
            "text": {},
        },
    }
    features = {
        "pythonClassName": _FD,
        "featuresDict": {
            "features": {
                "steps": {
                    "pythonClassName": _DATASET,
                    "sequence": {
                        "feature": {
                            "pythonClassName": _FD,
                            "featuresDict": {"features": step_features},
                        },
                        "length": "-1",
                    },
                },
                "episode_metadata": {
                    "pythonClassName": _FD,
                    "featuresDict": {
                        "features": {
                            "file_path": {
                                "pythonClassName": _TEXT,
                                "text": {},
                            }
                        }
                    },
                },
            }
        },
    }
    (out / "features.json").write_text(json.dumps(features, indent=2))
    records: list[bytes] = []
    for i in range(num_episodes):
        ep = make_episode(
            i,
            num_frames=num_frames + i,
            image_size=image_size,
            state_dim=7,
            action_dim=7,
            depth_cameras=1 if depth else 0,
        )
        n = ep.streams["action"].num_samples
        pngs = []
        for fr in ep.streams["observation.images.cam0"].data:
            buf = io.BytesIO()
            Image.fromarray(fr).save(buf, format="PNG")
            pngs.append(buf.getvalue())
        flags = np.zeros(n, dtype=np.int64)
        first, last = flags.copy(), flags.copy()
        first[0], last[-1] = 1, 1
        extra: dict[str, Any] = {}
        if depth:
            d = ep.streams["observation.depth.cam0"].data
            dpngs = []
            for fr in d:
                buf = io.BytesIO()
                Image.fromarray(fr).save(buf, format="PNG")
                dpngs.append(buf.getvalue())
            extra["steps/observation/depth"] = dpngs
            extra["steps/observation/wrist_depth"] = (d.astype(np.float32) / 1000.0).ravel()
        records.append(
            encode_example(
                {
                    **extra,
                    "steps/observation/image": pngs,
                    "steps/observation/state": ep.streams["observation.state"].data.ravel(),
                    "steps/action": ep.streams["action"].data.ravel(),
                    "steps/reward": last.astype(np.float32),
                    "steps/is_first": first,
                    "steps/is_last": last,
                    "steps/is_terminal": last,
                    "steps/language_instruction": [b"move the red blob"] * n,
                    "episode_metadata/file_path": [f"ep_{i}.npy".encode()],
                }
            )
        )
    lengths = []
    for s in range(shards):
        part = records[s::shards]
        lengths.append(str(len(part)))
        write_tfrecord(out / f"fake_rlds-train.tfrecord-{s:05d}-of-{shards:05d}", part)
    info = {
        "name": "fake_rlds",
        "version": "1.0.0",
        "fileFormat": "tfrecord",
        "splits": [
            {
                "name": "train",
                "shardLengths": lengths,
                "filepathTemplate": "{DATASET}-{SPLIT}.{FILEFORMAT}-{SHARD_X_OF_Y}",
            }
        ],
    }
    (out / "dataset_info.json").write_text(json.dumps(info, indent=2))
    return out

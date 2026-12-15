"""Load an RLDS export with TensorFlow Datasets (run in an environment with tensorflow-datasets).

    python benchmarks/m23_check_tfds.py <export folder> <camera frames .npz prefix> [every]

Opens the folder with `tfds.builder_from_directory`, reads every episode through
`as_dataset`, and prints JSON with each episode's step count, language instructions and a
SHA-256 of every non-camera step feature (stacked over steps, as TFDS returns it). Camera
frames are decoded by TensorFlow; every `every`-th frame (default 25) is saved to
`<prefix>_<episode>.npz` so `benchmarks/m23_exports.py` can compare them with the source.
Needs only tensorflow-datasets and numpy, not gripstream.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np


class Digest:
    """SHA-256 over per-step arrays: dtype and per-step shape, then each step's bytes."""

    def __init__(self) -> None:
        self.h = None

    def add(self, a: np.ndarray) -> None:
        a = np.asarray(a)  # not ascontiguousarray: it turns 0-d scalars into shape (1,)
        if self.h is None:
            self.h = hashlib.sha256(f"{a.dtype.str}{a.shape}".encode())
        self.h.update(a.tobytes())


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}/"))
        else:
            out[f"{prefix}{k}"] = v
    return out


def main() -> None:
    import tensorflow_datasets as tfds

    path, prefix = sys.argv[1], sys.argv[2]
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    t0 = time.perf_counter()
    builder = tfds.builder_from_directory(path)
    split = builder.info.splits["train"]
    episodes = []
    # one episode at a time: a 4-camera ALOHA episode decodes to about 4 GB
    read_config = tfds.ReadConfig(interleave_cycle_length=1)
    dataset = builder.as_dataset(split="train", read_config=read_config)
    for i, ep in enumerate(tfds.as_numpy(dataset)):
        digests: dict = {}
        frames: dict = {}
        texts: set = set()
        n = 0
        for step in ep["steps"]:
            for k, v in flat(step).items():
                v = np.asarray(v)
                if k == "language_instruction":
                    texts.add(v.item().decode())
                elif v.dtype == np.uint8 and v.ndim == 3 and v.shape[-1] == 3:
                    if n % every == 0:
                        frames.setdefault(k, []).append(v)
                else:
                    digests.setdefault(k, Digest()).add(v)
            n += 1
        info: dict = {
            "steps": n,
            "digests": {k: d.h.hexdigest() for k, d in digests.items()},
            "texts": sorted(texts),
            "cameras": sorted(frames),
        }
        np.savez(
            f"{prefix}_{i}.npz", **{k.replace("/", "."): np.stack(v) for k, v in frames.items()}
        )
        info["metadata"] = {k: v.item() for k, v in flat(ep.get("episode_metadata", {})).items()}
        episodes.append(info)
    print(
        json.dumps(
            {
                "name": builder.info.name,
                "num_examples": int(split.num_examples),
                "episodes": episodes,
                "seconds": round(time.perf_counter() - t0, 1),
            }
        )
    )


if __name__ == "__main__":
    main()

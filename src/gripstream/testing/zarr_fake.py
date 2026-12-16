"""Write a small diffusion-policy style Zarr replay buffer, for tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from gripstream.testing.synthetic import make_episode


def write_fake_zarr(
    path: str | Path,
    num_episodes: int = 3,
    num_frames: int = 12,
    image_size: tuple[int, int] = (16, 16),
    float_images: bool = True,
    zip_store: bool = False,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Episodes from `make_episode(i, num_frames=num_frames + i)` under `data/` keys `img`,
    `state` and `action`, plus `meta/episode_ends`. Images are stored as float32 in [0, 255]
    like the diffusion-policy Push-T data when `float_images` is true. `extra` adds more
    `data/` arrays (one row per frame over all episodes)."""
    import zarr

    z: Any = zarr

    path = Path(path)
    eps = [
        make_episode(i, num_frames=num_frames + i, image_size=image_size, state_dim=5, action_dim=2)
        for i in range(num_episodes)
    ]
    img = np.concatenate([e.streams["observation.images.cam0"].data for e in eps])
    arrays = {
        "img": img.astype(np.float32) if float_images else img,
        "state": np.concatenate([e.streams["observation.state"].data for e in eps]),
        "action": np.concatenate([e.streams["action"].data for e in eps]),
        **(extra or {}),
    }
    ends = np.cumsum([e.streams["action"].num_samples for e in eps]).astype(np.int64)
    if zip_store:
        zip_cls: Any = getattr(getattr(z, "storage", None), "ZipStore", None) or z.ZipStore
        store = zip_cls(str(path), mode="w")
        root: Any = z.open_group(store=store, mode="w")
    else:
        store = None
        root = z.open_group(str(path), mode="w")
    data = root.create_group("data")
    meta = root.create_group("meta")
    for group, key, value in [(data, k, v) for k, v in arrays.items()] + [
        (meta, "episode_ends", ends)
    ]:
        if hasattr(group, "create_array"):
            group.create_array(key, data=value)
        else:  # zarr 2
            group.array(key, value)
    if store is not None:
        store.close()
    return path

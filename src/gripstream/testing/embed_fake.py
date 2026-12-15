"""A tiny deterministic stand-in for an image-text embedding model, so tests need no download."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

COLOURS = {
    "red": (1.0, 0.0, 0.0),
    "green": (0.0, 1.0, 0.0),
    "blue": (0.0, 0.0, 1.0),
    "yellow": (1.0, 1.0, 0.0),
    "white": (1.0, 1.0, 1.0),
}
GRID = 4


class ColorEmbedder:
    """Embeds a frame as its mean colour per cell of a 4x4 grid (48 numbers, unit length).

    Text is embedded as the colours it names, spread over the whole grid: "red" points at
    frames that are mostly red. Words that are not colours are ignored.
    """

    def __init__(self, name: str = "color-embedder") -> None:
        self.name = name
        self.logit_scale: float | None = 10.0
        self.logit_bias: float | None = -5.0
        self.image_calls = 0

    def embed_images(self, images: Sequence[npt.NDArray[np.uint8]]) -> npt.NDArray[np.float32]:
        out = []
        for im in images:
            self.image_calls += 1
            h, w = im.shape[:2]
            cells = []
            for gy in range(GRID):
                for gx in range(GRID):
                    cell = im[
                        gy * h // GRID : (gy + 1) * h // GRID, gx * w // GRID : (gx + 1) * w // GRID
                    ]
                    cells.append(cell.reshape(-1, im.shape[2])[:, :3].mean(axis=0) / 255.0)
            out.append(np.concatenate(cells))
        return _unit(np.asarray(out, dtype=np.float32).reshape(len(out), -1))

    def embed_texts(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        out = []
        for t in texts:
            rgb = np.zeros(3)
            for word in t.lower().split():
                rgb += np.asarray(COLOURS.get(word.strip(".,"), (0.0, 0.0, 0.0)))
            out.append(np.tile(rgb, GRID * GRID))
        return _unit(np.asarray(out, dtype=np.float32))


def _unit(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.asarray(x / np.maximum(n, 1e-12), dtype=np.float32)

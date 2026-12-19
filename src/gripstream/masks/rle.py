"""COCO run-length encoding of binary masks, compatible with `pycocotools.mask`.

A mask `(H, W)` is read in column-major (Fortran) order; `counts` alternate runs of 0 and 1
and always start with a run of 0 (possibly empty). The compact string form is COCO's:
each count, minus the count two places before it after the second, is written as 5-bit
groups with a continuation bit, offset by 48 into printable ASCII.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["area", "bbox", "decode", "encode", "from_string", "to_string"]


def _counts(mask: npt.NDArray[Any]) -> list[int]:
    flat = np.asarray(mask, dtype=bool).ravel(order="F")
    if flat.size == 0:
        return [0]
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    edges = np.concatenate([[0], change, [flat.size]])
    runs = np.diff(edges).tolist()
    return [0, *runs] if flat[0] else runs


def to_string(counts: list[int]) -> str:
    out = []
    for i, c in enumerate(counts):
        x = int(c) - (int(counts[i - 2]) if i > 2 else 0)
        more = True
        while more:
            ch = x & 0x1F
            x >>= 5
            more = (x != -1) if (ch & 0x10) else (x != 0)
            if more:
                ch |= 0x20
            out.append(chr(ch + 48))
    return "".join(out)


def from_string(s: str) -> list[int]:
    counts: list[int] = []
    p = 0
    while p < len(s):
        x = 0
        k = 0
        more = True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def encode(mask: npt.NDArray[Any]) -> dict[str, Any]:
    """`{"size": [H, W], "counts": str}` for a 2-D mask (any dtype, nonzero is set)."""
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {m.shape}")
    return {"size": [int(m.shape[0]), int(m.shape[1])], "counts": to_string(_counts(m))}


def decode(rle: dict[str, Any]) -> npt.NDArray[np.bool_]:
    """The boolean `(H, W)` mask of an RLE dict (string or list counts)."""
    h, w = (int(v) for v in rle["size"])
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = from_string(counts)
    runs = np.asarray(counts, dtype=np.int64)
    if int(runs.sum()) != h * w:
        raise ValueError(f"RLE counts sum to {int(runs.sum())}, expected {h * w}")
    values = np.zeros(len(runs), dtype=bool)
    values[1::2] = True
    flat: npt.NDArray[np.bool_] = np.repeat(values, runs)
    out: npt.NDArray[np.bool_] = flat.reshape((w, h)).T
    return out


def area(rle: dict[str, Any]) -> int:
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = from_string(counts)
    return int(sum(counts[1::2]))


def bbox(mask: npt.NDArray[Any]) -> list[float] | None:
    """`[x0, y0, x1, y1]` (pixel edges, x1 and y1 exclusive) of a mask, or None if empty."""
    m = np.asarray(mask, dtype=bool)
    rows = np.flatnonzero(m.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(m.any(axis=0))
    return [float(cols[0]), float(rows[0]), float(cols[-1] + 1), float(rows[-1] + 1)]

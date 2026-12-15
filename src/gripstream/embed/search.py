"""Search frame embeddings: by text, by an example frame, or for similar episodes."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.embed.backends import Embedder, match_probability
from gripstream.embed.store import EmbeddingIndex

F32 = npt.NDArray[np.float32]


@dataclass
class Hit:
    """One matching moment: episode position, time in the episode, camera and cosine score.

    `probability` is SigLIP's sigmoid match probability for text queries (None otherwise).
    """

    position: int
    t: float
    camera: str
    score: float
    probability: float | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


_F32_CACHE: dict[int, tuple[Any, F32]] = {}


def _matrix(index: EmbeddingIndex) -> F32:
    """The index vectors as float32 (BLAS needs it), cached per index object."""
    key = id(index)
    hit = _F32_CACHE.get(key)
    if hit is not None and hit[0] is index.vectors:
        return hit[1]
    m = np.ascontiguousarray(index.vectors, dtype=np.float32)
    if len(_F32_CACHE) > 8:
        _F32_CACHE.clear()
    _F32_CACHE[key] = (index.vectors, m)
    return m


def search_vector(
    index: EmbeddingIndex,
    query: npt.NDArray[Any],
    top_k: int = 20,
    *,
    camera: str | None = None,
    positions: Iterable[int] | None = None,
    exclude: Iterable[int] = (),
    per_episode: bool = True,
) -> list[Hit]:
    """Frames closest to a unit query vector; with `per_episode`, the best frame per episode."""
    if index.num_frames == 0:
        return []
    mask = index.rows(camera)
    if positions is not None:
        mask &= np.isin(index.episode, np.fromiter(positions, dtype=np.int32))
    ex = list(exclude)
    if ex:
        mask &= ~np.isin(index.episode, np.asarray(ex, dtype=np.int32))
    rows = np.flatnonzero(mask)
    if not len(rows):
        return []
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    sims = _matrix(index)[rows] @ q
    hits: list[Hit] = []
    seen: set[int] = set()
    for j in np.argsort(-sims, kind="stable"):
        r = int(rows[j])
        ep = int(index.episode[r])
        if per_episode and ep in seen:
            continue
        seen.add(ep)
        hits.append(
            Hit(
                position=ep,
                t=float(index.t[r]),
                camera=index.cameras[int(index.camera[r])],
                score=round(float(sims[j]), 5),
            )
        )
        if len(hits) >= top_k:
            break
    return hits


def search_text(
    index: EmbeddingIndex,
    embedder: Embedder,
    query: str,
    top_k: int = 20,
    *,
    camera: str | None = None,
    positions: Iterable[int] | None = None,
    per_episode: bool = True,
) -> list[Hit]:
    """Moments that best match a text description, best first."""
    if index.model is not None and embedder.name != index.model:
        raise ValueError(
            f"embeddings were made with {index.model}; search them with the same model, "
            f"not {embedder.name}"
        )
    q = embedder.embed_texts([query])[0]
    hits = search_vector(
        index, q, top_k, camera=camera, positions=positions, per_episode=per_episode
    )
    probs = match_probability(
        np.array([h.score for h in hits]), index.logit_scale, index.logit_bias
    )
    if probs is not None:
        for h, p in zip(hits, probs, strict=True):
            h.probability = round(float(p), 5)
    return hits


def nearest_frame(index: EmbeddingIndex, pos: int, t: float, camera: str | None = None) -> int:
    """Row of the embedded frame of episode `pos` closest in time to `t`."""
    mask = (index.episode == pos) & index.rows(camera)
    rows = np.flatnonzero(mask)
    if not len(rows):
        raise KeyError(
            f"episode {pos} has no embedded frames" + (f" for {camera}" if camera else "")
        )
    return int(rows[np.argmin(np.abs(index.t[rows] - t))])


def similar_moments(
    index: EmbeddingIndex,
    pos: int,
    t: float,
    camera: str | None = None,
    top_k: int = 20,
    include_self: bool = False,
) -> list[Hit]:
    """Moments in other episodes that look like episode `pos` at time `t` (no model needed)."""
    row = nearest_frame(index, pos, t, camera)
    cam = index.cameras[int(index.camera[row])]
    q = _matrix(index)[row]
    return search_vector(index, q, top_k, camera=cam, exclude=() if include_self else (pos,))


def similar_episodes(
    index: EmbeddingIndex, pos: int, top_k: int = 10, camera: str | None = None
) -> list[tuple[int, float]]:
    """Episodes whose mean frame embedding is closest to episode `pos`: (position, cosine)."""
    positions, vecs = index.episode_vectors(camera)
    where = np.flatnonzero(positions == pos)
    if not len(where):
        raise KeyError(f"episode {pos} has no embeddings")
    sims = vecs @ vecs[where[0]]
    sims[where[0]] = -np.inf
    order = np.argsort(-sims, kind="stable")[:top_k]
    return [(int(positions[i]), round(float(sims[i]), 5)) for i in order if np.isfinite(sims[i])]

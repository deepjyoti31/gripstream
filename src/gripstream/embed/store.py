"""Frame embeddings stored next to the shards in `embeddings.npz`.

One row per embedded frame: its vector (float16, unit length), the episode position in
`manifest.json`, the camera, the frame's time in the episode and the fraction of the episode
it sits at. Like the JSON sidecars it never touches the shards; the layout is in
docs/FORMAT.md. NumPy only: reading the file needs no model.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.embed.backends import normalize

EMBEDDINGS_FILE = "embeddings.npz"
EMBEDDINGS_VERSION = 1
F32 = npt.NDArray[np.float32]


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class EmbeddingIndex:
    """All frame embeddings of one packed dataset."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.path = self.root / EMBEDDINGS_FILE
        self.model: str | None = None
        self.dataset: str | None = None
        self.logit_scale: float | None = None
        self.logit_bias: float | None = None
        self.config: dict[str, Any] = {}
        self.cameras: list[str] = []
        self.hashes: dict[int, str | None] = {}  # embedded position -> manifest episode hash
        self.created: str | None = None
        self.vectors: npt.NDArray[np.float16] = np.zeros((0, 0), dtype=np.float16)
        self.episode: npt.NDArray[np.int32] = np.zeros(0, dtype=np.int32)
        self.camera: npt.NDArray[np.int16] = np.zeros(0, dtype=np.int16)
        self.t: npt.NDArray[np.float64] = np.zeros(0, dtype=np.float64)
        self.frac: F32 = np.zeros(0, dtype=np.float32)

    # -- io ------------------------------------------------------------------------------------

    @classmethod
    def load(cls, root: str | Path) -> EmbeddingIndex:
        """Read `embeddings.npz` under `root`; an empty index when there is none."""
        idx = cls(root)
        if not idx.path.exists():
            return idx
        with np.load(idx.path, allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta"]).decode())
            if meta.get("format") != "gsx-embeddings":
                raise ValueError(f"{idx.path}: not a gripstream embeddings file")
            if int(meta.get("version", 0)) > EMBEDDINGS_VERSION:
                raise ValueError(f"{idx.path}: version {meta['version']} is newer than this reader")
            idx.vectors = np.asarray(z["vectors"], dtype=np.float16)
            idx.episode = np.asarray(z["episode"], dtype=np.int32)
            idx.camera = np.asarray(z["camera"], dtype=np.int16)
            idx.t = np.asarray(z["t"], dtype=np.float64)
            idx.frac = np.asarray(z["frac"], dtype=np.float32)
        idx.model = meta.get("model")
        idx.dataset = meta.get("dataset")
        idx.logit_scale = meta.get("logit_scale")
        idx.logit_bias = meta.get("logit_bias")
        idx.config = meta.get("config") or {}
        idx.cameras = list(meta.get("cameras") or [])
        idx.hashes = {int(k): v for k, v in (meta.get("episodes") or {}).items()}
        idx.created = meta.get("created")
        return idx

    def meta(self) -> dict[str, Any]:
        return {
            "format": "gsx-embeddings",
            "version": EMBEDDINGS_VERSION,
            "created": self.created or _now(),
            "updated": _now(),
            "dataset": self.dataset,
            "model": self.model,
            "dim": self.dim,
            "logit_scale": self.logit_scale,
            "logit_bias": self.logit_bias,
            "config": self.config,
            "cameras": self.cameras,
            "episodes": {str(k): self.hashes[k] for k in sorted(self.hashes)},
        }

    def save(self) -> None:
        """Write atomically (temp file and rename), so readers never see half a file."""
        self.root.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".embeddings-", suffix=".npz", dir=self.root)
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez(
                    f,
                    meta=np.frombuffer(json.dumps(self.meta()).encode(), dtype=np.uint8),
                    vectors=self.vectors.astype(np.float16),
                    episode=self.episode.astype(np.int32),
                    camera=self.camera.astype(np.int16),
                    t=self.t.astype(np.float64),
                    frac=self.frac.astype(np.float32),
                )
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    # -- contents ------------------------------------------------------------------------------

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1]) if self.vectors.ndim == 2 else 0

    @property
    def num_frames(self) -> int:
        return int(self.episode.shape[0])

    def positions(self) -> list[int]:
        """Embedded episode positions, sorted."""
        return sorted(self.hashes)

    def __contains__(self, pos: object) -> bool:
        return pos in self.hashes

    def stale(self, manifest: dict[str, Any]) -> list[int]:
        """Positions to (re)embed: missing, or whose content hash changed since embedding."""
        out = []
        for pos, e in enumerate(manifest["episodes"]):
            if pos not in self.hashes:
                out.append(pos)
            elif e.get("hash") is not None and self.hashes[pos] != e.get("hash"):
                out.append(pos)
        return out

    def camera_id(self, name: str) -> int:
        if name not in self.cameras:
            self.cameras.append(name)
        return self.cameras.index(name)

    def drop(self, positions: Iterable[int]) -> None:
        gone = set(int(p) for p in positions)
        if not gone:
            return
        keep = ~np.isin(self.episode, np.fromiter(gone, dtype=np.int32))
        self._take(keep)
        for p in gone:
            self.hashes.pop(p, None)

    def _take(self, mask: npt.NDArray[Any]) -> None:
        self.vectors = self.vectors[mask]
        self.episode = self.episode[mask]
        self.camera = self.camera[mask]
        self.t = self.t[mask]
        self.frac = self.frac[mask]

    def set_episode(
        self,
        pos: int,
        vectors: npt.NDArray[Any],
        cameras: Sequence[str],
        t: npt.NDArray[np.float64],
        frac: npt.NDArray[Any],
        content_hash: str | None,
    ) -> None:
        """Replace all frames of one episode."""
        self.drop([pos])
        v = np.asarray(vectors, dtype=np.float16)
        if self.vectors.size == 0:
            self.vectors = np.zeros((0, v.shape[1]), dtype=np.float16)
        elif v.shape[1] != self.dim:
            raise ValueError(f"vector size {v.shape[1]} differs from the index ({self.dim})")
        cam = np.array([self.camera_id(c) for c in cameras], dtype=np.int16)
        self.vectors = np.concatenate([self.vectors, v])
        self.episode = np.concatenate([self.episode, np.full(len(v), pos, dtype=np.int32)])
        self.camera = np.concatenate([self.camera, cam])
        self.t = np.concatenate([self.t, np.asarray(t, dtype=np.float64)])
        self.frac = np.concatenate([self.frac, np.asarray(frac, dtype=np.float32)])
        self.hashes[pos] = content_hash

    def sort(self) -> None:
        """Order rows by episode, camera and time (cheap; done before saving)."""
        order = np.lexsort((self.t, self.camera, self.episode))
        self._take(order)

    def rows(self, camera: str | None = None) -> npt.NDArray[np.bool_]:
        """Mask of rows from one camera (all rows when None)."""
        if camera is None:
            return np.ones(self.num_frames, dtype=bool)
        if camera not in self.cameras:
            raise KeyError(f"no embeddings for camera {camera!r}; have {self.cameras}")
        return np.asarray(self.camera == self.cameras.index(camera), dtype=bool)

    # -- episode-level vectors -----------------------------------------------------------------

    def episode_vectors(self, camera: str | None = None) -> tuple[npt.NDArray[np.int64], F32]:
        """(positions, unit mean frame vector per episode): what an episode shows overall."""
        mask = self.rows(camera)
        pos = np.asarray(self.positions(), dtype=np.int64)
        out = np.zeros((len(pos), self.dim), dtype=np.float32)
        if not len(pos):
            return pos, out
        where = {int(p): i for i, p in enumerate(pos)}
        rows = np.array([where.get(int(e), -1) for e in self.episode[mask]], dtype=np.int64)
        ok = rows >= 0
        np.add.at(out, rows[ok], self.vectors[mask][ok].astype(np.float32))
        return pos, normalize(out)

    def signatures(
        self, points: int = 8, camera: str | None = None
    ) -> tuple[npt.NDArray[np.int64], F32]:
        """(positions, time-aligned signature per episode).

        Each camera's frames are sampled at `points` evenly spaced fractions of the episode
        (nearest embedded frame) and the unit vectors are concatenated over cameras and
        points, then scaled so that the dot product of two signatures is the mean cosine of
        matching frames. Two takes of one demonstration agree at every point; two different
        demonstrations of the same task drift apart in time even when the scene is the same.
        """
        cams = [camera] if camera is not None else list(self.cameras)
        pos = np.asarray(self.positions(), dtype=np.int64)
        d = self.dim
        sig = np.zeros((len(pos), len(cams) * points, d), dtype=np.float32)
        grid = np.linspace(0.0, 1.0, points, dtype=np.float32)
        order = np.lexsort((self.frac, self.camera, self.episode))
        ep, cm, fr, vec = (
            self.episode[order],
            self.camera[order],
            self.frac[order],
            self.vectors[order],
        )
        bounds = np.flatnonzero(np.diff(ep.astype(np.int64) * 65536 + cm)) + 1
        starts = np.concatenate([[0], bounds]) if len(ep) else np.zeros(0, dtype=np.int64)
        ends = np.concatenate([bounds, [len(ep)]]) if len(ep) else np.zeros(0, dtype=np.int64)
        where = {int(p): i for i, p in enumerate(pos)}
        cam_slot = {self.cameras.index(c): k for k, c in enumerate(cams) if c in self.cameras}
        for a, b in zip(starts, ends, strict=True):
            k = cam_slot.get(int(cm[a]))
            i = where.get(int(ep[a]))
            if k is None or i is None:
                continue
            f = fr[a:b]
            j = np.clip(np.searchsorted(f, grid), 0, len(f) - 1)
            left = np.clip(j - 1, 0, len(f) - 1)
            j = np.where(np.abs(f[left] - grid) <= np.abs(f[j] - grid), left, j)
            sig[i, k * points : (k + 1) * points] = vec[a:b][j].astype(np.float32)
        sig = normalize(sig).reshape(len(pos), -1) / np.sqrt(max(1, len(cams) * points))
        return pos, np.asarray(sig, dtype=np.float32)

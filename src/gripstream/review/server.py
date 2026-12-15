"""HTTP server behind `gripstream review`. Standard library only; the UI is in `static/`.

API (all JSON unless noted):
    GET  /api/datasets                          datasets with stream specs and counts
    GET  /api/datasets/<ds>/episodes            per-episode summary, annotation, quality, labels
    GET  /api/datasets/<ds>/episodes/<pos>      low-dim streams (base64), cameras, details
    GET  /api/datasets/<ds>/episodes/<pos>/video/<camera>.mp4   (supports Range)
    GET  /api/datasets/<ds>/episodes/<pos>/frame/<camera>.jpg?t=&w=   one frame as a thumbnail
    PUT  /api/datasets/<ds>/episodes/<pos>/annotation           save one annotation
    POST /api/datasets/<ds>/score                               retrain the learned score

With `embeddings.npz` (gripstream embed):
    GET  /api/datasets/<ds>/search?q=&k=&camera=               text search (loads the model)
    GET  /api/datasets/<ds>/episodes/<pos>/similar?k=           most similar episodes
    GET  /api/datasets/<ds>/episodes/<pos>/moments?t=&camera=&k=   moments that look alike
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import tempfile
import threading
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np

from gripstream import __version__
from gripstream.annotations import Annotations, EpisodeAnnotation
from gripstream.format.reader import GsxDataset
from gripstream.schema import StreamKind

QUALITY_FILE = "quality.json"
LABELS_FILE = "labels.json"
DUPLICATES_FILE = "duplicates.json"
SCORES_FILE = "scores.json"
EMBEDDINGS_FILE = "embeddings.npz"
STATIC_TYPES = {
    "index.html": "text/html; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}


class TooLarge(Exception):
    """The request body is over the limit (HTTP 413)."""


def find_datasets(paths: list[Path]) -> list[Path]:
    """Packed dataset folders: each path itself, or folders up to two levels below it."""
    found: list[Path] = []
    for p in paths:
        p = p.expanduser().resolve()
        if (p / "manifest.json").is_file():
            found.append(p)
            continue
        if not p.is_dir():
            raise FileNotFoundError(f"{p}: not a packed dataset or folder")
        for m in sorted(p.glob("*/manifest.json")) + sorted(p.glob("*/*/manifest.json")):
            found.append(m.parent)
    out: list[Path] = []
    for d in found:
        try:
            if json.loads((d / "manifest.json").read_text()).get("format") == "gsx":
                if d not in out:
                    out.append(d)
        except (OSError, ValueError):
            continue
    return out


def _b64(arr: np.ndarray[Any, Any], dtype: str) -> dict[str, Any]:
    a = np.ascontiguousarray(arr, dtype=dtype)
    return {
        "dtype": dtype,
        "shape": list(a.shape),
        "b64": base64.b64encode(a.astype(a.dtype.newbyteorder("<")).tobytes()).decode(),
    }


@dataclass
class _Sidecar:
    path: Path
    mtime: float | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def get(self) -> dict[str, Any]:
        """Parsed sidecar (quality.json or labels.json), re-read when the file changes."""
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            self.mtime, self.data = None, {}
            return self.data
        if mtime != self.mtime:
            try:
                self.data = json.loads(self.path.read_text())
            except ValueError:
                self.data = {}
            if not isinstance(self.data, dict):
                self.data = {}
            self.mtime = mtime
        return self.data


class _EmbeddingSidecar:
    """`embeddings.npz`, loaded on first use and again when the file changes."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / EMBEDDINGS_FILE
        self.mtime: float | None = None
        self.index: Any = None
        self.lock = threading.Lock()

    def get(self) -> Any:
        """The `EmbeddingIndex`, or None when the dataset has no embeddings."""
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            self.mtime, self.index = None, None
            return None
        with self.lock:
            if mtime != self.mtime:
                from gripstream.embed.store import EmbeddingIndex

                try:
                    idx = EmbeddingIndex.load(self.root)
                except (OSError, ValueError, KeyError):
                    idx = None
                self.index = idx if idx is not None and idx.num_frames else None
                self.mtime = mtime
            return self.index

    @property
    def exists(self) -> bool:
        return self.path.exists()


class _Dataset:
    def __init__(self, ds_id: str, root: Path) -> None:
        self.id = ds_id
        self.root = root
        self.gsx = GsxDataset(root, cache_bytes=64 * 1024 * 1024)
        self.annotations = Annotations.load(root)
        if self.annotations.name is None:
            self.annotations.name = str(self.gsx.manifest.get("name"))
        self.quality = _Sidecar(root / QUALITY_FILE)
        self.labels = _Sidecar(root / LABELS_FILE)
        self.duplicates = _Sidecar(root / DUPLICATES_FILE)
        self.scores = _Sidecar(root / SCORES_FILE)
        self.embeddings = _EmbeddingSidecar(root)
        self.features: tuple[tuple[float | None, ...], Any] | None = None  # (mtimes, table)
        self.score_lock = threading.Lock()  # retraining reads the data; keep video reads free
        self.lock = threading.Lock()

    @property
    def manifest(self) -> dict[str, Any]:
        return self.gsx.manifest

    def summary(self) -> dict[str, Any]:
        m = self.manifest
        q = self.quality.get()
        return {
            "id": self.id,
            "name": m.get("name"),
            "path": str(self.root),
            "num_episodes": m["num_episodes"],
            "num_frames": m.get("num_frames"),
            "total_bytes": m.get("total_bytes"),
            "source_format": m.get("source_format"),
            "pack": m.get("pack"),
            "streams": m["streams"],
            "tasks": m.get("tasks", []),
            "has_quality": bool(q),
            "quality_checks": q.get("checks", {}),
            "quality_summary": q.get("summary"),
            "tags": self.annotations.tags(),
            "has_labels": bool(self.labels.get().get("episodes")),
            "labels_model": self.labels.get().get("model"),
            **self._embedding_summary(),
            "has_duplicates": bool(self.duplicates.get().get("format")),
            "duplicates_summary": self.duplicates.get().get("summary"),
            "has_scores": bool(self.scores.get().get("episodes")),
            "scores_training": self.scores.get().get("training"),
        }

    def score_for(self, pos: int, detail: bool = False) -> dict[str, Any] | None:
        d = self.scores.get()
        eps = d.get("episodes") or {}
        val = eps.get(str(pos)) if isinstance(eps, dict) else None
        if not isinstance(val, dict) or not isinstance(val.get("p_good"), (int, float)):
            return None
        if not detail:
            return {"p_good": val["p_good"]}
        desc = d.get("features") or {}
        top = [
            {**t, "description": desc.get(t.get("feature"), t.get("feature"))}
            for t in val.get("top") or []
            if isinstance(t, dict)
        ]
        return {"p_good": val["p_good"], "rating": val.get("rating"), "top": top}

    def _embedding_summary(self) -> dict[str, Any]:
        idx = self.embeddings.get() if self.embeddings.exists else None
        if idx is None:
            return {"has_embeddings": False}
        return {
            "has_embeddings": True,
            "embeddings_model": idx.model,
            "embeddings_cameras": idx.cameras,
            "embeddings_episodes": len(idx.positions()),
        }

    def duplicates_for(self, pos: int) -> dict[str, Any] | None:
        eps = self.duplicates.get().get("episodes") or {}
        val = eps.get(str(pos)) if isinstance(eps, dict) else None
        return val if isinstance(val, dict) else None

    def duplicate_detail(self, pos: int) -> dict[str, Any] | None:
        """This episode's group: members and the evidence of each pair that involves it."""
        d = self.duplicates.get()
        mine = self.duplicates_for(pos)
        if mine is None:
            return None
        groups = d.get("groups") or []
        gi = mine.get("group")
        members = groups[gi] if isinstance(gi, int) and 0 <= gi < len(groups) else []
        pairs = [
            p
            for p in d.get("pairs") or []
            if isinstance(p, dict) and pos in (p.get("a"), p.get("b"))
        ]
        return {**mine, "members": members, "pairs": pairs}

    def quality_for(self, pos: int) -> dict[str, Any] | None:
        eps = self.quality.get().get("episodes") or {}
        val = eps.get(str(pos))
        return val if isinstance(val, dict) else None

    def labels_for(self, pos: int) -> dict[str, Any] | None:
        eps = self.labels.get().get("episodes") or {}
        val = eps.get(str(pos)) if isinstance(eps, dict) else None
        return val if isinstance(val, dict) else None

    def episodes(self) -> list[dict[str, Any]]:
        self.annotations.refresh_if_changed()
        out = []
        for pos, e in enumerate(self.manifest["episodes"]):
            q = self.quality_for(pos)
            flags = (q or {}).get("flags") or []
            lab = self.labels_for(pos)
            out.append(
                {
                    "pos": pos,
                    "index": e["index"],
                    "length": e["length"],
                    "duration_s": e.get("duration_s"),
                    "task": e.get("task"),
                    "annotation": self.annotations.get(pos).to_json(),
                    "quality": None
                    if q is None
                    else {
                        "status": q.get("status"),
                        "score": q.get("score"),
                        "checks": sorted({str(f.get("check")) for f in flags}),
                    },
                    "duplicates": self.duplicates_for(pos),
                    "score": self.score_for(pos),
                    "labels": None
                    if lab is None
                    else {
                        "caption": lab.get("caption"),
                        "success": lab.get("success"),
                        "success_p": lab.get("success_p"),
                        "steps": [
                            str(s.get("label"))
                            for s in lab.get("segments") or []
                            if isinstance(s, dict)
                        ],
                    },
                }
            )
        return out

    def episode(self, pos: int) -> dict[str, Any]:
        info = self.manifest["episodes"][pos]
        footer = self.gsx._episode_footer(pos)
        lowdim: dict[str, Any] = {}
        cameras: dict[str, Any] = {}
        with self.lock:  # GsxDataset shares one decoder; keep reads serial per dataset
            for name, meta in footer["streams"].items():
                kind = StreamKind(meta["kind"])
                ts = self.gsx.timestamps(pos, name)
                if kind in (StreamKind.CAMERA, StreamKind.DEPTH):
                    from gripstream.review.media import camera_fps, depth_display_range

                    shape = meta["shape"]
                    cameras[name] = {
                        "kind": kind.value,
                        "height": shape[0],
                        "width": shape[1],
                        "length": meta["length"],
                        "codec": meta.get("codec"),
                        "fps": camera_fps(self.gsx, pos, name),
                        "timestamps": _b64(ts, "float64"),
                    }
                    if kind is StreamKind.DEPTH:
                        cameras[name]["range"] = list(depth_display_range(self.gsx, pos, name))
                elif kind is StreamKind.POINTS:
                    continue  # point clouds are not plotted
                else:
                    data = self.gsx.read(pos, name)
                    flat = data.reshape(data.shape[0], -1) if data.ndim != 2 else data
                    lowdim[name] = {
                        "kind": kind.value,
                        "dtype": meta["dtype"],
                        "shape": meta["shape"],
                        "timestamps": _b64(ts, "float64"),
                        "data": _b64(flat, "float32"),
                    }
        return {
            "pos": pos,
            "index": info["index"],
            "length": info["length"],
            "duration_s": info.get("duration_s"),
            "task": info.get("task"),
            "lowdim": lowdim,
            "cameras": cameras,
            "annotation": self.annotations.get(pos).to_json(),
            "quality": self.quality_for(pos),
            "labels": self.labels_for(pos),
            "duplicates": self.duplicate_detail(pos),
            "score": self.score_for(pos, detail=True),
        }


class ReviewApp:
    """Holds the datasets and the video cache; independent of the HTTP layer for tests."""

    def __init__(
        self,
        paths: list[Path],
        cache_dir: Path | None = None,
        embedder: Any = None,
    ) -> None:
        roots = find_datasets(paths)
        if not roots:
            raise FileNotFoundError("no packed gripstream datasets found under the given paths")
        self.datasets: dict[str, _Dataset] = {}
        for root in roots:
            base = re.sub(r"[^A-Za-z0-9_.-]+", "-", root.name).strip("-") or "dataset"
            ds_id, k = base, 2
            while ds_id in self.datasets:
                ds_id, k = f"{base}-{k}", k + 1
            self.datasets[ds_id] = _Dataset(ds_id, root)
        self._own_cache = cache_dir is None
        self.cache_dir = Path(cache_dir or tempfile.mkdtemp(prefix="gripstream-review-"))
        self._video_locks: dict[tuple[str, int, str], threading.Lock] = {}
        self._locks_lock = threading.Lock()
        # Text search needs the model the embeddings were made with; it is loaded on the
        # first query and kept. Tests pass a ready embedder (or a factory: model -> embedder).
        self._embedders: dict[str, Any] = {}
        self._embedder_arg = embedder
        self._embedder_lock = threading.Lock()
        self._thumbs: dict[tuple[str, int, str, int, int], bytes] = {}

    def dataset(self, ds_id: str) -> _Dataset:
        ds = self.datasets.get(ds_id)
        if ds is None:
            raise KeyError(f"no dataset {ds_id!r}")
        return ds

    def video_path(self, ds_id: str, pos: int, camera: str) -> Path:
        """MP4 for one camera of one episode, exported on first request and cached."""
        ds = self.dataset(ds_id)
        meta = ds.gsx._episode_footer(pos)["streams"].get(camera)
        if meta is None or meta["kind"] not in (StreamKind.CAMERA.value, StreamKind.DEPTH.value):
            raise KeyError(f"episode {pos} has no camera {camera!r}")
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", camera)
        out = self.cache_dir / ds_id / f"{pos:06d}" / f"{safe}.mp4"
        key = (ds_id, pos, camera)
        with self._locks_lock:
            lock = self._video_locks.setdefault(key, threading.Lock())
        with lock:
            if not out.exists():
                from gripstream.review.media import export_mp4

                with ds.lock:
                    export_mp4(ds.gsx, pos, camera, out)
        return out

    # -- embeddings ------------------------------------------------------------------------------

    def _index(self, ds: _Dataset) -> Any:
        idx = ds.embeddings.get()
        if idx is None:
            raise LookupError(
                f"dataset {ds.id!r} has no embeddings; run `gripstream embed {ds.root}`"
            )
        return idx

    def embedder(self, model: str) -> Any:
        """The text model for embeddings made with `model`, loaded once."""
        with self._embedder_lock:
            if model in self._embedders:
                return self._embedders[model]
            arg = self._embedder_arg
            if arg is not None and not callable(getattr(arg, "embed_texts", None)):
                emb = arg(model)
            elif arg is not None:
                emb = arg
            else:
                from gripstream.embed.backends import SiglipEmbedder

                emb = SiglipEmbedder(model)
            self._embedders[model] = emb
            return emb

    def search(
        self, ds_id: str, query: str, k: int = 50, camera: str | None = None
    ) -> dict[str, Any]:
        from gripstream.embed.search import search_text

        ds = self.dataset(ds_id)
        idx = self._index(ds)
        query = query.strip()[:500]
        if not query:
            raise ValueError("empty query")
        import time

        t0 = time.perf_counter()
        emb = self.embedder(str(idx.model))
        loaded = time.perf_counter()
        hits = search_text(idx, emb, query, top_k=k, camera=camera or None)
        return {
            "query": query,
            "model": idx.model,
            "hits": [h.to_json() for h in hits],
            "seconds": round(time.perf_counter() - loaded, 3),
            "load_seconds": round(loaded - t0, 3),
        }

    def similar(self, ds_id: str, pos: int, k: int = 8) -> list[dict[str, Any]]:
        from gripstream.embed.search import similar_episodes

        idx = self._index(self.dataset(ds_id))
        return [{"position": p, "score": s} for p, s in similar_episodes(idx, pos, k)]

    def moments(
        self, ds_id: str, pos: int, t: float, camera: str | None = None, k: int = 50
    ) -> list[dict[str, Any]]:
        from gripstream.embed.search import similar_moments

        idx = self._index(self.dataset(ds_id))
        return [h.to_json() for h in similar_moments(idx, pos, t, camera or None, k)]

    def thumbnail(self, ds_id: str, pos: int, camera: str, t: float, width: int = 160) -> bytes:
        """One camera frame near time `t` as a JPEG at most `width` pixels wide."""
        ds = self.dataset(ds_id)
        meta = ds.gsx._episode_footer(pos)["streams"].get(camera)
        if meta is None or meta["kind"] != StreamKind.CAMERA.value:
            raise KeyError(f"episode {pos} has no camera {camera!r}")
        width = int(min(max(width, 32), 640))
        with ds.lock:
            ts = ds.gsx.timestamps(pos, camera)
            i = int(np.clip(np.searchsorted(ts, t - 1e-9), 0, len(ts) - 1))
            if i > 0 and abs(ts[i - 1] - t) < abs(ts[i] - t):
                i -= 1
            key = (ds.id, pos, camera, i, width)
            hit = self._thumbs.get(key)
            if hit is not None:
                return hit
            frame = ds.gsx.read(pos, camera, i, i + 1)[0]
        try:
            from PIL import Image
        except ImportError as e:
            raise LookupError("thumbnails need pillow (pip install pillow)") from e
        import io

        im = Image.fromarray(np.ascontiguousarray(frame[..., :3]))
        if im.width > width:
            im = im.resize((width, max(1, round(im.height * width / im.width))))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=80)
        data = buf.getvalue()
        if len(self._thumbs) > 2000:
            self._thumbs.clear()
        self._thumbs[key] = data
        return data

    # -- learned score ---------------------------------------------------------------------------

    def retrain(self, ds_id: str) -> dict[str, Any]:
        """Train the learned score on the current ratings and write scores.json."""
        from gripstream.scoring import episode_features, train_scores, write_scores

        ds = self.dataset(ds_id)
        names = ("manifest.json", "quality.json", "labels.json", EMBEDDINGS_FILE)
        mtimes = tuple(
            (ds.root / n).stat().st_mtime if (ds.root / n).exists() else None for n in names
        )
        with ds.score_lock:
            if ds.features is None or ds.features[0] != mtimes:
                ds.features = (mtimes, episode_features(ds.root))
            table = ds.features[1]
        ds.annotations.refresh_if_changed()
        eps = ds.annotations.episodes
        ratings = {p: 1 if a.rating == "good" else 0 for p, a in eps.items() if a.rating}
        report = train_scores(ds.root, table=table, ratings=ratings)
        write_scores(report, ds.root)
        return {"training": report["training"], "weights": report["weights"][:8]}

    def save_annotation(self, ds_id: str, pos: int, body: dict[str, Any]) -> dict[str, Any]:
        ds = self.dataset(ds_id)
        ann = EpisodeAnnotation.from_json(body)
        ann.index = int(ds.manifest["episodes"][pos]["index"])
        return dict(ds.annotations.set(pos, ann).to_json())

    def close(self) -> None:
        for ds in self.datasets.values():
            ds.gsx.close()
        if self._own_cache:
            shutil.rmtree(self.cache_dir, ignore_errors=True)


class _Handler(BaseHTTPRequestHandler):
    server_version = f"gripstream-review/{__version__}"
    protocol_version = "HTTP/1.1"
    app: ReviewApp
    allowed_hosts: set[str]
    quiet: bool = True

    # -- plumbing ----------------------------------------------------------------------------

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if not self.quiet:
            super().log_message(format, *args)

    def _host_ok(self) -> bool:
        """Reject other Host names, which blocks DNS-rebinding pages from reading the API."""
        if "*" in self.allowed_hosts:
            return True
        host = (self.headers.get("Host") or "").strip().lower()
        if host.startswith("["):
            name = host[: host.find("]") + 1]
        else:
            name = host.rsplit(":", 1)[0] if ":" in host else host
        return name in self.allowed_hosts

    def _send(
        self, status: int, body: bytes, ctype: str, extra: dict[str, str] | None = None
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if "Cache-Control" not in (extra or {}):
            self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj: Any, status: int = 200) -> None:
        self._send(status, json.dumps(obj).encode(), "application/json")

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status)

    def _route(self) -> list[str]:
        return [unquote(p) for p in urlsplit(self.path).path.split("/") if p]

    def _query(self) -> dict[str, str]:
        return {k: v[-1] for k, v in parse_qs(urlsplit(self.path).query).items()}

    # -- verbs -------------------------------------------------------------------------------

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "unexpected Host header")
        return self._guard(self._get)

    def do_POST(self) -> None:
        if self._write_ok():
            self._guard(self._post)

    def do_PUT(self) -> None:
        if self._write_ok():
            self._guard(self._put)

    def _guard(self, handler: Callable[[], None]) -> None:
        """Run one request handler and turn its exceptions into JSON errors."""
        try:
            handler()
        except TooLarge as e:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, str(e))
        except (KeyError, IndexError) as e:
            self._error(HTTPStatus.NOT_FOUND, str(e).strip("'\""))
        except LookupError as e:
            self._error(HTTPStatus.CONFLICT, str(e))
        except ImportError as e:
            self._error(HTTPStatus.SERVICE_UNAVAILABLE, str(e))
        except ValueError as e:
            self._error(HTTPStatus.BAD_REQUEST, str(e))
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as e:  # noqa: BLE001
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")

    def _write_ok(self) -> bool:
        """Common checks for requests that change something; sends the error if not."""
        if not self._host_ok():
            self._error(HTTPStatus.FORBIDDEN, "unexpected Host header")
            return False
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc.lower() != (self.headers.get("Host") or "").lower():
            self._error(HTTPStatus.FORBIDDEN, "cross-origin write refused")
            return False
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send application/json")
            return False
        return True

    def _body(self, limit: int = 1_000_000) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length > limit:
            raise TooLarge("request body too large")
        body = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
        return body

    # -- routes ------------------------------------------------------------------------------

    def _get(self) -> None:
        parts = self._route()
        if not parts or parts == ["index.html"]:
            return self._static("index.html")
        if parts[0] == "static" and len(parts) == 2 and parts[1] in STATIC_TYPES:
            return self._static(parts[1])
        if parts[0] != "api":
            raise KeyError("not found")
        return self._api_get(parts[1:])

    def _post(self) -> None:
        parts, app = self._route(), self.app
        self._body()  # read and size-check the request body
        if len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "score":
            return self._json(app.retrain(parts[2]))
        raise KeyError("not found")

    def _put(self) -> None:
        parts, body, app = self._route(), self._body(), self.app
        if len(parts) == 6 and parts[:2] == ["api", "datasets"] and parts[3] == "episodes":
            ds = app.dataset(parts[2])
            pos = self._pos(ds, parts[4])
            if parts[5] == "annotation":
                return self._json(app.save_annotation(ds.id, pos, body))
        raise KeyError("not found")

    # -- handlers ----------------------------------------------------------------------------

    def _static(self, name: str) -> None:
        body = resources.files("gripstream.review").joinpath("static").joinpath(name).read_bytes()
        self._send(
            200,
            body,
            STATIC_TYPES[name],
            {
                "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; "
                "media-src 'self' blob:; style-src 'self'; script-src 'self'; connect-src 'self'"
            },
        )

    @staticmethod
    def _pos(ds: _Dataset, raw: str) -> int:
        if not raw.isdigit() or int(raw) >= ds.manifest["num_episodes"]:
            raise KeyError(f"no episode {raw!r}")
        return int(raw)

    def _api_get(self, parts: list[str]) -> None:
        app = self.app
        if parts == ["datasets"]:
            return self._json(
                {"version": __version__, "datasets": [d.summary() for d in app.datasets.values()]}
            )
        if len(parts) >= 2 and parts[0] == "datasets":
            ds = app.dataset(parts[1])
            if len(parts) == 2:
                return self._json(ds.summary())
            if len(parts) == 3 and parts[2] == "episodes":
                return self._json(ds.episodes())
            q = self._query()
            if len(parts) == 3 and parts[2] == "search":
                k = int(q.get("k") or 50)
                return self._json(app.search(ds.id, q.get("q", ""), k, q.get("camera")))
            if len(parts) >= 4 and parts[2] == "episodes":
                pos = self._pos(ds, parts[3])
                if len(parts) == 4:
                    return self._json(ds.episode(pos))
                if len(parts) == 6 and parts[4] == "video" and parts[5].endswith(".mp4"):
                    path = app.video_path(ds.id, pos, parts[5][: -len(".mp4")])
                    return self._file(path, "video/mp4")
                if len(parts) == 6 and parts[4] == "frame" and parts[5].endswith(".jpg"):
                    jpg = app.thumbnail(
                        ds.id,
                        pos,
                        parts[5][: -len(".jpg")],
                        float(q.get("t") or 0.0),
                        int(q.get("w") or 160),
                    )
                    return self._send(
                        200, jpg, "image/jpeg", {"Cache-Control": "private, max-age=3600"}
                    )
                if len(parts) == 5 and parts[4] == "similar":
                    return self._json(app.similar(ds.id, pos, int(q.get("k") or 8)))
                if len(parts) == 5 and parts[4] == "moments":
                    t = float(q.get("t") or 0.0)
                    k = int(q.get("k") or 50)
                    return self._json(app.moments(ds.id, pos, t, q.get("camera"), k))
        raise KeyError("not found")

    def _file(self, path: Path, ctype: str) -> None:
        """Serve a file with single-range support, which <video> needs to seek."""
        size = path.stat().st_size
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        status = 200
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip()) if rng else None
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            if start > end or start >= size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = 206
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "private, max-age=3600")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with path.open("rb") as f:
            f.seek(start)
            left = length
            while left > 0:
                buf = f.read(min(1 << 20, left))
                if not buf:
                    break
                self.wfile.write(buf)
                left -= len(buf)


def make_server(
    app: ReviewApp, host: str = "127.0.0.1", port: int = 8765, quiet: bool = True
) -> ThreadingHTTPServer:
    allowed = set(LOCAL_HOSTS)
    if host in ("0.0.0.0", "::", ""):
        allowed = {"*"}
    else:
        allowed.add(host.lower())
    handler = type("Handler", (_Handler,), {"app": app, "allowed_hosts": allowed, "quiet": quiet})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def serve(
    paths: list[Path],
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    cache_dir: Path | None = None,
    quiet: bool = True,
    on_ready: Any = None,
) -> None:
    """Run the dashboard until interrupted."""
    app = ReviewApp(paths, cache_dir)
    server = make_server(app, host, port, quiet)
    url_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    if ":" in url_host:
        url_host = f"[{url_host}]"
    url = f"http://{url_host}:{server.server_address[1]}/"
    if on_ready is not None:
        on_ready(url, app)
    if open_browser:
        threading.Timer(0.3, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.close()

"""HTTP server behind `gripstream review`. Standard library only; the UI is in `static/`.

API (all JSON unless noted):
    GET  /api/datasets                          datasets with stream specs and counts
    GET  /api/datasets/<ds>/episodes            per-episode summary, annotation, quality, labels
    GET  /api/datasets/<ds>/episodes/<pos>      low-dim streams (base64), cameras, details
    GET  /api/datasets/<ds>/episodes/<pos>/video/<camera>.mp4   (supports Range)
    PUT  /api/datasets/<ds>/episodes/<pos>/annotation           save one annotation
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import tempfile
import threading
import webbrowser
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import numpy as np

from gripstream import __version__
from gripstream.annotations import Annotations, EpisodeAnnotation
from gripstream.format.reader import GsxDataset
from gripstream.schema import StreamKind

QUALITY_FILE = "quality.json"
LABELS_FILE = "labels.json"
STATIC_TYPES = {
    "index.html": "text/html; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}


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
        }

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
        }


class ReviewApp:
    """Holds the datasets and the video cache; independent of the HTTP layer for tests."""

    def __init__(self, paths: list[Path], cache_dir: Path | None = None) -> None:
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

    def dataset(self, ds_id: str) -> _Dataset:
        ds = self.datasets.get(ds_id)
        if ds is None:
            raise KeyError(f"no dataset {ds_id!r}")
        return ds

    def video_path(self, ds_id: str, pos: int, camera: str) -> Path:
        """MP4 for one camera of one episode, exported on first request and cached."""
        ds = self.dataset(ds_id)
        if camera not in ds.gsx._episode_footer(pos)["streams"]:
            raise KeyError(f"episode {pos} has no stream {camera!r}")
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

    def save_annotation(self, ds_id: str, pos: int, body: dict[str, Any]) -> dict[str, Any]:
        ds = self.dataset(ds_id)
        ann = EpisodeAnnotation.from_json(body)
        ann.index = int(ds.manifest["episodes"][pos]["index"])
        return ds.annotations.set(pos, ann).to_json()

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

    # -- verbs -------------------------------------------------------------------------------

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "unexpected Host header")
        parts = self._route()
        try:
            if not parts or parts == ["index.html"]:
                return self._static("index.html")
            if parts[0] == "static" and len(parts) == 2 and parts[1] in STATIC_TYPES:
                return self._static(parts[1])
            if parts[0] != "api":
                return self._error(HTTPStatus.NOT_FOUND, "not found")
            return self._api_get(parts[1:])
        except (KeyError, IndexError, ValueError) as e:
            return self._error(HTTPStatus.NOT_FOUND, str(e))
        except (BrokenPipeError, ConnectionResetError):
            return None
        except Exception as e:  # noqa: BLE001
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")

    def do_PUT(self) -> None:
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "unexpected Host header")
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc.lower() != (self.headers.get("Host") or "").lower():
            return self._error(HTTPStatus.FORBIDDEN, "cross-origin write refused")
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send application/json")
        parts = self._route()
        if len(parts) != 6 or parts[:2] != ["api", "datasets"] or parts[3] != "episodes":
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        if parts[5] != "annotation":
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        length = int(self.headers.get("Content-Length") or 0)
        if length > 1_000_000:
            return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "annotation too large")
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
            ds = self.app.dataset(parts[2])
            pos = self._pos(ds, parts[4])
            saved = self.app.save_annotation(parts[2], pos, body)
        except KeyError as e:
            return self._error(HTTPStatus.NOT_FOUND, str(e))
        except ValueError as e:
            return self._error(HTTPStatus.BAD_REQUEST, str(e))
        except OSError as e:
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"could not save: {e}")
        self._json(saved)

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
            if len(parts) >= 4 and parts[2] == "episodes":
                pos = self._pos(ds, parts[3])
                if len(parts) == 4:
                    return self._json(ds.episode(pos))
                if len(parts) == 6 and parts[4] == "video" and parts[5].endswith(".mp4"):
                    path = app.video_path(ds.id, pos, parts[5][: -len(".mp4")])
                    return self._file(path, "video/mp4")
        return self._error(HTTPStatus.NOT_FOUND, "not found")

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

"""HTTP server behind `gripstream review`. Standard library only; the UI is in `static/`.

API (all JSON unless noted):
    GET  /api/datasets                          datasets with stream specs and counts
    GET  /api/datasets/<ds>/episodes            per-episode summary, annotation, quality, labels
    GET  /api/datasets/<ds>/episodes/<pos>      low-dim streams (base64), cameras, details
    GET  /api/datasets/<ds>/episodes/<pos>/video/<camera>.mp4   (supports Range)
    GET  /api/datasets/<ds>/episodes/<pos>/audio/<stream>.wav   16-bit PCM
    GET  /api/datasets/<ds>/episodes/<pos>/frame/<camera>.jpg?t=&w=   one frame as a thumbnail
    PUT  /api/datasets/<ds>/episodes/<pos>/annotation           save one annotation
    PUT  /api/datasets/<ds>/episodes/<pos>/edits {start, end, cuts, splits}   trims, cut
         sections and splits in edits.json ({} reverts; admins only in team mode)
    PUT  /api/datasets/<ds>/episodes/<pos>/steps {segments: [{t_start, t_end, label}]}
         subtask steps in labels.json (admins only in team mode)
    POST /api/datasets/<ds>/score                               retrain the learned score

With `embeddings.npz` (gripstream embed):
    GET  /api/datasets/<ds>/search?q=&k=&camera=               text search (loads the model)
    GET  /api/datasets/<ds>/episodes/<pos>/similar?k=           most similar episodes
    GET  /api/datasets/<ds>/episodes/<pos>/moments?t=&camera=&k=   moments that look alike

With `--catalog FILE` (gripstream catalog), the page /catalog and:
    GET  /api/catalog                           summary and catalogued datasets
    GET  /api/catalog/search?<Query fields>&visual=&k=&camera=   episodes across datasets
    GET  /api/catalog/lineage                   lineage graph (nodes, edges)
    GET  /api/catalog/evals                     evaluation runs (evals.json) side by side
    POST /api/catalog/mixture {query fields, weighting}         mixture file for the result
    POST /api/catalog/subset {query fields, name}   copy the result to <catalog dir>/subsets
    POST /api/catalog/update                    re-index changed datasets

Team mode (`--team STATE_DIR`, see team.py) requires a login for every /api route except
/api/me and /api/login, keeps one review per reviewer, and adds:
    POST /api/login {name, password}, POST /api/logout, PUT /api/me/password {old, new}
    GET  /api/users, POST /api/users, PUT /api/users/<name>     (admins)
    PUT  /api/datasets/<ds>/episodes/<pos>/final {rating, note} (admins)
    GET  /api/datasets/<ds>/queues, POST /api/datasets/<ds>/queues (admins create)
    POST /api/datasets/<ds>/queues/<id>/next, POST /api/datasets/<ds>/queues/<id>/close
    GET  /api/datasets/<ds>/agreement                           (admins)
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import tempfile
import threading
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np

from gripstream import __version__
from gripstream.annotations import Annotations, EpisodeAnnotation
from gripstream.edits import EDITS_FILE, EditPlan, Edits, EpisodeEdits
from gripstream.format.reader import GsxDataset
from gripstream.schema import StreamKind
from gripstream.sensors import pcm_to_float

QUALITY_FILE = "quality.json"
LABELS_FILE = "labels.json"
DUPLICATES_FILE = "duplicates.json"
SCORES_FILE = "scores.json"
EVALS_FILE = "evals.json"
INFLUENCE_FILE = "influence.json"
EMBEDDINGS_FILE = "embeddings.npz"
STATIC_TYPES = {
    "index.html": "text/html; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
    "team.js": "text/javascript; charset=utf-8",
    "catalog.html": "text/html; charset=utf-8",
    "catalog.js": "text/javascript; charset=utf-8",
    "masks.js": "text/javascript; charset=utf-8",
}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}
COOKIE = "gs_session"


@dataclass
class TeamConfig:
    """Settings of team mode (`gripstream review --team STATE_DIR`).

    blind: reviewers see other reviewers' ratings and notes of an episode only after rating
    it themselves (admins always see them). min_votes: ratings an episode needs before the
    majority becomes its consensus rating in annotations.json.
    """

    state_dir: Path
    blind: bool = True
    min_votes: int = 1
    session_hours: float = 12.0
    secure_cookie: bool = False


class Unauthorized(Exception):
    """No valid login, or a wrong password (HTTP 401)."""


class Forbidden(Exception):
    """The logged-in user may not do this (HTTP 403)."""


class RateLimited(Exception):
    """Too many failed logins (HTTP 429)."""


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
        self.edits = _Sidecar(root / EDITS_FILE)
        self.evals = _Sidecar(root / EVALS_FILE)
        self.influence = _Sidecar(root / INFLUENCE_FILE)
        self.edit_lock = threading.Lock()  # one edits.json or labels.json write at a time
        self.embeddings = _EmbeddingSidecar(root)
        self.features: tuple[tuple[float | None, ...], Any] | None = None  # (mtimes, table)
        self.reviews: Any = None  # team mode: gripstream.review.team.Reviews
        self.queues: Any = None  # team mode: gripstream.review.team.Queues
        self.blind = True
        self.score_lock = threading.Lock()  # retraining reads the data; keep video reads free
        self.review_lock = threading.Lock()  # one review write and its consensus at a time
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
            "edited_episodes": len(self.edits.get().get("episodes") or {}),
            "eval_runs": self.eval_runs(),
            "has_influence": bool(self.influence.get().get("episodes")),
            "influence_method": self.influence.get().get("method"),
        }

    def influence_for(self, pos: int, detail: bool = False) -> dict[str, Any] | None:
        d = self.influence.get()
        eps = d.get("episodes") or {}
        val = eps.get(str(pos)) if isinstance(eps, dict) else None
        if not isinstance(val, dict) or not isinstance(val.get("score"), (int, float)):
            return None
        out = {"score": val["score"], "rank": val.get("rank"), "of": len(eps)}
        if detail:
            for k in ("heldout_term", "loss_term", "final_loss"):
                out[k] = val.get(k)
            out["method"] = d.get("method")
        return out

    def eval_runs(self) -> list[dict[str, Any]]:
        """This dataset's evaluation runs (evals.json), best success rate first."""
        from gripstream.evals.sidecar import EpisodeResult, EvalRun, compare, summarize

        d = self.evals.get()
        if d.get("format") != "gsx-evals":
            return []
        res = [
            EpisodeResult.from_json(e)
            for e in (d.get("episodes") or {}).values()
            if isinstance(e, dict)
        ]
        runs = []
        for rid, raw in (d.get("runs") or {}).items():
            if isinstance(raw, dict):
                run = EvalRun.from_json(str(rid), raw)
                run.summary = summarize(r for r in res if r.run == run.id)
                runs.append((str(self.root), run))
        return compare(runs)

    def eval_for(self, pos: int) -> dict[str, Any] | None:
        eps = self.evals.get().get("episodes") or {}
        val = eps.get(str(pos)) if isinstance(eps, dict) else None
        if not isinstance(val, dict):
            return None
        run = (self.evals.get().get("runs") or {}).get(str(val.get("run")))
        name = run.get("name") if isinstance(run, dict) else None
        return {**val, "run_name": name or ""}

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

    def edits_for(self, pos: int) -> dict[str, Any] | None:
        eps = self.edits.get().get("episodes") or {}
        val = eps.get(str(pos)) if isinstance(eps, dict) else None
        return val if isinstance(val, dict) else None

    def edit_detail(self, pos: int, edits: EpisodeEdits | None = None) -> dict[str, Any]:
        """One episode's edits and the episodes they make (pieces), for the dashboard."""
        if edits is None:
            raw = self.edits_for(pos)
            edits = EpisodeEdits.from_json(raw) if raw else EpisodeEdits()
        one = Edits(self.root)
        if not edits.is_empty():
            one.episodes[pos] = edits
        with self.lock:
            plan = EditPlan(self.gsx, one, [pos])
        return {
            **edits.to_json(),
            "pieces": [p.to_json() for p in plan.pieces],
            "dropped": plan.dropped,
        }

    def annotation_for(self, pos: int, user: Any = None) -> dict[str, Any]:
        """The annotation the dashboard edits: the user's own review in team mode."""
        if self.reviews is not None and user is not None:
            return dict(self.reviews.mine(pos, user.name).to_json())
        return dict(self.annotations.get(pos).to_json())

    def can_see_others(self, pos: int, user: Any) -> bool:
        if self.reviews is None or user is None:
            return False
        return bool(user.is_admin or not self.blind or self.reviews.mine(pos, user.name).rating)

    def team_summary(self, pos: int, user: Any) -> dict[str, Any] | None:
        if self.reviews is None or user is None:
            return None
        c = self.reviews.consensus(pos)
        n = c["votes"]["good"] + c["votes"]["bad"]
        if not self.can_see_others(pos, user):
            return {"hidden": True, "n": n}
        return {
            "hidden": False,
            "n": n,
            "votes": c["votes"],
            "rating": c["rating"],
            "source": c["source"],
            "disputed": c["disputed"],
            "final": (c["final"] or {}).get("rating"),
        }

    def team_detail(self, pos: int, user: Any) -> dict[str, Any] | None:
        if self.reviews is None or user is None:
            return None
        out = self.team_summary(pos, user) or {}
        if out.get("hidden"):
            return out
        out["final"] = self.reviews.consensus(pos)["final"]
        out["reviews"] = [
            {"reviewer": u, **a.to_json()}
            for u, a in sorted(self.reviews.of(pos).items())
            if u != user.name
        ]
        return out

    def episodes(self, user: Any = None) -> list[dict[str, Any]]:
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
                    "annotation": self.annotation_for(pos, user),
                    "team": self.team_summary(pos, user),
                    "quality": None
                    if q is None
                    else {
                        "status": q.get("status"),
                        "score": q.get("score"),
                        "checks": sorted({str(f.get("check")) for f in flags}),
                    },
                    "duplicates": self.duplicates_for(pos),
                    "score": self.score_for(pos),
                    "edited": self.edits_for(pos) is not None,
                    "eval": self.eval_for(pos),
                    "influence": self.influence_for(pos),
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

    def episode(self, pos: int, user: Any = None) -> dict[str, Any]:
        info = self.manifest["episodes"][pos]
        footer = self.gsx._episode_footer(pos)
        lowdim: dict[str, Any] = {}
        cameras: dict[str, Any] = {}
        audio: dict[str, Any] = {}
        with self.lock:  # GsxDataset shares one decoder; keep reads serial per dataset
            for name, meta in footer["streams"].items():
                kind = StreamKind(meta["kind"])
                if kind is StreamKind.AUDIO:
                    audio[name] = self._audio_summary(pos, name, meta)
                    continue
                ts = self.gsx.timestamps(pos, name)
                if kind in (StreamKind.CAMERA, StreamKind.DEPTH, StreamKind.TACTILE):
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
            "audio": audio,
            "annotation": self.annotation_for(pos, user),
            "team": self.team_detail(pos, user),
            "quality": self.quality_for(pos),
            "labels": self.labels_for(pos),
            "duplicates": self.duplicate_detail(pos),
            "score": self.score_for(pos, detail=True),
            "edits": self.edit_detail(pos),
            "eval": self.eval_for(pos),
            "influence": self.influence_for(pos, detail=True),
        }

    def _audio_summary(self, pos: int, name: str, meta: dict[str, Any]) -> dict[str, Any]:
        """Start time, rate and a min/max envelope (about 2000 bins) for the waveform panel."""

        ts = self.gsx.timestamps(pos, name)
        n = len(ts)
        rate = self.gsx.sample_rate(pos, name)
        if not rate and n > 1:
            rate = (n - 1) / float(ts[-1] - ts[0]) if ts[-1] > ts[0] else 0.0
        shape = meta["shape"]
        out: dict[str, Any] = {
            "sample_rate": rate,
            "channels": int(shape[0]) if shape else 1,
            "length": n,
            "t0": float(ts[0]) if n else 0.0,
            "t1": float(ts[-1]) if n else 0.0,
        }
        if n:
            data = _audio_float(self.gsx.read(pos, name))
            mono = data.mean(axis=1) if data.ndim == 2 else data
            bins = min(2000, n)
            edges = np.linspace(0, n, bins + 1).astype(np.int64)
            lo = np.minimum.reduceat(mono, edges[:-1])
            hi = np.maximum.reduceat(mono, edges[:-1])
            out["envelope"] = _b64(np.stack([lo, hi], axis=1), "float32")
            out["bins"] = bins
        return out

    def audio_wav(self, pos: int, name: str) -> bytes:
        """One audio stream of one episode as a 16-bit PCM WAV file."""

        footer = self.gsx._episode_footer(pos)["streams"].get(name)
        if footer is None or footer["kind"] != StreamKind.AUDIO.value:
            raise KeyError(f"episode {pos} has no audio stream {name!r}")
        import io
        import wave

        with self.lock:
            data = self.gsx.read(pos, name)
            rate = self.gsx.sample_rate(pos, name)
        if data.ndim == 1:
            data = data[:, None]
        if data.dtype != np.int16:
            data = (np.clip(_audio_float(data), -1.0, 1.0) * 32767.0).round().astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(int(data.shape[1]))
            w.setsampwidth(2)
            w.setframerate(int(round(rate or 16000)))
            w.writeframes(np.ascontiguousarray(data, dtype="<i2").tobytes())
        return buf.getvalue()


def _audio_float(data: Any) -> Any:
    """Audio samples as float32 in about [-1, 1], as the loader gives them, without NaN."""
    return np.nan_to_num(pcm_to_float(data))


class ReviewApp:
    """Holds the datasets and the video cache; independent of the HTTP layer for tests."""

    def __init__(
        self,
        paths: list[Path],
        cache_dir: Path | None = None,
        embedder: Any = None,
        team: TeamConfig | None = None,
        catalog: Any = None,
    ) -> None:
        self.catalog = catalog  # gripstream.catalog.Catalog, or a path to one
        if catalog is not None and not hasattr(catalog, "search"):
            from gripstream.catalog import Catalog

            self.catalog = Catalog(catalog)
        paths = list(paths)
        if self.catalog is not None and not paths:  # serve the catalog's local datasets
            paths = [
                Path(d["location"])
                for d in self.catalog.datasets()
                if "://" not in d["location"] and Path(d["location"], "manifest.json").exists()
            ]
        roots = find_datasets(paths) if paths else []
        if not roots and self.catalog is None:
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
        self.team = team
        self.users: Any = None
        self.sessions: Any = None
        self.limiter: Any = None
        if team is not None:
            self._start_team(team)

    # -- team mode ---------------------------------------------------------------------------------

    def _start_team(self, team: TeamConfig) -> None:
        from gripstream.review.team import LoginLimiter, Queues, Reviews, Sessions, UserStore

        self.users = UserStore(team.state_dir)
        if not any(u.is_admin for u in self.users.users.values()):
            raise ValueError(
                f"no admin account in {team.state_dir}; add one with "
                f"`gripstream review-users add {team.state_dir} NAME --admin`"
            )
        self.sessions = Sessions(team.state_dir, team.session_hours * 3600)
        self.limiter = LoginLimiter()
        for ds in self.datasets.values():
            ds.blind = team.blind
            ds.reviews = Reviews(ds.root, ds.annotations.name, team.min_votes)
            ds.queues = Queues(ds.root)
            self._import_single_user_edits(ds)
            ds.reviews.write_consensus(ds.annotations)

    @staticmethod
    def _import_single_user_edits(ds: _Dataset) -> None:
        """Keep annotations.json edits made outside team mode as an "imported" reviewer."""
        ann_path, rev_path = ds.annotations.path, ds.reviews.path
        if not ann_path.exists() or not ds.annotations.episodes:
            return
        if rev_path.exists() and ann_path.stat().st_mtime <= rev_path.stat().st_mtime:
            return
        from gripstream.annotations import Annotations

        changed = Annotations(ds.root, ds.annotations.name)
        for p, a in ds.annotations.episodes.items():
            m = ds.reviews.merged(p)
            mine = (a.rating, a.tags, a.notes, [(x.t, x.label) for x in a.marks])
            theirs = (m.rating, m.tags, m.notes, [(x.t, x.label) for x in m.marks])
            if mine != theirs:
                changed.episodes[p] = a
        if changed.episodes:
            ds.reviews.import_annotations(changed)

    def login(self, name: str, password: str, addr: str) -> tuple[Any, str]:
        """(user, cookie value); Unauthorized on a wrong password."""
        key = name.strip().lower()[:64]
        if self.limiter.blocked(addr, key):
            raise RateLimited("too many failed logins; wait a few minutes")
        user = self.users.authenticate(key, password[:1024])
        if user is None:
            self.limiter.failed(addr, key)
            raise Unauthorized("wrong user name or password")
        self.limiter.clear(addr, key)
        return user, self.sessions.issue(user)

    def me(self, user: Any) -> dict[str, Any]:
        if self.team is None:
            return {"team": False}
        return {
            "team": True,
            "user": None if user is None else user.public(),
            "blind": self.team.blind,
            "min_votes": self.team.min_votes,
        }

    def users_list(self) -> list[dict[str, Any]]:
        counts: dict[str, int] = {}
        for ds in self.datasets.values():
            for votes in ds.reviews.all_votes().values():
                for u in votes:
                    counts[u] = counts.get(u, 0) + 1
        return [
            {**u.public(), "reviews": counts.get(n, 0)} for n, u in sorted(self.users.users.items())
        ]

    def add_user(self, body: dict[str, Any]) -> dict[str, Any]:
        name, password = body.get("name"), body.get("password")
        if not isinstance(name, str) or not isinstance(password, str):
            raise ValueError("send name and password")
        u = self.users.add(
            name, password, str(body.get("role") or "reviewer"), str(body.get("display") or "")
        )
        return dict(u.public())

    def update_user(self, name: str, body: dict[str, Any]) -> dict[str, Any]:
        """Admin edit of one account: role, display, disabled, or a password reset."""
        password = body.get("password")
        if password is not None and not isinstance(password, str):
            raise ValueError("password must be a string")
        disabled = body.get("disabled")
        u = self.users.update(
            name,
            password=password,
            role=None if body.get("role") is None else str(body["role"]),
            display=None if body.get("display") is None else str(body["display"]),
            disabled=None if disabled is None else bool(disabled),
        )
        return dict(u.public())

    def change_password(self, user: Any, body: dict[str, Any]) -> str:
        """Change your own password; returns a fresh cookie (older sessions stop working)."""
        old, new = body.get("old"), body.get("new")
        if not isinstance(old, str) or not isinstance(new, str):
            raise ValueError("send old and new")
        if self.users.authenticate(user.name, old) is None:
            raise Forbidden("the current password is wrong")
        u = self.users.update(user.name, password=new)
        return str(self.sessions.issue(u))

    def save_final(self, ds_id: str, pos: int, body: dict[str, Any], user: Any) -> dict[str, Any]:
        ds = self.dataset(ds_id)
        note = body.get("note") or ""
        if not isinstance(note, str):
            raise ValueError("note must be a string")
        with ds.review_lock:
            ds.reviews.set_final(pos, body.get("rating"), user.name, note)
            ds.annotations.set(pos, ds.reviews.merged(pos))
        return ds.team_detail(pos, user) or {}

    def queues(self, ds_id: str, user: Any) -> list[dict[str, Any]]:
        ds = self.dataset(ds_id)
        out = []
        for q in ds.queues.queues.values():
            if not (user.is_admin or ds.queues.allowed(q, user.name)):
                continue
            out.append({**q.to_json(), "progress": ds.queues.progress(q, ds.reviews, user.name)})
        return sorted(out, key=lambda q: (q["closed"], q["created"]))

    def create_queue(self, ds_id: str, body: dict[str, Any], user: Any) -> dict[str, Any]:
        ds = self.dataset(ds_id)
        eps = body.get("episodes")
        n = ds.manifest["num_episodes"]
        if not isinstance(eps, list) or not all(isinstance(p, int) and 0 <= p < n for p in eps):
            raise ValueError(f"episodes must be a list of positions 0..{n - 1}")
        assignees = body.get("assignees") or None
        if assignees is not None and (
            not isinstance(assignees, list)
            or any(not isinstance(a, str) or self.users.get(a) is None for a in assignees)
        ):
            raise ValueError("assignees must be a list of user names")
        q = ds.queues.create(
            str(body.get("name") or ""),
            eps,
            user.name,
            int(body.get("reviews_per_episode") or 1),
            assignees,
        )
        return {**q.to_json(), "progress": ds.queues.progress(q, ds.reviews, user.name)}

    def _queue(self, ds: _Dataset, qid: str, user: Any) -> Any:
        q = ds.queues.get(qid)
        if not (user.is_admin or ds.queues.allowed(q, user.name)):
            raise Forbidden("this queue is assigned to other reviewers")
        return q

    def next_in_queue(self, ds_id: str, qid: str, user: Any, skip: Any = None) -> dict[str, Any]:
        """The next episode of a queue for this reviewer (null when none is left)."""
        ds = self.dataset(ds_id)
        q = self._queue(ds, qid, user)
        if skip is not None and (
            not isinstance(skip, list) or not all(isinstance(p, int) for p in skip)
        ):
            raise ValueError("skip must be a list of episode positions")
        pos = ds.queues.next_for(qid, user.name, ds.reviews, skip or ())
        return {
            "pos": pos,
            "closed": q.closed,
            "progress": ds.queues.progress(q, ds.reviews, user.name),
        }

    def close_queue(self, ds_id: str, qid: str, closed: bool, user: Any) -> dict[str, Any]:
        ds = self.dataset(ds_id)
        q = ds.queues.set_closed(qid, closed)
        return {**q.to_json(), "progress": ds.queues.progress(q, ds.reviews, user.name)}

    def agreement(self, ds_id: str) -> dict[str, Any]:
        from gripstream.review.agreement import agreement

        ds = self.dataset(ds_id)
        out = agreement(ds.reviews.all_votes())
        out["final"] = sorted(ds.reviews.final)
        out["names"] = {n: (u.display or n) for n, u in self.users.users.items()}
        return out

    def dataset(self, ds_id: str) -> _Dataset:
        ds = self.datasets.get(ds_id)
        if ds is None:
            raise KeyError(f"no dataset {ds_id!r}")
        return ds

    def video_path(self, ds_id: str, pos: int, camera: str) -> Path:
        """MP4 for one camera of one episode, exported on first request and cached."""
        ds = self.dataset(ds_id)
        meta = ds.gsx._episode_footer(pos)["streams"].get(camera)
        if meta is None or meta["kind"] not in (
            StreamKind.CAMERA.value,
            StreamKind.DEPTH.value,
            StreamKind.TACTILE.value,
        ):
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

    def audio_path(self, ds_id: str, pos: int, stream: str) -> Path:
        """WAV for one audio stream of one episode, written on first request and cached."""

        ds = self.dataset(ds_id)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", stream)
        out = self.cache_dir / ds_id / f"{pos:06d}" / f"{safe}.wav"
        key = (ds_id, pos, "audio:" + stream)
        with self._locks_lock:
            lock = self._video_locks.setdefault(key, threading.Lock())
        with lock:
            if not out.exists():
                wav = ds.audio_wav(pos, stream)
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".tmp")
                tmp.write_bytes(wav)
                os.replace(tmp, out)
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

    def save_annotation(
        self, ds_id: str, pos: int, body: dict[str, Any], user: Any = None
    ) -> dict[str, Any]:
        ds = self.dataset(ds_id)
        if ds.reviews is not None and user is None:
            raise Unauthorized("log in first")
        # without a team, reviews that a team made together may hold more than one person sends
        stored = ds.annotations.get(pos) if ds.reviews is None else None
        ann = EpisodeAnnotation.from_json(body, stored=stored)
        ann.index = int(ds.manifest["episodes"][pos]["index"])
        if ds.reviews is not None:
            with ds.review_lock:  # else a slower thread could write an older consensus
                saved = ds.reviews.set(pos, user.name, ann, ann.index)
                ds.annotations.set(pos, ds.reviews.merged(pos))
            out = dict(saved.to_json())
            out["team"] = ds.team_detail(pos, user)
            return out
        return dict(ds.annotations.set(pos, ann).to_json())

    def _may_edit(self, ds: _Dataset, user: Any) -> None:
        if ds.reviews is not None:
            if user is None:
                raise Unauthorized("log in first")
            if not user.is_admin:
                raise Forbidden("only admins edit episodes in team mode")

    def save_edits(
        self, ds_id: str, pos: int, body: dict[str, Any], user: Any = None
    ) -> dict[str, Any]:
        """Replace one episode's trims, cuts and splits (an empty body reverts it)."""
        ds = self.dataset(ds_id)
        self._may_edit(ds, user)
        e = EpisodeEdits.from_json(body)
        e.index = int(ds.manifest["episodes"][pos]["index"])
        e.by = getattr(user, "name", None)
        with ds.edit_lock:
            edits = Edits.load(ds.root)
            if edits.name is None:
                edits.name = str(ds.manifest.get("name"))
            saved = edits.set(pos, e)
        return ds.edit_detail(pos, saved)

    def save_steps(
        self, ds_id: str, pos: int, body: dict[str, Any], user: Any = None
    ) -> dict[str, Any]:
        """Replace one episode's subtask steps in labels.json (keeps the other labels)."""
        from gripstream.labels.sidecar import EpisodeLabels, Labels, Segment

        ds = self.dataset(ds_id)
        self._may_edit(ds, user)
        raw = body.get("segments")
        if not isinstance(raw, list) or len(raw) > 1000:
            raise ValueError("segments must be a list of at most 1000 steps")
        segs = []
        for s in raw:
            if not isinstance(s, dict):
                raise ValueError("a step is {t_start, t_end, label}")
            a, b = s.get("t_start"), s.get("t_end")
            if not all(isinstance(v, (int, float)) and np.isfinite(v) for v in (a, b)):
                raise ValueError("step times must be numbers")
            if float(b) < float(a):  # type: ignore[arg-type]
                raise ValueError("a step must end after it starts")
            label = str(s.get("label") or "")[:500]
            segs.append(Segment(float(a), float(b), label))  # type: ignore[arg-type]
        segs.sort(key=lambda x: x.t_start)
        with ds.edit_lock:
            labels = Labels.load(ds.root)
            if labels.name is None:
                labels.name = str(ds.manifest.get("name"))
            ep = labels.get(pos) or EpisodeLabels(
                index=int(ds.manifest["episodes"][pos]["index"]), model="human"
            )
            ep.segments, ep.segments_by = segs, "human"
            if not segs and not ep.caption and ep.success is None:
                labels.episodes.pop(pos, None)
                labels.save()
            else:
                labels.set(pos, ep)
        return ds.labels_for(pos) or {"segments": []}

    # -- masks ------------------------------------------------------------------------------------

    def masks_detail(self, ds_id: str, pos: int, user: Any = None) -> dict[str, Any]:
        """Every camera's objects and RLE masks of one episode (`masks/` sidecar)."""
        from gripstream.masks.store import Masks

        ds = self.dataset(ds_id)
        masks = Masks.load(ds.root)
        ep = masks.episode(pos)
        cams: dict[str, Any] = {}
        if ep is not None:
            for cam, objs in ep.objects.items():
                cams[cam] = {
                    "size": list(ep.sizes[cam]),
                    "objects": [
                        {
                            "id": oid,
                            "label": o.label,
                            "source": o.source,
                            "frames": {str(f): v["counts"] for f, v in sorted(o.frames.items())},
                        }
                        for oid, o in sorted(objs.items())
                    ],
                }
        try:
            self._may_edit(ds, user)
            can_edit = True
        except (Unauthorized, Forbidden):
            can_edit = False
        return {"labels": masks.labels, "cameras": cams, "can_edit": can_edit}

    def save_masks(
        self, ds_id: str, pos: int, body: dict[str, Any], user: Any = None
    ) -> dict[str, Any]:
        """Set (or clear, with null) the masks of some frames of some objects in one camera.
        An object with `"id": null` is new (drawn by hand)."""
        from gripstream.masks import rle
        from gripstream.masks.store import Masks, _now

        ds = self.dataset(ds_id)
        self._may_edit(ds, user)
        cam_any = body.get("camera")
        if not isinstance(cam_any, str):
            raise ValueError("camera must name a camera stream")
        cam: str = cam_any
        meta = ds.manifest["streams"].get(cam)
        if meta is None or meta["kind"] != "camera":
            raise ValueError("camera must name a camera stream")
        h, w = (int(v) for v in meta["shape"][:2])
        objects = body.get("objects")
        if not isinstance(objects, list) or len(objects) > 100:
            raise ValueError("objects must be a list of at most 100 objects")
        with ds.edit_lock:
            masks = Masks.load(ds.root)
            if masks.dataset == ds.root.name:
                masks.dataset = str(ds.manifest.get("name", masks.dataset))
            ep = masks.episode(pos, create=True)
            assert ep is not None
            ep.index = int(ds.manifest["episodes"][pos]["index"])
            if ep.sizes.get(cam, (h, w)) != (h, w):
                raise ValueError(f"stored masks of {cam} are {ep.sizes[cam]}, not {(h, w)}")
            for o in objects:
                if not isinstance(o, dict) or not isinstance(o.get("frames"), dict):
                    raise ValueError("an object is {id, label, frames: {frame: counts | null}}")
                label = str(o.get("label") or "").strip()[:200]
                if not label:
                    raise ValueError("an object needs a label")
                oid = o.get("id")
                if oid is None:
                    oid = masks.add_object(ep, cam, label, (h, w), source="human")
                elif not isinstance(oid, int) or oid not in ep.objects.get(cam, {}):
                    raise ValueError(f"no object {oid!r} in {cam}")
                obj = ep.objects[cam][oid]
                if obj.label != label:
                    obj.label = label
                    if label not in masks.labels:
                        masks.labels.append(label)
                for f, counts in o["frames"].items():
                    frame = int(f)
                    if not 0 <= frame < int(ds.manifest["episodes"][pos]["length"]):
                        raise ValueError(f"frame {frame} is out of range")
                    if counts is None:
                        obj.frames.pop(frame, None)
                        continue
                    if not isinstance(counts, str) or len(counts) > 4 * h * w:
                        raise ValueError("counts must be a COCO RLE string")
                    if sum(rle.from_string(counts)) != h * w:
                        raise ValueError(f"frame {frame}: RLE does not cover {h}x{w} pixels")
                    obj.frames[frame] = {"counts": counts, "edited": True}
                if obj.source == "model":
                    obj.source = "model+human"
                obj.updated, obj.by = _now(), getattr(user, "name", None)
                if not obj.frames:
                    del ep.objects[cam][oid]
            if cam in ep.objects and not ep.objects[cam]:
                del ep.objects[cam]
                ep.sizes.pop(cam, None)
            masks.save_episode(ep)
        return self.masks_detail(ds_id, pos, user)

    # -- catalog -----------------------------------------------------------------------------------

    def _need_catalog(self) -> Any:
        if self.catalog is None:
            raise KeyError("no catalog: start with --catalog FILE")
        return self.catalog

    def _review_ids(self) -> dict[str, str]:
        return {str(ds.root): ds.id for ds in self.datasets.values()}

    def catalog_info(self) -> dict[str, Any]:
        cat = self._need_catalog()
        ids = self._review_ids()
        dsets = []
        for d in cat.datasets():
            d.pop("norm_stats", None)
            d["review_id"] = ids.get(d["location"])
            dsets.append(d)
        return {"summary": cat.summary(), "datasets": dsets}

    def catalog_lineage(self) -> dict[str, Any]:
        """Which datasets were made from which: `nodes` and `edges`."""
        graph: dict[str, Any] = self._need_catalog().lineage()
        return graph

    def catalog_evals(self) -> dict[str, Any]:
        """Evaluation runs across the catalog, with dashboard ids to open rollouts and the
        training dataset."""
        ids = self._review_ids()
        runs = self._need_catalog().eval_runs()
        for r in runs:
            r["review_id"] = ids.get(r["dataset"])
            if r["train_dataset"]:
                r["train_dataset"]["review_id"] = ids.get(r["train_dataset"]["location"])
        return {"runs": runs}

    @staticmethod
    def catalog_query(params: dict[str, Any]) -> tuple[Any, str | None, dict[str, Any]]:
        """(Query, visual text or None, options) from query-string or JSON parameters."""
        from gripstream.catalog import Query

        p = {k: v for k, v in params.items() if v not in (None, "")}
        visual = p.pop("visual", None)
        opts: dict[str, Any] = {k: p.pop(k) for k in ("k", "camera", "weighting", "name") if k in p}
        for key in ("min_length", "max_length"):
            if key in p:
                p[key] = int(p[key])
        if "min_score" in p:
            p["min_score"] = float(p["min_score"])
        for key in ("drop_duplicates", "success", "edited", "eval_success"):
            if key in p and isinstance(p[key], str):
                p[key] = p[key].lower() in ("1", "true", "yes", "on")
        if p.get("drop_duplicates") is False:
            p.pop("drop_duplicates")
        return Query.from_json(p), (str(visual) if visual else None), opts

    def catalog_search(self, params: dict[str, Any]) -> dict[str, Any]:
        cat = self._need_catalog()
        q, visual, opts = self.catalog_query(params)
        if visual:
            hits = cat.visual_search(
                visual,
                self.embedder,
                top_k=int(opts.get("k") or 50),
                camera=opts.get("camera"),
                query=q,
            )
        else:
            hits = cat.search(q)
        ids = self._review_ids()
        out = []
        for h in hits:
            d = h.to_json()
            d["review_id"] = ids.get(h.dataset)
            out.append(d)
        per: dict[str, int] = {}
        for h in hits:
            per[h.dataset] = per.get(h.dataset, 0) + 1
        return {
            "query": q.to_json(),
            "visual": visual,
            "episodes": len(hits),
            "frames": int(sum(h.length for h in hits)),
            "per_dataset": per,
            "hits": out,
        }

    def _catalog_hits(self, params: dict[str, Any]) -> tuple[Any, list[Any], dict[str, Any]]:
        cat = self._need_catalog()
        q, visual, opts = self.catalog_query(params)
        if visual:
            hits = cat.visual_search(
                visual,
                self.embedder,
                top_k=int(opts.get("k") or 50),
                camera=opts.get("camera"),
                query=q,
            )
        else:
            hits = cat.search(q)
        if not hits:
            raise ValueError("the search found no episodes")
        return q, hits, opts

    def catalog_mixture(self, params: dict[str, Any]) -> dict[str, Any]:
        from gripstream.catalog import mixture_spec

        q, hits, opts = self._catalog_hits(params)
        return mixture_spec(
            self._need_catalog(), hits, weighting=str(opts.get("weighting") or "frames"), query=q
        )

    def catalog_subset(self, params: dict[str, Any]) -> dict[str, Any]:
        """Copy a search result into `<catalog folder>/subsets/<name>` and catalogue it."""
        from gripstream.catalog import build_subset

        cat = self._need_catalog()
        q, hits, opts = self._catalog_hits(params)
        name = str(opts.get("name") or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}", name):
            raise ValueError("name the subset with letters, digits, '.', '_' or '-'")
        out = cat.path.resolve().parent / "subsets" / name
        if out.exists() and any(out.iterdir()):
            raise LookupError(f"{out} already exists")
        m = build_subset(cat, hits, out, name=name, common_streams=True)
        cat.add(out)
        return {
            "path": str(out),
            "name": name,
            "episodes": m["num_episodes"],
            "frames": m["num_frames"],
            "fingerprint": m["fingerprint"],
            "query": q.to_json(),
        }

    def catalog_update(self) -> list[dict[str, Any]]:
        from dataclasses import asdict

        return [asdict(r) for r in self._need_catalog().update()]

    def close(self) -> None:
        if self.catalog is not None:
            self.catalog.close()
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
        except Unauthorized as e:
            self._error(HTTPStatus.UNAUTHORIZED, str(e) or "log in first")
        except Forbidden as e:
            self._error(HTTPStatus.FORBIDDEN, str(e) or "not allowed")
        except RateLimited as e:
            self._error(HTTPStatus.TOO_MANY_REQUESTS, str(e))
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

    # -- team mode ---------------------------------------------------------------------------

    def _user(self) -> Any:
        """The logged-in user in team mode; None without a valid session or outside team mode."""
        app = self.app
        if app.team is None:
            return None
        cookie: SimpleCookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie") or "")
        except CookieError:
            return None
        morsel = cookie.get(COOKIE)
        return None if morsel is None else app.sessions.verify(morsel.value, app.users)

    def _need_user(self) -> Any:
        user = self._user()
        if self.app.team is not None and user is None:
            raise Unauthorized("log in first")
        return user

    def _need_admin(self) -> Any:
        """The logged-in admin; team-only routes are 404 outside team mode."""
        if self.app.team is None:
            raise KeyError("not found")
        user = self._need_user()
        if not user.is_admin:
            raise Forbidden("admins only")
        return user

    def _cookie(self, value: str, max_age: int) -> dict[str, str]:
        attrs = [f"{COOKIE}={value}", "Path=/", "HttpOnly", "SameSite=Strict", f"Max-Age={max_age}"]
        if self.app.team is not None and self.app.team.secure_cookie:
            attrs.append("Secure")
        return {"Set-Cookie": "; ".join(attrs)}

    def _session_reply(self, user: Any, value: str) -> None:
        assert self.app.team is not None
        max_age = int(self.app.team.session_hours * 3600)
        body = json.dumps(self.app.me(user)).encode()
        self._send(200, body, "application/json", self._cookie(value, max_age))

    # -- routes ------------------------------------------------------------------------------

    def _get(self) -> None:
        parts = self._route()
        if not parts or parts == ["index.html"]:
            return self._static("index.html")
        if parts in (["catalog"], ["catalog.html"]):
            return self._static("catalog.html")
        if parts[0] == "static" and len(parts) == 2 and parts[1] in STATIC_TYPES:
            return self._static(parts[1])
        if parts[0] != "api":
            raise KeyError("not found")
        if parts == ["api", "me"]:
            return self._json(self.app.me(self._user()))
        return self._api_get(parts[1:], self._need_user())

    def _post(self) -> None:
        parts, body, app = self._route(), self._body(), self.app
        if parts == ["api", "login"] and app.team is not None:
            name, password = body.get("name"), body.get("password")
            if not isinstance(name, str) or not isinstance(password, str):
                raise ValueError("send name and password")
            user, value = app.login(name, password, self.client_address[0])
            return self._session_reply(user, value)
        if parts == ["api", "logout"] and app.team is not None:
            return self._send(200, b'{"ok": true}', "application/json", self._cookie("", 0))
        user = self._need_user()
        if parts == ["api", "users"]:
            self._need_admin()
            return self._json(app.add_user(body), HTTPStatus.CREATED)
        if parts == ["api", "catalog", "mixture"]:
            return self._json(app.catalog_mixture(body))
        if parts in (["api", "catalog", "subset"], ["api", "catalog", "update"]):
            if user is not None and not user.is_admin:
                raise Forbidden("only admins change the catalog in team mode")
            if parts[2] == "subset":
                return self._json(app.catalog_subset(body), HTTPStatus.CREATED)
            return self._json(app.catalog_update())
        if len(parts) >= 4 and parts[:2] == ["api", "datasets"]:
            ds_id, rest = parts[2], parts[3:]
            if rest == ["score"]:
                if user is not None and not user.is_admin:
                    raise Forbidden("only admins retrain the score in team mode")
                return self._json(app.retrain(ds_id))
            if rest == ["queues"]:
                admin = self._need_admin()
                return self._json(app.create_queue(ds_id, body, admin), HTTPStatus.CREATED)
            if len(rest) == 3 and rest[0] == "queues" and rest[2] == "next" and user is not None:
                return self._json(app.next_in_queue(ds_id, rest[1], user, body.get("skip")))
            if len(rest) == 3 and rest[0] == "queues" and rest[2] == "close":
                admin = self._need_admin()
                closed = bool(body.get("closed", True))
                return self._json(app.close_queue(ds_id, rest[1], closed, admin))
        raise KeyError("not found")

    def _put(self) -> None:
        parts, body, app = self._route(), self._body(16_000_000), self.app
        if parts == ["api", "me", "password"] and app.team is not None:
            user = self._need_user()
            return self._session_reply(user, app.change_password(user, body))
        user = self._need_user()
        if len(parts) == 3 and parts[:2] == ["api", "users"]:
            self._need_admin()
            return self._json(app.update_user(parts[2], body))
        if len(parts) == 6 and parts[:2] == ["api", "datasets"] and parts[3] == "episodes":
            ds = app.dataset(parts[2])
            pos = self._pos(ds, parts[4])
            if parts[5] == "annotation":
                return self._json(app.save_annotation(ds.id, pos, body, user))
            if parts[5] == "edits":
                return self._json(app.save_edits(ds.id, pos, body, user))
            if parts[5] == "steps":
                return self._json(app.save_steps(ds.id, pos, body, user))
            if parts[5] == "masks":
                return self._json(app.save_masks(ds.id, pos, body, user))
            if parts[5] == "final":
                admin = self._need_admin()
                return self._json(app.save_final(ds.id, pos, body, admin))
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

    def _api_get(self, parts: list[str], user: Any) -> None:
        app = self.app
        if parts == ["users"]:
            self._need_admin()
            return self._json(app.users_list())
        if parts == ["datasets"]:
            return self._json(
                {
                    "version": __version__,
                    "datasets": [d.summary() for d in app.datasets.values()],
                    "catalog": app.catalog is not None,
                }
            )
        if parts == ["catalog"]:
            return self._json(app.catalog_info())
        if parts == ["catalog", "search"]:
            return self._json(app.catalog_search(self._query()))
        if parts == ["catalog", "lineage"]:
            return self._json(app.catalog_lineage())
        if parts == ["catalog", "evals"]:
            return self._json(app.catalog_evals())
        if len(parts) >= 2 and parts[0] == "datasets":
            ds = app.dataset(parts[1])
            if len(parts) == 2:
                return self._json(ds.summary())
            if len(parts) == 3 and parts[2] == "episodes":
                return self._json(ds.episodes(user))
            if len(parts) == 3 and parts[2] == "queues" and user is not None:
                return self._json(app.queues(ds.id, user))
            if len(parts) == 3 and parts[2] == "agreement":
                self._need_admin()
                return self._json(app.agreement(ds.id))
            q = self._query()
            if len(parts) == 3 and parts[2] == "search":
                k = int(q.get("k") or 50)
                return self._json(app.search(ds.id, q.get("q", ""), k, q.get("camera")))
            if len(parts) >= 4 and parts[2] == "episodes":
                pos = self._pos(ds, parts[3])
                if len(parts) == 4:
                    return self._json(ds.episode(pos, user))
                if len(parts) == 6 and parts[4] == "video" and parts[5].endswith(".mp4"):
                    path = app.video_path(ds.id, pos, parts[5][: -len(".mp4")])
                    return self._file(path, "video/mp4")
                if len(parts) == 6 and parts[4] == "audio" and parts[5].endswith(".wav"):
                    path = app.audio_path(ds.id, pos, parts[5][: -len(".wav")])
                    return self._file(path, "audio/wav")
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
                if len(parts) == 5 and parts[4] == "masks":
                    return self._json(app.masks_detail(ds.id, pos, user))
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
    # Team mode needs a session cookie for every API call, and a DNS-rebinding page never has
    # one (cookies follow the host name), so any Host is fine there, e.g. behind a proxy.
    if host in ("0.0.0.0", "::", "") or app.team is not None:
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
    team: TeamConfig | None = None,
    catalog: Any = None,
) -> None:
    """Run the dashboard until interrupted (`team` turns on logins and per-reviewer reviews;
    `catalog` adds the catalog page at /catalog)."""
    app = ReviewApp(paths, cache_dir, team=team, catalog=catalog)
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

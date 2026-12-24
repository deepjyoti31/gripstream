"""One SQLite index over many packed datasets: search across them, lineage, mixtures.

`Catalog` reads each dataset's manifest and sidecars (local folders, object storage URLs and
`hf://` Hub repos, through `gripstream.format.storage`) and stores per dataset its streams,
cameras, robot, norm stats and lineage, and per episode its task, length, review annotation,
quality status, learned score, model labels, duplicate group, edits and frame embeddings.
Shards are never read, so indexing a remote dataset costs a few small requests.

Searches use the same rules as the single-dataset tools, so a catalog query returns the
episodes that searching each dataset on its own returns:

- filters follow `gripstream.tools.select_episodes` (task regex, lengths, review selection,
  quality, learned score, duplicates);
- `text` follows the review dashboard's episode filter: every word must appear in the task,
  notes, tags, mark labels, quality checks, caption or steps (case-insensitive);
- visual search (`Catalog.visual_search`) ranks embedded frames like `gripstream search`.

Re-indexing is incremental: each dataset has a signature of its manifest and sidecar files
(size and modification time, or the object store's ETag), and `update` re-reads only the
datasets whose signature changed.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import threading
from collections.abc import Container, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

CATALOG_VERSION = 1
SIDECARS = (
    "manifest.json",
    "norm_stats.json",
    "annotations.json",
    "quality.json",
    "labels.json",
    "embeddings.npz",
    "duplicates.json",
    "scores.json",
    "edits.json",
    "evals.json",
)
_STATUS_RANK = {"pass": 0, "warn": 1, "fail": 2}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS datasets (
  id INTEGER PRIMARY KEY,
  location TEXT UNIQUE NOT NULL,
  name TEXT, fingerprint TEXT, robot TEXT, source_format TEXT,
  num_episodes INTEGER, num_frames INTEGER, total_bytes INTEGER,
  streams TEXT, norm_stats TEXT, lineage TEXT, tasks TEXT,
  has_quality INTEGER, has_scores INTEGER, has_labels INTEGER, has_duplicates INTEGER,
  has_annotations INTEGER, embed_model TEXT, logit_scale REAL, logit_bias REAL,
  storage_options TEXT, signature TEXT, indexed_at TEXT, index_count INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS episodes (
  dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  pos INTEGER NOT NULL, idx INTEGER, task TEXT, length INTEGER, duration_s REAL,
  hash TEXT, rating TEXT, tags TEXT, notes TEXT, quality_status TEXT, quality_score REAL,
  quality_checks TEXT, p_good REAL, caption TEXT, steps TEXT, success INTEGER,
  duplicate_of INTEGER, redundant INTEGER, edited INTEGER, text TEXT,
  PRIMARY KEY (dataset_id, pos)
);
CREATE INDEX IF NOT EXISTS episodes_task ON episodes(task);
CREATE TABLE IF NOT EXISTS cameras (
  dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  name TEXT, kind TEXT, height INTEGER, width INTEGER, rate_hz REAL
);
CREATE TABLE IF NOT EXISTS frames (
  dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  pos INTEGER, camera TEXT, t REAL, vec BLOB
);
CREATE INDEX IF NOT EXISTS frames_ds ON frames(dataset_id);
CREATE TABLE IF NOT EXISTS eval_runs (
  dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  run TEXT NOT NULL, name TEXT, checkpoint TEXT, checkpoint_path TEXT,
  train_fingerprint TEXT, train_name TEXT, preprocessor TEXT, env TEXT, policy TEXT,
  episodes INTEGER, judged INTEGER, successes INTEGER, success_rate REAL, ci_lo REAL,
  ci_hi REAL, metrics TEXT, settings TEXT, created TEXT,
  PRIMARY KEY (dataset_id, run)
);
CREATE TABLE IF NOT EXISTS eval_episodes (
  dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  pos INTEGER NOT NULL, run TEXT, success INTEGER, seed INTEGER,
  PRIMARY KEY (dataset_id, pos)
);
"""


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def is_remote(location: str) -> bool:
    return "://" in location


def normalize_location(location: str | Path) -> str:
    """Absolute folder path for local datasets, the URL (without a trailing /) otherwise."""
    s = str(location)
    if is_remote(s):
        return s.rstrip("/")
    return str(Path(s).expanduser().resolve())


def episode_text(
    entry: dict[str, Any],
    pos: int,
    ann: dict[str, Any] | None,
    quality: dict[str, Any] | None,
    labels: dict[str, Any] | None,
) -> str:
    """What the text search looks in, built like the review dashboard's episode filter."""
    ann = ann or {}
    parts: list[str] = [str(entry.get("task") or ""), str(ann.get("notes") or "")]
    parts += [str(t) for t in ann.get("tags") or []]
    idx = entry.get("index")
    parts += [f"#{idx}", f"ep {pos}", str(idx)]
    parts += sorted({str(f.get("check")) for f in (quality or {}).get("flags") or []})
    parts += [str(m.get("label") or "") for m in ann.get("marks") or [] if isinstance(m, dict)]
    if labels:
        parts.append(str(labels.get("caption") or ""))
        parts += [str(s.get("label")) for s in labels.get("segments") or [] if isinstance(s, dict)]
    return " \u0001 ".join(parts).lower()


def text_matches(text: str, haystack: str) -> bool:
    words = text.strip().lower().split()
    return all(w in haystack for w in words)


@dataclass
class Query:
    """A catalog search. Every set field must match.

    text:        words that must all appear (see `episode_text`)
    task:        regular expression searched in the task (as `select_episodes`)
    robot, source_format, dataset: exact robot or format; dataset name or location substring
    camera:      a camera or depth stream the dataset has (exact name, or a substring)
    min_length, max_length: frames
    annotations: review selection: good, bad, unreviewed, not-bad, tag:<name> (join with +)
    quality:     "pass" or "warn": worst quality status to keep (datasets without
                 quality.json are left out, as `select_episodes` refuses them)
    min_score:   learned P(good) at least this (datasets without scores.json are left out)
    drop_duplicates: leave out every member of a duplicate group but its first
    success:     the model's success guess (labels.json)
    edited:      only episodes with (True) or without (False) dashboard edits
    eval_run:    policy rollouts of this evaluation run (evals.json run id, or a prefix)
    checkpoint:  policy rollouts of this checkpoint (sha256, or a prefix)
    eval_success: rollouts that succeeded (True) or failed (False)
    """

    text: str | None = None
    task: str | None = None
    robot: str | None = None
    source_format: str | None = None
    dataset: str | None = None
    camera: str | None = None
    min_length: int | None = None
    max_length: int | None = None
    annotations: str | None = None
    quality: str | None = None
    min_score: float | None = None
    drop_duplicates: bool = False
    success: bool | None = None
    edited: bool | None = None
    eval_run: str | None = None
    checkpoint: str | None = None
    eval_success: bool | None = None

    def to_json(self) -> dict[str, Any]:
        """The fields that are set. False and 0 can be: `success=False` asks for failures."""
        unset = Query()
        return {k: v for k, v in asdict(self).items() if v != "" and v is not getattr(unset, k)}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Query:
        known = {f for f in cls.__dataclass_fields__}
        bad = set(d) - known
        if bad:
            raise ValueError(f"unknown query fields {sorted(bad)}")
        q = cls(**{k: v for k, v in d.items() if v not in (None, "")})
        q.check()
        return q

    def check(self) -> None:
        if self.quality is not None and self.quality not in ("pass", "warn"):
            raise ValueError("quality must be 'pass' or 'warn'")
        if self.task is not None:
            try:
                re.compile(self.task)
            except re.error as e:
                raise ValueError(f"bad task pattern: {e}") from e
        for name in ("min_length", "max_length"):
            v = getattr(self, name)
            if v is not None:
                setattr(self, name, int(v))
        if self.min_score is not None:
            self.min_score = float(self.min_score)
        if self.annotations:
            for part in self.annotations.split("+"):
                p = part.strip()
                if p not in ("good", "bad", "not-bad", "unreviewed") and not p.startswith("tag:"):
                    raise ValueError(
                        f"unknown selection {p!r}: use good, bad, unreviewed, not-bad or tag:<name>"
                    )


@dataclass
class Hit:
    """One episode found by a search."""

    dataset: str  # location
    name: str
    pos: int
    index: int
    task: str | None
    length: int
    robot: str | None = None
    rating: str | None = None
    quality: str | None = None
    p_good: float | None = None
    caption: str | None = None
    score: float | None = None  # visual search: cosine of the best frame
    t: float | None = None  # visual search: time of the best frame
    camera: str | None = None
    probability: float | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class IndexResult:
    location: str
    status: str  # "indexed", "reindexed", "unchanged", "missing", "error"
    episodes: int = 0
    message: str = ""


@dataclass
class _Read:
    """Everything indexing needs from one dataset."""

    manifest: dict[str, Any]
    files: dict[str, Any] = field(default_factory=dict)  # parsed JSON sidecars
    embeddings: Any = None  # EmbeddingIndex or None


class Catalog:
    """A catalog file (SQLite). Safe to share between threads (one connection, a lock)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if self.path.parent and not self.path.parent.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.executescript(_SCHEMA)
        row = self.conn.execute("SELECT value FROM meta WHERE key='version'").fetchone()
        if row is None:
            self.conn.execute("INSERT INTO meta VALUES ('version', ?)", (str(CATALOG_VERSION),))
            self.conn.execute("INSERT INTO meta VALUES ('format', 'gsx-catalog')")
            self.conn.commit()
        elif int(row[0]) > CATALOG_VERSION:
            raise ValueError(f"{self.path}: catalog version {row[0]} is newer than this reader")
        self.conn.create_function("regexp", 2, _regexp, deterministic=True)
        self.lock = threading.RLock()
        self._vectors: dict[int, tuple[str | None, Any]] = {}  # dataset id -> (signature, rows)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Catalog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- reading datasets ------------------------------------------------------------------------

    @staticmethod
    def _store(location: str, storage_options: dict[str, Any] | None) -> Any:
        from gripstream.format.storage import open_store

        return open_store(location, storage_options=storage_options)

    @staticmethod
    def signature(location: str, storage_options: dict[str, Any] | None = None) -> str:
        """A hash of the sizes and change times (or ETags) of the manifest and sidecars."""
        parts: list[Any] = []
        if not is_remote(location):
            root = Path(location)
            if not (root / "manifest.json").exists():
                raise FileNotFoundError(f"{root}: no manifest.json")
            for name in SIDECARS:
                try:
                    st = (root / name).stat()
                    parts.append([name, st.st_size, st.st_mtime_ns])
                except OSError:
                    parts.append([name, None])
        else:
            fs, base = _fs(location, storage_options)
            for name in SIDECARS:
                try:
                    info = fs.info(f"{base}/{name}")
                except (FileNotFoundError, OSError):
                    parts.append([name, None])
                    continue
                keep = {
                    k: str(v)
                    for k, v in info.items()
                    if k in ("size", "ETag", "etag", "mtime", "LastModified", "md5_hash", "oid")
                }
                parts.append([name, keep])
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def _read(self, location: str, storage_options: dict[str, Any] | None) -> _Read:
        from gripstream.embed.store import EmbeddingIndex

        store = self._store(location, storage_options)
        manifest = json.loads(store.read_bytes("manifest.json"))
        if manifest.get("format") != "gsx":
            raise ValueError(f"{location}: not a gripstream dataset")
        out = _Read(manifest)
        for name in SIDECARS[1:]:
            if name.endswith(".npz") or not store.exists(name):
                continue
            try:
                data = json.loads(store.read_bytes(name))
            except ValueError:
                continue
            if isinstance(data, dict):
                out.files[name] = data
        if store.exists("embeddings.npz"):
            if not is_remote(location):
                out.embeddings = EmbeddingIndex.load(location)
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    Path(tmp, "embeddings.npz").write_bytes(store.read_bytes("embeddings.npz"))
                    out.embeddings = EmbeddingIndex.load(tmp)
        return out

    # -- indexing ------------------------------------------------------------------------------

    def add(
        self,
        location: str | Path,
        *,
        robot: str | None = None,
        storage_options: dict[str, Any] | None = None,
        force: bool = False,
    ) -> IndexResult:
        """Index one dataset, or re-index it if its files changed (or `force`)."""
        loc = normalize_location(location)
        with self.lock:
            row = self.conn.execute(
                "SELECT id, signature, robot, storage_options FROM datasets WHERE location=?",
                (loc,),
            ).fetchone()
            if row is not None:
                if robot is None:
                    robot = row["robot"]
                if storage_options is None and row["storage_options"]:
                    storage_options = json.loads(row["storage_options"])
            try:
                sig = self.signature(loc, storage_options)
            except FileNotFoundError as e:
                return IndexResult(loc, "missing", message=str(e))
            if row is not None and row["signature"] == sig and not force:
                n = self.conn.execute(
                    "SELECT COUNT(*) FROM episodes WHERE dataset_id=?", (row["id"],)
                ).fetchone()[0]
                return IndexResult(loc, "unchanged", int(n))
            read = self._read(loc, storage_options)
            ds_id = self._write(loc, read, robot, storage_options, sig, row)
            self.conn.commit()
            self._vectors.pop(ds_id, None)
            n = len(read.manifest.get("episodes") or [])
            return IndexResult(loc, "reindexed" if row is not None else "indexed", n)

    def update(self, force: bool = False) -> list[IndexResult]:
        """Re-index every catalogued dataset whose files changed since it was indexed."""
        with self.lock:
            locs = [r[0] for r in self.conn.execute("SELECT location FROM datasets ORDER BY id")]
        return [self.add(loc, force=force) for loc in locs]

    def remove(self, location: str | Path) -> bool:
        loc = normalize_location(location)
        with self.lock:
            cur = self.conn.execute("DELETE FROM datasets WHERE location=?", (loc,))
            self.conn.commit()
            return cur.rowcount > 0

    def _write(
        self,
        loc: str,
        read: _Read,
        robot: str | None,
        storage_options: dict[str, Any] | None,
        sig: str,
        row: Any,
    ) -> int:
        m = read.manifest
        f = read.files
        robot = robot or m.get("robot_type") or m.get("robot")
        emb = read.embeddings
        values = {
            "location": loc,
            "name": m.get("name"),
            "fingerprint": m.get("fingerprint"),
            "robot": robot,
            "source_format": m.get("source_format"),
            "num_episodes": int(m.get("num_episodes") or len(m.get("episodes") or [])),
            "num_frames": int(m.get("num_frames") or 0),
            "total_bytes": int(m.get("total_bytes") or 0),
            "streams": json.dumps(m.get("streams") or {}),
            "norm_stats": json.dumps(f.get("norm_stats.json") or {}),
            "lineage": json.dumps(m.get("lineage") or []),
            "tasks": json.dumps(m.get("tasks") or []),
            "has_quality": int("quality.json" in f),
            "has_scores": int("scores.json" in f),
            "has_labels": int("labels.json" in f),
            "has_duplicates": int("duplicates.json" in f),
            "has_annotations": int("annotations.json" in f),
            "embed_model": emb.model if emb is not None and emb.num_frames else None,
            "logit_scale": emb.logit_scale if emb is not None else None,
            "logit_bias": emb.logit_bias if emb is not None else None,
            "storage_options": json.dumps(storage_options) if storage_options else None,
            "signature": sig,
            "indexed_at": _now(),
        }
        cols = ", ".join(values)
        if row is None:
            qs = ", ".join("?" for _ in values)
            cur = self.conn.execute(
                f"INSERT INTO datasets ({cols}, index_count) VALUES ({qs}, 1)",
                list(values.values()),
            )
            ds_id = int(cur.lastrowid or 0)
        else:
            ds_id = int(row["id"])
            sets = ", ".join(f"{k}=?" for k in values)
            self.conn.execute(
                f"UPDATE datasets SET {sets}, index_count=index_count+1 WHERE id=?",
                [*values.values(), ds_id],
            )
            for table in ("episodes", "cameras", "frames", "eval_runs", "eval_episodes"):
                self.conn.execute(f"DELETE FROM {table} WHERE dataset_id=?", (ds_id,))
        for name, s in (m.get("streams") or {}).items():
            if s.get("kind") in ("camera", "depth"):
                shape = list(s.get("shape") or [0, 0])
                self.conn.execute(
                    "INSERT INTO cameras VALUES (?, ?, ?, ?, ?, ?)",
                    (ds_id, name, s["kind"], shape[0], shape[1], s.get("rate_hz")),
                )
        self.conn.executemany(
            "INSERT INTO episodes VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            list(_episode_rows(ds_id, read)),
        )
        self._write_evals(ds_id, f.get("evals.json") or {})
        if emb is not None and emb.num_frames:
            vecs = np.asarray(emb.vectors, dtype=np.float16)
            self.conn.executemany(
                "INSERT INTO frames VALUES (?, ?, ?, ?, ?)",
                (
                    (
                        ds_id,
                        int(emb.episode[i]),
                        emb.cameras[int(emb.camera[i])],
                        float(emb.t[i]),
                        vecs[i].tobytes(),
                    )
                    for i in range(emb.num_frames)
                ),
            )
        return ds_id

    def _write_evals(self, ds_id: int, data: dict[str, Any]) -> None:
        from gripstream.evals.sidecar import EpisodeResult, EvalRun, summarize

        if data.get("format") != "gsx-evals":
            return
        results = {
            int(p): EpisodeResult.from_json(e)
            for p, e in (data.get("episodes") or {}).items()
            if str(p).isdigit() and isinstance(e, dict)
        }
        for rid, raw in (data.get("runs") or {}).items():
            if not isinstance(raw, dict):
                continue
            run = EvalRun.from_json(str(rid), raw)
            s = summarize(r for r in results.values() if r.run == run.id)
            ci = s.get("ci95") or [None, None]
            self.conn.execute(
                "INSERT INTO eval_runs VALUES "
                "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ds_id,
                    run.id,
                    run.name,
                    run.checkpoint_sha,
                    run.checkpoint.get("path"),
                    run.train_fingerprint,
                    run.train_dataset.get("name"),
                    (run.preprocessor or {}).get("sha256"),
                    run.env.get("id"),
                    run.policy,
                    s["episodes"],
                    s["judged"],
                    s["successes"],
                    s["success_rate"],
                    ci[0],
                    ci[1],
                    json.dumps(s["metrics"]),
                    json.dumps(run.settings),
                    run.created,
                ),
            )
        self.conn.executemany(
            "INSERT INTO eval_episodes VALUES (?, ?, ?, ?, ?)",
            [
                (ds_id, p, r.run, None if r.success is None else int(r.success), r.seed)
                for p, r in results.items()
            ],
        )

    # -- reading the catalog ---------------------------------------------------------------------

    def eval_runs(self) -> list[dict[str, Any]]:
        """Every evaluation run in the catalog, best success rate first.

        `train_dataset` is the catalogued dataset whose fingerprint equals the run's training
        fingerprint (None when the training data is not catalogued), so a rollout traces back
        to the exact samples its checkpoint was trained on.
        """
        with self.lock:
            rows = self.conn.execute(
                "SELECT r.*, d.location, d.name AS dataset_name FROM eval_runs r "
                "JOIN datasets d ON d.id = r.dataset_id"
            ).fetchall()
            fps: dict[str, list[dict[str, Any]]] = {}
            for r in self.conn.execute(
                "SELECT location, name, fingerprint FROM datasets WHERE fingerprint IS NOT NULL"
            ):
                fps.setdefault(r["fingerprint"], []).append(
                    {"location": r["location"], "name": r["name"]}
                )
        out = []
        for r in rows:
            d = dict(r)
            d.pop("dataset_id", None)
            d["metrics"] = json.loads(d["metrics"] or "{}")
            d["settings"] = json.loads(d["settings"] or "{}")
            lo, hi = d.pop("ci_lo"), d.pop("ci_hi")
            d["ci95"] = [lo, hi] if lo is not None else None
            d["dataset"] = d.pop("location")
            matches = fps.get(d["train_fingerprint"] or "") or []
            d["train_dataset"] = matches[0] if matches else None
            out.append(d)
        out.sort(key=lambda d: (d["success_rate"] is None, -(d["success_rate"] or 0.0), d["run"]))
        return out

    def datasets(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute("SELECT * FROM datasets ORDER BY id").fetchall()
            cams = self.conn.execute("SELECT * FROM cameras").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k in ("streams", "norm_stats", "lineage", "tasks"):
                d[k] = json.loads(d[k] or "null")
            d.pop("storage_options", None)
            d["cameras"] = [
                {k: c[k] for k in ("name", "kind", "height", "width", "rate_hz")}
                for c in cams
                if c["dataset_id"] == r["id"]
            ]
            out.append(d)
        return out

    def summary(self) -> dict[str, Any]:
        with self.lock:
            n_ds, n_ep, n_fr = self.conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(num_episodes), 0), COALESCE(SUM(num_frames), 0) "
                "FROM datasets"
            ).fetchone()
            robots = [
                r[0]
                for r in self.conn.execute(
                    "SELECT DISTINCT robot FROM datasets WHERE robot IS NOT NULL ORDER BY robot"
                )
            ]
            cams = [r[0] for r in self.conn.execute("SELECT DISTINCT name FROM cameras ORDER BY 1")]
            fmts = [
                r[0]
                for r in self.conn.execute(
                    "SELECT DISTINCT source_format FROM datasets WHERE source_format IS NOT NULL"
                )
            ]
            tasks = self.conn.execute(
                "SELECT task, COUNT(*) FROM episodes WHERE task IS NOT NULL GROUP BY task "
                "ORDER BY COUNT(*) DESC LIMIT 200"
            ).fetchall()
            models = [
                r[0]
                for r in self.conn.execute(
                    "SELECT DISTINCT embed_model FROM datasets WHERE embed_model IS NOT NULL"
                )
            ]
        return {
            "path": str(self.path),
            "datasets": int(n_ds),
            "episodes": int(n_ep),
            "frames": int(n_fr),
            "robots": robots,
            "cameras": cams,
            "source_formats": sorted(fmts),
            "tasks": [{"task": t, "episodes": int(n)} for t, n in tasks],
            "embedding_models": models,
        }

    def _where(self, q: Query) -> tuple[str, list[Any]]:
        q.check()
        sql = ["1=1"]
        args: list[Any] = []
        if q.task is not None:
            sql.append("regexp(?, COALESCE(e.task, ''))")
            args.append(q.task)
        if q.robot:
            sql.append("d.robot = ?")
            args.append(q.robot)
        if q.source_format:
            sql.append("d.source_format = ?")
            args.append(q.source_format)
        if q.dataset:
            sql.append("(d.name = ? OR instr(d.location, ?) > 0)")
            args += [q.dataset, q.dataset]
        if q.camera:
            sql.append(
                "EXISTS (SELECT 1 FROM cameras c WHERE c.dataset_id = d.id AND "
                "(c.name = ? OR instr(c.name, ?) > 0))"
            )
            args += [q.camera, q.camera]
        if q.min_length is not None:
            sql.append("e.length >= ?")
            args.append(q.min_length)
        if q.max_length is not None:
            sql.append("e.length <= ?")
            args.append(q.max_length)
        if q.annotations:
            for part in q.annotations.split("+"):
                p = part.strip()
                if p in ("good", "bad"):
                    sql.append("e.rating = ?")
                    args.append(p)
                elif p == "not-bad":
                    sql.append("(e.rating IS NULL OR e.rating != 'bad')")
                elif p == "unreviewed":
                    sql.append("e.rating IS NULL")
                else:
                    sql.append("instr(e.tags, ?) > 0")
                    args.append(f"\u0001{p[4:]}\u0001")
        if q.quality is not None:
            sql.append("d.has_quality = 1 AND COALESCE(e.quality_status, 'fail') IN (%s)")
            keep = [s for s, r in _STATUS_RANK.items() if r <= _STATUS_RANK[q.quality]]
            sql[-1] = sql[-1] % ", ".join("?" for _ in keep)
            args += keep
        if q.drop_duplicates:
            sql.append("COALESCE(e.redundant, 0) = 0")
        if q.min_score is not None:
            sql.append("d.has_scores = 1 AND COALESCE(e.p_good, 0.0) >= ?")
            args.append(q.min_score)
        if q.success is not None:
            sql.append("e.success = ?")
            args.append(int(bool(q.success)))
        if q.edited is not None:
            sql.append("e.edited = ?")
            args.append(int(bool(q.edited)))
        if q.eval_run or q.checkpoint or q.eval_success is not None:
            sub = [
                "SELECT 1 FROM eval_episodes ee JOIN eval_runs er ON er.dataset_id = ee.dataset_id "
                "AND er.run = ee.run WHERE ee.dataset_id = e.dataset_id AND ee.pos = e.pos"
            ]
            if q.eval_run:
                sub.append("substr(ee.run, 1, ?) = ?")
                args += [len(q.eval_run), q.eval_run]
            if q.checkpoint:
                sub.append("substr(COALESCE(er.checkpoint, ''), 1, ?) = ?")
                args += [len(q.checkpoint), q.checkpoint]
            if q.eval_success is not None:
                sub.append("ee.success = ?")
                args.append(int(bool(q.eval_success)))
            sql.append(f"EXISTS ({' AND '.join(sub)})")
        if q.text:
            for w in q.text.strip().lower().split():
                sql.append("instr(e.text, ?) > 0")
                args.append(w)
        return " AND ".join(sql), args

    def search(self, query: Query | None = None, limit: int | None = None) -> list[Hit]:
        """Episodes matching every set field of `query`, by dataset then position."""
        q = query or Query()
        where, args = self._where(q)
        sql = (
            "SELECT d.location, d.name, d.robot, e.* FROM episodes e "
            f"JOIN datasets d ON d.id = e.dataset_id WHERE {where} ORDER BY d.id, e.pos"
        )
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        with self.lock:
            rows = self.conn.execute(sql, args).fetchall()
        return [_hit(r) for r in rows]

    def count(self, query: Query | None = None) -> dict[str, int]:
        where, args = self._where(query or Query())
        with self.lock:
            rows = self.conn.execute(
                "SELECT d.location, COUNT(*), SUM(e.length) FROM episodes e JOIN datasets d "
                f"ON d.id = e.dataset_id WHERE {where} GROUP BY d.id",
                args,
            ).fetchall()
        return {r[0]: int(r[1]) for r in rows}

    def visual_search(
        self,
        text: str | None,
        embedder: Any = None,
        *,
        top_k: int = 50,
        camera: str | None = None,
        query: Query | None = None,
        vector: Any = None,
        model: str | None = None,
    ) -> list[Hit]:
        """Episodes whose frames best match a text (or a unit `vector` from `model`), over
        every dataset embedded with the embedder's model; the best frame per episode.

        `embedder` may be one object with `name` and `embed_texts`, or a function from a
        model name to one. Filters in `query` narrow the episodes first. Scores are cosine
        similarities, comparable within one model; with several models the probability (when
        the model gives one) decides the order, else the score.
        """
        from gripstream.embed.backends import match_probability

        allowed: dict[int, set[int]] | None = None
        q = query or Query()
        if q.to_json():
            allowed = {}
            where, args = self._where(q)
            with self.lock:
                for ds_id, pos in self.conn.execute(
                    f"SELECT e.dataset_id, e.pos FROM episodes e JOIN datasets d ON "
                    f"d.id = e.dataset_id WHERE {where}",
                    args,
                ):
                    allowed.setdefault(int(ds_id), set()).add(int(pos))
        with self.lock:
            dsets = self.conn.execute(
                "SELECT id, location, name, robot, embed_model, logit_scale, logit_bias, "
                "signature FROM datasets WHERE embed_model IS NOT NULL ORDER BY id"
            ).fetchall()
        hits: list[Hit] = []
        qvecs: dict[str, Any] = {}
        for d in dsets:
            mdl = d["embed_model"]
            if model is not None and mdl != model:
                continue
            if allowed is not None and int(d["id"]) not in allowed:
                continue
            if vector is not None:
                if mdl not in qvecs:
                    qvecs[mdl] = np.asarray(vector, dtype=np.float32).reshape(-1)
            elif mdl not in qvecs:
                emb = (
                    embedder(mdl)
                    if callable(embedder) and not hasattr(embedder, "name")
                    else embedder
                )
                if emb is None or getattr(emb, "name", None) != mdl:
                    continue
                qvecs[mdl] = np.asarray(emb.embed_texts([text or ""])[0], dtype=np.float32)
            pos, cams, ts, mat = self._frame_matrix(int(d["id"]), d["signature"])
            if not len(pos):
                continue
            mask = np.ones(len(pos), dtype=bool)
            if camera is not None:
                mask &= cams == camera
            if allowed is not None:
                mask &= np.isin(pos, np.fromiter(allowed[int(d["id"])], dtype=np.int64))
            rows = np.flatnonzero(mask)
            if not len(rows):
                continue
            sims = mat[rows] @ qvecs[mdl]
            seen: set[int] = set()
            found: list[tuple[int, int, float]] = []
            for j in np.argsort(-sims, kind="stable"):
                r = int(rows[j])
                p = int(pos[r])
                if p in seen:
                    continue
                seen.add(p)
                found.append((p, r, round(float(sims[j]), 5)))
                if len(found) >= top_k:
                    break
            probs = match_probability(
                np.array([s for _, _, s in found]), d["logit_scale"], d["logit_bias"]
            )
            with self.lock:
                info = {
                    int(r["pos"]): r
                    for r in self.conn.execute(
                        "SELECT * FROM episodes WHERE dataset_id=?", (d["id"],)
                    )
                }
            for k, (p, r, s) in enumerate(found):
                e = info.get(p)
                if e is None:
                    continue
                h = _hit(
                    {**dict(e), "location": d["location"], "name": d["name"], "robot": d["robot"]}
                )
                h.score, h.t, h.camera = s, float(ts[r]), str(cams[r])
                h.probability = None if probs is None else round(float(probs[k]), 5)
                hits.append(h)
        hits.sort(key=lambda h: -(h.probability if h.probability is not None else h.score or 0))
        return hits[:top_k]

    def _frame_matrix(self, ds_id: int, sig: str) -> tuple[Any, Any, Any, Any]:
        cached = self._vectors.get(ds_id)
        if cached is not None and cached[0] == sig:
            return cached[1]  # type: ignore[no-any-return]
        with self.lock:
            rows = self.conn.execute(
                "SELECT pos, camera, t, vec FROM frames WHERE dataset_id=? ORDER BY rowid",
                (ds_id,),
            ).fetchall()
        pos = np.array([r[0] for r in rows], dtype=np.int64)
        cams = np.array([r[1] for r in rows], dtype=object)
        ts = np.array([r[2] for r in rows], dtype=np.float64)
        mat = (
            np.stack([np.frombuffer(r[3], dtype=np.float16) for r in rows]).astype(np.float32)
            if rows
            else np.zeros((0, 0), dtype=np.float32)
        )
        out = (pos, cams, ts, mat)
        self._vectors[ds_id] = (sig, out)
        return out

    def models(self) -> list[str]:
        with self.lock:
            return [
                r[0]
                for r in self.conn.execute(
                    "SELECT DISTINCT embed_model FROM datasets WHERE embed_model IS NOT NULL"
                )
            ]

    # -- lineage ---------------------------------------------------------------------------------

    def lineage(self, locations: Container[str] | None = None) -> dict[str, Any]:
        """The lineage graph: catalogued datasets and the datasets they were made from.

        Nodes are keyed by fingerprint (or a source path or name when there is none); an edge
        goes from each parent to the dataset an operation made from it. `locations` draws only
        the datasets there, with what their own manifests say of where they came from.
        """
        nodes: dict[str, dict[str, Any]] = {}
        edges: list[dict[str, Any]] = []
        ds = [d for d in self.datasets() if locations is None or d["location"] in locations]
        for d in ds:
            key = d["fingerprint"] or d["location"]
            nodes[key] = {
                "id": key,
                "name": d["name"],
                "location": d["location"],
                "catalogued": True,
                "episodes": d["num_episodes"],
            }
        catalogued = set(nodes)

        def add_edge(key: str, label: str, child: str, step: dict[str, Any]) -> None:
            if key not in nodes:
                nodes[key] = {
                    "id": key,
                    "name": Path(label).name or label or key[:12],
                    "location": label,
                    "catalogued": False,
                    "source": key.startswith("source:"),
                }
            edge = {"from": key, "to": child, "op": step.get("op"), "time": step.get("time")}
            if edge not in edges and key != child:
                edges.append(edge)

        def walk(steps: list[dict[str, Any]], child: str) -> None:
            """Newest step first: the step that made `child` names its parents; with one
            parent, the steps before it are that parent's history."""
            for k in range(len(steps) - 1, -1, -1):
                step = steps[k]
                op = step.get("op")
                if step.get("source_fingerprint"):
                    parent = str(step["source_fingerprint"])
                    add_edge(parent, str(step.get("source") or ""), child, step)
                    if parent not in catalogued:
                        walk(steps[:k], parent)
                    return
                if step.get("inputs"):
                    for inp in step["inputs"]:
                        key = inp.get("fingerprint") or inp.get("path")
                        if not key:
                            continue
                        add_edge(str(key), str(inp.get("name") or ""), child, step)
                        if key not in catalogued:
                            walk(list(inp.get("lineage") or []), str(key))
                    return
                if op in ("pack", "append") and step.get("source"):
                    add_edge(f"source:{step['source']}", str(step["source"]), child, step)
                # in-place steps (hash, rendition, append) keep the same dataset: go on

        for d in ds:
            walk(list(d["lineage"] or []), d["fingerprint"] or d["location"])
        return {"nodes": list(nodes.values()), "edges": edges}


def _regexp(pattern: str, value: str) -> bool:
    return re.search(pattern, value or "") is not None


def _fs(location: str, storage_options: dict[str, Any] | None) -> tuple[Any, str]:
    protocol = location.split("://", 1)[0]
    if protocol == "hf":
        from gripstream.hub import HubFileSystem, pin_url

        opts = dict(storage_options or {})
        return HubFileSystem(**opts), pin_url(location, opts)
    import fsspec

    return fsspec.filesystem(protocol, **(storage_options or {})), location


def _episode_rows(ds_id: int, read: _Read) -> Iterable[tuple[Any, ...]]:
    m, f = read.manifest, read.files
    ann = (f.get("annotations.json") or {}).get("episodes") or {}
    qual = (f.get("quality.json") or {}).get("episodes") or {}
    labs = (f.get("labels.json") or {}).get("episodes") or {}
    scores = (f.get("scores.json") or {}).get("episodes") or {}
    edits = (f.get("edits.json") or {}).get("episodes") or {}
    dup_of: dict[int, int] = {}
    for g in (f.get("duplicates.json") or {}).get("groups") or []:
        for p in g:
            dup_of[int(p)] = int(g[0])
    for pos, e in enumerate(m.get("episodes") or []):
        a = ann.get(str(pos)) if isinstance(ann.get(str(pos)), dict) else None
        q = qual.get(str(pos)) if isinstance(qual.get(str(pos)), dict) else None
        lab = labs.get(str(pos)) if isinstance(labs.get(str(pos)), dict) else None
        sc = scores.get(str(pos)) if isinstance(scores.get(str(pos)), dict) else None
        tags = [str(t) for t in (a or {}).get("tags") or []]
        succ = (lab or {}).get("success")
        yield (
            ds_id,
            pos,
            e.get("index"),
            e.get("task"),
            int(e.get("length") or 0),
            e.get("duration_s"),
            e.get("hash"),
            (a or {}).get("rating"),
            "\u0001" + "\u0001".join(tags) + "\u0001" if tags else "",
            (a or {}).get("notes") or "",
            (q or {}).get("status"),
            (q or {}).get("score"),
            json.dumps(sorted({str(fl.get("check")) for fl in (q or {}).get("flags") or []})),
            float(sc.get("p_good", 0.0)) if sc is not None else None,
            (lab or {}).get("caption"),
            json.dumps(
                [
                    str(s.get("label"))
                    for s in (lab or {}).get("segments") or []
                    if isinstance(s, dict)
                ]
            ),
            None if not isinstance(succ, bool) else int(succ),
            dup_of.get(pos) if dup_of.get(pos, pos) != pos else None,
            int(pos in dup_of and dup_of[pos] != pos),
            int(str(pos) in edits),
            episode_text(e, pos, a, q, lab),
        )


def _hit(r: Any) -> Hit:
    d = dict(r)
    return Hit(
        dataset=d["location"],
        name=d["name"],
        pos=int(d["pos"]),
        index=int(d["idx"]) if d.get("idx") is not None else int(d["pos"]),
        task=d.get("task"),
        length=int(d.get("length") or 0),
        robot=d.get("robot"),
        rating=d.get("rating"),
        quality=d.get("quality_status"),
        p_good=d.get("p_good"),
        caption=d.get("caption"),
    )


# -- building from search results ---------------------------------------------------------------


def group_hits(hits: Sequence[Hit]) -> dict[str, list[int]]:
    """{dataset location: sorted positions} of a search result."""
    out: dict[str, set[int]] = {}
    for h in hits:
        out.setdefault(h.dataset, set()).add(h.pos)
    return {k: sorted(v) for k, v in out.items()}


def mixture_spec(
    catalog: Catalog,
    hits: Sequence[Hit],
    *,
    weighting: str = "frames",
    query: Query | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A mixture file for a search result: one source per dataset with its positions.

    weighting: "frames" (each source in proportion to its selected frames, like
    concatenating them), "episodes" or "equal".
    """
    if weighting not in ("frames", "episodes", "equal"):
        raise ValueError("weighting must be frames, episodes or equal")
    info = {d["location"]: d for d in catalog.datasets()}
    lengths: dict[str, int] = {}
    for h in hits:
        lengths[h.dataset] = lengths.get(h.dataset, 0) + h.length
    sources: list[dict[str, Any]] = []
    for loc, positions in group_hits(hits).items():
        d = info.get(loc, {})
        w = {"frames": lengths[loc], "episodes": len(positions), "equal": 1}[weighting]
        sources.append(
            {
                "root": loc,
                "name": d.get("name"),
                "fingerprint": d.get("fingerprint"),
                "episodes": positions,
                "frames": lengths[loc],
                "weight": float(w),
            }
        )
    total = sum(float(s["weight"]) for s in sources) or 1.0
    for s in sources:
        s["weight"] = round(float(s["weight"]) / total, 6)
    q = query.to_json() if isinstance(query, Query) else (query or {})
    return {
        "format": "gsx-mixture",
        "version": 1,
        "created": _now(),
        "catalog": str(catalog.path),
        "query": q,
        "weighting": weighting,
        "sources": sources,
    }


def load_mixture(
    spec: str | Path | dict[str, Any],
    *,
    torch: bool = False,
    key_maps: Sequence[Any] | None = None,
    image_size: tuple[int, int] | None = None,
    pad: bool = True,
    check_fingerprint: bool = True,
    **dataset_kwargs: Any,
) -> Any:
    """A `MixtureDataset` (or `TorchMixtureDataset` with `torch=True`) from a mixture file
    or dict: each source is a `GsxFrameDataset` over its listed episodes, with
    `dataset_kwargs` (chunk_len, delta_timestamps, normalize, ...)."""
    from gripstream.format.reader import GsxDataset
    from gripstream.loader import GsxFrameDataset, MixtureDataset

    data: dict[str, Any] = spec if isinstance(spec, dict) else json.loads(Path(spec).read_text())
    if data.get("format") != "gsx-mixture":
        raise ValueError("not a gripstream mixture file")
    sources = []
    for s in data["sources"]:
        if check_fingerprint and s.get("fingerprint"):
            fp = GsxDataset(s["root"], cache_bytes=0).manifest.get("fingerprint")
            if fp != s["fingerprint"]:
                raise ValueError(
                    f"{s['root']} changed since the mixture was built (fingerprint {str(fp)[:12]}"
                    f" is not {s['fingerprint'][:12]}); search again or pass "
                    "check_fingerprint=False"
                )
        sources.append(GsxFrameDataset(s["root"], episodes=s["episodes"], **dataset_kwargs))
    weights = [float(s.get("weight", 1.0)) for s in data["sources"]]
    cls: Any = MixtureDataset
    if torch:
        from gripstream.loader.torch import TorchMixtureDataset

        cls = TorchMixtureDataset
    return cls(sources, weights=weights, key_maps=key_maps, image_size=image_size, pad=pad)


def build_subset(
    catalog: Catalog,
    hits: Sequence[Hit],
    out: str | Path,
    *,
    name: str | None = None,
    overwrite: bool = False,
    common_streams: bool = False,
) -> dict[str, Any]:
    """Copy the episodes of a search result into one new dataset (no re-encode): a `subset`
    of one dataset, or a `merge` of per-dataset subsets when the result spans several."""
    from gripstream.format.reader import GsxDataset
    from gripstream.tools import Source, write_episodes

    groups = group_hits(hits)
    if not groups:
        raise ValueError("the search found no episodes")
    sources = [
        Source(GsxDataset(loc, cache_bytes=0), positions) for loc, positions in groups.items()
    ]
    op: dict[str, Any] = {"op": "subset" if len(sources) == 1 else "merge"}
    op["catalog"] = str(catalog.path)
    op["positions"] = {loc: p for loc, p in groups.items()}
    if len(sources) == 1:
        op["source"] = next(iter(groups))
    return write_episodes(
        sources,
        out,
        name=name,
        common_streams=common_streams,
        renumber=None if len(sources) > 1 else False,
        overwrite=overwrite,
        operation=op,
    )


def default_catalog_path() -> Path:
    return Path(os.environ.get("GRIPSTREAM_CATALOG") or "catalog.sqlite")

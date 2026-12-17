"""Policy evaluation results stored next to the shards in `evals.json`.

A rollout dataset is an ordinary packed dataset whose episodes are policy rollouts. Each
rollout's manifest entry carries a small `"eval"` link (run id, checkpoint hash, training
dataset fingerprint, preprocessor hash, seed), and `evals.json` holds the runs (what was
evaluated, where and how) and every rollout's outcome and metrics. Like the other sidecars it
keys episodes by their position in `manifest.json` (as a string). Layout: docs/FORMAT.md.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import tempfile
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EVALS_FILE = "evals.json"
EVALS_VERSION = 1


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def file_sha256(path: str | Path) -> str:
    """sha256 of a file's bytes (checkpoints can be large: read in 1 MiB blocks)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of a success rate (stays inside [0, 1] for small n)."""
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def _str_or_none(v: Any) -> str | None:
    return str(v) if isinstance(v, (str, int, float)) and not isinstance(v, bool) else None


@dataclass
class EvalRun:
    """One evaluation run: a checkpoint, the data it was trained on, and how it was run.

    checkpoint: {"path", "sha256", "bytes"} of the policy file.
    train_dataset: {"fingerprint", "name", "path"} of the training dataset; the fingerprint
        is the manifest fingerprint (`gripstream hash`), so it names the exact samples.
    preprocessor: {"path", "sha256", "dataset_fingerprint"} of the `gripstream.deploy`
        preprocessor file the policy's inputs went through, if any.
    env: {"kind": "sim" | "real", "id": str, "kwargs": {...}}.
    settings: eval settings (episodes, seed, max_steps, device, ...).
    env_reported: what the environment itself reported (e.g. {"successes", "episodes"}),
        kept apart from the per-episode outcomes so the two can be checked against each other.
    """

    id: str
    name: str = ""
    created: str = ""
    checkpoint: dict[str, Any] = field(default_factory=dict)
    train_dataset: dict[str, Any] = field(default_factory=dict)
    preprocessor: dict[str, Any] | None = None
    policy: str | None = None
    env: dict[str, Any] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)
    env_reported: dict[str, Any] | None = None
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def checkpoint_sha(self) -> str | None:
        return _str_or_none(self.checkpoint.get("sha256"))

    @property
    def train_fingerprint(self) -> str | None:
        return _str_or_none(self.train_dataset.get("fingerprint"))

    def link(self) -> dict[str, Any]:
        """The `"eval"` entry stored on each rollout's manifest episode."""
        pre = self.preprocessor or {}
        return {
            "run": self.id,
            "checkpoint": self.checkpoint_sha,
            "train_fingerprint": self.train_fingerprint,
            "preprocessor": _str_or_none(pre.get("sha256")),
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "created": self.created,
            "checkpoint": self.checkpoint,
            "train_dataset": self.train_dataset,
            "preprocessor": self.preprocessor,
            "policy": self.policy,
            "env": self.env,
            "settings": self.settings,
            "env_reported": self.env_reported,
            "summary": self.summary,
        }

    @classmethod
    def from_json(cls, run_id: str, d: Mapping[str, Any]) -> EvalRun:
        def obj(k: str) -> dict[str, Any]:
            v = d.get(k)
            return dict(v) if isinstance(v, Mapping) else {}

        pre = d.get("preprocessor")
        rep = d.get("env_reported")
        return cls(
            id=run_id,
            name=str(d.get("name") or ""),
            created=str(d.get("created") or ""),
            checkpoint=obj("checkpoint"),
            train_dataset=obj("train_dataset"),
            preprocessor=dict(pre) if isinstance(pre, Mapping) else None,
            policy=_str_or_none(d.get("policy")),
            env=obj("env"),
            settings=obj("settings"),
            env_reported=dict(rep) if isinstance(rep, Mapping) else None,
            summary=obj("summary"),
        )


@dataclass
class EpisodeResult:
    """One rollout's outcome. `success` is None when it is not known (yet)."""

    run: str
    index: int | None = None  # source episode index, kept so the file reads on its own
    seed: int | None = None
    success: bool | None = None
    metrics: dict[str, float] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "run": self.run,
            "seed": self.seed,
            "success": self.success,
            "metrics": self.metrics,
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> EpisodeResult:
        succ = d.get("success")
        idx, seed = d.get("index"), d.get("seed")
        metrics = d.get("metrics") if isinstance(d.get("metrics"), Mapping) else {}
        return cls(
            run=str(d.get("run") or ""),
            index=idx if isinstance(idx, int) and not isinstance(idx, bool) else None,
            seed=seed if isinstance(seed, int) and not isinstance(seed, bool) else None,
            success=succ if isinstance(succ, bool) else None,
            metrics={
                str(k): float(v)
                for k, v in (metrics or {}).items()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            },
        )


def summarize(results: Iterable[EpisodeResult]) -> dict[str, Any]:
    """Success rate (with a 95% Wilson interval) and the mean of every metric."""
    rs = list(results)
    known = [r.success for r in rs if r.success is not None]
    k = sum(1 for s in known if s)
    out: dict[str, Any] = {
        "episodes": len(rs),
        "judged": len(known),
        "successes": k,
        "success_rate": k / len(known) if known else None,
        "ci95": list(wilson_interval(k, len(known))) if known else None,
    }
    sums: dict[str, list[float]] = {}
    for r in rs:
        for name, v in r.metrics.items():
            sums.setdefault(name, []).append(v)
    out["metrics"] = {n: sum(v) / len(v) for n, v in sorted(sums.items())}
    return out


class Evals:
    """`evals.json` of one dataset: runs and per-rollout results."""

    def __init__(self, root: str | Path, name: str | None = None) -> None:
        self.root = Path(root)
        self.name = name
        self.runs: dict[str, EvalRun] = {}
        self.episodes: dict[int, EpisodeResult] = {}
        self.updated: str | None = None

    @property
    def path(self) -> Path:
        return self.root / EVALS_FILE

    @classmethod
    def load(cls, root: str | Path) -> Evals:
        ev = cls(root)
        if not ev.path.exists():
            return ev
        data = json.loads(ev.path.read_text())
        if not isinstance(data, dict) or data.get("format") != "gsx-evals":
            raise ValueError(f"{ev.path}: not a gripstream evals file")
        if int(data.get("version") or 0) > EVALS_VERSION:
            raise ValueError(
                f"{ev.path}: evals version {data['version']} is newer than this reader"
            )
        ev.name = data.get("dataset")
        ev.updated = data.get("updated")
        for rid, r in (data.get("runs") or {}).items():
            if isinstance(r, Mapping):
                ev.runs[str(rid)] = EvalRun.from_json(str(rid), r)
        for pos, e in (data.get("episodes") or {}).items():
            if isinstance(e, Mapping) and str(pos).isdigit():
                ev.episodes[int(pos)] = EpisodeResult.from_json(e)
        return ev

    def new_run(self, **fields: Any) -> EvalRun:
        """Add a run with a fresh id (checkpoint hash prefix plus a random suffix)."""
        sha = str((fields.get("checkpoint") or {}).get("sha256") or "")[:10] or "run"
        rid = f"{sha}-{uuid.uuid4().hex[:6]}"
        run = EvalRun(id=rid, created=fields.pop("created", None) or _now(), **fields)
        self.runs[rid] = run
        return run

    def results(self, run_id: str) -> dict[int, EpisodeResult]:
        return {p: r for p, r in sorted(self.episodes.items()) if r.run == run_id}

    def refresh_summaries(self) -> None:
        for rid, run in self.runs.items():
            run.summary = summarize(self.results(rid).values())

    def to_json(self) -> dict[str, Any]:
        self.refresh_summaries()
        return {
            "format": "gsx-evals",
            "version": EVALS_VERSION,
            "updated": self.updated,
            "dataset": self.name,
            "runs": {rid: r.to_json() for rid, r in self.runs.items()},
            "episodes": {str(p): r.to_json() for p, r in sorted(self.episodes.items())},
        }

    def save(self) -> Path:
        """Write atomically (temp file and rename); removes the file when it holds nothing."""
        if not self.runs and not self.episodes:
            self.path.unlink(missing_ok=True)
            return self.path
        self.updated = _now()
        fd, tmp = tempfile.mkstemp(prefix=".evals-", suffix=".json", dir=self.root)
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(self.to_json(), f, indent=1)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return self.path


def remap_evals(refs: Iterable[tuple[Path, int, int]], out: Path, name: str) -> None:
    """Carry evaluation results to a copied dataset (`subset`, `split`, `merge`).

    `refs` holds (source root, source position, new index) in output order. Runs come along
    when at least one of their rollouts does; run ids stay unique across merged inputs.
    """
    loaded: dict[Path, Evals] = {}
    dst = Evals(out, name)
    rename: dict[tuple[Path, str], str] = {}
    for new_pos, (src_root, pos, index) in enumerate(refs):
        if src_root not in loaded:
            try:
                loaded[src_root] = Evals.load(src_root)
            except (OSError, ValueError):
                loaded[src_root] = Evals(src_root)
        src = loaded[src_root]
        r = src.episodes.get(pos)
        if r is None:
            continue
        key = (src_root, r.run)
        if key not in rename:
            rid = r.run
            if rid in dst.runs:  # same id from another input
                rid = f"{rid}-{len(dst.runs)}"
            rename[key] = rid
            run = src.runs.get(r.run) or EvalRun(id=r.run)
            dst.runs[rid] = EvalRun.from_json(rid, run.to_json())
        dst.episodes[new_pos] = EpisodeResult(
            rename[key], index, r.seed, r.success, dict(r.metrics)
        )
    if dst.runs:
        dst.save()


def compare(runs: Iterable[tuple[str, EvalRun]]) -> list[dict[str, Any]]:
    """Rows for a side-by-side table: one per run, best success rate first."""
    rows = []
    for location, run in runs:
        s = run.summary or {}
        rows.append(
            {
                "dataset": location,
                "run": run.id,
                "name": run.name,
                "checkpoint": run.checkpoint_sha,
                "checkpoint_path": run.checkpoint.get("path"),
                "train_fingerprint": run.train_fingerprint,
                "train_name": run.train_dataset.get("name"),
                "preprocessor": (run.preprocessor or {}).get("sha256"),
                "env": run.env.get("id"),
                "policy": run.policy,
                "episodes": s.get("episodes", 0),
                "successes": s.get("successes", 0),
                "success_rate": s.get("success_rate"),
                "ci95": s.get("ci95"),
                "metrics": s.get("metrics") or {},
                "created": run.created,
            }
        )
    rows.sort(key=lambda r: -1.0 if r["success_rate"] is None else -float(r["success_rate"]))
    return rows

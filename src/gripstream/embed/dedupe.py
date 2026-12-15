"""Find exact and near-duplicate episodes (`gripstream dedupe`) and the `duplicates.json` sidecar.

Three signals, cheapest first:

- **Exact**: equal episode content hashes in the manifest (same stored bytes). No model.
- **Visual**: time-aligned frame embeddings from `embeddings.npz`. Each camera is sampled at a
  few evenly spaced points of the episode and two episodes score the mean cosine of matching
  frames, so a re-encoded, trimmed or re-ingested copy of a demonstration scores near 1 while
  another demonstration of the same task in the same scene drifts lower as soon as its timing
  differs.
- **Trajectory**: the robot state (or action) scaled by the dataset's standard deviation. Two
  episodes score the root mean square difference in standard deviations at the best time
  shift of up to `max_shift_s`, so a copy with a few frames trimmed off the start still
  lines up with its original. A fixed-grid signature finds the candidate pairs quickly.

With a trajectory, a pair is a near-duplicate when the shifted trajectory distance is at or
below `trajectory_threshold`, the durations are within `max_duration_ratio`, and (with
embeddings) the visual similarity is at least `visual_threshold`, a loose gate that rules
out the same motion in a different scene. Without a low-dim stream only the pictures are
left, and the much stricter `visual_only_threshold` applies: different demonstrations in one
scene look alike, so expect misses and false pairs there.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.schema import StreamKind

DUPLICATES_FILE = "duplicates.json"
DUPLICATES_VERSION = 1
F32 = npt.NDArray[np.float32]
BLOCK = 1024


@dataclass
class DedupeConfig:
    visual_threshold: float = 0.9  # gate on top of the trajectory test
    visual_only_threshold: float = 0.98  # datasets without a low-dim stream
    trajectory_threshold: float = 0.12  # RMS difference in standard deviations, best shift
    max_shift_s: float = 1.0  # largest time shift tried when lining up two trajectories
    candidate_radius: float = 0.35  # fixed-grid distance that makes a pair worth comparing
    max_duration_ratio: float = 1.2
    points: int = 8  # time-aligned frames per camera in a visual signature
    trajectory_points: int = 32
    stream: str | None = None  # low-dim stream for trajectories (default: state, else action)
    camera: str | None = None  # embeddings of one camera only (default: every camera)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DuplicatePair:
    """Two episode positions (a < b) and the evidence that they are copies."""

    a: int
    b: int
    exact: bool
    visual: float | None = None  # mean cosine of time-aligned frames, 1.0 for identical
    trajectory: float | None = None  # RMS distance in dataset standard deviations
    duration_ratio: float = 1.0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def pick_stream(manifest: dict[str, Any], stream: str | None = None) -> str | None:
    """The low-dim stream that best shows how the robot moves.

    `observation.state` if present; else a state stream of joint or end-effector positions
    (robomimic's `observation.robot0_joint_pos`, say); else the widest state stream that is
    not a velocity, effort or object pose; else the first action stream.
    """
    streams = manifest["streams"]
    if stream is not None:
        image_kinds = (StreamKind.CAMERA.value, StreamKind.DEPTH.value, StreamKind.POINTS.value)
        if stream not in streams or streams[stream]["kind"] in image_kinds:
            raise ValueError(f"{stream!r} is not a low-dim stream of this dataset")
        return stream
    states = sorted(n for n, s in streams.items() if s["kind"] == StreamKind.STATE.value)
    if "observation.state" in states:
        return "observation.state"
    for pattern in (r"joint_?pos(?!_cos|_sin)", r"qpos", r"eef_?pos"):
        hits = [n for n in states if re.search(pattern, n) and "gripper" not in n]
        if hits:
            return str(hits[0])
    plain = [n for n in states if not re.search(r"vel|effort|object|torque", n)]
    if plain:
        return str(max(plain, key=lambda n: int(np.prod(streams[n]["shape"]) or 0)))
    actions = sorted(n for n, s in streams.items() if s["kind"] == StreamKind.ACTION.value)
    return actions[0] if actions else (states[0] if states else None)


@dataclass
class Trajectories:
    """Scaled robot trajectories of every episode, for `find_duplicates`.

    `signatures` resample each episode to `points` evenly spaced fractions of its length and
    are scaled so that the Euclidean distance of two rows is their RMS difference in standard
    deviations. `grids` sample each episode every `step` seconds from its start, for the
    shift-tolerant comparison (`shift_distance`).
    """

    stream: str | None
    signatures: F32
    grids: list[F32]
    step: float
    durations: npt.NDArray[np.float64]

    @property
    def available(self) -> bool:
        return bool(self.signatures.shape[1] > 0)


def load_trajectories(ds: Any, stream: str | None = None, points: int = 32) -> Trajectories:
    """Trajectories of every episode of a `GsxDataset` (see `Trajectories`)."""
    manifest = ds.manifest
    name = pick_stream(manifest, stream)
    n = ds.num_episodes
    dur = np.array([float(e.get("duration_s") or 0.0) for e in manifest["episodes"]])
    if name is None:
        return Trajectories(None, np.zeros((n, 0), dtype=np.float32), [], 1.0, dur)
    raw: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] = []
    periods = []
    for pos in range(n):
        x = np.asarray(ds.read(pos, name), dtype=np.float64)
        ts = np.asarray(ds.timestamps(pos, name), dtype=np.float64)
        x = x.reshape(len(x), -1)
        if len(ts) >= 2 and ts[-1] > ts[0]:
            dur[pos] = dur[pos] or float(ts[-1] - ts[0])
            periods.append(float(np.median(np.diff(ts))))
        raw.append((x, ts - ts[0] if len(ts) else ts))
    width = max((x.shape[1] for x, _ in raw), default=0)
    stats = ds.norm_stats.get(name) or {}
    flat = np.concatenate(
        [x for x, _ in raw if x.shape[1] == width and len(x)] or [np.zeros((1, width))]
    )
    mean = np.asarray(stats.get("mean", flat.mean(0)), dtype=np.float64).reshape(-1)[:width]
    std = np.asarray(stats.get("std", flat.std(0)), dtype=np.float64).reshape(-1)[:width]
    live = std > 1e-6  # columns that never move carry no information
    k = int(live.sum())
    # one grid step for the whole dataset: 1/128 of a typical episode, not finer than the data
    typical = float(np.median(dur[dur > 0])) if np.any(dur > 0) else 1.0
    step = max(typical / 128.0, float(np.median(periods)) if periods else 0.0, 1e-3)
    frac_grid = np.linspace(0.0, 1.0, points)
    sig = np.zeros((n, points, k))
    grids: list[F32] = []
    for pos, (x, t) in enumerate(raw):
        if len(x) == 0 or x.shape[1] != width:
            grids.append(np.zeros((0, k), dtype=np.float32))
            continue
        z = np.nan_to_num((x[:, live] - mean[live]) / std[live], nan=0.0, posinf=0.0, neginf=0.0)
        span = float(t[-1]) if len(t) >= 2 and t[-1] > 0 else 0.0
        frac = t / span if span > 0 else np.linspace(0.0, 1.0, len(t))
        sig[pos] = np.stack([np.interp(frac_grid, frac, z[:, d]) for d in range(k)], 1)
        at = np.arange(0.0, span + 1e-9, step) if span > 0 else np.zeros(1)
        g = np.stack([np.interp(at, t if span > 0 else [0.0], z[:, d]) for d in range(k)], 1)
        grids.append(np.asarray(g, dtype=np.float32))
    scale = np.sqrt(max(1, points * k))
    signatures = np.asarray(sig.reshape(n, -1) / scale, dtype=np.float32)
    return Trajectories(name, signatures, grids, step, dur)


def trajectory_signatures(
    ds: Any, stream: str | None = None, points: int = 32
) -> tuple[str | None, F32, npt.NDArray[np.float64]]:
    """(stream, fixed-grid signatures, durations); see `load_trajectories`."""
    tr = load_trajectories(ds, stream, points)
    return tr.stream, tr.signatures, tr.durations


def shift_distance(a: F32, b: F32, max_lag: int, min_overlap: float = 0.5) -> float:
    """RMS difference of two equally sampled trajectories at the best shift of up to
    `max_lag` samples; the overlap must cover `min_overlap` of the shorter one."""
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return float("inf")
    need = max(1, int(np.ceil(min_overlap * min(la, lb))))
    best = float("inf")
    for lag in range(-max_lag, max_lag + 1):
        i0, i1 = max(0, -lag), min(la, lb - lag)
        if i1 - i0 < need:
            continue
        d = a[i0:i1] - b[i0 + lag : i1 + lag]
        best = min(best, float(np.sqrt(np.mean(d * d))))
    return best


def _pairs_above(sig: F32, threshold: float) -> list[tuple[int, int, float]]:
    """(i, j, dot) with i < j and dot >= threshold, computed in blocks."""
    out: list[tuple[int, int, float]] = []
    n = len(sig)
    for a in range(0, n, BLOCK):
        s = sig[a : a + BLOCK] @ sig[a:].T
        ii, jj = np.nonzero(s >= threshold)
        for i, j in zip(ii, jj, strict=True):
            gi, gj = a + int(i), a + int(j)
            if gj > gi:
                out.append((gi, gj, float(s[i, j])))
    return out


def _pairs_within(sig: F32, radius: float) -> list[tuple[int, int, float]]:
    """(i, j, distance) with i < j and Euclidean distance <= radius, in blocks."""
    out: list[tuple[int, int, float]] = []
    n = len(sig)
    sq = np.einsum("ij,ij->i", sig, sig)
    for a in range(0, n, BLOCK):
        d2 = sq[a : a + BLOCK, None] + sq[None, a:] - 2.0 * (sig[a : a + BLOCK] @ sig[a:].T)
        ii, jj = np.nonzero(d2 <= radius * radius)
        for i, j in zip(ii, jj, strict=True):
            gi, gj = a + int(i), a + int(j)
            if gj > gi:
                out.append((gi, gj, float(np.sqrt(max(d2[i, j], 0.0)))))
    return out


def find_duplicates(
    root: str | Path, config: DedupeConfig | None = None, *, use_embeddings: bool = True
) -> tuple[list[DuplicatePair], dict[str, Any]]:
    """Duplicate pairs of a packed dataset, strongest first, and a description of the method."""
    from gripstream.embed.store import EmbeddingIndex
    from gripstream.format.reader import GsxDataset

    cfg = config or DedupeConfig()
    ds = GsxDataset(root, cache_bytes=0)
    try:
        manifest = ds.manifest
        n = ds.num_episodes
        traj = load_trajectories(ds, cfg.stream, cfg.trajectory_points)
    finally:
        ds.close()
    has_traj = traj.available
    dur = traj.durations
    max_lag = int(np.ceil(cfg.max_shift_s / traj.step)) if has_traj else 0

    index = EmbeddingIndex.load(root) if use_embeddings else None
    if index is not None and index.num_frames == 0:
        index = None
    missing: list[int] = []
    if index is not None:
        missing = index.stale(manifest)

    def ratio(i: int, j: int) -> float:
        lo, hi = sorted((float(dur[i]), float(dur[j])))
        return hi / lo if lo > 0 else (1.0 if hi == 0 else float("inf"))

    found: dict[tuple[int, int], DuplicatePair] = {}

    # Exact copies: same stored bytes.
    by_hash: dict[str, list[int]] = {}
    for pos, e in enumerate(manifest["episodes"]):
        if e.get("hash"):
            by_hash.setdefault(str(e["hash"]), []).append(pos)
    for members in by_hash.values():
        for k, i in enumerate(members):
            for j in members[k + 1 :]:
                found[(i, j)] = DuplicatePair(i, j, True, 1.0, 0.0 if has_traj else None, 1.0)

    vrow: dict[int, int] = {}
    vsig: npt.NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
    if index is not None:
        positions, vsig = index.signatures(cfg.points, cfg.camera)
        vrow = {int(p): k for k, p in enumerate(positions)}

    if has_traj:
        # candidates from the fixed-grid signature, then the shift-tolerant test
        for a, b, _ in _pairs_within(traj.signatures, cfg.candidate_radius):
            if (a, b) in found or ratio(a, b) > cfg.max_duration_ratio:
                continue
            td = shift_distance(traj.grids[a], traj.grids[b], max_lag)
            if td > cfg.trajectory_threshold:
                continue
            vis = None
            if a in vrow and b in vrow:
                vis = float(vsig[vrow[a]] @ vsig[vrow[b]])
                if vis < cfg.visual_threshold:
                    continue
            found[(a, b)] = DuplicatePair(a, b, False, _r(vis), _r(td), round(ratio(a, b), 4))
    elif index is not None:
        for i, j, sim in _pairs_above(vsig, cfg.visual_only_threshold):
            a, b = sorted((int(positions[i]), int(positions[j])))
            if (a, b) in found or ratio(a, b) > cfg.max_duration_ratio:
                continue
            found[(a, b)] = DuplicatePair(a, b, False, round(sim, 5), None, round(ratio(a, b), 4))

    pairs = sorted(
        found.values(),
        key=lambda p: (not p.exact, -(p.visual or 0.0), p.trajectory or 0.0, p.a, p.b),
    )
    method = {
        "embeddings": None if index is None else index.model,
        "trajectory_stream": traj.stream,
        "trajectory_step_s": round(traj.step, 4) if has_traj else None,
        "episodes_without_embeddings": missing,
        "config": cfg.to_dict(),
        "num_episodes": n,
    }
    return pairs, method


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 5)


def group_pairs(pairs: Sequence[DuplicatePair]) -> list[list[int]]:
    """Connected groups of duplicate episodes, each sorted, ordered by first member."""
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        ra, rb = find(p.a), find(p.b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups: dict[int, list[int]] = {}
    for x in list(parent):
        groups.setdefault(find(x), []).append(x)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def build_report(
    pairs: Sequence[DuplicatePair], method: dict[str, Any], dataset: str | None = None
) -> dict[str, Any]:
    """The `duplicates.json` document. The first member of each group is the one to keep."""
    groups = group_pairs(pairs)
    episodes: dict[str, Any] = {}
    for gi, g in enumerate(groups):
        for p in g:
            episodes[str(p)] = {
                "group": gi,
                "size": len(g),
                "duplicate_of": None if p == g[0] else g[0],
            }
    return {
        "format": "gsx-duplicates",
        "version": DUPLICATES_VERSION,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "dataset": dataset,
        "method": method,
        "summary": {
            "pairs": len(pairs),
            "exact_pairs": sum(p.exact for p in pairs),
            "groups": len(groups),
            "redundant_episodes": sum(len(g) - 1 for g in groups),
        },
        "pairs": [p.to_json() for p in pairs],
        "groups": groups,
        "episodes": episodes,
    }


def write_duplicates(report: dict[str, Any], root: str | Path) -> Path:
    path = Path(root) / DUPLICATES_FILE
    fd, tmp = tempfile.mkstemp(prefix=".duplicates-", suffix=".json", dir=root)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(report, f, indent=1)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def load_duplicates(root: str | Path) -> dict[str, Any]:
    path = Path(root) / DUPLICATES_FILE
    data: dict[str, Any] = json.loads(path.read_text())
    if data.get("format") != "gsx-duplicates":
        raise ValueError(f"{path}: not a gripstream duplicates file")
    if int(data.get("version", 0)) > DUPLICATES_VERSION:
        raise ValueError(f"{path}: version {data['version']} is newer than this reader")
    return data


def redundant_positions(report: dict[str, Any]) -> list[int]:
    """Every group member except the first: the episodes to drop to remove duplicates."""
    return sorted(p for g in report.get("groups", []) for p in g[1:])

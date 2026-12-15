"""Per-episode features for the learned quality score.

Every feature is a number per episode, with NaN where it does not apply. They come from four
places, each optional except the first:

- **Motion** of the robot stream (`observation.state`, else joint or end-effector positions,
  else the action), scaled by the dataset's standard deviation per column: duration, speed,
  path length, pauses, roughness, direction changes, distance of the first and last state from
  the dataset's typical ones, gripper open and close count, and how well the state follows
  the action.
- **Rule checks** from `quality.json`: score, number of failing and warning checks, one 0/1
  column per check that fires anywhere in the dataset, and the idle, spike and lag metrics.
- **Model labels** from `labels.json`: the success probability and the number of steps.
- **Embeddings** from `embeddings.npz`: the first principal components of each episode's
  mean frame vector (what the episode looks like).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.schema import StreamKind

F64 = npt.NDArray[np.float64]

FEATURES: dict[str, str] = {
    "log_duration": "episode length vs the dataset median (log ratio)",
    "speed_mean": "mean speed of the robot stream (standard deviations per second)",
    "speed_p95": "95th percentile speed",
    "path_length": "distance travelled by the robot stream (standard deviations)",
    "idle_frac": "share of time the robot is nearly still",
    "pauses": "number of still stretches longer than half a second",
    "roughness": "mean size of second differences over mean size of first differences",
    "reversals_per_s": "direction changes per second and column (hesitation, corrections)",
    "start_dev": "distance of the first state from the dataset's median first state",
    "end_dev": "distance of the last state from the dataset's median last state",
    "gripper_switches": "gripper opens plus closes (re-grasps raise it)",
    "action_roughness": "roughness of the action stream",
    "tracking_error": "mean distance between the action and the next state (same width only)",
    "quality_score": "rule-check score from quality.json (1 is clean)",
    "quality_fails": "number of failing rule checks",
    "quality_warns": "number of warning rule checks",
    "quality_idle_frac": "idle share measured by the rule checks",
    "quality_max_step": "largest one-step jump as a share of range (rule checks)",
    "quality_camera_lag": "largest camera lag in seconds (rule checks)",
    "vlm_success": "the labelling model's success probability (labels.json)",
    "vlm_steps": "number of steps the labelling model found",
}


@dataclass
class FeatureTable:
    """Features of every episode of one dataset: `values[i, j]` is feature `names[j]` of
    episode position `i`; NaN where a feature does not apply."""

    names: list[str]
    values: F64
    descriptions: dict[str, str] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)

    @property
    def num_episodes(self) -> int:
        return int(self.values.shape[0])

    def column(self, name: str) -> F64:
        return np.asarray(self.values[:, self.names.index(name)], dtype=np.float64)


def _gripper(manifest: dict[str, Any]) -> tuple[str, int] | None:
    from gripstream.labels.pipeline import find_gripper

    found = find_gripper(manifest)
    if found is not None:
        return found
    for name, s in sorted(manifest["streams"].items()):
        if s["kind"] == StreamKind.STATE.value and re.search(r"gripper.*(pos|state)", name):
            return name, 0
    return None


def _roughness(x: F64) -> float:
    if len(x) < 3:
        return float("nan")
    d1 = np.linalg.norm(np.diff(x, axis=0), axis=1).mean()
    d2 = np.linalg.norm(np.diff(x, n=2, axis=0), axis=1).mean()
    return float(d2 / d1) if d1 > 1e-12 else float("nan")


def _smooth(v: F64, k: int) -> F64:
    if k <= 1 or len(v) < k:
        return v
    kernel = np.ones(k) / k
    pad = np.pad(v, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, d], kernel, "valid") for d in range(v.shape[1])], 1)


def _zscore(x: F64, stats: dict[str, Any]) -> F64:
    x = x.reshape(len(x), -1)
    if "mean" in stats and "std" in stats:
        mean = np.asarray(stats["mean"], dtype=np.float64).reshape(-1)[: x.shape[1]]
        std = np.asarray(stats["std"], dtype=np.float64).reshape(-1)[: x.shape[1]]
    else:
        mean, std = x.mean(axis=0), x.std(axis=0)
    live = std > 1e-6
    return np.asarray((x[:, live] - mean[live]) / std[live], dtype=np.float64)


def motion_features(root: str | Path) -> tuple[dict[str, F64], str | None]:
    """Motion features of every episode, and the robot stream they were computed from."""
    from gripstream.embed.dedupe import pick_stream
    from gripstream.format.reader import GsxDataset
    from gripstream.labels.pipeline import gripper_boundaries

    ds = GsxDataset(root, cache_bytes=0)
    try:
        manifest = ds.manifest
        n = ds.num_episodes
        stream = pick_stream(manifest)
        actions = [
            k for k, s in manifest["streams"].items() if s["kind"] == StreamKind.ACTION.value
        ]
        action = actions[0] if actions else None
        grip = _gripper(manifest)
        out: dict[str, F64] = {k: np.full(n, np.nan) for k in FEATURES if k in _MOTION}
        speeds: list[F64] = []
        dts: list[F64] = []
        firsts: list[F64] = []
        lasts: list[F64] = []
        for pos in range(n):
            dur = float(manifest["episodes"][pos].get("duration_s") or 0.0)
            out["log_duration"][pos] = dur
            if stream is None:
                speeds.append(np.zeros(0))
                dts.append(np.zeros(0))
                continue
            ts = np.asarray(ds.timestamps(pos, stream), dtype=np.float64)
            x = _zscore(
                np.asarray(ds.read(pos, stream), dtype=np.float64), ds.norm_stats.get(stream, {})
            )
            if len(ts) >= 2:
                out["log_duration"][pos] = float(ts[-1] - ts[0]) or dur
            if len(x) < 3 or x.shape[1] == 0:
                speeds.append(np.zeros(0))
                dts.append(np.zeros(0))
                continue
            firsts.append(x[0])
            lasts.append(x[-1])
            dt = np.diff(ts)
            dt[dt <= 0] = np.median(dt[dt > 0]) if np.any(dt > 0) else 1.0
            rate = 1.0 / float(np.median(dt))
            # Speed from a lightly smoothed signal (0.2 s window), so sensor noise does not
            # read as motion; roughness below uses the raw signal on purpose.
            xs = _smooth(x, max(1, int(round(0.2 * rate))))
            v = np.diff(xs, axis=0) / dt[:, None]
            speed = np.linalg.norm(v, axis=1) / np.sqrt(x.shape[1])
            speeds.append(speed)
            dts.append(dt)
            out["speed_mean"][pos] = float(np.sum(speed * dt) / max(np.sum(dt), 1e-9))
            out["speed_p95"][pos] = float(np.percentile(speed, 95))
            out["path_length"][pos] = float(np.sum(speed * dt))
            out["roughness"][pos] = _roughness(x)
            vs = v
            p95 = np.percentile(np.abs(vs), 95, axis=0)
            big = np.abs(vs) > 0.2 * np.maximum(p95, 1e-9)
            sign = np.sign(vs) * big
            flips = 0
            for d in range(sign.shape[1]):
                s = sign[:, d][sign[:, d] != 0]
                flips += int(np.count_nonzero(np.diff(s) != 0))
            out["reversals_per_s"][pos] = flips / max(float(ts[-1] - ts[0]), 1e-9) / x.shape[1]
            if action is not None:
                a_raw = np.asarray(ds.read(pos, action), dtype=np.float64)
                a = _zscore(a_raw, ds.norm_stats.get(action, {}))
                out["action_roughness"][pos] = _roughness(a)
                if a.shape == x.shape and len(a) > 1:
                    out["tracking_error"][pos] = float(
                        np.linalg.norm(a[:-1] - x[1:], axis=1).mean() / np.sqrt(x.shape[1])
                    )
            if grip is not None:
                g = np.asarray(ds.read(pos, grip[0]), dtype=np.float64)
                gt = np.asarray(ds.timestamps(pos, grip[0]), dtype=np.float64)
                g = g.reshape(len(g), -1)[:, grip[1]]
                out["gripper_switches"][pos] = float(len(gripper_boundaries(gt, g)))
        durs = out["log_duration"]
        med = float(np.nanmedian(durs[durs > 0])) if np.any(durs > 0) else 1.0
        out["log_duration"] = np.where(durs > 0, np.log(np.maximum(durs, 1e-9) / med), np.nan)
        # Idle: slower than a tenth of the dataset's typical moving speed.
        moving = (
            np.concatenate([s for s in speeds if len(s)])
            if any(len(s) for s in speeds)
            else np.zeros(0)
        )
        thresh = 0.1 * float(np.median(moving)) if moving.size else 0.0
        for pos, (sp, dt) in enumerate(zip(speeds, dts, strict=True)):
            if not len(sp):
                continue
            still = sp < thresh
            out["idle_frac"][pos] = float(np.sum(dt[still]) / max(np.sum(dt), 1e-9))
            pauses, run = 0, 0.0
            for s_, d_ in zip(still, dt, strict=True):
                run = run + d_ if s_ else 0.0
                if s_ and run - d_ < 0.5 <= run:
                    pauses += 1
            out["pauses"][pos] = float(pauses)
        if firsts:
            f0 = np.median(np.stack(firsts), axis=0)
            f1 = np.median(np.stack(lasts), axis=0)
            k = 0
            for pos, sp in enumerate(speeds):
                if not len(sp):
                    continue
                out["start_dev"][pos] = float(np.linalg.norm(firsts[k] - f0) / np.sqrt(len(f0)))
                out["end_dev"][pos] = float(np.linalg.norm(lasts[k] - f1) / np.sqrt(len(f1)))
                k += 1
        return out, stream
    finally:
        ds.close()


_MOTION = (
    "log_duration",
    "speed_mean",
    "speed_p95",
    "path_length",
    "idle_frac",
    "pauses",
    "roughness",
    "reversals_per_s",
    "start_dev",
    "end_dev",
    "gripper_switches",
    "action_roughness",
    "tracking_error",
)


def quality_features(root: str | Path, n: int) -> dict[str, F64]:
    """Columns from `quality.json`, or nothing when the dataset has no report."""
    path = Path(root) / "quality.json"
    if not path.exists():
        return {}
    rep = json.loads(path.read_text())
    eps = rep.get("episodes") or {}
    out: dict[str, F64] = {k: np.full(n, np.nan) for k in FEATURES if k.startswith("quality_")}
    fired = sorted({str(f.get("check")) for e in eps.values() for f in e.get("flags") or []})
    for c in fired:
        out[f"flag.{c}"] = np.full(n, np.nan)
    for key, e in eps.items():
        if not str(key).isdigit() or not 0 <= int(key) < n:
            continue
        p = int(key)
        flags = e.get("flags") or []
        fails = {f.get("check") for f in flags if f.get("severity") == "fail"}
        warns = {f.get("check") for f in flags if f.get("severity") == "warn"} - fails
        out["quality_score"][p] = float(e.get("score", np.nan))
        out["quality_fails"][p] = float(len(fails))
        out["quality_warns"][p] = float(len(warns))
        m = e.get("metrics") or {}
        out["quality_idle_frac"][p] = float(m.get("idle_frac", np.nan))
        steps = [float(v) for k, v in m.items() if k.startswith("max_step_frac.")]
        out["quality_max_step"][p] = max(steps) if steps else np.nan
        lags = [abs(float(v)) for k, v in m.items() if k.startswith("camera_lag_s.")]
        out["quality_camera_lag"][p] = max(lags) if lags else np.nan
        have = {str(f.get("check")) for f in flags if f.get("severity") in ("warn", "fail")}
        for c in fired:
            out[f"flag.{c}"][p] = 1.0 if c in have else 0.0
    return out


def label_features(root: str | Path, n: int) -> dict[str, F64]:
    """Columns from `labels.json`, or nothing when the dataset has no labels."""
    from gripstream.labels.sidecar import LABELS_FILE, Labels

    if not (Path(root) / LABELS_FILE).exists():
        return {}
    lab = Labels.load(root)
    if not lab.episodes:
        return {}
    succ = np.full(n, np.nan)
    steps = np.full(n, np.nan)
    for p, e in lab.episodes.items():
        if not 0 <= p < n:
            continue
        if e.success_p is not None:
            succ[p] = e.success_p
        elif e.success is not None:
            succ[p] = 1.0 if e.success else 0.0
        steps[p] = float(len(e.segments))
    return {"vlm_success": succ, "vlm_steps": steps}


def embedding_features(root: str | Path, n: int, components: int = 8) -> dict[str, F64]:
    """The first principal components of the mean frame embedding of each episode."""
    from gripstream.embed.store import EMBEDDINGS_FILE, EmbeddingIndex

    if components <= 0 or not (Path(root) / EMBEDDINGS_FILE).exists():
        return {}
    idx = EmbeddingIndex.load(root)
    if idx.num_frames == 0:
        return {}
    pos, vec = idx.episode_vectors()
    ok = pos < n
    pos, vec = pos[ok], vec[ok]
    if len(pos) < 3:
        return {}
    centred = vec - vec.mean(axis=0)
    _, sv, vt = np.linalg.svd(centred, full_matrices=False)
    k = min(components, len(sv))
    proj = centred @ vt[:k].T
    out: dict[str, F64] = {}
    for j in range(k):
        col = np.full(n, np.nan)
        col[pos] = proj[:, j]
        out[f"embed.pc{j + 1}"] = col
    return out


def episode_features(
    root: str | Path,
    *,
    quality: bool = True,
    labels: bool = True,
    embeddings: bool = True,
    embed_components: int = 8,
) -> FeatureTable:
    """The feature table of a packed dataset (every source that is present and enabled)."""
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    n = int(manifest["num_episodes"])
    cols: dict[str, F64] = {}
    desc = dict(FEATURES)
    motion, stream = motion_features(root)
    cols.update(motion)
    sources = [f"motion of {stream}" if stream else "episode length"]
    if quality:
        q = quality_features(root, n)
        if q:
            sources.append("quality.json")
        for k in q:
            if k.startswith("flag."):
                desc[k] = f"rule check {k[5:]} fired (quality.json)"
        cols.update(q)
    if labels:
        lab = label_features(root, n)
        if lab:
            sources.append("labels.json")
        cols.update(lab)
    if embeddings:
        emb = embedding_features(root, n, embed_components)
        if emb:
            sources.append("embeddings.npz")
        for k in emb:
            desc[k] = f"principal component {k[8:]} of the episode's mean frame embedding"
        cols.update(emb)
    keep = [k for k, v in cols.items() if np.isfinite(v).any()]
    values = np.stack([cols[k] for k in keep], axis=1) if keep else np.zeros((n, 0))
    return FeatureTable(keep, values, {k: desc.get(k, k) for k in keep}, sources)

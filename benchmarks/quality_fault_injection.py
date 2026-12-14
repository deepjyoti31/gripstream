"""Validate the quality checks on real data by injecting known faults into clean episodes.

For a LeRobot or HDF5 dataset this script:

1. checks the first N episodes as they are (flags here are real findings, or false positives);
2. takes a few of those episodes, injects one fault at a time into a copy (NaNs, dropped or
   frozen or black camera frames, a camera delay, a pause, a joint spike, a stalled sensor,
   a gripper that never moves, ...), and checks each copy against the clean rest;
3. prints, per fault, how often the matching check fired, and writes the details as JSON.

    uv run python benchmarks/quality_fault_injection.py lerobot/svla_so101_pickplace \\
        --episodes 30 --bases 5 --out benchmarks/results/quality_so101.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

from gripstream.ingest import open_dataset
from gripstream.quality import QualityConfig, check_signals
from gripstream.quality.signals import EpisodeSignals, from_episode
from gripstream.schema import Episode, Stream, StreamKind

Fault = Callable[[Episode], Episode | None]


def _copy(ep: Episode) -> Episode:
    return replace(ep, streams=dict(ep.streams), metadata=dict(ep.metadata))


def _set(ep: Episode, name: str, data: np.ndarray, ts: np.ndarray | None = None) -> None:
    s = ep.streams[name]
    ep.streams[name] = Stream(name, s.kind, data, s.timestamps if ts is None else ts)


def _state(ep: Episode) -> str:
    if "observation.state" in ep.streams:
        return "observation.state"
    return next(n for n, s in ep.streams.items() if s.kind is StreamKind.STATE)


def _cams(ep: Episode) -> list[str]:
    return [n for n, s in ep.streams.items() if s.kind is StreamKind.CAMERA]


def _fps(ep: Episode) -> float:
    return ep.streams[_state(ep)].rate_hz or 30.0


def _busiest(ep: Episode, seconds: float) -> int:
    """Start of the window where the arm moves most (faults there matter most)."""
    x = np.asarray(ep.streams[_state(ep)].data, dtype=np.float64)
    rng = np.ptp(x, axis=0)
    rng[rng == 0] = np.inf
    speed = (np.abs(np.diff(x, axis=0)) / rng).sum(axis=1)
    w = max(1, int(seconds * _fps(ep)))
    if speed.size <= w:
        return 0
    return int(np.argmax(np.convolve(speed, np.ones(w), mode="valid")))


def _gripper_dims(ep: Episode, name: str) -> list[int]:
    names = ep.metadata.get("names", {})
    dims = names.get(name, []) if isinstance(names, dict) else []
    return [i for i, n in enumerate(dims) if "gripper" in str(n).lower()]


def _shrink(ep: Episode) -> Episode:
    """Keep about 160 px per camera side, as the checks do, so big datasets fit in memory."""
    ep = _copy(ep)
    for name in _cams(ep):
        frames = ep.streams[name].data
        k = max(1, max(frames.shape[1], frames.shape[2]) // 160)
        _set(ep, name, np.ascontiguousarray(frames[:, ::k, ::k]))
    return ep


def f_non_finite(ep: Episode) -> Episode:
    ep = _copy(ep)
    x = ep.streams[_state(ep)].data.astype(np.float32, copy=True)
    x[len(x) // 2 : len(x) // 2 + 3, 0] = np.nan
    _set(ep, _state(ep), x)
    return ep


def f_too_short(ep: Episode) -> Episode:
    ep = _copy(ep)
    n = max(2, int(0.15 * max(s.num_samples for s in ep.streams.values())))
    for name, s in list(ep.streams.items()):
        _set(ep, name, s.data[:n], s.timestamps[:n])
    return ep


def f_dropped_frames(ep: Episode) -> Episode | None:
    if not _cams(ep):
        return None
    ep = _copy(ep)
    cam = ep.streams[_cams(ep)[0]]
    a = cam.num_samples // 2
    keep = np.r_[0:a, a + int(0.5 * _fps(ep)) : cam.num_samples]
    _set(ep, cam.name, cam.data[keep], cam.timestamps[keep])
    return ep


def f_truncated_stream(ep: Episode) -> Episode | None:
    if not _cams(ep):
        return None
    ep = _copy(ep)
    cam = ep.streams[_cams(ep)[0]]
    n = cam.num_samples - int(1.0 * _fps(ep))
    _set(ep, cam.name, cam.data[:n], cam.timestamps[:n])
    return ep


def f_timestamp_gap(ep: Episode) -> Episode:
    ep = _copy(ep)
    s = ep.streams["action"] if "action" in ep.streams else ep.streams[_state(ep)]
    ts = s.timestamps.copy()
    ts[len(ts) // 2 :] += 0.5
    _set(ep, s.name, s.data, ts)
    return ep


def f_frozen_frames(ep: Episode) -> Episode | None:
    if not _cams(ep):
        return None
    ep = _copy(ep)
    cam = ep.streams[_cams(ep)[0]]
    a = _busiest(ep, 1.0)
    frames = cam.data.copy()
    frames[a : a + int(1.0 * _fps(ep))] = frames[a]
    _set(ep, cam.name, frames)
    return ep


def f_blank_frames(ep: Episode) -> Episode | None:
    if not _cams(ep):
        return None
    ep = _copy(ep)
    cam = ep.streams[_cams(ep)[0]]
    frames = cam.data.copy()
    a = cam.num_samples // 3
    frames[a : a + 5] = 0
    _set(ep, cam.name, frames)
    return ep


def f_camera_desync(ep: Episode) -> Episode | None:
    if not _cams(ep):
        return None
    ep = _copy(ep)
    k = int(round(0.4 * _fps(ep)))
    for name in _cams(ep):
        frames = ep.streams[name].data
        _set(ep, name, np.concatenate([np.repeat(frames[:1], k, axis=0), frames[:-k]]))
    return ep


def _lowdim(ep: Episode) -> list[str]:
    return [n for n, s in ep.streams.items() if s.kind in (StreamKind.STATE, StreamKind.ACTION)]


def f_static_episode(ep: Episode) -> Episode:
    ep = _copy(ep)
    for name in _lowdim(ep):
        x = ep.streams[name].data
        _set(ep, name, np.repeat(x[:1], len(x), axis=0))
    return ep


def f_idle_period(ep: Episode) -> Episode | None:
    ep = _copy(ep)
    k = int(4.0 * _fps(ep))
    n = min(s.num_samples for s in ep.streams.values())
    if n <= k + 2:
        return None
    a = min(_busiest(ep, 1.0), (n - k) // 2)
    for name, s in list(ep.streams.items()):
        x = s.data
        pause = np.repeat(x[a : a + 1], k, axis=0)
        _set(ep, name, np.concatenate([x[:a], pause, x[a : len(x) - k]]))
    return ep


def _spike(ep: Episode, name: str) -> Episode:
    ep = _copy(ep)
    x = ep.streams[name].data.astype(np.float32, copy=True)
    grippers = set(_gripper_dims(ep, name))
    d = next(i for i in range(x.shape[1]) if i not in grippers and np.ptp(x[:, i]) > 0)
    i = _busiest(ep, 1.0) + int(0.5 * _fps(ep))
    x[i, d] += 0.3 * float(np.ptp(x[:, d]))
    _set(ep, name, x)
    return ep


def f_velocity_spike(ep: Episode) -> Episode:
    return _spike(ep, _state(ep))


def f_action_spike(ep: Episode) -> Episode | None:
    return _spike(ep, "action") if "action" in ep.streams else None


def f_dead_channel(ep: Episode) -> Episode:
    ep = _copy(ep)
    name = _state(ep)
    x = ep.streams[name].data.astype(np.float32, copy=True)
    grippers = set(_gripper_dims(ep, name))
    d = next(i for i in range(x.shape[1]) if i not in grippers and np.ptp(x[:, i]) > 0)
    x[:, d] = x[0, d]
    _set(ep, name, x)
    return ep


def f_frozen_state(ep: Episode) -> Episode | None:
    if "action" not in ep.streams:
        return None
    ep = _copy(ep)
    name = _state(ep)
    x = ep.streams[name].data.astype(np.float32, copy=True)
    a = _busiest(ep, 1.0)
    x[a : a + int(1.0 * _fps(ep))] = x[a]
    _set(ep, name, x)
    return ep


def f_gripper_never_actuates(ep: Episode) -> Episode | None:
    ep = _copy(ep)
    found = False
    for name in _lowdim(ep):
        dims = _gripper_dims(ep, name)
        if dims:
            found = True
            x = ep.streams[name].data.astype(np.float32, copy=True)
            x[:, dims] = x[0, dims]
            _set(ep, name, x)
    return ep if found else None


FAULTS: dict[str, Fault] = {
    "non_finite": f_non_finite,
    "too_short": f_too_short,
    "dropped_frames": f_dropped_frames,
    "truncated_stream": f_truncated_stream,
    "timestamp_gap": f_timestamp_gap,
    "frozen_frames": f_frozen_frames,
    "blank_frames": f_blank_frames,
    "camera_desync": f_camera_desync,
    "static_episode": f_static_episode,
    "idle_period": f_idle_period,
    "velocity_spike": f_velocity_spike,
    "action_spike": f_action_spike,
    "dead_channel": f_dead_channel,
    "frozen_state": f_frozen_state,
    "gripper_never_actuates": f_gripper_never_actuates,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source")
    ap.add_argument("--episodes", type=int, default=30, help="clean episodes used as context")
    ap.add_argument("--bases", type=int, default=5, help="episodes that get faults injected")
    ap.add_argument("--profile", default="standard")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cfg = QualityConfig.for_profile(args.profile)
    reader = open_dataset(args.source)
    n = min(args.episodes, reader.num_episodes)
    t0 = time.perf_counter()
    clean: list[EpisodeSignals] = []
    bases: list[Episode] = []
    step = max(1, n // args.bases)
    for i in range(n):
        ep = reader.read_episode(i)
        clean.append(from_episode(ep, i))
        if i % step == 0 and len(bases) < args.bases:
            bases.append(_shrink(ep))
    baseline = check_signals(clean, cfg)
    base_flags = {r.position: sorted({f.check for f in r.flags}) for r in baseline}
    print(f"{args.source}: {n} clean episodes read in {time.perf_counter() - t0:.0f} s")
    flagged = {k: v for k, v in base_flags.items() if v}
    print(f"baseline ({args.profile}): {len(flagged)} of {n} episodes flagged: {flagged}")

    rows: dict[str, dict[str, object]] = {}
    for fault, make in FAULTS.items():
        hits, tried, extra = 0, 0, set()
        for base in bases:
            pos = next(i for i, s in enumerate(clean) if s.index == base.index)
            bad = make(base)
            if bad is None:
                continue
            sig = from_episode(bad, pos)
            others = [s for s in clean if s.position != pos]
            result = check_signals([*others, sig], cfg)[-1]
            got = {f.check for f in result.flags}
            tried += 1
            hits += fault in got
            extra |= got - {fault} - set(base_flags[pos])
        if tried:
            rows[fault] = {"detected": hits, "tried": tried, "other_flags": sorted(extra)}
            print(f"  {fault:24s} detected {hits}/{tried}   other flags: {sorted(extra)}")
        else:
            print(f"  {fault:24s} not applicable to this dataset")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "source": args.source,
                    "profile": args.profile,
                    "episodes": n,
                    "baseline_flagged": flagged,
                    "faults": rows,
                },
                indent=1,
            )
        )


if __name__ == "__main__":
    main()

"""Rule-based per-episode quality checks.

Checks run in two steps. `from_episode` / `from_gsx` (in `signals.py`) reduce each episode to
compact signals; `DatasetContext.build` then computes dataset-wide ranges and typical values,
and `check_episode` compares one episode against them. Flags are for review: nothing is
deleted or rewritten.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.quality.config import QualityConfig
from gripstream.quality.signals import EpisodeSignals
from gripstream.schema import StreamKind

F64 = npt.NDArray[np.float64]
SEVERITIES = ("info", "warn", "fail")
MAX_RUNS_PER_FLAG = 20  # cap on separately listed time ranges per check and stream
SPIKE_NEIGHBOURS = 3  # steps on each side that a spike is compared against

CHECKS: dict[str, tuple[str, str]] = {
    "non_finite": ("fail", "NaN or inf values in a numeric stream"),
    "too_short": ("fail", "episode too short in absolute terms (fail) or vs the median (warn)"),
    "truncated_stream": ("warn", "a stream starts late, ends early or is empty"),
    "timestamp_gap": ("warn", "gap in a low-dim stream's timestamps"),
    "irregular_timestamps": ("warn", "repeated timestamps or jittery sample spacing"),
    "dropped_frames": ("warn", "gap in a camera stream's timestamps"),
    "frozen_frames": ("warn", "camera image stops changing while the robot moves"),
    "blank_frames": ("warn", "near-uniform (black, white or empty) camera frames"),
    "depth_dropout": ("warn", "depth frames where most pixels have no valid depth"),
    "camera_desync": ("warn", "camera motion lags or leads robot motion"),
    "static_episode": ("fail", "the robot barely moves during the whole episode"),
    "idle_period": ("warn", "a long stretch with no robot motion (info at start or end)"),
    "velocity_spike": ("warn", "a measured joint jumps further in one step than is plausible"),
    "action_spike": ("warn", "a commanded joint jumps further in one step than is plausible"),
    "joint_limit": ("fail", "a joint goes outside its configured limits"),
    "dead_channel": ("warn", "a state channel never changes in this episode"),
    "frozen_state": ("warn", "state readings repeat while actions keep changing"),
    "gripper_never_actuates": ("warn", "the gripper barely opens or closes"),
}


@dataclass
class Flag:
    """One finding. `start` and `end` are sample indices of `stream` (end exclusive)."""

    check: str
    severity: str
    message: str
    stream: str | None = None
    start: int | None = None
    end: int | None = None
    t_start: float | None = None
    t_end: float | None = None
    value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeResult:
    position: int
    index: int
    length: int
    duration_s: float
    task: str | None
    flags: list[Flag] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def status(self) -> str:
        sev = {f.severity for f in self.flags}
        return "fail" if "fail" in sev else "warn" if "warn" in sev else "pass"

    @property
    def score(self) -> float:
        """1.0 is clean. Each distinct failing check costs 0.5, each distinct warning 0.15."""
        fails = {f.check for f in self.flags if f.severity == "fail"}
        warns = {f.check for f in self.flags if f.severity == "warn"} - fails
        return round(max(0.0, 1.0 - 0.5 * len(fails) - 0.15 * len(warns)), 3)


# -- dataset context ---------------------------------------------------------------------------


@dataclass
class StreamStats:
    p01: F64
    p99: F64
    step_p99: F64  # 99th percentile of |x[t+1] - x[t]| per dim

    @property
    def range(self) -> F64:
        return np.asarray(self.p99 - self.p01, dtype=np.float64)


@dataclass
class DatasetContext:
    """Dataset-wide reference values the per-episode checks compare against."""

    num_episodes: int
    median_length: float
    lowdim: dict[str, StreamStats]
    camera_lag: dict[str, float]  # median estimated lag per camera, seconds

    @classmethod
    def build(cls, signals: Sequence[EpisodeSignals], config: QualityConfig) -> DatasetContext:
        values: dict[str, list[F64]] = {}
        steps: dict[str, list[F64]] = {}
        for s in signals:
            for name, x in s.lowdim.items():
                if s.kinds[name] not in (StreamKind.STATE, StreamKind.ACTION):
                    continue
                finite = x[np.isfinite(x).all(axis=1)]
                values.setdefault(name, []).append(finite)
                if finite.shape[0] > 1:
                    steps.setdefault(name, []).append(np.abs(np.diff(finite, axis=0)))
        stats: dict[str, StreamStats] = {}
        for name, parts in values.items():
            v = np.concatenate(parts)
            if v.shape[0] == 0:
                continue
            st = np.concatenate(steps[name]) if name in steps else np.zeros((1, v.shape[1]))
            stats[name] = StreamStats(
                p01=np.percentile(v, 1, axis=0),
                p99=np.percentile(v, 99, axis=0),
                step_p99=np.percentile(st, 99, axis=0),
            )
        lengths = [s.length for s in signals]
        ctx = cls(
            num_episodes=len(signals),
            median_length=float(np.median(lengths)) if lengths else 0.0,
            lowdim=stats,
            camera_lag={},
        )
        lags: dict[str, list[float]] = {}
        for s in signals:
            for cam, est in _camera_lags(s, ctx, config).items():
                if est.corr >= config.desync_min_corr and not est.edge:
                    lags.setdefault(cam, []).append(est.lag_s)
        ctx.camera_lag = {cam: float(np.median(v)) for cam, v in lags.items() if v}
        return ctx


# -- helpers -----------------------------------------------------------------------------------


def _runs(mask: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    """[start, end) of every run of True values."""
    if mask.size == 0:
        return []
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return [(int(a), int(b)) for a, b in zip(starts, ends, strict=True)]


def _t(ts: F64, i: int) -> float | None:
    if ts.size == 0:
        return None
    return float(ts[min(max(i, 0), ts.size - 1)])


def _flag(
    check: str,
    message: str,
    *,
    severity: str | None = None,
    stream: str | None = None,
    span: tuple[int, int] | None = None,
    ts: F64 | None = None,
    value: float | None = None,
) -> Flag:
    f = Flag(check, severity or CHECKS[check][0], message, stream=stream, value=value)
    if span is not None:
        f.start, f.end = span
        if ts is not None:
            f.t_start, f.t_end = _t(ts, span[0]), _t(ts, span[1] - 1)
    if f.value is not None:
        f.value = round(float(f.value), 6)
    return f


def _rate(ts: F64) -> float:
    if ts.size < 2:
        return 0.0
    dt = np.diff(ts)
    dt = dt[dt > 0]
    return 1.0 / float(np.median(dt)) if dt.size else 0.0


def _robot_stream(sig: EpisodeSignals, ctx: DatasetContext) -> str | None:
    """The stream that best shows how the robot actually moves: measured state, else action."""
    for kind in (StreamKind.STATE, StreamKind.ACTION):
        cands = [n for n in sig.lowdim if sig.kinds[n] is kind and n in ctx.lowdim]
        if "observation.state" in cands:
            return "observation.state"
        cands = [n for n in cands if "effort" not in n and "vel" not in n] or cands
        if cands:
            return max(cands, key=lambda n: sig.lowdim[n].shape[1])
    return None


def _gripper_dims(sig: EpisodeSignals, config: QualityConfig) -> list[tuple[str, int]]:
    if config.gripper:
        out = []
        for spec in config.gripper:
            stream, _, dim = spec.rpartition(":")
            if stream in sig.lowdim and dim.isdigit():
                out.append((stream, int(dim)))
        return out
    dims = []
    for stream, names in sig.names.items():
        if stream in sig.lowdim:
            dims += [(stream, i) for i, n in enumerate(names) if "gripper" in n.lower()]
    return dims


def _scaled_range(ctx: DatasetContext, name: str) -> F64:
    r: F64 = np.array(ctx.lowdim[name].range, dtype=np.float64)
    r[r <= 1e-9] = np.inf  # columns that never move are ignored by range-relative checks
    return r


def _moving_mask(x: F64, rng: F64, window: int, frac: float) -> npt.NDArray[np.bool_]:
    """Per-sample: True if any window covering the sample moves more than `frac` of range."""
    t = x.shape[0]
    if t <= window:
        disp = np.abs(x[-1] - x[0]) / rng if t > 1 else np.zeros(x.shape[1])
        return np.full(t, bool(np.nanmax(disp, initial=0.0) > frac))
    disp = np.nanmax(np.abs(x[window:] - x[:-window]) / rng, axis=1)
    moving = (disp > frac).astype(np.int32)
    return np.convolve(moving, np.ones(window + 1, dtype=np.int32), mode="full")[:t] > 0


@dataclass
class _Lag:
    lag_s: float  # positive: the camera moves after the robot
    corr: float  # correlation at that lag
    fps: float
    curve: F64  # correlation at every lag from -max_lag to +max_lag frames
    edge: bool  # the peak sits on the search boundary, so the estimate is unreliable
    halves: list[float] = field(default_factory=list)  # lag of each half of the episode, s

    def corr_at(self, lag_s: float) -> float:
        half = self.curve.size // 2
        i = int(round(lag_s * self.fps)) + half
        return float(self.curve[min(max(i, 0), self.curve.size - 1)])


def _camera_lags(
    sig: EpisodeSignals, ctx: DatasetContext, config: QualityConfig
) -> dict[str, _Lag]:
    """Cross-correlate each camera's image motion with robot joint speed."""
    robot = _robot_stream(sig, ctx)
    if robot is None or not sig.cameras:
        return {}
    x = sig.lowdim[robot]
    rts = sig.timestamps[robot]
    rng = _scaled_range(ctx, robot)
    if x.shape[0] < 3:
        return {}
    with np.errstate(invalid="ignore"):
        steps = np.abs(np.diff(x, axis=0)) / np.where(np.isinf(rng), np.nan, rng)
    speed = np.nansum(np.where(np.isfinite(steps), steps, np.nan), axis=1)
    speed_t = rts[1:]
    out: dict[str, _Lag] = {}
    for cam, cs in sig.cameras.items():
        cts = sig.timestamps[cam]
        fps = _rate(cts)
        if fps <= 0 or cs.motion.size < 3 * fps:
            continue
        a = cs.motion.astype(np.float64)
        blank = cs.std < config.blank_std
        cut = blank[1:] | blank[:-1]  # a blank frame is not motion
        if cut.any() and not cut.all():
            a[cut] = np.median(a[~cut])
        b = np.interp(cts[1 : 1 + a.size], speed_t, speed)
        if a.std() < 1e-9 or b.std() < 1e-9:
            continue
        max_lag = int(round(min(1.0 * fps, a.size // 3)))
        curve = _xcorr(a, b, max_lag)
        best = int(np.argmax(curve))
        # a real desync is a constant offset, so both halves of the episode must agree on it
        halves = []
        if a.size >= 6 * max_lag:
            mid = a.size // 2
            for sl in (slice(0, mid), slice(mid, a.size)):
                if a[sl].std() > 1e-9 and b[sl].std() > 1e-9:
                    halves.append((int(np.argmax(_xcorr(a[sl], b[sl], max_lag))) - max_lag) / fps)
        out[cam] = _Lag(
            lag_s=(best - max_lag) / fps,
            corr=float(curve[best]),
            fps=fps,
            curve=curve,
            edge=best in (0, curve.size - 1),
            halves=halves,
        )
    return out


def _xcorr(a: F64, b: F64, max_lag: int) -> F64:
    """Normalised cross-correlation at lags -max_lag..max_lag (positive: `a` comes later)."""
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    curve = np.empty(2 * max_lag + 1)
    for k, lag in enumerate(range(-max_lag, max_lag + 1)):
        if lag >= 0:
            curve[k] = np.mean(a[lag:] * b[: a.size - lag])
        else:
            curve[k] = np.mean(a[:lag] * b[-lag:])
    return curve


# -- checks ------------------------------------------------------------------------------------


def _check_non_finite(sig: EpisodeSignals) -> list[Flag]:
    flags = []
    masks: dict[str, npt.NDArray[np.bool_]] = {
        name: np.asarray(~np.isfinite(x).all(axis=1), dtype=bool) for name, x in sig.lowdim.items()
    }
    for name, bad in {**masks, **sig.non_finite}.items():
        if bad.any():
            runs = _runs(bad)
            span = (runs[0][0], runs[-1][1])
            flags.append(
                _flag(
                    "non_finite",
                    f"{name}: {int(bad.sum())} samples with NaN or inf",
                    stream=name,
                    span=span,
                    ts=sig.timestamps[name],
                    value=int(bad.sum()),
                )
            )
    return flags


def _check_length(sig: EpisodeSignals, ctx: DatasetContext, cfg: QualityConfig) -> list[Flag]:
    n, dur = sig.length, sig.duration_s
    if n < cfg.min_frames or dur < cfg.min_seconds:
        return [_flag("too_short", f"{n} frames, {dur:.2f} s", value=dur)]
    if ctx.num_episodes >= 5 and n < cfg.short_frac * ctx.median_length:
        return [
            _flag(
                "too_short",
                f"{n} frames vs a median of {ctx.median_length:.0f}: possibly aborted",
                severity="warn",
                value=n / ctx.median_length,
            )
        ]
    return []


def _check_streams_and_timestamps(sig: EpisodeSignals, cfg: QualityConfig) -> list[Flag]:
    flags: list[Flag] = []
    starts = {n: float(ts[0]) for n, ts in sig.timestamps.items() if ts.size}
    ends = {n: float(ts[-1]) for n, ts in sig.timestamps.items() if ts.size}
    first, last = min(starts.values(), default=0.0), max(ends.values(), default=0.0)
    for name, ts in sig.timestamps.items():
        if ts.size == 0:
            flags.append(_flag("truncated_stream", f"{name}: no samples", stream=name))
            continue
        dt = 1.0 / _rate(ts) if _rate(ts) > 0 else 0.0
        tol = max(cfg.truncate_tol_s, 2 * dt)
        if starts[name] - first > tol:
            flags.append(
                _flag(
                    "truncated_stream",
                    f"{name}: starts {starts[name] - first:.2f} s after the first stream",
                    stream=name,
                    value=starts[name] - first,
                )
            )
        if last - ends[name] > tol:
            flags.append(
                _flag(
                    "truncated_stream",
                    f"{name}: ends {last - ends[name]:.2f} s before the last stream",
                    stream=name,
                    value=last - ends[name],
                )
            )

    # streams often share one clock: check each distinct timestamp array once
    groups: dict[bytes, list[str]] = {}
    for name, ts in sig.timestamps.items():
        if ts.size > 2:
            groups.setdefault(ts.tobytes(), []).append(name)
    for names in groups.values():
        ts = sig.timestamps[names[0]]
        image = (StreamKind.CAMERA, StreamKind.DEPTH)
        has_cam = any(sig.kinds[n] in image for n in names)
        label = names[0] if len(names) == 1 else f"{names[0]} (+{len(names) - 1} on same clock)"
        stream = next((n for n in names if sig.kinds[n] in image), names[0])
        steps = np.diff(ts)
        pos = steps[steps > 0]
        if pos.size == 0:
            continue
        med = float(np.median(pos))
        repeats = int((steps <= 0).sum())
        if repeats:
            flags.append(
                _flag(
                    "irregular_timestamps",
                    f"{label}: {repeats} repeated timestamps",
                    stream=stream,
                    value=repeats,
                )
            )
        gaps = steps > cfg.gap_factor * med
        check = "dropped_frames" if has_cam else "timestamp_gap"
        for a, b in _runs(gaps)[:MAX_RUNS_PER_FLAG]:
            missing = int(round(float(np.sum(steps[a:b])) / med)) - (b - a)
            what = f"about {missing} frames missing" if has_cam else f"{steps[a:b].sum():.3f} s gap"
            flags.append(
                _flag(
                    check,
                    f"{label}: {what} after {ts[a]:.2f} s",
                    stream=stream,
                    span=(a, b + 1),
                    ts=ts,
                    value=float(np.sum(steps[a:b])),
                )
            )
        regular = pos[pos <= cfg.gap_factor * med]
        jitter = float(regular.std() / med) if regular.size > 2 else 0.0
        if jitter > cfg.jitter_max:
            flags.append(
                _flag(
                    "irregular_timestamps",
                    f"{label}: sample spacing varies by {jitter:.0%} of the median step",
                    stream=stream,
                    value=jitter,
                )
            )
    return flags


def _check_cameras(sig: EpisodeSignals, ctx: DatasetContext, cfg: QualityConfig) -> list[Flag]:
    flags: list[Flag] = []
    robot = _robot_stream(sig, ctx)
    robot_moving: npt.NDArray[np.bool_] | None = None
    robot_ts: F64 = np.zeros(0)
    if robot is not None:
        robot_ts = sig.timestamps[robot]
        rts = sig.timestamps[robot]
        win = max(1, int(round(cfg.idle_window_s * max(_rate(rts), 1.0))))
        rng = _scaled_range(ctx, robot)
        robot_moving = _moving_mask(sig.lowdim[robot], rng, win, cfg.idle_frac)
    for cam, cs in sig.cameras.items():
        ts = sig.timestamps[cam]
        fps = _rate(ts) or 30.0
        blank = cs.std < cfg.blank_std
        if int(blank.sum()) >= cfg.blank_min_frames:
            runs = _runs(blank)
            for a, b in runs[:MAX_RUNS_PER_FLAG]:
                flags.append(
                    _flag(
                        "blank_frames",
                        f"{cam}: {b - a} blank frames (mean grey {cs.mean[a]:.0f})",
                        stream=cam,
                        span=(a, b),
                        ts=ts,
                        value=b - a,
                    )
                )
        if robot_moving is not None and cs.motion.size:
            # frame i+1 repeats frame i; compare against robot motion at the same time
            still = cs.motion < cfg.frozen_eps
            rmove = np.interp(ts[1 : 1 + still.size], robot_ts, robot_moving) > 0.5
            min_len = max(2, int(round(cfg.frozen_seconds * fps)))
            long_runs = [(a, b) for a, b in _runs(still) if b - a >= min_len]
            frozen = [(a, b) for a, b in long_runs if rmove[a:b].mean() >= 0.8]
            for a, b in frozen[:MAX_RUNS_PER_FLAG]:
                flags.append(
                    _flag(
                        "frozen_frames",
                        f"{cam}: image frozen for {(b - a) / fps:.2f} s while the robot moves",
                        stream=cam,
                        span=(a, b + 1),
                        ts=ts,
                        value=(b - a) / fps,
                    )
                )
    return flags


def _check_depth(sig: EpisodeSignals, cfg: QualityConfig, metrics: dict[str, float]) -> list[Flag]:
    flags: list[Flag] = []
    for name, ds in sig.depth.items():
        if ds.valid.size == 0:
            continue
        metrics[f"depth_valid_frac.{name}"] = round(float(ds.valid.mean()), 4)
        ts = sig.timestamps[name]
        low = ds.valid < cfg.depth_min_valid
        for a, b in _runs(low)[:MAX_RUNS_PER_FLAG]:
            if b - a < cfg.blank_min_frames:
                continue
            flags.append(
                _flag(
                    "depth_dropout",
                    f"{name}: {b - a} frames with under {cfg.depth_min_valid:.0%} valid depth "
                    f"(lowest {float(np.min(ds.valid[a:b])):.0%})",
                    stream=name,
                    span=(a, b),
                    ts=ts,
                    value=b - a,
                )
            )
    return flags


def _check_desync(
    sig: EpisodeSignals, ctx: DatasetContext, cfg: QualityConfig, metrics: dict[str, float]
) -> list[Flag]:
    flags: list[Flag] = []
    for cam, est in _camera_lags(sig, ctx, cfg).items():
        lag, corr = est.lag_s, est.corr
        metrics[f"camera_lag_s.{cam}"] = round(lag, 4)
        metrics[f"camera_lag_corr.{cam}"] = round(corr, 3)
        if corr < cfg.desync_min_corr or est.edge:
            continue
        usual = ctx.camera_lag.get(cam, 0.0)
        off = abs(lag - usual) > cfg.desync_max_s or abs(lag) > cfg.desync_abs_max_s
        # a real desync is a constant offset: each half of the episode must be off the same way
        off = off and all(
            (h - usual) * (lag - usual) > 0 and abs(h - usual) > cfg.desync_max_s / 2
            for h in est.halves
        )
        # the shift must clearly beat the usual alignment, not just edge past it on noise
        if off and corr - est.corr_at(usual) >= cfg.desync_min_gain:
            flags.append(
                _flag(
                    "camera_desync",
                    f"{cam}: image motion {'lags' if lag > 0 else 'leads'} robot motion by "
                    f"{abs(lag):.2f} s (dataset usual {usual:+.2f} s, correlation "
                    f"{est.corr_at(usual):.2f} there vs {corr:.2f})",
                    stream=cam,
                    value=lag,
                )
            )
    return flags


def _check_motion(
    sig: EpisodeSignals, ctx: DatasetContext, cfg: QualityConfig, metrics: dict[str, float]
) -> list[Flag]:
    robot = _robot_stream(sig, ctx)
    if robot is None:
        return []
    x, ts = sig.lowdim[robot], sig.timestamps[robot]
    if x.shape[0] < 2:
        return []
    fps = _rate(ts) or 30.0
    win = max(1, int(round(cfg.idle_window_s * fps)))
    moving = _moving_mask(x, _scaled_range(ctx, robot), win, cfg.idle_frac)
    idle = ~moving
    idle_frac = float(idle.mean())
    metrics["idle_frac"] = round(idle_frac, 4)
    if idle_frac >= cfg.static_frac:
        return [
            _flag(
                "static_episode",
                f"{robot}: idle for {idle_frac:.0%} of the episode",
                stream=robot,
                span=(0, x.shape[0]),
                ts=ts,
                value=idle_frac,
            )
        ]
    flags: list[Flag] = []
    n = x.shape[0]
    for a, b in _runs(idle):
        if len(flags) >= MAX_RUNS_PER_FLAG:
            break
        secs = (b - a) / fps
        edge = a == 0 or b == n
        if edge and secs >= cfg.idle_edge_seconds:
            where = "start" if a == 0 else "end"
            flags.append(
                _flag(
                    "idle_period",
                    f"{robot}: idle for {secs:.1f} s at the {where}",
                    severity="info",
                    stream=robot,
                    span=(a, b),
                    ts=ts,
                    value=secs,
                )
            )
        elif not edge and secs >= cfg.idle_seconds:
            flags.append(
                _flag(
                    "idle_period",
                    f"{robot}: idle for {secs:.1f} s mid-episode",
                    stream=robot,
                    span=(a, b),
                    ts=ts,
                    value=secs,
                )
            )
    return flags


def _check_spikes(
    sig: EpisodeSignals, ctx: DatasetContext, cfg: QualityConfig, metrics: dict[str, float]
) -> list[Flag]:
    flags: list[Flag] = []
    grippers = set(_gripper_dims(sig, cfg))
    for name, x in sig.lowdim.items():
        kind = sig.kinds[name]
        if kind not in (StreamKind.STATE, StreamKind.ACTION) or name not in ctx.lowdim:
            continue
        if kind is StreamKind.STATE and name != _robot_stream(sig, ctx):
            continue  # velocities, efforts and other sensors are spiky by nature
        if x.shape[0] < 3:
            continue
        st = ctx.lowdim[name]
        rng = _scaled_range(ctx, name)
        thresh = np.maximum(cfg.spike_range_frac * rng, cfg.spike_mult * st.step_p99)
        for d in range(x.shape[1]):
            if (name, d) in grippers:
                thresh[d] = np.inf  # grippers open and close in steps on purpose
        with np.errstate(invalid="ignore"):
            step = np.abs(np.diff(x, axis=0))
        step[~np.isfinite(step)] = 0.0  # non_finite reports these
        over = step / thresh
        # a spike stands out from its neighbours; fast but smooth motion does not
        local = _neighbour_median(step, SPIKE_NEIGHBOURS)
        over[step <= cfg.spike_local_mult * local] = 0.0
        worst = float(np.max(np.nan_to_num(step / rng, nan=0.0), initial=0.0))
        metrics[f"max_step_frac.{name}"] = round(worst, 4)
        spikes = (over > 1.0).any(axis=1)
        check = "action_spike" if kind is StreamKind.ACTION else "velocity_spike"
        names = sig.names.get(name, [])
        for a, b in _runs(spikes)[:MAX_RUNS_PER_FLAG]:
            dims = np.flatnonzero((over[a:b] > 1.0).any(axis=0))
            labels = [names[i] if i < len(names) else str(i) for i in dims[:4]]
            jump = float(np.max(step[a:b][:, dims] / rng[dims]))
            flags.append(
                _flag(
                    check,
                    f"{name}[{', '.join(labels)}]: jumps {jump:.0%} of its range in one step",
                    stream=name,
                    span=(a, b + 1),
                    ts=sig.timestamps[name],
                    value=jump,
                )
            )
    return flags


def _neighbour_median(step: F64, k: int) -> F64:
    """Median of the k steps on each side of every step, excluding the step itself."""
    from numpy.lib.stride_tricks import sliding_window_view

    padded = np.pad(step, ((k, k), (0, 0)), mode="constant", constant_values=np.nan)
    win = sliding_window_view(padded, 2 * k + 1, axis=0)  # (T, D, 2k+1)
    neighbours = np.concatenate([win[..., :k], win[..., k + 1 :]], axis=-1)
    with np.errstate(all="ignore"):
        med = np.nanmedian(neighbours, axis=-1)
    return np.asarray(np.nan_to_num(med, nan=0.0), dtype=np.float64)


def _check_limits(sig: EpisodeSignals, cfg: QualityConfig) -> list[Flag]:
    flags = []
    for name, lim in cfg.limits.items():
        if name not in sig.lowdim:
            continue
        x = sig.lowdim[name]
        lo = np.asarray(lim.get("min", [-np.inf] * x.shape[1]), dtype=np.float64)
        hi = np.asarray(lim.get("max", [np.inf] * x.shape[1]), dtype=np.float64)
        out = (x < lo) | (x > hi)
        if not out.any():
            continue
        names = sig.names.get(name, [])
        for d in np.flatnonzero(out.any(axis=0))[:MAX_RUNS_PER_FLAG]:
            runs = _runs(out[:, d])
            excess = float(np.max(np.maximum(lo[d] - x[:, d], x[:, d] - hi[d])))
            label = names[d] if d < len(names) else str(d)
            flags.append(
                _flag(
                    "joint_limit",
                    f"{name}[{label}]: outside [{lo[d]:g}, {hi[d]:g}] for "
                    f"{int(out[:, d].sum())} samples, by up to {excess:.4g}",
                    stream=name,
                    span=(runs[0][0], runs[-1][1]),
                    ts=sig.timestamps[name],
                    value=excess,
                )
            )
    return flags


def _check_state_health(sig: EpisodeSignals, ctx: DatasetContext, cfg: QualityConfig) -> list[Flag]:
    flags: list[Flag] = []
    robot = _robot_stream(sig, ctx)
    if robot is None or sig.kinds[robot] is not StreamKind.STATE:
        return flags
    x, ts = sig.lowdim[robot], sig.timestamps[robot]
    fps = _rate(ts) or 30.0
    if x.shape[0] < max(3, cfg.min_frames):
        return flags
    rng = ctx.lowdim[robot].range
    grippers = {d for s, d in _gripper_dims(sig, cfg) if s == robot}
    names = sig.names.get(robot, [])
    dead = [
        d for d in range(x.shape[1]) if d not in grippers and rng[d] > 1e-9 and np.ptp(x[:, d]) == 0
    ]
    if dead and len(dead) < x.shape[1]:
        labels = [names[d] if d < len(names) else str(d) for d in dead]
        flags.append(
            _flag(
                "dead_channel",
                f"{robot}[{', '.join(labels[:6])}]: constant for the whole episode",
                stream=robot,
                value=len(dead),
            )
        )
    # state rows repeating exactly while the commanded action keeps changing
    action = next(
        (n for n in sig.lowdim if sig.kinds[n] is StreamKind.ACTION and n in ctx.lowdim), None
    )
    if action is None or sig.lowdim[action].shape[0] != x.shape[0]:
        return flags
    with np.errstate(invalid="ignore"):  # inf - inf: never a repeat; non_finite reports these
        same = (np.diff(x, axis=0) == 0).all(axis=1)
    min_len = max(2, int(round(cfg.frozen_seconds * fps)))
    win = max(1, int(round(cfg.idle_window_s * fps)))
    a_rng = _scaled_range(ctx, action)
    for s_, d in _gripper_dims(sig, cfg):
        if s_ == action:
            a_rng[d] = np.inf  # small gripper commands often sit inside the servo deadband
    act = sig.lowdim[action]
    disp = np.zeros(act.shape[0])
    if act.shape[0] > win:
        disp[: act.shape[0] - win] = np.nanmax(np.abs(act[win:] - act[:-win]) / a_rng, axis=1)
    for a, b in _runs(same):
        # the action must keep moving clearly through most of the run, not just at its end
        if b - a < min_len or b - a <= win:
            continue
        if (disp[a : b + 1 - win] > 5 * cfg.idle_frac).mean() < 0.5:
            continue
        flags.append(
            _flag(
                "frozen_state",
                f"{robot}: readings repeat for {(b - a) / fps:.2f} s while {action} keeps moving",
                stream=robot,
                span=(a, b + 1),
                ts=ts,
                value=(b - a) / fps,
            )
        )
        if len(flags) >= MAX_RUNS_PER_FLAG:
            break
    return flags


def _check_gripper(sig: EpisodeSignals, ctx: DatasetContext, cfg: QualityConfig) -> list[Flag]:
    flags = []
    dims = _gripper_dims(sig, cfg)
    # prefer measured grippers; fall back to commanded ones
    state_dims = [(s, d) for s, d in dims if sig.kinds[s] is StreamKind.STATE]
    for stream, d in state_dims or dims:
        if stream not in ctx.lowdim or d >= sig.lowdim[stream].shape[1]:
            continue
        rng = float(ctx.lowdim[stream].range[d])
        if rng <= 1e-9:
            continue
        moved = float(np.nan_to_num(np.ptp(sig.lowdim[stream][:, d]))) / rng
        if moved < cfg.gripper_frac:
            names = sig.names.get(stream, [])
            label = names[d] if d < len(names) else str(d)
            flags.append(
                _flag(
                    "gripper_never_actuates",
                    f"{stream}[{label}]: moves only {moved:.0%} of its range",
                    stream=stream,
                    value=moved,
                )
            )
    return flags


def check_episode(sig: EpisodeSignals, ctx: DatasetContext, config: QualityConfig) -> EpisodeResult:
    """Run every check on one episode."""
    res = EpisodeResult(
        position=sig.position,
        index=sig.index,
        length=sig.length,
        duration_s=round(sig.duration_s, 4),
        task=sig.task,
    )
    m = res.metrics
    res.flags += _check_non_finite(sig)
    res.flags += _check_length(sig, ctx, config)
    res.flags += _check_streams_and_timestamps(sig, config)
    res.flags += _check_cameras(sig, ctx, config)
    res.flags += _check_depth(sig, config, m)
    res.flags += _check_desync(sig, ctx, config, m)
    res.flags += _check_motion(sig, ctx, config, m)
    res.flags += _check_spikes(sig, ctx, config, m)
    res.flags += _check_limits(sig, config)
    res.flags += _check_state_health(sig, ctx, config)
    res.flags += _check_gripper(sig, ctx, config)
    return res


def check_signals(
    signals: Sequence[EpisodeSignals], config: QualityConfig | None = None
) -> list[EpisodeResult]:
    """Check a whole dataset's worth of episode signals."""
    config = config or QualityConfig()
    ctx = DatasetContext.build(signals, config)
    return [check_episode(s, ctx, config) for s in signals]

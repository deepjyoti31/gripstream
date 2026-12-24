"""Depth images and point clouds: units, 16-bit storage, back-projection and sampling.

Depth streams (`StreamKind.DEPTH`) hold one `(H, W)` image per sample, as integers (uint16
millimetres from most RGB-D cameras, ROS `16UC1`) or floats (ROS `32FC1` and simulators use
metres; some datasets store float millimetres). Every depth stream has a unit, the metres per
value as read, kept in the manifest (`depth_unit`): readers set it when the source says
(ROS encodings), otherwise integers default to 1 mm and floats are guessed from their values
(a median above 30 means millimetres, else metres).

Packing stores depth as 16-bit FFV1 frames, a chunk (about one second) at a time:

- integer depth in 0..65535 is stored as is and reads back bit-exact;
- float depth goes through a value table when it can: the chunk's distinct values, sorted,
  with every pixel stored as its position in the table. This is bit-exact, and depth computed
  from disparity (Kinect, structured light, stereo) has only a few hundred distinct values, so
  the positions compress better than the values. Integer depth whose chunk uses at most half
  of the values in its range takes a table too, and so does integer depth outside 0..65535
  (else it stays bit-exact through zstd);
- float depth with more than 65535 distinct values in a chunk (continuous depth, for example
  after resizing), or when `depth_resolution` is asked for, is stored as integer multiples of
  a step (`depth_step`, in the stream's own units): the coarsest of 1 cm, 1 mm, 0.5 mm,
  0.25 mm, 0.2 mm, 0.125 mm and 0.1 mm that reproduces the first samples exactly, else 1 mm.
  The error is at most half a step; the largest over the episode is stored in the shard
  footer (`depth_max_error`, metres).

Invalid pixels (0 for integers; NaN, inf or <= 0 for floats) are stored as 0 in stepped
chunks. Float depth reads back with NaN there if the source used NaN, else 0. Tables keep
every value except NaN payloads.

Point clouds are either stored as fixed-size `(T, N, C)` streams (`StreamKind.POINTS`, x, y, z
first) or built from depth and camera intrinsics when samples are loaded (`PointCloudSpec`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "DEFAULT_RESOLUTION",
    "DEFAULT_UNIT",
    "EXACT_RESOLUTIONS",
    "MAX_TABLE",
    "TABLE_PROBE",
    "Intrinsics",
    "PointCloudSpec",
    "Quantized",
    "as_depth",
    "backproject",
    "colorize",
    "depth_in_metres",
    "depth_range",
    "depth_to_cloud",
    "dequantize",
    "farthest_point_sample",
    "find_exact_step",
    "from_table",
    "guess_unit",
    "quantize",
    "value_table",
]

DEFAULT_UNIT = 0.001  # metres per value of integer depth: 1 mm, the RealSense and Kinect unit
DEFAULT_RESOLUTION = 0.001  # metres per stored step of float depth when none is exact
MAX_STEP = 65535
# Resolutions (metres per step) tried, coarsest first, to store float depth without loss.
EXACT_RESOLUTIONS = (0.01, 0.001, 0.0005, 0.00025, 0.0002, 0.000125, 0.0001)
MM_GUESS = 30.0  # float depth with a larger median value is taken to be in millimetres
MAX_TABLE = 65535  # distinct values a value table holds (stored index 0 is NaN)
TABLE_PROBE = 16384  # float depth with more distinct values in its first frame is continuous

F32 = npt.NDArray[np.float32]


def _divisor(step: float) -> float | None:
    """1/step when it is a whole number (mm in metres, TUM's 1/5000 m), else None."""
    inv = 1.0 / step
    r = round(inv)
    return float(r) if r > 0 and abs(inv - r) < 1e-6 * r else None


def scale_values(q: npt.NDArray[Any], step: float) -> npt.NDArray[np.float64]:
    """`q * step` in float64, computed as `q / (1 / step)` when 1/step is a whole number so
    that values like 0.2 mm steps come out as the nearest float, as a source would compute
    them."""
    div = _divisor(step)
    q64 = np.asarray(q, dtype=np.float64)
    return q64 / div if div is not None else q64 * step


def guess_unit(arr: npt.NDArray[Any]) -> float:
    """Metres per value for depth whose source does not say: integers are millimetres; floats
    are millimetres if their median valid value is above `MM_GUESS`, else metres."""
    a = np.asarray(arr)
    if a.dtype.kind in "iu":
        return DEFAULT_UNIT
    sample = a[:: max(1, a.shape[0] // 8)] if a.ndim else a
    v = sample[np.isfinite(sample) & (sample > 0)]
    if v.size == 0:
        return 1.0
    return DEFAULT_UNIT if float(np.median(v)) > MM_GUESS else 1.0


def dequantize(
    q: npt.NDArray[np.uint16], step: float, dtype: str, invalid: str = "zero"
) -> npt.NDArray[Any]:
    """Stored uint16 steps back to the source dtype (see `quantize`)."""
    dt = np.dtype(dtype)
    if dt.kind in "iu":
        return np.asarray(q).astype(dt)
    out = scale_values(q, step).astype(dt)
    if invalid == "nan":
        out[np.asarray(q) == 0] = np.nan
    return out


@dataclass
class Quantized:
    """Depth as stored: uint16 steps plus what is needed to read it back."""

    data: npt.NDArray[np.uint16]
    step: float  # source units per stored step (1 for integer depth)
    invalid: str  # "zero" or "nan": what invalid pixels read back as (float sources)
    max_error: float  # in source units; 0.0 when every valid pixel reads back exactly
    exact: bool  # the source reads back bit-exact (NaN equal to NaN)


def fits_uint16(arr: npt.NDArray[Any]) -> bool:
    """True when integer depth can be stored in 16 bits without change."""
    if arr.dtype.kind not in "iu":
        return False
    if arr.size == 0:
        return True
    return int(arr.min()) >= 0 and int(arr.max()) <= MAX_STEP


def _exact_at(v64: npt.NDArray[np.float64], step: float, dtype: Any, v: Any) -> bool:
    div = _divisor(step)
    q = np.rint(v64 * div if div is not None else v64 / step)
    if q.max() > MAX_STEP or q.min() < 1:
        return False
    return bool(np.array_equal(scale_values(q, step).astype(dtype), v))


def _valid_values(arr: npt.NDArray[Any]) -> npt.NDArray[Any]:
    a = np.asarray(arr)
    out: npt.NDArray[Any] = a[np.isfinite(a) & (a > 0)]
    return out


def find_exact_step(arr: npt.NDArray[Any], unit: float = 1.0) -> float | None:
    """The coarsest step (source units) from `EXACT_RESOLUTIONS` that stores float depth
    without loss, or None."""
    v = _valid_values(arr)
    if v.size == 0:
        return None
    v64 = v.astype(np.float64)
    for res in EXACT_RESOLUTIONS:
        if _exact_at(v64, res / unit, v.dtype, v):
            return res / unit
    return None


def is_exact(arr: npt.NDArray[Any], step: float) -> bool:
    """True when every valid value of float depth is a whole number of `step`s (<= 65535)."""
    v = _valid_values(arr)
    return v.size == 0 or _exact_at(v.astype(np.float64), step, v.dtype, v)


def distinct_count(arr: npt.NDArray[Any]) -> int:
    """Number of distinct values, NaN left out (integers in 0..65535 counted in linear time)."""
    a = np.asarray(arr).ravel()
    if a.dtype.kind in "iu" and fits_uint16(a):
        return int(np.count_nonzero(np.bincount(a.astype(np.uint16), minlength=1)))
    if a.dtype.kind == "f":
        a = a[~np.isnan(a)]
    return int(np.unique(a).size)


def value_table(
    chunk: npt.NDArray[Any],
) -> tuple[npt.NDArray[Any], npt.NDArray[np.uint16]] | None:
    """Lossless 16-bit form of depth with at most `MAX_TABLE` distinct values.

    Returns `(table, positions)`: the distinct values sorted by value (so a smooth surface
    stays smooth for FFV1's predictor), and per pixel 1 + its value's position, or 0 for NaN.
    Floats are told apart by their bits, so -0.0 and 0.0 both come back. None when there are
    more distinct values.
    """
    a = np.ascontiguousarray(chunk)
    if a.dtype.kind == "f":
        bits = a.view(f"u{a.dtype.itemsize}")
        nan = np.isnan(a)
        has_nan = bool(nan.any())
        ub = np.unique(bits[~nan] if has_nan else bits)
        if ub.size > MAX_TABLE:
            return None
        vals = ub.view(a.dtype)
        order = np.argsort(vals, kind="stable")
        rank = np.empty(order.size, dtype=np.int64)
        rank[order] = np.arange(order.size)
        if ub.size == 0:
            return vals, np.zeros(a.shape, dtype=np.uint16)
        pos = np.minimum(np.searchsorted(ub, bits), ub.size - 1)
        idx = (rank[pos] + 1).astype(np.uint16)
        if has_nan:
            idx[nan] = 0
        return vals[order], idx
    if a.dtype.kind not in "iu":
        raise ValueError(f"depth must be integer or float, got {a.dtype}")
    table = np.unique(a)
    if table.size > MAX_TABLE:
        return None
    return table, (np.searchsorted(table, a) + 1).astype(np.uint16)


def from_table(q: npt.NDArray[np.uint16], table: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Positions written by `value_table` back to values (0 reads as NaN, or 0 for integers)."""
    first = np.array([np.nan if table.dtype.kind == "f" else 0], dtype=table.dtype)
    out: npt.NDArray[Any] = np.concatenate([first, table])[np.asarray(q)]
    return out


def quantize(
    arr: npt.NDArray[Any], step: float | None = None, unit: float = 1.0, block: int = 32
) -> Quantized:
    """Depth `(T, ...)` to uint16 steps, `block` samples at a time to bound memory.

    Integer input must fit in 0..65535 (check with `fits_uint16`) and is stored as is. Float
    input in `unit` metres per value is stored in multiples of `step` (source units; default:
    `find_exact_step` on the first 64 samples, else 1 mm). The error is at most half a step,
    except for depths beyond 65535 steps, which are clipped. Depths below half a step become
    invalid (0), like other non-positive values.
    """
    a = np.asarray(arr)
    if a.dtype.kind in "iu":
        if not fits_uint16(a):
            raise ValueError("integer depth outside 0..65535 cannot be stored in 16 bits")
        return Quantized(a.astype(np.uint16), 1.0, "zero", 0.0, True)
    if a.dtype.kind != "f":
        raise ValueError(f"depth must be integer or float, got {a.dtype}")
    if step is None:
        step = find_exact_step(a[:64], unit) or DEFAULT_RESOLUTION / unit
    n = a.shape[0] if a.ndim else 1
    flat = a.reshape(n, -1) if a.ndim else a.reshape(1, 1)
    invalid = "zero"
    for start in range(0, n, block):
        if np.isnan(flat[start : start + block]).any():
            invalid = "nan"
            break
    div = _divisor(step)
    q = np.zeros(flat.shape, dtype=np.uint16)
    err, exact = 0.0, True
    for start in range(0, n, block):
        part = flat[start : start + block]
        valid = np.isfinite(part) & (part > 0)
        p64 = part.astype(np.float64)
        scaled = p64 * div if div is not None else p64 / step
        qp = np.where(valid, np.clip(np.rint(np.nan_to_num(scaled)), 0, MAX_STEP), 0)
        q[start : start + block] = qp.astype(np.uint16)
        back = dequantize(q[start : start + block], step, str(a.dtype), invalid)
        if valid.any():
            got = np.where(qp > 0, back.astype(np.float64), 0.0)
            err = max(err, float(np.max(np.abs(got[valid] - p64[valid]))))
        exact = exact and bool(np.array_equal(back, part, equal_nan=True))
    return Quantized(q.reshape(a.shape), float(step), invalid, err, exact)


def as_depth(raw: Any) -> npt.NDArray[Any]:
    """Depth samples as (T, H, W): drops a trailing channel axis of 1, keeps the dtype
    (floats become float32)."""
    arr = np.asarray(raw)
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.dtype.kind == "f" and arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    return arr


def same_unit(a: float | None, b: float | None) -> bool:
    """Whether two depth units agree (None, a unit nobody stated, agrees with any)."""
    return a is None or b is None or math.isclose(float(a), float(b), rel_tol=1e-6)


def depth_in_metres(
    data: npt.NDArray[Any], unit: float | None, out_dtype: Any = np.float32
) -> npt.NDArray[Any]:
    """Depth samples as metres with invalid pixels set to 0 (what networks expect).

    `unit` is the stream's metres per value (`depth_unit` in the manifest); None means 1 mm
    for integers and metres for floats.
    """
    a = np.asarray(data)
    if unit is None:
        unit = DEFAULT_UNIT if a.dtype.kind in "iu" else 1.0
    m = scale_values(a, unit) if unit != 1.0 else a.astype(np.float64, copy=False)
    m = np.where(np.isfinite(m) & (m > 0), m, 0.0)
    return m.astype(out_dtype)


# -- camera model ---------------------------------------------------------------------------


@dataclass
class Intrinsics:
    """Pinhole intrinsics in pixels, for an image of `width` x `height`.

    Pixel (u, v) = (column, row) has its centre at (u, v), as in OpenCV and ROS `CameraInfo`.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int | None = None
    height: int | None = None

    @classmethod
    def from_k(
        cls, k: Sequence[float], width: int | None = None, height: int | None = None
    ) -> Intrinsics:
        """From a row-major 3x3 camera matrix (ROS `CameraInfo.k`)."""
        kk = [float(x) for x in k]
        return cls(kk[0], kk[4], kk[2], kk[5], width, height)

    @classmethod
    def from_any(cls, value: Any) -> Intrinsics:
        """From an `Intrinsics`, a dict with fx, fy, cx, cy, or a sequence (fx, fy, cx, cy)."""
        if isinstance(value, Intrinsics):
            return value
        if isinstance(value, dict):
            return cls(
                float(value["fx"]),
                float(value["fy"]),
                float(value["cx"]),
                float(value["cy"]),
                int(value["width"]) if value.get("width") is not None else None,
                int(value["height"]) if value.get("height") is not None else None,
            )
        fx, fy, cx, cy = (float(x) for x in value)
        return cls(fx, fy, cx, cy)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy}
        if self.width is not None and self.height is not None:
            d.update({"width": self.width, "height": self.height})
        return d

    def scaled(self, height: int, width: int) -> Intrinsics:
        """The same camera for an image resized to `height` x `width` (pixel centres kept)."""
        if self.width is None or self.height is None:
            return self
        sx, sy = width / self.width, height / self.height
        return Intrinsics(
            self.fx * sx,
            self.fy * sy,
            (self.cx + 0.5) * sx - 0.5,
            (self.cy + 0.5) * sy - 0.5,
            width,
            height,
        )


def episode_intrinsics(
    streams: dict[str, dict[str, Any]], own: dict[str, Any]
) -> dict[str, dict[str, Any] | None]:
    """What an episode's own entry says about intrinsics, next to its dataset's stream table.

    `streams` is that table, whose entries have the intrinsics of the first episode, and `own` has
    those of this one, by stream. Returns the ones that differ, with None for a stream that has
    some in the table but none in this episode: it must not pass for the first one's camera."""
    out: dict[str, dict[str, Any] | None] = {}
    for name, entry in streams.items():
        got = own.get(name) or None
        if got != (entry.get("intrinsics") or None):
            out[name] = None if got is None else dict(got)
    return out


def backproject(
    depth_m: npt.NDArray[Any], intr: Intrinsics, stride: int = 1
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.intp]]:
    """Valid pixels of a metric depth image to camera-frame points.

    Returns `(points (N, 3), flat pixel indices (N,))`; x right, y down, z forward (the
    optical frame). `stride` keeps every n-th row and column.
    """
    d = np.asarray(depth_m, dtype=np.float64)
    h, w = d.shape
    rows = np.arange(0, h, stride)
    cols = np.arange(0, w, stride)
    sub = d[np.ix_(rows, cols)]
    valid = np.isfinite(sub) & (sub > 0)
    r, c = np.nonzero(valid)
    z = sub[r, c]
    v = rows[r].astype(np.float64)
    u = cols[c].astype(np.float64)
    pts = np.stack([(u - intr.cx) * z / intr.fx, (v - intr.cy) * z / intr.fy, z], axis=1)
    return pts, rows[r] * w + cols[c]


def farthest_point_sample(points: npt.NDArray[Any], k: int, start: int = 0) -> npt.NDArray[np.intp]:
    """Indices of `k` points picked by iterative farthest-point sampling (xyz only).

    Coordinates are kept as separate float32 arrays and every step works in place: about 13 ms
    for 1024 of 8192 points, seven times faster than the plain `(n, 3)` form.
    """
    p = np.asarray(points)[:, :3]
    n = p.shape[0]
    if k >= n:
        return np.arange(n)
    x, y, z = (np.ascontiguousarray(p[:, i], dtype=np.float32) for i in range(3))
    out = np.empty(k, dtype=np.intp)
    dist = np.full(n, np.inf, dtype=np.float32)
    d = np.empty(n, dtype=np.float32)
    t = np.empty(n, dtype=np.float32)
    cur = start % n
    for i in range(k):
        out[i] = cur
        np.subtract(x, x[cur], out=d)
        np.multiply(d, d, out=d)
        np.subtract(y, y[cur], out=t)
        np.multiply(t, t, out=t)
        np.add(d, t, out=d)
        np.subtract(z, z[cur], out=t)
        np.multiply(t, t, out=t)
        np.add(d, t, out=d)
        np.minimum(dist, d, out=dist)
        cur = int(np.argmax(dist))
    return out


@dataclass
class PointCloudSpec:
    """How the loader turns a depth stream into a fixed-size point cloud per sample.

    depth:      the depth stream
    num_points: points per sample; clouds with fewer valid points repeat points to fill up
                and mark the repeats in `<name>_is_pad`
    rgb:        a camera stream of the same size and registered to the depth image: adds
                r, g, b in [0, 1] as channels 3 to 5
    intrinsics: (fx, fy, cx, cy), a dict or `Intrinsics`, used for every episode; default: each
                episode's own, from the manifest (ROS `CameraInfo`)
    transform:  4x4 camera-to-target matrix (for example camera to robot base)
    bounds:     ((xmin, ymin, zmin), (xmax, ymax, zmax)) crop, applied after `transform`
    max_depth:  drop points farther than this many metres from the camera
    sampling:   "fps" (farthest-point sampling, as in DP3), "random" or "uniform" (evenly
                spaced over the valid pixels; deterministic and fastest)
    presample:  for "fps", first pick this many points at random (keeps FPS fast)
    stride:     back-project every n-th row and column only
    seed:       sampling is seeded with (seed, sample index), so a sample is reproducible
    """

    depth: str
    num_points: int = 1024
    rgb: str | None = None
    intrinsics: Any = None
    transform: Any = None
    bounds: Any = None
    max_depth: float | None = None
    sampling: str = "fps"
    presample: int = 8192
    stride: int = 1
    seed: int = 0
    _intr: Intrinsics | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.sampling not in ("fps", "random", "uniform"):
            raise ValueError("sampling must be 'fps', 'random' or 'uniform'")
        if self.num_points < 1:
            raise ValueError("num_points must be at least 1")
        if self.intrinsics is not None:
            self._intr = Intrinsics.from_any(self.intrinsics)
        if self.transform is not None:
            t = np.asarray(self.transform, dtype=np.float64)
            if t.shape != (4, 4):
                raise ValueError("transform must be a 4x4 matrix")
            self.transform = t
        if self.bounds is not None:
            b = np.asarray(self.bounds, dtype=np.float64)
            if b.shape != (2, 3):
                raise ValueError("bounds must be ((xmin, ymin, zmin), (xmax, ymax, zmax))")
            self.bounds = b

    @property
    def channels(self) -> int:
        return 6 if self.rgb else 3


def depth_to_cloud(
    depth_m: npt.NDArray[Any],
    spec: PointCloudSpec,
    intr: Intrinsics,
    rgb: npt.NDArray[np.uint8] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[F32, npt.NDArray[np.bool_]]:
    """One fixed-size cloud `(num_points, 3 or 6)` and its padding mask, from metric depth."""
    rng = rng or np.random.default_rng(spec.seed)
    h, w = depth_m.shape
    if intr.width is not None and intr.height is not None and (intr.width, intr.height) != (w, h):
        intr = intr.scaled(h, w)
    pts, pix = backproject(depth_m, intr, spec.stride)
    if spec.max_depth is not None:
        keep = pts[:, 2] <= spec.max_depth
        pts, pix = pts[keep], pix[keep]
    if spec.transform is not None:
        t = spec.transform
        pts = pts @ t[:3, :3].T + t[:3, 3]
    if spec.bounds is not None:
        lo, hi = spec.bounds
        keep = np.all((pts >= lo) & (pts <= hi), axis=1)
        pts, pix = pts[keep], pix[keep]
    channels = spec.channels
    k = spec.num_points
    out = np.zeros((k, channels), dtype=np.float32)
    pad = np.ones(k, dtype=np.bool_)
    n = pts.shape[0]
    if n == 0:
        return out, pad
    if n > k:
        if spec.sampling == "uniform":
            idx = np.linspace(0, n - 1, k).round().astype(np.intp)
        elif spec.sampling == "random":
            idx = np.sort(rng.choice(n, size=k, replace=False))
        else:
            cand: npt.NDArray[Any] = np.arange(n)
            if n > spec.presample:
                cand = np.sort(rng.choice(n, size=spec.presample, replace=False))
            start = int(rng.integers(cand.size))
            idx = cand[farthest_point_sample(pts[cand], k, start)]
        pad[:] = False
    else:
        fill = rng.choice(n, size=k - n, replace=True) if k > n else np.zeros(0, np.intp)
        idx = np.concatenate([np.arange(n), fill]).astype(np.intp)
        pad[:n] = False
    out[:, :3] = pts[idx]
    if rgb is not None and channels == 6:
        flat = np.asarray(rgb).reshape(-1, rgb.shape[-1])
        out[:, 3:6] = flat[pix[idx], :3].astype(np.float32) / 255.0
    return out, pad


# -- display --------------------------------------------------------------------------------

# Turbo colour map (Google, Apache-2.0), as the polynomial fit published with it.
_TURBO_R = (0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943)
_TURBO_G = (0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604)
_TURBO_B = (0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973)


def _turbo_lut() -> npt.NDArray[np.uint8]:
    x = np.linspace(0.0, 1.0, 256)
    chans = []
    for coef in (_TURBO_R, _TURBO_G, _TURBO_B):
        v = sum(c * x**i for i, c in enumerate(coef))
        chans.append(np.clip(v, 0.0, 1.0))
    return np.round(np.stack(chans, axis=1) * 255).astype(np.uint8)


TURBO = _turbo_lut()


def colorize(
    depth_m: npt.NDArray[Any], lo: float, hi: float, lut: npt.NDArray[np.uint8] = TURBO
) -> npt.NDArray[np.uint8]:
    """Metric depth `(..., H, W)` to RGB `(..., H, W, 3)`: near is blue, far is red, invalid
    black."""
    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0)
    span = max(hi - lo, 1e-6)
    idx = np.clip((np.nan_to_num(d) - lo) / span * 255.0, 0, 255).astype(np.uint8)
    rgb = lut[idx]
    rgb[~valid] = 0
    return rgb


def depth_range(depth_m: npt.NDArray[Any]) -> tuple[float, float]:
    """1st and 99th percentile of valid metric depth (for a stable colour scale)."""
    d = np.asarray(depth_m, dtype=np.float32)
    v = d[np.isfinite(d) & (d > 0)]
    if v.size == 0:
        return 0.0, 1.0
    if v.size > 200_000:
        v = v[:: v.size // 200_000]
    lo, hi = np.percentile(v, [1, 99])
    return float(lo), float(max(hi, lo + 1e-3))

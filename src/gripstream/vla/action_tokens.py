"""Action tokenizers for vision-language-action models, fitted per dataset and saved with it.

Two kinds, both working on action chunks of shape (T, D) (T steps, D action dimensions) in the
units the dataset stores, after scaling each dimension to [-1, 1] with bounds fitted on the
data (1st and 99th percentile by default, as OpenVLA and pi0-FAST do):

- `BinTokenizer` (RT-2 and OpenVLA style): every value becomes one of `n_bins` uniform bins
  per dimension, T x D tokens per chunk. Values inside the bounds come back within half a bin;
  values outside are clipped to the bounds.
- `FastTokenizer` (FAST, as used by pi0-FAST; Pertsch et al. 2025): a DCT along time per
  dimension, the coefficients scaled by `scale` and rounded to integers, flattened
  frequency-major (every dimension's lowest frequency first), then compressed with byte-pair
  encoding trained on the dataset. Smooth chunks need far fewer tokens than T x D; the
  rounding sets the error (`scale` higher: smaller error, more tokens).

    from gripstream.vla import FastTokenizer, action_chunks, save_tokenizer

    chunks = action_chunks("data/so101_gsx", horizon=50)          # (N, 50, 6)
    tok = FastTokenizer.fit(chunks, scale=10, vocab_size=1024)
    ids = tok.encode(chunks[:4])                                   # 4 lists of token ids
    back = tok.decode(ids)                                         # (4, 50, 6)
    save_tokenizer(tok, "data/so101_gsx")                          # action_tokenizers.json

To fit one tokenizer for several robots, fit it on chunks in an M36 shared layout
(`action_chunks` of `SharedSpaceDataset`s, or `chunks_from_dataset` of a mixture of them) and
save it with each dataset under the layout's name.

FAST's byte-pair encoding uses the Rust `tokenizers` package (`pip install
'gripstream[vla]'`); binning needs only numpy.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
SIDECAR = "action_tokenizers.json"
BOUNDS = ("quantile", "minmax")
_CHAR0 = 0x100  # integer v is stored as chr(_CHAR0 + v): clear of whitespace and controls


# -- bounds and DCT ----------------------------------------------------------------------------


@dataclass
class Bounds:
    """Per-dimension low and high that map to -1 and 1 (constant dimensions map to 0)."""

    low: F64
    high: F64

    @classmethod
    def fit(cls, values: npt.ArrayLike, how: str = "quantile") -> Bounds:
        v = np.asarray(values, dtype=np.float64)
        v = v.reshape(-1, v.shape[-1])
        if how == "quantile":
            low, high = np.percentile(v, 1, axis=0), np.percentile(v, 99, axis=0)
        elif how == "minmax":
            low, high = v.min(axis=0), v.max(axis=0)
        else:
            raise ValueError(f"bounds must be one of {BOUNDS}")
        return cls(np.asarray(low, np.float64), np.asarray(high, np.float64))

    @classmethod
    def from_stats(cls, stats: Mapping[str, Any]) -> Bounds:
        """From a `norm_stats.json` entry: 1st and 99th percentiles (else min and max)."""
        lo = stats.get("p01", stats.get("q01", stats["min"]))
        hi = stats.get("p99", stats.get("q99", stats["max"]))
        return cls(np.asarray(lo, np.float64), np.asarray(hi, np.float64))

    @property
    def dim(self) -> int:
        return int(self.low.shape[0])

    def _span(self) -> F64:
        span = self.high - self.low
        return np.where(span > 0, span, 1.0)

    def normalize(self, x: npt.ArrayLike) -> F64:
        a = np.asarray(x, dtype=np.float64)
        out = 2.0 * (a - self.low) / self._span() - 1.0
        return np.where(self.high > self.low, out, 0.0)

    def unnormalize(self, z: npt.ArrayLike) -> F64:
        a = np.asarray(z, dtype=np.float64)
        out = (a + 1.0) / 2.0 * self._span() + self.low
        return np.where(self.high > self.low, out, self.low)

    def to_dict(self) -> dict[str, Any]:
        return {"low": self.low.tolist(), "high": self.high.tolist()}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Bounds:
        return cls(np.asarray(d["low"], np.float64), np.asarray(d["high"], np.float64))


def dct_matrix(n: int) -> F64:
    """Orthonormal DCT-II matrix: `C @ x` is `scipy.fft.dct(x, axis=0, norm="ortho")`."""
    k = np.arange(n)[:, None]
    t = np.arange(n)[None, :]
    c = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * t + 1) * k / (2 * n))
    c[0] /= np.sqrt(2.0)
    return np.asarray(c, dtype=np.float64)


# -- tokenizers --------------------------------------------------------------------------------


class ActionTokenizer(ABC):
    """Turns action chunks (T, D) into token ids and back. Token ids run from 0 to
    `vocab_size - 1`; map them into a language model's vocabulary with `gripstream.vla.prompts`."""

    kind: str = ""

    def __init__(self, bounds: Bounds, horizon: int | None) -> None:
        self.bounds = bounds
        self.horizon = horizon

    @property
    def dim(self) -> int:
        return self.bounds.dim

    @property
    @abstractmethod
    def vocab_size(self) -> int: ...

    @abstractmethod
    def encode(self, actions: npt.ArrayLike) -> list[list[int]]:
        """Token ids of each chunk: `actions` is (T, D) or (B, T, D)."""

    @abstractmethod
    def decode(self, tokens: Sequence[Sequence[int]], horizon: int | None = None) -> F64:
        """Chunks (B, T, D) from token ids, in the dataset's units. Malformed sequences (as a
        model may generate) are cut or padded rather than refused; see `last_valid`."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]: ...

    def _batch(self, actions: npt.ArrayLike) -> F64:
        a = np.asarray(actions, dtype=np.float64)
        if a.ndim == 2:
            a = a[None]
        if a.ndim != 3 or a.shape[-1] != self.dim:
            raise ValueError(
                f"expected (T, {self.dim}) or (B, T, {self.dim}) actions, got {a.shape}"
            )
        return a

    def max_tokens(self, horizon: int | None = None) -> int | None:
        """Longest token sequence for one chunk, when it is fixed (None: data dependent)."""
        return None


class BinTokenizer(ActionTokenizer):
    """Uniform bins per dimension over the fitted bounds: one token per value, T x D tokens
    per chunk (time-major: step 0's dimensions first). Decodes to bin centres."""

    kind = "bin"

    def __init__(self, bounds: Bounds, n_bins: int = 256, horizon: int | None = None) -> None:
        super().__init__(bounds, horizon)
        if n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        self.n_bins = int(n_bins)
        self.last_valid: list[bool] = []

    @classmethod
    def fit(
        cls,
        actions: npt.ArrayLike,
        n_bins: int = 256,
        bounds: str = "quantile",
        horizon: int | None = None,
    ) -> BinTokenizer:
        """Fit bounds on actions of any shape (..., D)."""
        return cls(Bounds.fit(actions, bounds), n_bins, horizon)

    @property
    def vocab_size(self) -> int:
        return self.n_bins

    @property
    def bin_width(self) -> F64:
        """Bin width per dimension in the dataset's units."""
        return np.asarray((self.bounds.high - self.bounds.low) / self.n_bins, np.float64)

    def digitize(self, actions: npt.ArrayLike) -> npt.NDArray[np.int64]:
        """Bin index of every value, same shape as `actions`."""
        z = np.clip(self.bounds.normalize(actions), -1.0, 1.0)
        b = np.floor((z + 1.0) / 2.0 * self.n_bins).astype(np.int64)
        return np.minimum(b, self.n_bins - 1)

    def centers(self, bins: npt.ArrayLike) -> F64:
        b = np.clip(np.asarray(bins, dtype=np.float64), 0, self.n_bins - 1)
        return self.bounds.unnormalize((b + 0.5) / self.n_bins * 2.0 - 1.0)

    def encode(self, actions: npt.ArrayLike) -> list[list[int]]:
        a = self._batch(actions)
        return [row.reshape(-1).tolist() for row in self.digitize(a)]

    def decode(self, tokens: Sequence[Sequence[int]], horizon: int | None = None) -> F64:
        d = self.dim
        t = horizon or self.horizon
        out, self.last_valid = [], []
        for seq in tokens:
            ids = np.asarray(list(seq), dtype=np.int64)
            steps = t if t is not None else max(1, len(ids) // d)
            want = steps * d
            ok = len(ids) == want and bool(((ids >= 0) & (ids < self.n_bins)).all())
            self.last_valid.append(ok)
            ids = np.clip(ids[:want], 0, self.n_bins - 1)
            if len(ids) < want:  # repeat the last full step, else the middle bin
                fill = ids[-d:] if len(ids) >= d else np.full(d, self.n_bins // 2)
                reps = math.ceil((want - len(ids)) / d)
                ids = np.concatenate([ids, np.tile(fill, reps)])[:want]
            out.append(self.centers(ids.reshape(steps, d)))
        return np.stack(out) if out else np.zeros((0, t or 0, d))

    def max_tokens(self, horizon: int | None = None) -> int | None:
        t = horizon or self.horizon
        return None if t is None else t * self.dim

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "n_bins": self.n_bins,
            "horizon": self.horizon,
            "bounds": self.bounds.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BinTokenizer:
        return cls(Bounds.from_dict(d["bounds"]), int(d["n_bins"]), d.get("horizon"))


def _tokenizers() -> Any:
    try:
        import tokenizers
    except ImportError as e:  # pragma: no cover
        raise ImportError("FastTokenizer needs `tokenizers`: pip install 'gripstream[vla]'") from e
    return tokenizers


class FastTokenizer(ActionTokenizer):
    """FAST: DCT per dimension over the chunk, scale and round, byte-pair encode.

    Chunks are normalised to [-1, 1] with the fitted bounds first (not clipped), so `scale`
    has the same meaning on every dataset: the rounding step of a DCT coefficient is
    1 / scale in normalised units. `horizon` is fixed at fit time (the DCT length).
    """

    kind = "fast"

    def __init__(
        self,
        bounds: Bounds,
        horizon: int,
        scale: float,
        min_coef: int,
        max_coef: int,
        bpe_json: str,
    ) -> None:
        super().__init__(bounds, horizon)
        self.scale = float(scale)
        self.min_coef = int(min_coef)
        self.max_coef = int(max_coef)
        self.bpe_json = bpe_json
        self._bpe: Any = None
        self._c = dct_matrix(horizon)
        self.last_valid: list[bool] = []

    # -- fitting -------------------------------------------------------------------------------

    @classmethod
    def fit(
        cls,
        chunks: npt.ArrayLike,
        scale: float = 10.0,
        vocab_size: int = 1024,
        bounds: str | Bounds = "quantile",
        min_frequency: int = 2,
    ) -> FastTokenizer:
        """Fit bounds and the byte-pair vocabulary on chunks (N, T, D)."""
        tk = _tokenizers()
        a = np.asarray(chunks, dtype=np.float64)
        if a.ndim != 3:
            raise ValueError(f"chunks must be (N, T, D), got {a.shape}")
        b = bounds if isinstance(bounds, Bounds) else Bounds.fit(a, bounds)
        horizon = int(a.shape[1])
        coefs = cls._coefficients(b.normalize(a), dct_matrix(horizon), scale)
        lo, hi = int(np.min(coefs)), int(np.max(coefs))
        alphabet = hi - lo + 1
        if alphabet > vocab_size:
            raise ValueError(
                f"vocab_size {vocab_size} is smaller than the {alphabet} distinct coefficient "
                "values: raise vocab_size or lower scale"
            )
        if _CHAR0 + alphabet >= 0xD800:
            raise ValueError("coefficient range too wide: lower scale")
        bpe = tk.Tokenizer(tk.models.BPE())
        trainer = tk.trainers.BpeTrainer(
            vocab_size=int(vocab_size),
            min_frequency=int(min_frequency),
            special_tokens=[],
            initial_alphabet=[chr(_CHAR0 + i) for i in range(alphabet)],
            show_progress=False,
            max_token_length=10_000,
        )
        texts = (cls._text(row - lo) for row in coefs)
        bpe.train_from_iterator(texts, trainer=trainer, length=len(coefs))
        return cls(b, horizon, scale, lo, hi, bpe.to_str())

    # -- encoding ------------------------------------------------------------------------------

    @staticmethod
    def _coefficients(z: F64, c: F64, scale: float) -> npt.NDArray[np.int64]:
        """Rounded, scaled DCT coefficients, flattened frequency-major: (N, T * D)."""
        coef = np.einsum("kt,ntd->nkd", c, z)
        out: npt.NDArray[np.int64] = np.rint(coef * scale).astype(np.int64).reshape(len(z), -1)
        return out

    @staticmethod
    def _text(values: npt.NDArray[np.int64]) -> str:
        return "".join(chr(_CHAR0 + int(v)) for v in values)

    @property
    def bpe(self) -> Any:
        if self._bpe is None:
            self._bpe = _tokenizers().Tokenizer.from_str(self.bpe_json)
        return self._bpe

    @property
    def vocab_size(self) -> int:
        return int(self.bpe.get_vocab_size())

    def coefficients(self, actions: npt.ArrayLike) -> npt.NDArray[np.int64]:
        """The integer DCT coefficients that get byte-pair encoded, (B, T * D)."""
        a = self._batch(actions)
        if a.shape[1] != self.horizon:
            raise ValueError(f"chunks must have {self.horizon} steps, got {a.shape[1]}")
        return self._coefficients(self.bounds.normalize(a), self._c, self.scale)

    def encode(self, actions: npt.ArrayLike) -> list[list[int]]:
        coefs = np.clip(self.coefficients(actions), self.min_coef, self.max_coef) - self.min_coef
        enc = self.bpe.encode_batch([self._text(row) for row in coefs])
        return [list(e.ids) for e in enc]

    def decode(self, tokens: Sequence[Sequence[int]], horizon: int | None = None) -> F64:
        t, d = self.horizon, self.dim
        if horizon is not None and horizon != t:
            raise ValueError(f"this tokenizer decodes {t}-step chunks")
        assert t is not None
        want = t * d
        out, self.last_valid = [], []
        for seq in tokens:
            pieces = [self.bpe.id_to_token(int(i)) for i in seq]
            ok = all(p is not None for p in pieces)
            text = "".join(p for p in pieces if p is not None)
            vals = np.array([ord(ch) - _CHAR0 for ch in text], dtype=np.int64) + self.min_coef
            ok = ok and len(vals) == want
            self.last_valid.append(ok)
            coef = np.zeros(want, dtype=np.float64)  # missing high frequencies stay 0
            coef[: min(want, len(vals))] = vals[:want]
            z = self._c.T @ (coef.reshape(t, d) / self.scale)
            out.append(self.bounds.unnormalize(z))
        return np.stack(out) if out else np.zeros((0, t, d))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "horizon": self.horizon,
            "scale": self.scale,
            "min_coef": self.min_coef,
            "max_coef": self.max_coef,
            "bounds": self.bounds.to_dict(),
            "bpe": json.loads(self.bpe_json),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> FastTokenizer:
        return cls(
            Bounds.from_dict(d["bounds"]),
            int(d["horizon"]),
            float(d["scale"]),
            int(d["min_coef"]),
            int(d["max_coef"]),
            json.dumps(d["bpe"]),
        )


KINDS: dict[str, type[ActionTokenizer]] = {"bin": BinTokenizer, "fast": FastTokenizer}


def tokenizer_from_dict(d: Mapping[str, Any]) -> ActionTokenizer:
    kind = d.get("kind")
    if kind == "bin":
        return BinTokenizer.from_dict(d)
    if kind == "fast":
        return FastTokenizer.from_dict(d)
    raise ValueError(f"unknown action tokenizer kind {kind!r}")


# -- evaluation --------------------------------------------------------------------------------


def evaluate(tok: ActionTokenizer, chunks: npt.ArrayLike) -> dict[str, Any]:
    """Round trip of `chunks` (N, T, D): tokens per chunk and the error, in normalised units
    (the [-1, 1] scale of the fitted bounds) and in the dataset's units."""
    a = np.asarray(chunks, dtype=np.float64)
    ids = tok.encode(a)
    back = tok.decode(ids, a.shape[1])
    err = back - a
    zerr = tok.bounds.normalize(back) - tok.bounds.normalize(a)
    lens = np.array([len(x) for x in ids], dtype=np.float64)
    inside = (a >= tok.bounds.low) & (a <= tok.bounds.high)
    out = {
        "chunks": int(len(a)),
        "horizon": int(a.shape[1]),
        "dim": int(a.shape[2]),
        "tokens_mean": float(lens.mean()),
        "tokens_max": int(np.max(lens)),
        "values_per_token": float(a.shape[1] * a.shape[2] / lens.mean()),
        "mse_normalized": float((zerr**2).mean()),
        "rmse_normalized": float(np.sqrt((zerr**2).mean())),
        "max_abs_error_normalized_inside": float(np.max(np.abs(zerr[inside])))
        if inside.any()
        else 0.0,
        "mae": float(np.abs(err).mean()),
        "max_abs_error": float(np.max(np.abs(err))),
        "fraction_outside_bounds": float(1.0 - inside.mean()),
    }
    if isinstance(tok, BinTokenizer):
        width = tok.bin_width
        rel = np.abs(err) / np.where(width > 0, width, np.inf)
        out["max_error_in_bins_inside"] = float(np.max(rel[inside])) if inside.any() else 0.0
    return out


# -- chunks from datasets ----------------------------------------------------------------------


def _windows(a: F64, horizon: int, stride: int) -> F64:
    """Every window of `horizon` steps (stride `stride`); the end repeats the last step, as
    chunked loaders pad, so short episodes still give one chunk."""
    n = len(a)
    if n == 0:
        return np.zeros((0, horizon, a.shape[-1]))
    starts = range(0, max(1, n - horizon + 1), max(1, stride))
    idx = np.minimum(np.arange(horizon)[None, :] + np.array(list(starts))[:, None], n - 1)
    return np.asarray(a[idx], dtype=np.float64)


def action_chunks(
    source: Any,
    horizon: int,
    stream: str = "action",
    stride: int = 1,
    max_chunks: int | None = 100_000,
    episodes: Iterable[int] | None = None,
    seed: int = 0,
) -> F64:
    """Action chunks (N, horizon, D) of a packed dataset: windows of `horizon` steps of
    `stream` in every episode (stride `stride`), an even random subset of `max_chunks`.

    source: a dataset folder or URL, a `GsxDataset`, or a `SharedSpaceDataset` (its action in
    the shared layout, absolute; build the wrapped `GsxFrameDataset` without cameras).
    """
    from gripstream.format.reader import GsxDataset

    if hasattr(source, "mapping") and hasattr(source, "convert"):  # SharedSpaceDataset
        return _shared_chunks(source, horizon, stride, max_chunks, episodes, seed)
    ds = source if isinstance(source, GsxDataset) else GsxDataset(source)
    eps = list(range(ds.num_episodes)) if episodes is None else list(episodes)
    parts = []
    for ep in eps:
        a = np.asarray(ds.read(ep, stream), dtype=np.float64)
        parts.append(_windows(a.reshape(len(a), -1), horizon, stride))
    out = np.concatenate(parts) if parts else np.zeros((0, horizon, 0))
    return _subsample(out, max_chunks, seed)


def _subsample(a: F64, max_chunks: int | None, seed: int) -> F64:
    if max_chunks is not None and len(a) > max_chunks:
        keep = np.sort(np.random.default_rng(seed).choice(len(a), max_chunks, replace=False))
        return a[keep]
    return a


def _shared_chunks(
    ds: Any,
    horizon: int,
    stride: int,
    max_chunks: int | None,
    episodes: Iterable[int] | None,
    seed: int,
) -> F64:
    """Absolute shared-layout action chunks of a `SharedSpaceDataset`, from whole episodes."""
    src = ds.source
    layout = ds.layout
    m = ds.mapping
    streams = sorted({s.stream for s in m.action.values()} | {s.stream for s in m.state.values()})
    eps = range(src.ds.num_episodes) if episodes is None else episodes
    parts = []
    for ep in eps:
        data = {s: np.asarray(src.ds.read(ep, s)) for s in streams}
        adata = {
            s: data[s].reshape(len(data[s]), -1) for s in {x.stream for x in m.action.values()}
        }
        state = None
        if any(k == "delta" for k in m.action_kind.values()):
            sdata = {
                s: data[s].reshape(len(data[s]), -1) for s in {x.stream for x in m.state.values()}
            }
            state = m.state_to_shared(sdata)
        act = m.action_to_shared(adata, state)
        act = np.where(m.action_mask, act, 0.0).reshape(-1, layout.size)
        parts.append(_windows(act, horizon, stride))
    out = np.concatenate(parts) if parts else np.zeros((0, horizon, layout.size))
    return _subsample(out, max_chunks, seed)


def chunks_from_dataset(
    ds: Any, key: str = "action", max_chunks: int = 20_000, seed: int = 0
) -> F64:
    """Action chunks as a loader dataset gives them (any dataset whose samples hold `key` with
    shape (T, D), such as a `GsxFrameDataset` with `chunk_len`, a `SharedSpaceDataset` in its
    action mode and normalisation, or a `MixtureDataset`). Build it without cameras: every
    drawn sample is loaded."""
    n = len(ds)
    idx: npt.NDArray[np.int64] = np.arange(n, dtype=np.int64)
    if n > max_chunks:
        idx = np.sort(np.random.default_rng(seed).choice(n, max_chunks, replace=False))
    return np.stack([np.asarray(ds[int(i)][key], dtype=np.float64) for i in idx])


# -- saving with the dataset -------------------------------------------------------------------


def save_tokenizer(
    tok: ActionTokenizer,
    root: str | Path,
    name: str = "action",
    info: Mapping[str, Any] | None = None,
) -> Path:
    """Store `tok` under `name` in `<root>/action_tokenizers.json` (other names are kept).
    `info` records what it was fitted on (stream, layout, fingerprint, ...)."""
    root = Path(root)
    path = root / SIDECAR
    data: dict[str, Any] = {"version": 1, "tokenizers": {}}
    if path.exists():
        data = json.loads(path.read_text())
    entry = tok.to_dict()
    if info:
        entry["fitted_on"] = dict(info)
    manifest = root / "manifest.json"
    if manifest.exists():
        entry.setdefault("fitted_on", {})
        entry["fitted_on"].setdefault(
            "fingerprint", json.loads(manifest.read_text()).get("fingerprint")
        )
    data["tokenizers"][name] = entry
    tmp = path.with_name(f".{SIDECAR}.tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)
    return path


def list_tokenizers(root: str | Path) -> dict[str, dict[str, Any]]:
    """`{name: summary}` of the tokenizers saved with a dataset."""
    path = Path(root) / SIDECAR
    if not path.exists():
        return {}
    out = {}
    for name, d in json.loads(path.read_text())["tokenizers"].items():
        out[name] = {k: v for k, v in d.items() if k not in ("bpe", "bounds")}
        out[name]["dim"] = len(d["bounds"]["low"])
    return out


def load_tokenizer(root: str | Path, name: str = "action") -> ActionTokenizer:
    """The tokenizer saved under `name` with a dataset."""
    path = Path(root) / SIDECAR
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: fit one with `gripstream tokenizer fit`")
    saved = json.loads(path.read_text())["tokenizers"]
    if name not in saved:
        raise KeyError(f"no action tokenizer {name!r} in {path} (has {sorted(saved)})")
    return tokenizer_from_dict(saved[name])

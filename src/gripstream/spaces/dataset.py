"""A dataset whose state and action come out in a shared layout, for mixing robots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.spaces.layout import SpaceMapping, relative
from gripstream.stats import StatsAccumulator

ACTION_MODES = ("absolute", "relative", "delta")
_META = ("episode_index", "frame_index", "timestamp", "task")


class SharedSpaceDataset:
    """Wraps a `GsxFrameDataset` so `observation.state` and `action` are in a shared layout.

    source: the dataset, built with the history and chunk settings you train with, without
        normalising the mapped streams (`normalize=False` for them).
    mapping: a `SpaceMapping` from the source's streams to the layout.
    action_mode: how actions come out:
        "absolute"  targets in the shared frame
        "relative"  every chunk step relative to the current state (positions and joints
                    subtract, rotations as `R_action @ R_state^T`; grippers stay absolute)
        "delta"     every step relative to the step before (the first to the current state)
    normalize: None, or a mode of `gripstream.normalize` ("mean_std", "min_max",
        "quantiles") applied with stats this dataset computes over its own episodes in the
        shared layout and action mode, so each robot is normalised by its own statistics.
        Masked dimensions stay 0.
    rename: `{source key: output key or None}` for the other keys (cameras); keys not named
        and not mapped are dropped unless listed in `keep`.

    Samples hold `observation.state` and `action` in the layout (with history and chunk axes
    as the source gives them), `observation.state_mask` and `action_mask` (which dimensions
    this robot fills), the source's pad masks, the renamed cameras, metadata keys and `robot`.
    """

    def __init__(
        self,
        source: Any,
        mapping: SpaceMapping,
        action_mode: str = "absolute",
        normalize: str | None = None,
        rename: Mapping[str, str | None] | None = None,
        keep: Sequence[str] = (),
        state_stream: str = "observation.state",
    ) -> None:
        if action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode must be one of {ACTION_MODES}")
        self.source = source
        self.mapping = mapping
        self.layout = mapping.layout
        self.action_mode = action_mode
        self.rename = dict(rename or {})
        self.keep = set(keep)
        self.state_key = state_stream
        missing = [s for s in mapping.streams if s not in source.streams]
        if missing:
            raise KeyError(f"the source does not load streams {missing}")
        normed = [s for s in mapping.streams if s in getattr(source, "norm_modes", {})]
        if normed:
            raise ValueError(f"streams {normed} are normalised by the source; map raw values")
        self._comps = [c for c in mapping.action if self.layout.by_name[c].kind != "gripper"]
        self.norm = None
        self.stats: dict[str, dict[str, Any]] = {}
        if normalize is not None:
            from gripstream.normalize import Normalizer

            self.stats = self.compute_stats()
            self.norm = {
                k: Normalizer(normalize, self.stats[k]) for k in ("observation.state", "action")
            }

    # -- passthrough for loaders and mixtures --------------------------------------------------

    def __len__(self) -> int:
        return len(self.source)

    @property
    def index(self) -> Any:
        return self.source.index

    @property
    def kinds(self) -> dict[str, Any]:
        out = {}
        for k, v in self.source.kinds.items():
            new = self.rename.get(k, k)
            if new is not None:
                out[new] = v
        return out

    @property
    def image_keys(self) -> tuple[str, ...]:
        """Renamed camera keys, scaled per batch by the loaders like the source's."""
        out = []
        for k in getattr(self.source, "image_keys", ()) or ():
            new = self.rename.get(k, k)
            if new is not None:
                out.append(new)
        return tuple(out)

    @property
    def batch_image_dtype(self) -> str:
        return str(getattr(self.source, "batch_image_dtype", "float"))

    @property
    def image_layout(self) -> str:
        return str(self.source.image_layout)

    @property
    def video_decode(self) -> str:
        return str(getattr(self.source, "video_decode", "worker"))

    @property
    def ds(self) -> Any:
        return self.source.ds

    @property
    def cache_bytes(self) -> int:
        return int(self.source.cache_bytes)

    def video_segment(self) -> tuple[int, int]:
        return self.source.video_segment()  # type: ignore[no-any-return]

    def chunks_per_run(self) -> int:
        return int(self.source.chunks_per_run())

    def cursor_bytes(self) -> int:
        return int(self.source.cursor_bytes())

    def use_cursors(self, max_open: int = 32) -> None:
        self.source.use_cursors(max_open)

    def _out_key(self, key: str) -> str | None:
        """What samples call a source key that is not mapped, or None if they leave it out."""
        return self.rename[key] if key in self.rename else key if key in self.keep else None

    def set_image_format(self, image_format: str, streams: Sequence[str] | None = None) -> None:
        """`GsxFrameDataset.set_image_format`, with cameras under the names samples use."""
        cams = [k for k in self.source.image_keys if self._out_key(k) is not None]
        if streams is not None:
            cams = [k for k in cams if self._out_key(k) in streams]
        self.source.set_image_format(image_format, cams)

    @property
    def yuv_streams(self) -> dict[str, tuple[int, int, int, int]]:
        """Cameras samples hold as raw I420 planes (see `GsxFrameDataset`)."""
        named = ((self._out_key(k), v) for k, v in self.source.yuv_streams.items())
        return {k: v for k, v in named if k is not None}

    @property
    def norm_stats(self) -> dict[str, Any]:
        """Shared-layout stats of this dataset (to un-normalise its predictions)."""
        return self.stats

    # -- conversion ----------------------------------------------------------------------------

    def _rows(
        self, item: Mapping[str, Any], streams: Sequence[str]
    ) -> tuple[dict[str, Any], tuple[int, ...]]:
        """Rows of each stream (history and chunk axes flattened) and their leading shape."""
        meta = self.source.ds.manifest["streams"]
        data: dict[str, Any] = {}
        lead: tuple[int, ...] | None = None
        for s in streams:
            a = np.asarray(item[s])
            n_trail = len(meta[s]["shape"])
            lead_s = a.shape[: a.ndim - n_trail]
            if lead is not None and lead_s != lead:
                raise ValueError("streams of one part have different history or chunk axes")
            lead = lead_s
            data[s] = a.reshape(int(np.prod(lead_s, dtype=np.int64)), -1)
        return data, lead or ()

    def _action_offsets(self) -> npt.NDArray[np.float64] | None:
        src = self.source
        stream = next(iter(self.mapping.action.values())).stream
        if stream in src.delta:
            return np.asarray(src.delta[stream], dtype=np.float64)
        if stream == "action" and getattr(src, "chunk_len", None):
            rate = float(src.ds.manifest["streams"][stream]["rate_hz"]) or 1.0
            return np.arange(src.chunk_len, dtype=np.float64) / rate
        return None

    def _state_at_actions(self, i: int) -> npt.NDArray[np.float64]:
        """Shared state at the times of the sample's action rows (for delta actions)."""
        src = self.source
        state_streams = sorted({s.stream for s in self.mapping.state.values()})
        off = self._action_offsets()
        saved = (src.streams, src.delta, src.chunk_len)
        try:
            src.streams = state_streams
            src.delta = {s: off for s in state_streams} if off is not None else {}
            src.chunk_len = None
            item = src[i]
        finally:
            src.streams, src.delta, src.chunk_len = saved
        data, _ = self._rows(item, state_streams)
        return self.mapping.state_to_shared(data)

    def convert(
        self, item: Mapping[str, Any], i: int | None = None
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """(state, action) of source sample `i` in the layout, before normalisation."""
        m = self.mapping
        sdata, slead = self._rows(item, sorted({s.stream for s in m.state.values()}))
        state = m.state_to_shared(sdata).reshape(*slead, self.layout.size)
        current = state.reshape(-1, self.layout.size)[-1]
        adata, alead = self._rows(item, sorted({s.stream for s in m.action.values()}))
        sref = None
        if any(k == "delta" for k in m.action_kind.values()):
            if i is None:
                raise ValueError("delta actions need the sample index")
            sref = self._state_at_actions(i)
        action = m.action_to_shared(adata, sref).reshape(*alead, self.layout.size)
        if self.action_mode == "relative":
            action = relative(self.layout, current, action, self._comps)
        elif self.action_mode == "delta":
            flat = action.reshape(-1, self.layout.size)
            prev = np.concatenate([current[None], flat[:-1]])
            action = relative(self.layout, prev, flat, self._comps).reshape(action.shape)
        return state, action

    def __getitem__(self, i: int) -> dict[str, Any]:
        item = self.source[i]
        state, action = self.convert(item, int(i))
        sm, am = self.mapping.state_mask, self.mapping.action_mask
        state = np.where(sm, state, 0.0)
        action = np.where(am, action, 0.0)
        if self.norm is not None:
            state = np.where(sm, self.norm["observation.state"](state), 0.0)
            action = np.where(am, self.norm["action"](action), 0.0)
        out: dict[str, Any] = {k: item[k] for k in _META if k in item}
        out["robot"] = self.mapping.name
        out["observation.state"] = state.astype(np.float32)
        out["observation.state_mask"] = sm.copy()
        out["action"] = action.astype(np.float32)
        out["action_mask"] = am.copy()
        mapped = set(self.mapping.streams)
        for k, v in item.items():
            base = k[: -len("_is_pad")] if k.endswith("_is_pad") else k
            suffix = k[len(base) :]
            if k in _META:
                continue
            if base in mapped:
                if suffix and base == self.state_key:
                    out[f"observation.state{suffix}"] = v
                elif suffix and base in {s.stream for s in self.mapping.action.values()}:
                    out[f"action{suffix}"] = v
                continue
            if base in self.rename:
                new = self.rename[base]
                if new is not None:
                    out[new + suffix] = v
            elif base in self.keep:
                out[k] = v
        return out

    # -- statistics ----------------------------------------------------------------------------

    def compute_stats(self, max_frames: int = 200_000) -> dict[str, dict[str, Any]]:
        """Stats of state and action in the layout over this dataset's episodes (every frame,
        or an even subsample of `max_frames`), in this dataset's action mode."""
        acc = StatsAccumulator()
        total = len(self.source)
        step = max(1, total // max_frames)
        for i in range(0, total, step):
            item = self._lowdim_item(i)
            state, action = self.convert(item, i)
            acc.add_array("observation.state", state.reshape(-1, self.layout.size))
            acc.add_array("action", action.reshape(-1, self.layout.size))
        stats = acc.compute()
        for k, mask in (
            ("observation.state", self.mapping.state_mask),
            ("action", self.mapping.action_mask),
        ):
            s = stats[k]
            for name in ("mean", "min", "p01"):
                s[name] = [v if m else 0.0 for v, m in zip(s[name], mask, strict=True)]
            for name in ("std", "max", "p99"):
                s[name] = [v if m else 1.0 for v, m in zip(s[name], mask, strict=True)]
        return stats

    def _lowdim_item(self, i: int) -> dict[str, Any]:
        """A sample with only the mapped streams (no video decoding)."""
        src = self.source
        streams = src.streams
        try:
            src.streams = [s for s in streams if s in self.mapping.streams]
            return dict(src[i])
        finally:
            src.streams = streams

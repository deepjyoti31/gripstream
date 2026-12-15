"""Thresholds for the rule-based quality checks, grouped into three profiles."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

PROFILES = ("conservative", "standard", "strict")


@dataclass
class QualityConfig:
    """Every threshold the checks use. Start from `QualityConfig.for_profile(name)`.

    Fractions of a joint's range use the dataset-wide 1st to 99th percentile of that column, so
    one config works for radians, degrees and normalised units alike.
    """

    profile: str = "standard"
    # length
    min_frames: int = 10
    min_seconds: float = 1.0
    short_frac: float = 0.25  # shorter than this fraction of the median episode: too short
    # timestamps
    gap_factor: float = 2.5  # a step longer than this many median steps is a gap
    jitter_max: float = 0.25  # std of steps / median step
    truncate_tol_s: float = 0.1  # a stream that starts later or ends earlier than this
    # cameras
    blank_std: float = 2.0  # grey-level std below which a frame is blank
    blank_min_frames: int = 3
    depth_min_valid: float = 0.2  # depth frames with fewer valid pixels than this are dropouts
    frozen_eps: float = 0.05  # mean absolute grey-level change below which frames are repeats
    frozen_seconds: float = 0.5
    desync_max_s: float = 0.2  # camera lag away from the dataset's usual lag for that camera
    desync_abs_max_s: float = 0.5  # camera lag away from zero
    desync_min_corr: float = 0.3  # only trust a lag estimate with at least this correlation
    desync_min_gain: float = 0.15  # and this much better than at the usual lag
    # motion
    idle_window_s: float = 0.5
    idle_frac: float = 0.01  # moving less than this fraction of range per window is idle
    idle_seconds: float = 3.0  # interior idle run that gets flagged
    idle_edge_seconds: float = 6.0  # idle run at the start or end that gets flagged (info)
    static_frac: float = 0.95  # idle for this fraction of the episode: static episode
    spike_range_frac: float = 0.1  # one step larger than this fraction of range
    spike_mult: float = 4.0  # and this many times the dataset's 99th percentile step
    spike_local_mult: float = 3.0  # and this many times the median of neighbouring steps
    gripper_frac: float = 0.1  # gripper moves less than this fraction of its range
    # robot description (optional)
    gripper: list[str] = field(default_factory=list)  # ["stream:dim", ...]; default: by name
    limits: dict[str, dict[str, list[float]]] = field(default_factory=dict)  # stream: min, max

    @classmethod
    def for_profile(cls, profile: str = "standard", **overrides: Any) -> QualityConfig:
        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile!r}; expected one of {PROFILES}")
        base = cls(profile=profile)
        if profile == "conservative":
            base = replace(
                base,
                short_frac=0.15,
                gap_factor=4.0,
                jitter_max=0.5,
                truncate_tol_s=0.25,
                blank_min_frames=10,
                frozen_seconds=1.0,
                desync_max_s=0.4,
                desync_abs_max_s=1.0,
                idle_seconds=6.0,
                idle_edge_seconds=12.0,
                static_frac=0.98,
                spike_range_frac=0.2,
                spike_mult=6.0,
                gripper_frac=0.05,
            )
        elif profile == "strict":
            base = replace(
                base,
                short_frac=0.4,
                gap_factor=1.8,
                jitter_max=0.15,
                truncate_tol_s=0.05,
                blank_min_frames=1,
                frozen_seconds=0.3,
                desync_max_s=0.1,
                desync_abs_max_s=0.3,
                idle_seconds=1.5,
                idle_edge_seconds=3.0,
                static_frac=0.9,
                spike_range_frac=0.05,
                spike_mult=3.0,
                gripper_frac=0.2,
            )
        return replace(base, **overrides) if overrides else base

    @classmethod
    def from_json(cls, path: str | Path, profile: str | None = None) -> QualityConfig:
        """Load overrides from a JSON file; its "profile" key picks the base profile."""
        data = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"{path}: unknown quality config keys {sorted(unknown)}")
        name = profile or data.pop("profile", "standard")
        data.pop("profile", None)
        return cls.for_profile(name, **data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

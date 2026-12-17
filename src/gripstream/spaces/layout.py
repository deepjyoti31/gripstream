"""Shared action and state layouts, and per-dataset mappings into them.

A `Layout` is an ordered list of named components:

    arm<k>.pos      3  end-effector position (metres)
    arm<k>.rot      n  end-effector orientation in the layout's rotation format
    arm<k>.gripper  1  gripper opening
    arm<k>.joints   n  joint positions (radians), padded to the layout's width
    base.vel        3  mobile base velocity (vx, vy, yaw rate)

`Layout.ee(arms=2)` is the shared end-effector layout, `Layout.joints(arms=2, dof=7)` the
shared joint layout. A `SpaceMapping` says how one dataset fills a layout: for every
component it fills, a source (`copy`, `rotation`, `fk` or `pose_matrix`) reading columns of
the dataset's own streams. `to_shared` converts a batch of source rows to layout vectors
plus a mask of the components the dataset fills; `to_source` inverts it for the columns
that are copies or rotations.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.spaces import rotations as rot
from gripstream.spaces.kinematics import Chain, chain

F64 = npt.NDArray[np.float64]
KINDS = ("position", "rotation", "gripper", "joints", "base_velocity", "other")
SOURCE_TYPES = ("copy", "rotation", "fk", "pose_matrix")
ACTION_KINDS = ("absolute", "delta")


@dataclass
class Component:
    """One named part of a layout."""

    name: str
    kind: str
    size: int
    rotation: str | None = None  # the rotation format, for kind "rotation"

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"component {self.name!r}: kind must be one of {KINDS}")
        if self.kind == "rotation":
            fmt = self.rotation or "rot6d"
            self.rotation = fmt
            if rot.rotation_size(fmt) != self.size:
                raise ValueError(f"{self.name!r}: {fmt} has {rot.rotation_size(fmt)} values")


class Layout:
    """An ordered set of components; vectors in the layout concatenate them."""

    def __init__(self, components: Sequence[Component], name: str = "") -> None:
        self.components = list(components)
        self.name = name
        names = [c.name for c in self.components]
        if len(set(names)) != len(names):
            raise ValueError("component names must be unique")
        self.slices: dict[str, slice] = {}
        k = 0
        for c in self.components:
            self.slices[c.name] = slice(k, k + c.size)
            k += c.size
        self.size = k
        self.by_name = {c.name: c for c in self.components}

    @classmethod
    def ee(
        cls,
        arms: int = 1,
        rotation: str = "rot6d",
        gripper: bool = True,
        joints: int = 0,
        base_velocity: bool = False,
    ) -> Layout:
        """End-effector layout: per arm position, rotation, gripper (and optionally joints,
        padded to `joints` values), then an optional base velocity."""
        comps: list[Component] = []
        for a in range(arms):
            comps.append(Component(f"arm{a}.pos", "position", 3))
            comps.append(
                Component(f"arm{a}.rot", "rotation", rot.rotation_size(rotation), rotation)
            )
            if gripper:
                comps.append(Component(f"arm{a}.gripper", "gripper", 1))
            if joints:
                comps.append(Component(f"arm{a}.joints", "joints", joints))
        if base_velocity:
            comps.append(Component("base.vel", "base_velocity", 3))
        return cls(comps, f"ee{arms}_{rotation}")

    @classmethod
    def joints(
        cls, arms: int = 1, dof: int = 7, gripper: bool = True, base_velocity: bool = False
    ) -> Layout:
        """Joint layout: per arm `dof` joint positions (padded) and a gripper."""
        comps: list[Component] = []
        for a in range(arms):
            comps.append(Component(f"arm{a}.joints", "joints", dof))
            if gripper:
                comps.append(Component(f"arm{a}.gripper", "gripper", 1))
        if base_velocity:
            comps.append(Component("base.vel", "base_velocity", 3))
        return cls(comps, f"joints{arms}x{dof}")

    def names(self) -> list[str]:
        """A name per layout dimension (`arm0.pos.0`, ...), for manifests and plots."""
        return [f"{c.name}.{i}" for c in self.components for i in range(c.size)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "components": [
                {"name": c.name, "kind": c.kind, "size": c.size, "rotation": c.rotation}
                for c in self.components
            ],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Layout:
        return cls([Component(**c) for c in d["components"]], d.get("name", ""))


@dataclass
class Source:
    """How one layout component is read from a dataset's stream columns.

    type "copy": `x * scale + offset` of the columns (positions, grippers, joints, base
        velocities). Joint components shorter than the layout are padded (masked).
    type "rotation": the columns are a rotation in `format` (after `x * scale + offset`, for
        scaled axis-angle actions), converted to the layout's.
    type "fk": the columns are joint positions (`x * scale + offset` gives radians, for
        example `scale = pi / 180` for degrees); `chain` (a built-in name or a chain dict)
        gives the end-effector pose; `part` picks "pos" or "rot". `base` is an optional 4x4
        transform applied in front (robot base in the shared frame).
    type "pose_matrix": the columns are a 4x4 (16 values) or 3x4 (12 values) homogeneous
        transform, `order` "row" or "col" (column-major, as libfranka's O_T_EE); `part` picks
        "pos" or "rot".
    """

    type: str
    stream: str
    columns: list[int]
    scale: float | list[float] = 1.0
    offset: float | list[float] = 0.0
    format: str | None = None
    chain: Any = None
    part: str = "pos"
    order: str = "row"
    base: list[list[float]] | None = None
    _chain: Chain | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.type not in SOURCE_TYPES:
            raise ValueError(f"source type must be one of {SOURCE_TYPES}, not {self.type!r}")
        self.columns = [int(c) for c in self.columns]
        if self.type == "rotation":
            rot.rotation_size(self.format or "")
        if self.type == "fk":
            self._chain = chain(self.chain)
            if len(self.columns) != self._chain.dof:
                raise ValueError(f"fk: {self._chain.dof} joints, {len(self.columns)} columns")
        if self.type in ("fk", "pose_matrix") and self.part not in ("pos", "rot"):
            raise ValueError("part must be 'pos' or 'rot'")
        if self.type == "pose_matrix" and len(self.columns) not in (12, 16):
            raise ValueError("pose_matrix needs 12 or 16 columns")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": self.type, "stream": self.stream, "columns": self.columns}
        if self.type in ("copy", "fk", "rotation"):
            d.update(scale=self.scale, offset=self.offset)
        if self.type == "rotation":
            d["format"] = self.format
        if self.type == "fk":
            d["chain"] = self.chain if isinstance(self.chain, str) else chain(self.chain).to_dict()
            if self.base is not None:
                d["base"] = self.base
        if self.type in ("fk", "pose_matrix"):
            d["part"] = self.part
        if self.type == "pose_matrix":
            d["order"] = self.order
        return d

    def pose(self, x: F64) -> F64:
        """(N, 4, 4) poses for fk and pose_matrix sources."""
        if self.type == "fk":
            assert self._chain is not None
            q = x * np.asarray(self.scale, np.float64) + np.asarray(self.offset, np.float64)
            t = self._chain.fk(q)
            if self.base is not None:
                t = np.asarray(self.base, np.float64) @ t
            return t
        n = x.shape[0]
        m: F64
        if len(self.columns) == 16:
            m = x.reshape(n, 4, 4)
            full: F64 = np.swapaxes(m, 1, 2) if self.order == "col" else m
            return full
        m = x.reshape(n, 4, 3).swapaxes(1, 2) if self.order == "col" else x.reshape(n, 3, 4)
        out: F64 = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        out[:, :3, :] = m
        return out


class SpaceMapping:
    """How one dataset's state and action streams fill a shared layout.

    state, action: `{component: Source or source dict}` for the state and action vectors.
    action_kind: what the dataset's action columns mean: "absolute" targets, or "delta"
        (relative to the current state: positions add, rotations compose as
        `R_delta @ R_state` in the shared frame, joints add; grippers stay absolute).
        A mapping of component names to kinds sets it per component.
    name: the dataset's name (robot), shown in samples as `robot`.
    """

    def __init__(
        self,
        layout: Layout | Mapping[str, Any],
        state: Mapping[str, Source | Mapping[str, Any]],
        action: Mapping[str, Source | Mapping[str, Any]],
        action_kind: str | Mapping[str, str] = "absolute",
        name: str = "",
    ) -> None:
        self.layout = layout if isinstance(layout, Layout) else Layout.from_dict(layout)
        self.name = name
        self.state = {k: _source(v) for k, v in state.items()}
        self.action = {k: _source(v) for k, v in action.items()}
        for part in (self.state, self.action):
            for comp, src in part.items():
                self._check(comp, src)
        kinds = (
            dict.fromkeys(self.action, action_kind)
            if isinstance(action_kind, str)
            else dict(action_kind)
        )
        for comp, kind in kinds.items():
            if kind not in ACTION_KINDS:
                raise ValueError(f"action kind must be one of {ACTION_KINDS}")
            if kind == "delta" and comp not in self.state:
                raise ValueError(f"delta action {comp!r} needs the same component in the state")
        self.action_kind = {k: kinds.get(k, "absolute") for k in self.action}
        self.state_mask = self._mask(self.state)
        self.action_mask = self._mask(self.action)

    def _check(self, comp: str, src: Source) -> None:
        c = self.layout.by_name.get(comp)
        if c is None:
            raise KeyError(f"layout {self.layout.name!r} has no component {comp!r}")
        if c.kind == "rotation" and src.type not in ("rotation", "fk", "pose_matrix"):
            raise ValueError(f"{comp!r} is a rotation; source type {src.type!r} cannot fill it")
        if src.type in ("fk", "pose_matrix") and (src.part == "rot") != (c.kind == "rotation"):
            raise ValueError(f"{comp!r}: part {src.part!r} does not fit a {c.kind} component")
        if src.type == "copy" and len(src.columns) > c.size:
            raise ValueError(f"{comp!r} holds {c.size} values, got {len(src.columns)} columns")

    def _mask(self, part: Mapping[str, Source]) -> npt.NDArray[np.bool_]:
        m = np.zeros(self.layout.size, dtype=np.bool_)
        for comp, src in part.items():
            sl = self.layout.slices[comp]
            n = len(src.columns) if src.type == "copy" else sl.stop - sl.start
            m[sl.start : sl.start + n] = True
        return m

    @property
    def streams(self) -> list[str]:
        """Source streams the mapping reads."""
        return sorted({s.stream for part in (self.state, self.action) for s in part.values()})

    # -- conversion ----------------------------------------------------------------------------

    def _fill(self, part: Mapping[str, Source], data: Mapping[str, Any], n: int) -> F64:
        out = np.zeros((n, self.layout.size), dtype=np.float64)
        poses: dict[int, F64] = {}
        for comp, src in part.items():
            c = self.layout.by_name[comp]
            sl = self.layout.slices[comp]
            x = np.asarray(data[src.stream], dtype=np.float64).reshape(n, -1)[:, src.columns]
            if src.type == "copy":
                v = x * np.asarray(src.scale, np.float64) + np.asarray(src.offset, np.float64)
                out[:, sl.start : sl.start + v.shape[1]] = v
            elif src.type == "rotation":
                assert src.format is not None and c.rotation is not None
                x = x * np.asarray(src.scale, np.float64) + np.asarray(src.offset, np.float64)
                out[:, sl] = rot.convert(x, src.format, c.rotation)
            else:
                key = id(src)
                t = poses.get(key)
                if t is None:
                    t = poses[key] = src.pose(x)
                if src.part == "pos":
                    out[:, sl] = t[:, :3, 3]
                else:
                    assert c.rotation is not None
                    out[:, sl] = rot.from_matrix(t[:, :3, :3], c.rotation)
        return out

    def state_to_shared(self, data: Mapping[str, Any]) -> F64:
        """`{stream: (N, D) rows}` to (N, layout size) float64 state vectors (0 where masked)."""
        return self._fill(self.state, data, _rows(data, self.state))

    def action_to_shared(self, data: Mapping[str, Any], state: F64 | None = None) -> F64:
        """Source action rows to absolute layout vectors. `state` (shared state vectors, one
        per row or one for all) is needed for delta actions."""
        n = _rows(data, self.action)
        out = self._fill(self.action, data, n)
        deltas = [c for c, k in self.action_kind.items() if k == "delta"]
        if deltas:
            if state is None:
                raise ValueError("delta actions need the state to convert to absolute")
            s = np.broadcast_to(np.asarray(state, np.float64), out.shape)
            out = compose(self.layout, s, out, deltas)
        return out

    def to_source(self, part: str, shared: Any) -> dict[str, F64]:
        """Invert copy and rotation components: `{stream: (N, D) array}` with NaN in columns
        the layout cannot give back (fk and pose_matrix sources). part: "state" or "action"
        (absolute actions only)."""
        srcs = self.state if part == "state" else self.action
        if part == "action" and any(k == "delta" for k in self.action_kind.values()):
            raise ValueError("to_source inverts absolute actions only")
        shared = np.asarray(shared, dtype=np.float64)
        n = shared.shape[0]
        width: dict[str, int] = {}
        for s in srcs.values():
            width[s.stream] = max(width.get(s.stream, 0), max(s.columns) + 1)
        out = {k: np.full((n, w), np.nan) for k, w in width.items()}
        for comp, src in srcs.items():
            c = self.layout.by_name[comp]
            sl = self.layout.slices[comp]
            v = shared[:, sl]
            if src.type == "copy":
                v = (v[:, : len(src.columns)] - np.asarray(src.offset, np.float64)) / np.asarray(
                    src.scale, np.float64
                )
                out[src.stream][:, src.columns] = v
            elif src.type == "rotation":
                assert src.format is not None and c.rotation is not None
                r = rot.convert(v, c.rotation, src.format)
                r = (r - np.asarray(src.offset, np.float64)) / np.asarray(src.scale, np.float64)
                out[src.stream][:, src.columns] = r
        return out

    # -- saving --------------------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "layout": self.layout.to_dict(),
            "state": {k: v.to_dict() for k, v in self.state.items()},
            "action": {k: v.to_dict() for k, v in self.action.items()},
            "action_kind": self.action_kind,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SpaceMapping:
        return cls(
            d["layout"],
            d["state"],
            d["action"],
            d.get("action_kind", "absolute"),
            d.get("name", ""),
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_text(json.dumps(self.to_dict(), indent=1) + "\n")
        return p

    @classmethod
    def load(cls, path: str | Path) -> SpaceMapping:
        return cls.from_dict(json.loads(Path(path).read_text()))


def _source(v: Source | Mapping[str, Any]) -> Source:
    return v if isinstance(v, Source) else Source(**dict(v))


def _rows(data: Mapping[str, Any], part: Mapping[str, Source]) -> int:
    streams = {s.stream for s in part.values()}
    if not streams:
        return next((int(np.shape(v)[0]) for v in data.values()), 0)
    ns = {int(np.shape(data[s])[0]) for s in streams}
    if len(ns) != 1:
        raise ValueError(f"streams {sorted(streams)} have different numbers of rows: {ns}")
    return ns.pop()


def compose(layout: Layout, state: F64, delta: F64, components: Sequence[str]) -> F64:
    """Absolute vectors from delta vectors on `components` (others pass through)."""
    out = np.array(delta, dtype=np.float64)
    for comp in components:
        c = layout.by_name[comp]
        sl = layout.slices[comp]
        if c.kind == "rotation":
            assert c.rotation is not None
            r = rot.to_matrix(delta[..., sl], c.rotation) @ rot.to_matrix(
                state[..., sl], c.rotation
            )
            out[..., sl] = rot.from_matrix(r, c.rotation)
        elif c.kind == "gripper":
            continue
        else:
            out[..., sl] = state[..., sl] + delta[..., sl]
    return out


def relative(layout: Layout, reference: F64, absolute: F64, components: Sequence[str]) -> F64:
    """The inverse of `compose`: vectors on `components` relative to `reference`."""
    out = np.array(absolute, dtype=np.float64)
    for comp in components:
        c = layout.by_name[comp]
        sl = layout.slices[comp]
        if c.kind == "rotation":
            assert c.rotation is not None
            ra = rot.to_matrix(absolute[..., sl], c.rotation)
            rr = rot.to_matrix(reference[..., sl], c.rotation)
            out[..., sl] = rot.from_matrix(ra @ np.swapaxes(rr, -1, -2), c.rotation)
        elif c.kind == "gripper":
            continue
        else:
            out[..., sl] = absolute[..., sl] - reference[..., sl]
    return out

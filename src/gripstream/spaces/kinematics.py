"""Forward kinematics of serial arms, in NumPy (float64), from URDF or MJCF.

A `Chain` is the list of joints from the robot base to the end-effector frame. Each step is a
fixed transform (the joint origin in its parent frame) followed by the joint's own motion
about (revolute) or along (prismatic) its axis; fixed joints only add the transform.
`Chain.fk(q)` maps joint positions, shape (..., n), to 4x4 base-to-tip transforms.

Built-in chains (`chain("so101")`, ...) are the arms of the datasets gripstream checks on;
their numbers come from the robots' own description files:

- `so101`: TheRobotStudio SO-ARM100 `Simulation/SO101/so101_new_calib.urdf` (Apache-2.0),
  base_link to gripper_frame_link, joints shoulder_pan to wrist_roll in radians.
- `aloha_left`, `aloha_right`: the ViperX 300 6DOF arms of gym-aloha's MuJoCo scene
  (`vx300s_left.xml`, `vx300s_right.xml`, Apache-2.0, from the ACT repository, MIT), world
  frame to the gripper's calibration site 0.15 m past `gripper_link`.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.spaces.rotations import euler_to_matrix, quat_to_matrix

F64 = npt.NDArray[np.float64]


def _transform(xyz: Sequence[float], rot: F64) -> F64:
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = xyz
    return t


@dataclass
class Joint:
    """One step of a chain: `origin` (4x4, in the parent frame) then motion about `axis`."""

    name: str
    type: str  # "revolute", "continuous", "prismatic" or "fixed"
    origin: F64
    axis: F64 = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "origin": self.origin.tolist(),
            "axis": self.axis.tolist(),
        }


class Chain:
    """Base-to-tip kinematic chain; `fk(q)` takes one value per moving joint, in order."""

    def __init__(self, joints: Sequence[Joint], name: str = "") -> None:
        self.joints = list(joints)
        self.name = name
        for j in self.joints:
            if j.type not in ("revolute", "continuous", "prismatic", "fixed"):
                raise ValueError(f"joint {j.name!r}: unsupported type {j.type!r}")
            n = np.linalg.norm(j.axis)
            if j.type != "fixed" and n == 0:
                raise ValueError(f"joint {j.name!r} has no axis")
            if n:
                j.axis = j.axis / n

    @property
    def joint_names(self) -> list[str]:
        return [j.name for j in self.joints if j.type != "fixed"]

    @property
    def dof(self) -> int:
        return len(self.joint_names)

    def fk(self, q: Any) -> F64:
        """(..., dof) joint positions (radians, metres) to (..., 4, 4) tip poses."""
        q = np.asarray(q, dtype=np.float64)
        if q.shape[-1] != self.dof:
            raise ValueError(f"{self.name or 'chain'} has {self.dof} joints, got {q.shape[-1]}")
        lead = q.shape[:-1]
        t: F64 = np.broadcast_to(np.eye(4), (*lead, 4, 4)).copy()
        k = 0
        for j in self.joints:
            t = t @ j.origin
            if j.type == "fixed":
                continue
            a = q[..., k]
            k += 1
            m = np.broadcast_to(np.eye(4), (*lead, 4, 4)).copy()
            if j.type == "prismatic":
                m[..., :3, 3] = a[..., None] * j.axis
            else:
                m[..., :3, :3] = _axis_rotation(j.axis, a)
            t = t @ m
        return t

    # -- loading and saving --------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "joints": [j.to_dict() for j in self.joints]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Chain:
        return cls(
            [
                Joint(
                    j["name"],
                    j["type"],
                    np.asarray(j["origin"], float),
                    np.asarray(j["axis"], float),
                )
                for j in d["joints"]
            ],
            d.get("name", ""),
        )

    @classmethod
    def from_urdf(cls, urdf: str | Path, base: str, tip: str, name: str = "") -> Chain:
        """The chain from link `base` to link `tip` of a URDF file (or URDF text)."""
        text = Path(urdf).read_text() if not str(urdf).lstrip().startswith("<") else str(urdf)
        root = ET.fromstring(text)
        by_child: dict[str, ET.Element] = {}
        for j in root.findall("joint"):
            child = j.find("child")
            if child is not None:
                by_child[child.attrib["link"]] = j
        path: list[ET.Element] = []
        link = tip
        while link != base:
            step = by_child.get(link)
            if step is None:
                raise ValueError(f"no joint path from {base!r} to {tip!r}")
            path.append(step)
            parent = step.find("parent")
            assert parent is not None
            link = parent.attrib["link"]
        joints = []
        for j in reversed(path):
            o = j.find("origin")
            xyz = [
                float(v)
                for v in (o.attrib.get("xyz", "0 0 0") if o is not None else "0 0 0").split()
            ]
            rpy = [
                float(v)
                for v in (o.attrib.get("rpy", "0 0 0") if o is not None else "0 0 0").split()
            ]
            ax = j.find("axis")
            axis = [
                float(v)
                for v in (ax.attrib.get("xyz", "1 0 0") if ax is not None else "1 0 0").split()
            ]
            jt = j.attrib.get("type", "fixed")
            joints.append(
                Joint(j.attrib["name"], jt, _transform(xyz, euler_to_matrix(rpy)), np.array(axis))
            )
        return cls(joints, name)

    @classmethod
    def from_mjcf(
        cls,
        mjcf: str | Path,
        tip_body: str,
        tip_offset: Sequence[float] = (0.0, 0.0, 0.0),
        name: str = "",
        angle: str = "radian",
    ) -> Chain:
        """The chain from the world to body `tip_body` (plus `tip_offset` in its frame) of a
        MuJoCo XML file. Bodies may carry `pos` and `quat` or `euler` (MuJoCo's default
        intrinsic xyz sequence, in `angle` units: the file's `<compiler angle=...>`, which
        MuJoCo defaults to degrees); hinge and slide joints are read, each at the body origin
        (`pos="0 0 0"`), at most one per body."""
        text = Path(mjcf).read_text() if not str(mjcf).lstrip().startswith("<") else str(mjcf)
        root = ET.fromstring(text)
        parents = {c: p for p in root.iter() for c in p}
        tip = next((b for b in root.iter("body") if b.attrib.get("name") == tip_body), None)
        if tip is None:
            raise ValueError(f"no body {tip_body!r}")
        bodies = []
        b: ET.Element | None = tip
        while b is not None and b.tag == "body":
            bodies.append(b)
            b = parents.get(b)
        joints: list[Joint] = []
        for body in reversed(bodies):
            pos = [float(v) for v in body.attrib.get("pos", "0 0 0").split()]
            origin = _transform(pos, _mjcf_rotation(body.attrib, angle))
            moving = [
                j
                for j in body.findall("joint")
                if j.attrib.get("type", "hinge") in ("hinge", "slide")
            ]
            if len(moving) > 1:
                raise ValueError(f"body {body.attrib.get('name')!r} has several joints")
            if moving:
                j = moving[0]
                if any(float(v) != 0 for v in j.attrib.get("pos", "0 0 0").split()):
                    raise ValueError(f"joint {j.attrib.get('name')!r}: only pos 0 0 0 is supported")
                axis = np.array([float(v) for v in j.attrib.get("axis", "0 0 1").split()])
                jt = "prismatic" if j.attrib.get("type") == "slide" else "revolute"
                joints.append(Joint(j.attrib.get("name", ""), jt, origin, axis))
            else:
                joints.append(Joint(str(body.attrib.get("name", "")), "fixed", origin))
        if any(tip_offset):
            joints.append(Joint("tip", "fixed", _transform(tip_offset, np.eye(3))))
        return cls(joints, name)


def _mjcf_rotation(attrib: dict[str, str], angle: str) -> F64:
    if "quat" in attrib:
        return quat_to_matrix([float(v) for v in attrib["quat"].split()], scalar_first=True)
    if "euler" in attrib:
        e = np.array([float(v) for v in attrib["euler"].split()])
        if angle == "degree":
            e = np.deg2rad(e)
        r: F64 = np.eye(3)
        for k in range(3):  # intrinsic x, y, z: rotate about the moving axes
            r = np.matmul(r, _axis_rotation(np.eye(3)[k], np.asarray(e[k], dtype=np.float64)))
        return r
    if any(k in attrib for k in ("axisangle", "xyaxes", "zaxis")):
        raise ValueError("only quat and euler body orientations are supported")
    return np.eye(3)


def _axis_rotation(axis: F64, angle: F64) -> F64:
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    t = 1 - c
    r = np.stack(
        [
            c + x * x * t, x * y * t - z * s, x * z * t + y * s,
            y * x * t + z * s, c + y * y * t, y * z * t - x * s,
            z * x * t - y * s, z * y * t + x * s, c + z * z * t,
        ],
        axis=-1,
    )  # fmt: skip
    return r.reshape(*np.shape(angle), 3, 3)


_DATA = Path(__file__).with_name("robots.json")


def builtin_chains() -> list[str]:
    """Names of the built-in chains."""
    return sorted(json.loads(_DATA.read_text()))


def chain(name_or_spec: str | dict[str, Any] | Chain) -> Chain:
    """A built-in chain by name, a chain from its `to_dict()` form, or a chain as is."""
    if isinstance(name_or_spec, Chain):
        return name_or_spec
    if isinstance(name_or_spec, dict):
        return Chain.from_dict(name_or_spec)
    specs = json.loads(_DATA.read_text())
    if name_or_spec not in specs:
        raise KeyError(f"no built-in chain {name_or_spec!r}; built in: {sorted(specs)}")
    return Chain.from_dict(specs[name_or_spec])

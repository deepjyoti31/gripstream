"""Common action and state spaces across robots.

- `Layout`: a shared vector layout (end-effector pose with a chosen rotation format, gripper,
  joints, base velocity), `Layout.ee()` and `Layout.joints()`.
- `SpaceMapping` and `Source`: how one dataset's columns fill a layout (copies, rotation
  conversions, forward kinematics, homogeneous matrices; absolute or delta actions).
- `SharedSpaceDataset`: a loader dataset in the shared layout, with masks, action modes
  (absolute, relative, delta) and per-robot normalisation; mix several with `MixtureDataset`.
- `gripstream.spaces.rotations` and `gripstream.spaces.kinematics` (`Chain`, built-in arms).
"""

from __future__ import annotations

from gripstream.spaces.dataset import SharedSpaceDataset
from gripstream.spaces.kinematics import Chain, Joint, builtin_chains, chain
from gripstream.spaces.layout import Component, Layout, Source, SpaceMapping, compose, relative
from gripstream.spaces.rotations import ROTATION_FORMATS, convert, from_matrix, to_matrix

__all__ = [
    "ROTATION_FORMATS",
    "Chain",
    "Component",
    "Joint",
    "Layout",
    "SharedSpaceDataset",
    "Source",
    "SpaceMapping",
    "builtin_chains",
    "chain",
    "compose",
    "convert",
    "from_matrix",
    "relative",
    "to_matrix",
]

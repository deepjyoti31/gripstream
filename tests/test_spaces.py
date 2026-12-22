from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from gripstream.loader import GsxFrameDataset, MixtureDataset, NumpyLoader
from gripstream.schema import Stream, StreamKind
from gripstream.spaces import (
    ROTATION_FORMATS,
    Chain,
    Layout,
    SharedSpaceDataset,
    Source,
    SpaceMapping,
    builtin_chains,
    chain,
    compose,
    convert,
    from_matrix,
    relative,
    to_matrix,
)
from gripstream.spaces.rotations import quat_to_matrix
from gripstream.testing import make_episode

URDF = """<robot name="two">
  <link name="base"/><link name="l1"/><link name="l2"/><link name="tip"/>
  <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 0 1"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/>
    <origin xyz="0.5 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/></joint>
  <joint name="t" type="fixed"><parent link="l2"/><child link="tip"/>
    <origin xyz="0.25 0 0" rpy="0 0 1.5707963267948966"/></joint>
</robot>"""

MJCF = """<mujoco><worldbody>
  <body name="base" pos="1 0 0" euler="0 0 3.141592653589793">
    <body name="l1" pos="0 0 0.1"><joint name="j1" axis="0 0 1"/>
      <body name="l2" pos="0.5 0 0"><joint name="j2" axis="0 0 1"/>
        <body name="slider" pos="0.25 0 0"><joint name="s" type="slide" axis="1 0 0"/></body>
      </body>
    </body>
  </body>
</worldbody></mujoco>"""


def _random_rotations(n: int, seed: int = 0) -> np.ndarray:
    q = np.random.default_rng(seed).normal(size=(n, 4))
    return quat_to_matrix(q / np.linalg.norm(q, axis=1, keepdims=True))


def test_rotation_formats_round_trip() -> None:
    r = _random_rotations(500)
    for fmt in ROTATION_FORMATS:
        v = from_matrix(r, fmt)
        assert v.shape == (500, ROTATION_FORMATS[fmt])
        assert np.allclose(to_matrix(v, fmt), r, atol=1e-12), fmt
    q = from_matrix(r, "quat_xyzw")
    assert (q[:, 3] >= 0).all()
    assert np.array_equal(convert(q, "quat_xyzw", "quat_wxyz")[:, 0], q[:, 3])
    assert np.allclose(
        to_matrix([0, 0, math.pi / 2], "euler_xyz"), [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    )
    assert np.allclose(to_matrix([0, 0, 0], "axis_angle"), np.eye(3))
    with pytest.raises(ValueError):
        to_matrix([1, 2], "nope")


def test_urdf_and_mjcf_chains() -> None:
    c = Chain.from_urdf(URDF, "base", "tip")
    assert c.joint_names == ["j1", "j2"] and c.dof == 2
    t = c.fk([0.0, 0.0])
    assert np.allclose(t[:3, 3], [0.75, 0, 0.1])
    t = c.fk(np.array([[math.pi / 2, 0.0], [0.0, math.pi / 2]]))
    assert np.allclose(t[0, :3, 3], [0, 0.75, 0.1]) and np.allclose(t[1, :3, 3], [0.5, 0.25, 0.1])
    assert np.allclose(t[1, :3, :3], to_matrix([0, 0, math.pi], "euler_xyz"))
    m = Chain.from_mjcf(MJCF, "slider")
    assert m.dof == 3
    assert np.allclose(m.fk([0, 0, 0.1])[:3, 3], [1 - 0.85, 0, 0.1], atol=1e-12)
    again = Chain.from_dict(c.to_dict())
    assert np.allclose(again.fk([0.3, -0.2]), c.fk([0.3, -0.2]))
    with pytest.raises(ValueError, match="joints"):
        c.fk([0.0])
    assert {"so101", "aloha_left", "aloha_right"} <= set(builtin_chains())
    assert chain("so101").dof == 5 and chain("aloha_left").dof == 6
    # ALOHA's arms face each other: at zero joints both grippers point to the table centre
    left, right = chain("aloha_left").fk(np.zeros(6)), chain("aloha_right").fk(np.zeros(6))
    assert np.allclose(left[:3, 3] * [-1, 1, 1], right[:3, 3], atol=1e-3)


def _mapping(layout: Layout) -> SpaceMapping:
    state = {
        "arm0.pos": {
            "type": "fk",
            "stream": "observation.state",
            "columns": [0, 1],
            "chain": Chain.from_urdf(URDF, "base", "tip").to_dict(),
            "part": "pos",
        },
        "arm0.rot": {
            "type": "fk",
            "stream": "observation.state",
            "columns": [0, 1],
            "chain": Chain.from_urdf(URDF, "base", "tip").to_dict(),
            "part": "rot",
        },
        "arm0.gripper": {"type": "copy", "stream": "observation.state", "columns": [6]},
        "arm0.joints": {
            "type": "copy",
            "stream": "observation.state",
            "columns": [0, 1, 2, 3, 4, 5],
        },
    }
    action = {
        "arm0.pos": {"type": "copy", "stream": "action", "columns": [0, 1, 2], "scale": 0.05},
        "arm0.rot": {
            "type": "rotation",
            "stream": "action",
            "columns": [3, 4, 5],
            "format": "axis_angle",
            "scale": 0.1,
        },
        "arm0.gripper": {"type": "copy", "stream": "action", "columns": [6]},
    }
    return SpaceMapping(
        layout, state, action, {"arm0.pos": "delta", "arm0.rot": "delta"}, name="toy"
    )


def test_mapping_conversion_and_round_trip() -> None:
    layout = Layout.ee(arms=2, rotation="quat_wxyz", joints=7)
    assert layout.size == 2 * (3 + 4 + 1 + 7) and layout.names()[0] == "arm0.pos.0"
    m = _mapping(layout)
    assert m.state_mask.sum() == 3 + 4 + 1 + 6 and not m.state_mask[layout.slices["arm1.pos"]].any()
    rng = np.random.default_rng(1)
    s = rng.uniform(-1, 1, size=(20, 7)).astype(np.float32)
    a = rng.uniform(-1, 1, size=(20, 7)).astype(np.float32)
    shared = m.state_to_shared({"observation.state": s})
    t = Chain.from_urdf(URDF, "base", "tip").fk(s[:, :2].astype(np.float64))
    assert np.allclose(shared[:, layout.slices["arm0.pos"]], t[:, :3, 3])
    assert np.allclose(to_matrix(shared[:, layout.slices["arm0.rot"]], "quat_wxyz"), t[:, :3, :3])
    back = m.to_source("state", shared)["observation.state"]
    assert np.array_equal(back[:, [0, 1, 2, 3, 4, 5, 6]].astype(np.float32), s)
    with pytest.raises(ValueError, match="delta"):
        m.action_to_shared({"action": a})
    act = m.action_to_shared({"action": a}, shared)
    pos = layout.slices["arm0.pos"]
    assert np.allclose(act[:, pos], shared[:, pos] + 0.05 * a[:, :3])
    want = to_matrix(0.1 * a[:, 3:6], "axis_angle") @ to_matrix(
        shared[:, layout.slices["arm0.rot"]], "quat_wxyz"
    )
    assert np.allclose(to_matrix(act[:, layout.slices["arm0.rot"]], "quat_wxyz"), want)
    # relative inverts compose
    comps = ["arm0.pos", "arm0.rot", "arm0.gripper"]
    rel = relative(layout, shared, act, comps)
    again = compose(layout, shared, rel, comps)
    assert np.allclose(to_matrix(again[:, layout.slices["arm0.rot"]], "quat_wxyz"), want)
    # saved and loaded
    m2 = SpaceMapping.from_dict(m.to_dict())
    assert np.array_equal(m2.state_to_shared({"observation.state": s}), shared)


def test_mapping_errors() -> None:
    layout = Layout.ee()
    with pytest.raises(KeyError, match="no component"):
        SpaceMapping(layout, {"arm3.pos": Source("copy", "s", [0, 1, 2])}, {})
    with pytest.raises(ValueError, match="rotation"):
        SpaceMapping(layout, {"arm0.rot": Source("copy", "s", [0])}, {})
    with pytest.raises(ValueError, match="needs the same component"):
        SpaceMapping(layout, {}, {"arm0.pos": Source("copy", "a", [0, 1, 2])}, "delta")
    with pytest.raises(ValueError, match="12 or 16"):
        Source("pose_matrix", "s", [0, 1, 2])
    with pytest.raises(ValueError, match="holds 3"):
        SpaceMapping(layout, {"arm0.pos": Source("copy", "s", [0, 1, 2, 3])}, {})


def test_pose_matrix_column_major() -> None:
    r = _random_rotations(4, seed=3)
    t = np.broadcast_to(np.eye(4), (4, 4, 4)).copy()
    t[:, :3, :3] = r
    t[:, :3, 3] = [[1, 2, 3]] * 4
    col = t.transpose(0, 2, 1).reshape(4, 16)
    layout = Layout.ee(rotation="matrix")
    m = SpaceMapping(
        layout,
        {
            "arm0.pos": Source("pose_matrix", "s", list(range(16)), order="col", part="pos"),
            "arm0.rot": Source("pose_matrix", "s", list(range(16)), order="col", part="rot"),
        },
        {},
    )
    out = m.state_to_shared({"s": col})
    assert np.allclose(out[:, :3], [1, 2, 3]) and np.allclose(out[:, 3:12].reshape(4, 3, 3), r)


@pytest.fixture(scope="module")
def two_robots(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    pytest.importorskip("zstandard")
    pytest.importorskip("av")
    from gripstream.format import PackOptions, pack

    base = tmp_path_factory.mktemp("spaces")
    a = [make_episode(i, num_frames=20, fps=10, image_size=(16, 16)) for i in range(2)]
    b = []
    for i in range(2):
        ep = make_episode(
            10 + i, num_frames=15, fps=10, image_size=(24, 24), state_dim=6, action_dim=6
        )
        n = 15
        t = np.arange(n) / 10
        q = np.random.default_rng(i).normal(size=(n, 4))
        ep.streams["observation.eef_quat"] = Stream(
            "observation.eef_quat",
            StreamKind.STATE,
            (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32),
            t,
        )
        b.append(ep)
    pack(a, base / "a", PackOptions(profile="random_access"), name="a")
    pack(b, base / "b", PackOptions(profile="random_access"), name="b")
    return base / "a", base / "b"


def _robot_b(layout: Layout) -> SpaceMapping:
    return SpaceMapping(
        layout,
        {
            "arm0.pos": Source("copy", "observation.state", [0, 1, 2]),
            "arm0.rot": Source(
                "rotation", "observation.eef_quat", [0, 1, 2, 3], format="quat_xyzw"
            ),
            "arm0.gripper": Source("copy", "observation.state", [5]),
        },
        {
            "arm0.pos": Source("copy", "action", [0, 1, 2]),
            "arm0.gripper": Source("copy", "action", [5]),
        },
        name="b",
    )


def test_shared_space_dataset_and_mixture(two_robots: tuple[Path, Path]) -> None:
    pa, pb = two_robots
    layout = Layout.ee(arms=2, rotation="rot6d", joints=7)
    ma = _mapping(layout)
    mb = _robot_b(layout)
    delta = {"observation.state": [-0.1, 0.0]}
    src_a = GsxFrameDataset(pa, delta_timestamps=delta, chunk_len=4, image_dtype="uint8")
    src_b = GsxFrameDataset(
        pb,
        delta_timestamps={**delta, "observation.eef_quat": [-0.1, 0.0]},
        chunk_len=4,
        image_dtype="uint8",
    )
    da = SharedSpaceDataset(
        src_a, ma, action_mode="relative", rename={"observation.images.cam0": "observation.image"}
    )
    db = SharedSpaceDataset(
        src_b,
        mb,
        action_mode="absolute",
        normalize="mean_std",
        rename={"observation.images.cam0": "observation.image"},
    )
    item = da[5]
    assert item["observation.state"].shape == (2, layout.size)
    assert item["action"].shape == (4, layout.size) and item["action"].dtype == np.float32
    assert item["action_is_pad"].shape == (4,) and item["observation.state_is_pad"].shape == (2,)
    assert item["robot"] == "toy" and "observation.image" in item
    assert not item["action"][:, ~ma.action_mask].any()
    # relative position actions: the absolute target minus the current state position
    raw = src_a[5]
    s_now = ma.state_to_shared({"observation.state": raw["observation.state"][-1:]})
    s_at = da._state_at_actions(5)
    absolute = ma.action_to_shared({"action": raw["action"]}, s_at)
    pos = layout.slices["arm0.pos"]
    assert np.allclose(item["action"][:, pos], absolute[:, pos] - s_now[:, pos], atol=1e-6)
    # per-robot normalisation: masked dims 0, unmasked roughly standardised
    acts = np.concatenate([db[i]["action"] for i in range(len(db))])
    m = mb.action_mask
    assert not acts[:, ~m].any()
    assert np.allclose(acts[:, m].mean(0), 0, atol=0.35)
    assert db.norm_stats["action"]["std"][layout.slices["arm1.pos"].start] == 1.0
    mix = MixtureDataset([da, db], image_size=(16, 16))
    batch = [mix[i] for i in (0, len(da), 3, len(da) + 7)]
    assert {b["robot"] for b in batch} == {"toy", "b"}
    assert all(b["action"].shape == (4, layout.size) for b in batch)
    assert all(b["observation.image"].shape == (3, 16, 16) for b in batch)
    with pytest.raises(ValueError, match="normalised by the source"):
        SharedSpaceDataset(GsxFrameDataset(pb, normalize=True), mb)
    # with uint8 items (the default) the loaders scale the renamed camera per batch
    dc = SharedSpaceDataset(
        GsxFrameDataset(pa, chunk_len=4),
        ma,
        rename={"observation.images.cam0": "observation.image"},
    )
    assert dc.image_keys == ("observation.image",) and dc.batch_image_dtype == "float"
    assert dc[0]["observation.image"].dtype == np.uint8
    loader = NumpyLoader(dc, batch_size=4, num_workers=0, shuffle=None)
    img = next(iter(loader))["observation.image"]
    assert img.dtype == np.float32 and 0.0 <= img.min() and img.max() <= 1.0


def test_shared_space_datasets_interleave(two_robots: tuple[Path, Path]) -> None:
    """The loaders' default shuffle, alone and in a mixture, gives the samples indexing gives."""
    pa, _ = two_robots
    layout = Layout.ee(rotation="rot6d", joints=7)

    def shared() -> SharedSpaceDataset:
        return SharedSpaceDataset(
            GsxFrameDataset(pa, chunk_len=3),
            _mapping(layout),
            action_mode="relative",
            normalize="mean_std",
            rename={"observation.images.cam0": "observation.image"},
        )

    want = MixtureDataset([shared(), shared()])
    index = {}
    for i in range(len(want)):
        it = want[i]
        index[tuple(int(it[k]) for k in ("dataset_index", "episode_index", "frame_index"))] = it
    for data in (shared(), MixtureDataset([shared(), shared()], weights=[1, 2])):
        seen = 0
        for b in NumpyLoader(data, 4, num_workers=0, image_dtype="uint8"):
            for j in range(4):
                d = int(b["dataset_index"][j]) if "dataset_index" in b else 0
                it = index[d, int(b["episode_index"][j]), int(b["frame_index"][j])]
                for k in ("observation.state", "action", "action_mask", "observation.image"):
                    np.testing.assert_array_equal(b[k][j], it[k], err_msg=k)
                seen += 1
        assert seen > len(data) - 4
    one = shared()
    one.set_image_format("yuv420")
    assert list(one.yuv_streams) == ["observation.image"]
    assert one[0]["observation.image"].ndim == 1


def test_delta_actions_use_the_state_at_each_step(two_robots: tuple[Path, Path]) -> None:
    pa, _ = two_robots
    layout = Layout.ee(rotation="rot6d", joints=7)
    m = _mapping(layout)
    src = GsxFrameDataset(pa, chunk_len=3)
    d = SharedSpaceDataset(src, m)
    states = m.state_to_shared({"observation.state": src.ds.read(0, "observation.state")})
    acts = src.ds.read(0, "action")
    item = d[4]
    pos = layout.slices["arm0.pos"]
    want = states[4:7, pos] + 0.05 * acts[4:7, :3]
    assert np.allclose(item["action"][:, pos], want, atol=1e-6)

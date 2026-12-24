from __future__ import annotations

import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gripstream.integrations.lerobot import LeRobotAdapter, delta_timestamps, feature_specs
from gripstream.testing import make_episode

torch = pytest.importorskip("torch")
pytest.importorskip("zstandard")
pytest.importorskip("av")

ROOT = Path(__file__).resolve().parents[1]
CAM = "observation.images.cam0"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from gripstream.format import PackOptions, pack

    eps = [
        make_episode(i, num_frames=30, fps=10.0, image_size=(32, 40), state_dim=3, action_dim=2)
        for i in range(2)
    ]
    out = tmp_path_factory.mktemp("adapter") / "d"
    pack(eps, out, PackOptions(profile="random_access"), name="d")
    return out


def _cfg(**kw: object) -> SimpleNamespace:
    base = {
        "observation_delta_indices": [-1, 0],
        "action_delta_indices": list(range(-1, 7)),
        "reward_delta_indices": None,
        "input_features": {},
        "output_features": {},
    }
    base.update(kw)
    return SimpleNamespace(**base)


def test_feature_specs_and_delta(dataset: Path) -> None:
    a = LeRobotAdapter(dataset)
    specs = a.specs
    assert specs["observation.images.cam0"] == ("VISUAL", (3, 32, 40))
    assert specs["observation.state"] == ("STATE", (3,))
    assert specs["action"] == ("ACTION", (2,))
    assert a.fps == 10.0
    d = a.delta_timestamps(_cfg())
    assert d["action"][0] == pytest.approx(-0.1) and len(d["action"]) == 8
    assert d["observation.state"] == pytest.approx([-0.1, 0.0])
    assert feature_specs(
        {"streams": {"observation.environment_state": {"kind": "state", "shape": [4]}}}
    ) == {"observation.environment_state": ("ENV", (4,))}
    assert delta_timestamps(_cfg(observation_delta_indices=None), 10.0, specs).keys() == {"action"}


def test_stats_layout(dataset: Path) -> None:
    s = LeRobotAdapter(dataset).stats()
    assert s["observation.images.cam0"]["mean"].shape == (3, 1, 1)
    assert s["action"]["min"].shape == (2,) and "q99" in s["action"]
    assert isinstance(s["action"]["std"], torch.Tensor)


def test_dataloader_batches_and_rename(dataset: Path) -> None:
    a = LeRobotAdapter(dataset, rename_map={"observation.images.cam0": "observation.image"})
    feats = {"observation.image": 1, "observation.state": 1}
    cfg = _cfg(input_features=feats, output_features={"action": 1})
    b = next(iter(a.dataloader(cfg, batch_size=4, num_workers=0)))
    assert b["observation.image"].shape == (4, 2, 3, 32, 40)
    assert (
        b["observation.image"].dtype == torch.float32 and float(b["observation.image"].max()) <= 1
    )
    assert b["observation.image_is_pad"].shape == (4, 2)
    assert b["action"].shape == (4, 8, 2) and b["action_is_pad"].dtype == torch.bool
    assert "observation.images.cam0" not in b
    # Values match the packed data: the current state (offset 0) is frame `frame_index`.
    from gripstream.format.reader import GsxDataset

    ds = GsxDataset(dataset)
    ep = int(b["episode_index"][0])
    f = int(b["frame_index"][0])
    np.testing.assert_array_equal(
        b["observation.state"][0, 1].numpy(), ds.read(ep, "observation.state")[f]
    )


def test_dataloader_uses_the_default_shuffle(dataset: Path) -> None:
    """A global shuffle made the adapter several times slower than `make_dataloader`."""
    from gripstream.loader import make_dataloader

    a = LeRobotAdapter(dataset)
    ours = a.dataloader(_cfg(), num_workers=0, batch_size=4)
    plain = make_dataloader(a.dataset(_cfg(), image_dtype=None), num_workers=0, batch_size=4)
    assert ours.state_dict()["order"] == plain.state_dict()["order"]
    params = inspect.signature(a.dataloader).parameters
    default = inspect.signature(make_dataloader).parameters
    assert params["num_workers"].default == default["num_workers"].default
    uniform = a.dataloader(_cfg(), num_workers=0, batch_size=4, shuffle="global")
    assert uniform.state_dict()["order"] != plain.state_dict()["order"]


def test_real_lerobot_policy_forward(dataset: Path) -> None:
    pytest.importorskip("lerobot")
    pytest.importorskip("diffusers")
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    a = LeRobotAdapter(dataset)
    cfg = a.configure(
        DiffusionConfig(
            device="cpu",
            horizon=8,
            n_action_steps=4,
            down_dims=(32, 64),
            crop_shape=(28, 36),
            pretrained_backbone_weights=None,
        )
    )
    policy = get_policy_class(cfg.type)(cfg)
    pre, _ = make_pre_post_processors(cfg, dataset_stats=a.stats())
    b = next(iter(a.dataloader(cfg, batch_size=2, num_workers=0)))
    loss, _ = policy.forward(pre(b))
    assert torch.isfinite(loss)


def test_example_policies_train_step(dataset: Path) -> None:
    pytest.importorskip("torchvision")
    sys.path.insert(0, str(ROOT / "examples"))
    try:
        from data import load
        from models import ACTConfig, ACTPolicy, DiffusionConfig, DiffusionPolicy
    finally:
        sys.path.pop(0)
    cam = "observation.images.cam0"
    delta = {
        cam: [-0.1, 0.0],
        "observation.state": [-0.1, 0.0],
        "action": [i / 10 for i in range(-1, 7)],
    }
    batches, stats, fps = load(f"gsx:{dataset}", delta, batch_size=4, num_workers=0)
    assert fps == 10.0
    b = next(batches)
    batch = {
        "observation.image": b[cam],
        "observation.state": b["observation.state"],
        "action": b["action"],
        "action_is_pad": b["action_is_pad"],
    }
    dp = DiffusionPolicy(
        stats["observation.state"],
        stats["action"],
        DiffusionConfig(horizon=8, crop=28, down_dims=(32, 64), train_timesteps=4),
    )
    loss = dp.loss(batch)
    loss.backward()
    assert torch.isfinite(loss)
    dp.eval()
    assert dp.sample(batch["observation.image"][:1], batch["observation.state"][:1]).shape == (
        1,
        8,
        2,
    )
    act = ACTPolicy(
        stats["observation.state"],
        stats["action"],
        ACTConfig(chunk=8, d_model=64, heads=4, ff=128, crop=28),
    )
    single = {
        **batch,
        "observation.image": batch["observation.image"][:, -1],
        "observation.state": batch["observation.state"][:, -1],
    }
    loss2, parts = act.loss(single)
    loss2.backward()
    assert torch.isfinite(loss2) and parts["kl"] >= 0
    act.eval()
    assert act.predict(single["observation.image"], single["observation.state"]).shape == (4, 8, 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"image_format": "yuv420"},  # converted in the collate step
        {"image_format": "yuv420", "device": "cpu"},  # what a GPU loader does by default
        {"device": "cpu", "dataset_kwargs": {"video_decode": "device"}},
        {"device": "cpu", "dataset_kwargs": {"video_decode": "device"}, "resize": (24, 24)},
    ],
)
def test_renamed_cameras_reach_the_policy_as_images(dataset: Path, kwargs: dict) -> None:
    new = "observation.image"
    size = kwargs.pop("resize", None)
    frames = {}
    for key in (CAM, new):
        a = LeRobotAdapter(dataset, {CAM: key} if key != CAM else None, image_size=size)
        cfg = _cfg(input_features={key: 1, "observation.state": 1}, output_features={"action": 1})
        loader = a.dataloader(cfg, batch_size=4, shuffle=None, num_workers=0, **kwargs)
        batch = next(iter(loader))
        assert key in batch and (key == CAM or CAM not in batch)
        frames[key] = batch[key]
    assert frames[new].shape == (4, 2, 3, *(size or (32, 40)))
    assert frames[new].dtype == torch.float32 and 0.5 < float(frames[new].max()) <= 1.0
    assert torch.equal(frames[new], frames[CAM])


def test_renamed_dataset_limits_yuv_by_the_new_names(dataset: Path) -> None:
    new = "observation.image"
    ds = LeRobotAdapter(dataset, {CAM: new}).dataset(_cfg(), image_dtype=None)
    ds.set_image_format("yuv420")
    assert list(ds.yuv_streams) == [new] == list(ds.image_keys)
    ds.set_image_format("yuv420", [CAM])
    assert ds.yuv_streams == {}
    ds.set_image_format("yuv420", [new])
    assert list(ds.yuv_streams) == [new] and ds[0][new].ndim == 2

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import PackOptions, pack
from gripstream.loader import GsxFrameDataset, NumpyLoader
from gripstream.testing import make_episode

pytest.importorskip("av")

FPS = 10.0


@pytest.fixture(scope="module")
def packed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    eps = [make_episode(i, num_frames=20 + 5 * i, fps=FPS, image_size=(32, 32)) for i in range(3)]
    out = tmp_path_factory.mktemp("gsx") / "ds"
    pack(eps, out, PackOptions(profile="random_access"))
    return out


def _keys(batch: dict[str, Any]) -> list[tuple[int, int]]:
    return list(zip(batch["episode_index"].tolist(), batch["frame_index"].tolist(), strict=True))


def test_item_layout_and_types(packed: Path) -> None:
    chw = GsxFrameDataset(packed, chunk_len=4, image_dtype="float")
    hwc = GsxFrameDataset(packed, chunk_len=4, image_layout="hwc", image_dtype="uint8")
    a, b = chw[5], hwc[5]
    assert a["observation.images.cam0"].shape == (3, 32, 32)
    assert a["observation.images.cam0"].dtype == np.float32
    assert b["observation.images.cam0"].shape == (32, 32, 3)
    assert b["observation.images.cam0"].dtype == np.uint8
    np.testing.assert_array_equal(
        np.moveaxis(b["observation.images.cam0"], -1, 0).astype(np.float32) / 255,
        a["observation.images.cam0"],
    )
    assert a["action"].shape == (4, 7) and a["action_is_pad"].dtype == np.bool_
    with pytest.raises(ValueError):
        GsxFrameDataset(packed, image_layout="nhwc")


@pytest.mark.parametrize("shuffle", ["interleave", "block", "chunk", "global", None])
def test_numpy_loader_covers_epoch(packed: Path, shuffle: str | None) -> None:
    ds = GsxFrameDataset(packed, chunk_len=4)
    with NumpyLoader(ds, batch_size=8, num_workers=2, shuffle=shuffle, drop_last=False) as dl:
        seen = []
        n = 0
        for batch in dl:
            assert batch["observation.images.cam0"].shape[1:] == (3, 32, 32)
            assert batch["action"].shape[1:] == (4, 7)
            assert isinstance(batch["task"], list)
            seen.extend(_keys(batch))
            n += 1
        assert n == len(dl)
    assert len(seen) == len(ds) == len(set(seen))


def test_numpy_matches_torch(packed: Path) -> None:
    """Done-when for M12: the same indices give identical batches in NumPy and PyTorch."""
    torch = pytest.importorskip("torch")
    from gripstream.loader import GsxTorchDataset, make_dataloader

    kw: dict[str, Any] = {
        "delta_timestamps": {"observation.state": [-0.1, 0.0]},
        "chunk_len": 6,
        "normalize": True,
    }
    for shuffle in ("block", "chunk"):
        tdl = make_dataloader(
            GsxTorchDataset(packed, **kw), batch_size=8, num_workers=2, shuffle=shuffle, seed=3
        )
        with NumpyLoader(
            GsxFrameDataset(packed, **kw), batch_size=8, num_workers=2, shuffle=shuffle, seed=3
        ) as ndl:
            pairs = list(zip(tdl, ndl, strict=True))
        assert pairs
        for tb, nb in pairs:
            assert set(tb) == set(nb)
            for k, v in tb.items():
                if isinstance(v, torch.Tensor):
                    assert v.numpy().dtype == nb[k].dtype, k
                    np.testing.assert_array_equal(v.numpy(), nb[k], err_msg=k)
                else:
                    assert list(v) == nb[k]


def test_epochs_and_persistent_workers(packed: Path) -> None:
    ds = GsxFrameDataset(packed, streams=["action"])
    with NumpyLoader(ds, batch_size=5, num_workers=2, shuffle="global", seed=1) as dl:
        first = [_keys(b) for b in dl]
        pool = dl._pool
        again = [_keys(b) for b in dl]
        assert dl._pool is pool  # workers persist across epochs
        assert first == again  # same epoch, same order
        dl.set_epoch(1)
        it = iter(dl)
        next(it)  # abandon this epoch part-way; stale results must not leak
        third = [_keys(b) for b in dl]
        assert third != first
        assert sorted(k for b in third for k in b) == sorted(k for b in first for k in b)


def test_in_process_loader(packed: Path) -> None:
    ds = GsxFrameDataset(packed, streams=["action"])
    a = [b["action"] for b in NumpyLoader(ds, batch_size=7, num_workers=0, shuffle=None)]
    with NumpyLoader(ds, batch_size=7, num_workers=2, shuffle=None) as dl:
        b = [x["action"] for x in dl]
    assert len(a) == len(b) == len(ds) // 7
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)


class _Broken:
    def __len__(self) -> int:
        return 10

    def __getitem__(self, i: int) -> dict[str, Any]:
        if i == 7:
            raise ValueError("bad sample")
        return {"x": np.array(i)}


def test_worker_error_is_raised() -> None:
    dl = NumpyLoader(_Broken(), batch_size=2, num_workers=2, shuffle=None)
    with pytest.raises(RuntimeError, match="bad sample"):
        list(dl)
    assert dl._pool is None


def test_jax_training_step_on_cpu(packed: Path) -> None:
    """Done-when for M12: a JAX training step runs on CPU from the NumPy loader."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from gripstream.loader.jax import prefetch_to_device

    ds = GsxFrameDataset(
        packed, chunk_len=4, image_dtype="uint8", image_layout="hwc", normalize=True
    )

    def loss_fn(params: dict[str, Any], batch: dict[str, Any]) -> Any:
        img = batch["observation.images.cam0"].astype(jnp.float32) / 255.0
        feats = jnp.concatenate([img.mean(axis=(1, 2)), batch["observation.state"]], axis=-1)
        pred = (feats @ params["w"] + params["b"]).reshape(-1, 4, 7)
        err = (pred - batch["action"]) ** 2
        return jnp.mean(jnp.where(batch["action_is_pad"][..., None], 0.0, err))

    @jax.jit
    def step(params: dict[str, Any], batch: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        loss, grads = jax.value_and_grad(loss_fn)(params, batch)
        return jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, params, grads), loss

    params = {"w": jnp.zeros((3 + 7, 28)), "b": jnp.zeros(28)}
    arrays_only = ("observation.images.cam0", "observation.state", "action", "action_is_pad")
    losses = []
    with NumpyLoader(ds, batch_size=8, num_workers=2, seed=0) as dl:
        for epoch in range(3):
            dl.set_epoch(epoch)
            for batch in prefetch_to_device(dl, size=2):
                assert isinstance(batch["action"], jax.Array)
                assert batch["action"].devices() == {jax.devices("cpu")[0]}
                params, loss = step(params, {k: batch[k] for k in arrays_only})
                losses.append(float(loss))
    assert len(losses) == 3 * (len(ds) // 8)
    assert np.isfinite(losses).all()
    assert np.mean(losses[-3:]) < np.mean(losses[:3])


def test_uint8_workers_float_batches(packed: Path) -> None:
    """M49: workers send uint8 frames and loaders scale whole batches to the same floats the
    dataset gives with image_dtype="float"; image_dtype="uint8" keeps uint8 end to end."""
    cam = "observation.images.cam0"
    default = GsxFrameDataset(packed, chunk_len=4)
    assert default.image_keys == (cam,)
    assert default[3][cam].dtype == np.uint8
    as_float = GsxFrameDataset(packed, chunk_len=4, image_dtype="float")
    kw: dict[str, Any] = {"batch_size": 4, "shuffle": None, "num_workers": 0}
    a = next(iter(NumpyLoader(default, **kw)))
    b = next(iter(NumpyLoader(as_float, **kw)))
    assert a[cam].dtype == np.float32
    np.testing.assert_array_equal(a[cam], b[cam])
    with NumpyLoader(default, **{**kw, "num_workers": 1}) as loader:
        assert loader.collate_fn([default[0]])[cam].dtype == np.uint8  # what the workers send
        np.testing.assert_array_equal(next(iter(loader))[cam], b[cam])
    raw = next(iter(NumpyLoader(default, image_dtype="uint8", **kw)))
    assert raw[cam].dtype == np.uint8
    kept = next(iter(NumpyLoader(GsxFrameDataset(packed, image_dtype="uint8"), **kw)))
    assert kept[cam].dtype == np.uint8
    with pytest.raises(ValueError):
        NumpyLoader(default, image_dtype="half", **kw)


def test_torch_loader_scales_after_workers(packed: Path) -> None:
    torch = pytest.importorskip("torch")
    from gripstream.loader import GsxTorchDataset, make_dataloader

    cam = "observation.images.cam0"
    kw: dict[str, Any] = {"batch_size": 4, "shuffle": None, "num_workers": 1, "pin_memory": False}
    a = next(iter(make_dataloader(GsxTorchDataset(packed, chunk_len=4), **kw)))
    b = next(iter(make_dataloader(GsxTorchDataset(packed, chunk_len=4, image_dtype="float"), **kw)))
    assert a[cam].dtype == torch.float32
    torch.testing.assert_close(a[cam], b[cam], rtol=0, atol=0)
    on_cpu = make_dataloader(GsxTorchDataset(packed, chunk_len=4), device="cpu", **kw)
    c = next(iter(on_cpu))
    torch.testing.assert_close(c[cam], b[cam], rtol=0, atol=0)
    raw = make_dataloader(GsxTorchDataset(packed, chunk_len=4), image_dtype="uint8", **kw)
    assert next(iter(raw))[cam].dtype == torch.uint8

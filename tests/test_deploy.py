from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.deploy import ActionQueue, Preprocessor, replay_inputs
from gripstream.loader import GsxFrameDataset
from gripstream.loader.language import LanguageConfig
from gripstream.normalize import Normalizer
from gripstream.renditions import _resize_rgb, resize_rgb_numpy
from gripstream.schema import Episode, Stream, StreamKind
from gripstream.testing import make_episode

pytest.importorskip("zstandard")
pytest.importorskip("av")

FPS = 10.0
CAM = "observation.images.cam0"
DEPTH = "observation.depth.cam0"
LOSSLESS = {"codec": "ffv1", "profile": "random_access"}
OBS = [-0.2, -0.1, 0.0]
ACT = [-0.1, 0.0, 0.1, 0.2, 0.3]


def _episodes() -> list[Episode]:
    eps = [
        make_episode(i, num_frames=18, fps=FPS, image_size=(30, 40), depth_cameras=1)
        for i in range(2)
    ]
    # a slower sensor with its own clock: the nearest-in-time lookups must match the loader's
    for ep in eps:
        t = np.arange(0, 1.8, 0.25)
        ep.streams["observation.force"] = Stream(
            "observation.force", StreamKind.STATE, np.cos(t)[:, None].astype(np.float32), t
        )
    return eps


@pytest.fixture(scope="module")
def packed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, list[Episode]]:
    from gripstream.format import PackOptions, pack

    base = tmp_path_factory.mktemp("deploy")
    eps = _episodes()
    plain = base / "plain"
    pack(eps, plain, PackOptions(**LOSSLESS), name="d")  # type: ignore[arg-type]
    rend = base / "rend"
    pack(eps, rend, PackOptions(renditions=("24x24",), rendition_mode="pad", **LOSSLESS), name="d")  # type: ignore[arg-type]
    return plain, rend, eps


def _source(ep: Episode) -> dict[str, tuple[Any, Any]]:
    return {k: (s.timestamps, s.data) for k, s in ep.streams.items()}


def _compare(loader: GsxFrameDataset, pre: Preprocessor, eps: list[Episode], **kw: Any) -> int:
    """Replay every episode and compare with the loader's samples; returns samples checked."""
    n = 0
    for e, ep in enumerate(eps):
        got = replay_inputs(pre, _source(ep), task=ep.task, **kw)
        start = loader.index.episode_range(e).start
        assert len(got) == loader.ds.episodes[e]["length"]
        for j, live in enumerate(got):
            want = loader[start + j]
            for k, v in want.items():
                if k in ("episode_index", "subtask", "subtask_index", "subtask_progress"):
                    continue
                if k == "action" or k == "action_is_pad":
                    assert k not in live
                    continue
                assert k in live, k
                if k == "observation.force":
                    # slower than the anchor: training takes the nearest sample (which can be
                    # up to half its period ahead), live inputs the latest one
                    s = ep.streams[k]
                    t0 = float(want["timestamp"])
                    latest = int(np.searchsorted(s.timestamps, t0 + 1e-9, side="right")) - 1
                    assert np.array_equal(live[k], pre.convert(k, s.data[latest]))
                    continue
                if isinstance(v, str):
                    assert live[k] == v, (k, j)
                else:
                    a, b = np.asarray(live[k]), np.asarray(v)
                    assert a.dtype == b.dtype and a.shape == b.shape, (k, a.dtype, b.dtype)
                    assert np.array_equal(a, b), (k, e, j)
            n += 1
    return n


@pytest.mark.parametrize("rendition", [False, True])
def test_replay_matches_the_loader(
    packed: tuple[Path, Path, list[Episode]], rendition: bool
) -> None:
    plain, rend, eps = packed
    root = rend if rendition else plain
    cam_stats = {"mean": [0.4, 0.5, 0.6], "std": [0.2, 0.25, 0.3]}
    kw: dict[str, Any] = dict(
        delta_timestamps={CAM: OBS, "observation.state": OBS, DEPTH: OBS[1:], "action": ACT},
        image_size="24x24",
        resize_mode="pad",
        normalize={"observation.state": "min_max", "action": "mean_std", CAM: "mean_std"},
        norm_stats={CAM: cam_stats},
    )
    loader = GsxFrameDataset(root, **kw)
    assert ("@" in loader._src.get(CAM, "")) == rendition
    pre = Preprocessor.from_dataset(root, n_action_steps=2, **kw)
    assert _compare(loader, pre, eps) == 36
    # the saved spec gives the same transforms
    pre2 = Preprocessor(json.loads(json.dumps(pre.spec)))
    assert _compare(loader, pre2, eps[:1]) == 18
    assert pre.spec["action"] == {
        "mode": "queue",
        "coeff": 0.01,
        "stream": "action",
        "start": 1,
        "horizon": 5,
        "n_action_steps": 2,
    }


def test_hwc_uint8_and_defaults(packed: tuple[Path, Path, list[Episode]], tmp_path: Path) -> None:
    plain, _, eps = packed
    kw: dict[str, Any] = dict(image_dtype="uint8", image_layout="hwc", chunk_len=4, normalize=True)
    loader = GsxFrameDataset(plain, **kw)
    pre = Preprocessor.from_dataset(plain, **kw)
    assert _compare(loader, pre, eps) == 36
    path = pre.save(tmp_path / "ckpt")
    assert path == tmp_path / "ckpt" / "preprocessor.json"
    again = Preprocessor.load(tmp_path / "ckpt")
    assert again.spec == pre.spec
    spec = again.input_spec()
    assert spec[CAM] == ((1, 30, 40, 3), "uint8")
    assert spec[DEPTH] == ((1, 30, 40, 1), "float32")
    assert spec["observation.state"] == ((1, 7), "float32")
    assert "action" not in spec
    assert "observation.state" in again.describe()


def test_language_tokens(packed: tuple[Path, Path, list[Episode]]) -> None:
    plain, _, eps = packed
    lang = LanguageConfig("task", tokenizer=lambda t: [len(t), 7], max_length=4)
    loader = GsxFrameDataset(plain, streams=["observation.state"], language=lang)
    pre = Preprocessor.from_dataset(plain, streams=["observation.state"], language=lang)
    task = eps[0].task
    assert task
    _compare(loader, pre, eps[:1], instruction=task)
    item = pre.prepare({"observation.state": np.zeros(7, np.float32)}, instruction=task)
    assert item["language_tokens"].tolist() == [len(task), 7, 0, 0]
    with pytest.raises(KeyError, match="not seen in training"):
        pre.prepare({"observation.state": np.zeros(7, np.float32)}, instruction="wave")
    pre.tokenizer = lambda t: [1, 2, 3, 4, 5]
    item = pre.prepare({"observation.state": np.zeros(7, np.float32)}, instruction="wave")
    assert item["language"] == "wave" and item["language_tokens"].tolist() == [1, 2, 3, 4]
    assert pre.input_spec()["language_mask"] == ((1, 4), "bool")


def test_history_is_padded_and_bounded(packed: tuple[Path, Path, list[Episode]]) -> None:
    plain, _, _ = packed
    pre = Preprocessor.from_dataset(
        plain, streams=["observation.state"], delta_timestamps={"observation.state": OBS}
    )
    for k in range(50):
        item = pre.prepare({"observation.state": np.full(7, k, np.float32)})
        if k == 0:
            assert item["observation.state_is_pad"].tolist() == [True, True, False]
            assert item["observation.state"][:, 0].tolist() == [0, 0, 0]
    assert item["observation.state"][:, 0].tolist() == [47, 48, 49]
    assert not item["observation.state_is_pad"].any()
    assert len(pre._hist["observation.state"].times) <= 4
    pre.reset()
    assert pre.prepare({"observation.state": np.ones(7, np.float32)})["frame_index"] == 0
    with pytest.raises(ValueError, match="look ahead"):
        Preprocessor.from_dataset(
            plain, streams=["observation.state"], delta_timestamps={"observation.state": [0.1]}
        )


def test_actions_unnormalised_and_queued(packed: tuple[Path, Path, list[Episode]]) -> None:
    plain, _, _ = packed
    pre = Preprocessor.from_dataset(
        plain,
        streams=["observation.state", "action"],
        delta_timestamps={"observation.state": [-0.1, 0.0], "action": [-0.1, 0, 0.1, 0.2]},
        normalize={"observation.state": "mean_std", "action": "min_max"},
        n_action_steps=2,
    )
    norm = Normalizer("min_max", GsxFrameDataset(plain).norm_stats["action"])
    calls: list[dict[str, Any]] = []
    target = np.linspace(-1, 1, 7, dtype=np.float32)

    def policy(batch: dict[str, Any]) -> Any:
        calls.append(batch)
        assert batch["observation.state"].shape == (1, 2, 7)
        k = len(calls)
        return np.stack([target * 0 + k + i / 10 for i in range(4)])[None]

    acts = [pre.act({"observation.state": np.zeros(7, np.float32)}, policy) for _ in range(5)]
    assert len(calls) == 3  # chunks at steps 0, 2 and 4
    raw = [norm(a) for a in acts]
    assert np.allclose([r[0] for r in raw], [1.1, 1.2, 2.1, 2.2, 3.1], atol=1e-5)
    assert np.allclose(pre.postprocess(norm(acts[0])), acts[0], atol=1e-5)


def test_ensemble_matches_lerobots_formula() -> None:
    rng = np.random.default_rng(0)
    h, coeff = 5, 0.3
    chunks = [rng.normal(size=(h, 2)) for _ in range(9)]
    q = ActionQueue(mode="ensemble", coeff=coeff)
    got = []
    for c in chunks:
        q.push(c)
        got.append(q.pop())
    # reference: the action for step s is the weighted mean of chunk[t][s - t] over t <= s,
    # weight exp(-coeff * age rank) with the oldest prediction first
    w = np.exp(-coeff * np.arange(h))
    for s in range(len(chunks)):
        preds = [chunks[t][s - t] for t in range(max(0, s - h + 1), s + 1)]
        ws = w[: len(preds)]
        want = (np.array(preds) * ws[:, None]).sum(0) / ws.sum()
        assert np.allclose(got[s], want, atol=1e-5), s
    with pytest.raises(ValueError):
        ActionQueue(mode="nope")


def test_normalizer_modes() -> None:
    x = np.array([[0.0, 2.0], [4.0, 6.0]], np.float32)
    st = {"mean": [1, 2], "std": [2, 0], "min": [0, 2], "max": [4, 2], "q01": [0, 0], "q99": [8, 8]}
    assert np.allclose(Normalizer("mean_std", st)(x), [[-0.5, 0], [1.5, 4 / 1e-8]], rtol=1e-6)
    mm = Normalizer("min_max", st)
    assert np.allclose(mm(x)[:, 0], [-1, 1])
    assert np.allclose(mm.inverse(mm(x))[:, 0], x[:, 0])
    assert np.allclose(Normalizer("quantiles", st)(x), [[-1, -0.5], [0, 0.5]])
    assert Normalizer("identity")(x) is not None
    with pytest.raises(ValueError, match="needs stats"):
        Normalizer("min_max", {"mean": [0]})
    img = np.ones((3, 2, 2), np.float32)
    n = Normalizer("mean_std", {"mean": [0, 0.5, 1], "std": [1, 1, 1]}, channel_axis=-3)
    assert n(img)[:, 0, 0].tolist() == pytest.approx([1, 0.5, 0], abs=1e-6)


def test_loader_normalize_errors(packed: tuple[Path, Path, list[Episode]]) -> None:
    plain, _, _ = packed
    with pytest.raises(KeyError, match="no stats"):
        GsxFrameDataset(plain, normalize={CAM: "mean_std"})
    with pytest.raises(ValueError, match="image_dtype"):
        GsxFrameDataset(
            plain, normalize={CAM: "mean_std"}, image_dtype="uint8", norm_stats={CAM: {}}
        )
    with pytest.raises(ValueError, match="mode"):
        GsxFrameDataset(plain, normalize={"action": "zscore"})
    with pytest.raises(KeyError, match="not a loaded"):
        GsxFrameDataset(plain, normalize={"nope": "mean_std"})


def test_numpy_resize_is_close_to_swscale() -> None:
    frame = make_episode(0, num_frames=1, image_size=(120, 160)).streams[CAM].data[0]
    frame = np.clip(
        frame.astype(int) + np.random.default_rng(0).integers(0, 30, frame.shape), 0, 255
    )
    frame = frame.astype(np.uint8)
    for h, w in ((64, 64), (96, 128), (50, 70)):
        a = _resize_rgb(frame, h, w).astype(float)
        b = resize_rgb_numpy(frame, h, w).astype(float)
        psnr = 10 * np.log10(255**2 / max(((a - b) ** 2).mean(), 1e-12))
        assert psnr > 40, (h, w, psnr)


def test_runs_without_torch_or_pyav(
    packed: tuple[Path, Path, list[Episode]], tmp_path: Path
) -> None:
    plain, _, eps = packed
    pre = Preprocessor.from_dataset(
        plain,
        streams=[CAM, "observation.state", "action"],
        delta_timestamps={CAM: OBS, "action": ACT},
        image_size="20x20",
        normalize=True,
    )
    pre.save(tmp_path)
    frame = eps[0].streams[CAM].data[0]
    np.save(tmp_path / "frame.npy", frame)
    want = pre.prepare({CAM: frame, "observation.state": np.zeros(7, np.float32)})[CAM]
    np.save(tmp_path / "want.npy", want)
    code = f"""
import sys
for m in ("torch", "av"):
    sys.modules[m] = None
import numpy as np
from gripstream.deploy import Preprocessor
pre = Preprocessor.load({str(tmp_path)!r})
frame = np.load({str(tmp_path / "frame.npy")!r})
got = pre.prepare({{{CAM!r}: frame, "observation.state": np.zeros(7, np.float32)}})[{CAM!r}]
want = np.load({str(tmp_path / "want.npy")!r})
assert got.shape == want.shape == (3, 3, 20, 20), got.shape
assert np.abs(got - want).max() <= 2 / 255 + 1e-6
a = pre.act({{{CAM!r}: frame, "observation.state": np.zeros(7, np.float32)}},
            lambda b: np.zeros((5, 7), np.float32))
assert a.shape == (7,)
assert "torch" not in [k for k, v in sys.modules.items() if v is not None]
print("ok")
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr

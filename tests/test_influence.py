"""Episode influence (gripstream.influence)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("av")
pytest.importorskip("zstandard")

from gripstream.influence import (  # noqa: E402
    ProbeConfig,
    gradient_scores,
    influence_scores,
    load_influence,
    load_probe_data,
    lowest,
    per_sample_grads,
    score_dataset,
    score_with_target,
    self_influence,
    standardize,
    tracin,
    write_influence,
)


def _linear_data(n_eps: int, bad: set[int], seed: int = 0) -> dict[int, dict[str, Any]]:
    """Episodes of y = 2x; `bad` episodes have y = -2x (actions that contradict the rest)."""
    rng = np.random.default_rng(seed)
    out = {}
    for p in range(n_eps):
        x = torch.tensor(rng.normal(size=(16, 1)), dtype=torch.float32)
        y = (-2.0 if p in bad else 2.0) * x
        out[p] = {"x": x, "y": y}
    return out


def _loss(model: Any, b: dict[str, Any]) -> Any:
    return ((model(b["x"]) - b["y"]) ** 2).mean()


def test_tracin_flags_contradicting_episodes() -> None:
    eps = _linear_data(12, bad={3, 7})
    held = _linear_data(4, bad=set(), seed=1)
    model = torch.nn.Linear(1, 1)
    ckpts = []
    for w in (0.5, 1.0, 1.5):  # weights on the way from 0 to the clean answer 2
        with torch.no_grad():
            model.weight.fill_(w)
            model.bias.zero_()
        ckpts.append({k: v.clone() for k, v in model.state_dict().items()})
    raw, per = tracin(model, ckpts, _loss, lambda: iter(eps.items()), lambda: iter(held.values()))
    order = sorted(raw, key=lambda p: raw[p])
    assert set(order[:2]) == {3, 7}  # stepping on them moves the weight away from 2
    assert all(raw[p] > 0 for p in eps if p not in (3, 7))
    assert len(per) == 3 and per[0].heldout_loss > per[2].heldout_loss
    z = standardize(raw)
    assert z[3] < -2 and z[7] < -2


def test_per_sample_grads_match_autograd() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 2))
    b = {"x": torch.randn(5, 3), "y": torch.randn(5, 2)}
    g = per_sample_grads(model, _loss, b)
    for i in range(5):
        model.zero_grad()
        _loss(model, {"x": b["x"][i : i + 1], "y": b["y"][i : i + 1]}).backward()
        ref = torch.cat([p.grad.reshape(-1) for p in model.parameters()])
        torch.testing.assert_close(g[i], ref)
    si = self_influence(model, _loss, [(0, b)])
    assert si[0] == pytest.approx(float((g * g).sum(1).mean()), rel=1e-5)
    cs = gradient_scores(model, _loss, [(0, b)], [b])
    assert cs.dots[0] == pytest.approx(cs.norms[0] ** 2, rel=1e-4)  # same batch both sides


def test_self_influence_sees_zero_mean_noise() -> None:
    """Noise cancels in an episode's mean gradient but not in its per-sample gradients."""
    model = torch.nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(2.0)
        model.bias.zero_()
    x = torch.linspace(-1, 1, 32)[:, None]
    clean = {"x": x, "y": 2 * x}
    noise = torch.tensor(np.random.default_rng(0).normal(0, 1, (32, 1)), dtype=torch.float32)
    noise = noise - noise.mean()
    noisy = {"x": x, "y": 2 * x + noise}
    si = self_influence(model, _loss, [(0, clean), (1, noisy)])
    assert si[1] > 10 * max(si[0], 1e-9)


@pytest.fixture
def bad_dataset(tmp_path: Path) -> tuple[Path, set[int]]:
    """A packed dataset where actions follow the state; a few episodes have wrong actions."""
    from gripstream.format import PackOptions, pack
    from gripstream.schema import Episode, Stream, StreamKind

    rng = np.random.default_rng(0)
    bad = {2, 9, 15}
    eps = []
    for i in range(20):
        t = np.arange(30) / 10.0
        state = np.cumsum(rng.normal(0, 0.1, (30, 2)), axis=0).astype(np.float32)
        action = (np.roll(state, -1, axis=0) * 1.5).astype(np.float32)
        if i in bad:
            action = action + rng.normal(0, 3.0, action.shape).astype(np.float32)
        img = np.zeros((30, 8, 8, 3), np.uint8)
        img[..., 0] = np.clip(state[:, :1, None] * 50 + 128, 0, 255).astype(np.uint8)
        eps.append(
            Episode(
                index=i,
                streams={
                    "observation.state": Stream("observation.state", StreamKind.STATE, state, t),
                    "action": Stream("action", StreamKind.ACTION, action, t),
                    "observation.image": Stream("observation.image", StreamKind.CAMERA, img, t),
                },
            )
        )
    out = tmp_path / "bad"
    pack(eps, out, PackOptions(codec="ffv1"), name="bad")
    return out, bad


def test_score_dataset_and_subset(bad_dataset: tuple[Path, set[int]], tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from gripstream.cli import app
    from gripstream.tools import select_episodes, subset

    root, bad = bad_dataset
    cfg = ProbeConfig(steps=150, batch_size=64, image_size=8, horizon=2, hidden=32)
    report = score_dataset(root, cfg, confirm=3, confirm_random=2)
    eps = report["episodes"]
    assert len(eps) == 20 and {e["fold"] for e in eps.values()} == {0, 1}
    worst = sorted(eps, key=lambda p: eps[p]["score"])[:3]
    assert len({int(p) for p in worst} & bad) >= 2
    assert {c["group"] for c in report["confirmation"]} == {"lowest", "random-1", "random-2"}
    write_influence(report, root)
    assert load_influence(root)["format"] == "gsx-influence"
    assert set(lowest(root, 3)) == {int(p) for p in worst}

    keep = select_episodes(root, min_influence=-2.0)
    sc = influence_scores(root)
    assert keep == sorted(p for p in sc if sc[p] >= -2.0)
    sub = tmp_path / "sub"
    subset(root, sub, positions=[5, 0])
    carried = load_influence(sub)["episodes"]
    assert carried["0"]["score"] == eps["5"]["score"] and carried["1"]["index"] == 0

    from gripstream.review.server import ReviewApp

    app_ = ReviewApp([root], cache_dir=tmp_path / "cache")
    try:
        ds = next(iter(app_.datasets.values()))
        assert ds.summary()["has_influence"]
        lo = int(worst[0])
        assert ds.episodes()[lo]["influence"]["rank"] == 0
        assert ds.episode(lo)["influence"]["method"] == "combined"
    finally:
        app_.close()

    r = CliRunner().invoke(
        app,
        [
            "influence",
            str(root),
            "--steps",
            "60",
            "--image-size",
            "0",
            "--horizon",
            "2",
            "--top",
            "3",
            "--no-write",
        ],
    )
    assert r.exit_code == 0, r.output
    assert "lowest influence" in r.output


class _Target:
    """An InfluenceTarget over the linear toy problem."""

    def __init__(self) -> None:
        self.model = torch.nn.Linear(1, 1)
        self.eps = _linear_data(10, bad={4})
        self.held = _linear_data(3, bad=set(), seed=2)

    def load(self, ck: Any) -> None:
        with torch.no_grad():
            self.model.weight.fill_(float(ck))
            self.model.bias.zero_()

    def loss(self, model: Any, b: Any) -> Any:
        return _loss(model, b)

    def episode_batches(self, positions: Any) -> Any:
        return ((p, self.eps[p]) for p in positions)

    def heldout_batches(self) -> Any:
        return iter(self.held.values())


def test_score_with_target(tmp_path: Path) -> None:
    from gripstream.format import pack
    from gripstream.testing import make_episode

    root = tmp_path / "ds"
    pack([make_episode(i, num_frames=5, num_cameras=0) for i in range(10)], root, name="ds")
    report = score_with_target(root, _Target(), [0.5, 1.0], list(range(10)))
    eps = report["episodes"]
    assert min(eps, key=lambda p: eps[p]["score"]) == "4"
    assert json.loads(json.dumps(report))["model"]["kind"] == "custom"


def _shifted(out: Path, first: int, offset: float = 0.0, num_dims: int = 3) -> Path:
    """Two episodes whose actions are twice their states, plus `offset` in the first action."""
    from gripstream.format import pack
    from gripstream.schema import Episode, Stream, StreamKind

    eps = []
    for i in range(first, first + 2):
        rng = np.random.default_rng(i)
        state = np.cumsum(rng.normal(0, 0.1, (60, num_dims)), axis=0).astype(np.float32)
        state[:, -1] = 0.25  # a joint that never moves
        action = 2 * state
        action[:, 0] += offset
        t = np.arange(60) / 30.0
        streams = {
            "observation.state": Stream("observation.state", StreamKind.STATE, state, t),
            "action": Stream("action", StreamKind.ACTION, action, t),
        }
        eps.append(Episode(i, streams))
    pack(eps, out)
    return out


def test_held_out_dataset_is_on_the_scale_of_the_training_data(tmp_path: Path) -> None:
    cfg = ProbeConfig(steps=300, batch_size=64, image_size=0, horizon=2, hidden=32)
    train = _shifted(tmp_path / "train", 0)
    data = load_probe_data(train, cfg)
    assert abs(float(data.target.mean())) < 1e-3
    same = load_probe_data(train, cfg, like=data)
    np.testing.assert_array_equal(same.state, data.state)
    np.testing.assert_array_equal(same.target, data.target)
    moved = load_probe_data(_shifted(tmp_path / "moved", 0, offset=5.0), cfg, like=data)
    assert data.target_scale is not None
    spread = data.target_scale[1][0]
    np.testing.assert_allclose((moved.target - data.target)[0, 0], 5.0 / spread[0], rtol=1e-4)
    np.testing.assert_allclose(moved.target[:, 1], data.target[:, 1], atol=1e-5)
    assert spread[2] == 1.0  # the joint that never moves: other values are not blown up

    # the held-out loss sees that the actions of the other dataset are elsewhere
    def loss(held: Path) -> float:
        report = score_dataset(train, cfg, heldout_root=held)
        return float(report["folds"][0]["heldout_loss"])

    near = loss(train)
    assert loss(tmp_path / "moved") > near + 10 * near

    wide = _shifted(tmp_path / "wide", 4, num_dims=4)
    with pytest.raises(ValueError, match="4 state values per sample, 3 in the training data"):
        load_probe_data(wide, cfg, like=data)

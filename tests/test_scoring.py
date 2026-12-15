from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from gripstream.annotations import Annotations, EpisodeAnnotation
from gripstream.cli import app as cli_app
from gripstream.schema import Episode, Stream
from gripstream.scoring import (
    LogisticScorer,
    apply_model,
    auc,
    episode_features,
    load_ratings,
    load_scores,
    train_scores,
    write_scores,
)
from gripstream.scoring.model import cross_validate, stratified_folds
from gripstream.testing import make_episode

pytest.importorskip("zstandard")
pytest.importorskip("av")


def _sloppy(ep: Episode, seed: int) -> Episode:
    """A worse take: a long pause in the middle and shaky motion."""
    rng = np.random.default_rng(seed)
    streams = {}
    for name, s in ep.streams.items():
        data = s.data.copy()
        n = len(data)
        if name in ("observation.state", "action"):
            mid = n // 2
            hold = np.repeat(data[mid : mid + 1], 30, axis=0)
            data = np.concatenate([data[:mid], hold, data[mid:]])
            data = data + rng.normal(0, 0.03, size=data.shape).astype(data.dtype)
        else:
            data = np.concatenate(
                [data[: n // 2], np.repeat(data[n // 2 : n // 2 + 1], 30, 0), data[n // 2 :]]
            )
        ts = np.arange(len(data)) / 30.0
        streams[name] = Stream(name, s.kind, data, ts)
    return Episode(index=ep.index, streams=streams, task=ep.task)


@pytest.fixture(scope="module")
def rated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from gripstream.format import PackOptions, pack

    eps = []
    for i in range(24):
        ep = make_episode(i, num_frames=90, image_size=(16, 16))
        eps.append(_sloppy(ep, i) if i % 2 else ep)
    root = tmp_path_factory.mktemp("score") / "d"
    pack(eps, root, PackOptions(profile="random_access", codec="ffv1"), name="d")
    ann = Annotations(root)
    for i in range(12):  # rate the first half; odd positions are the sloppy ones
        ann.set(i, EpisodeAnnotation(rating="bad" if i % 2 else "good"), save=False)
    ann.save()
    return root


def test_auc_matches_pair_counting() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 60)
    p = np.round(rng.random(60), 1)  # ties on purpose
    pos, neg = p[y == 1], p[y == 0]
    want = np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])
    assert auc(y, p) == pytest.approx(want)
    assert np.isnan(auc(np.ones(3), np.zeros(3)))


def test_logistic_fit_and_roundtrip() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    y = (x[:, 0] - 0.5 * x[:, 1] + rng.normal(0, 0.3, 200) > 0).astype(float)
    x[5, 2] = np.nan  # missing values sit at the centre
    m = LogisticScorer.standardiser(["a", "b", "c"], x, l2=0.1).fit(x, y)
    assert m.weights[0] > 1.0 and m.weights[1] < -0.3
    assert abs(m.weights[2]) < 0.2 * abs(m.weights[0])
    assert auc(y, m.predict(x)) > 0.95
    again = LogisticScorer.from_json(json.loads(json.dumps(m.to_json())))
    np.testing.assert_allclose(again.predict(x), m.predict(x), atol=1e-6)
    np.testing.assert_allclose(
        m.contributions(x).sum(1) + m.bias, np.log(m.predict(x) / (1 - m.predict(x))), atol=1e-6
    )
    aligned = m.align(["c", "a"], x[:, [2, 0]])
    assert np.isnan(aligned[:, 1]).all() and np.array_equal(aligned[:, 0], x[:, 0])


def test_folds_and_cross_validation() -> None:
    y = np.array([0] * 7 + [1] * 13)
    folds = stratified_folds(y, 5)
    assert sorted(np.concatenate(folds).tolist()) == list(range(20))
    assert all(0 < y[f].sum() < len(f) for f in folds)
    rng = np.random.default_rng(2)
    x = rng.normal(size=(20, 2)) + y[:, None]
    base = LogisticScorer.standardiser(["a", "b"], x)
    cv = cross_validate(base, x, y)
    assert cv.folds == 5 and cv.auc > 0.7 and cv.l2 in cv.grid


def test_features_see_the_sloppy_takes(rated: Path) -> None:
    table = episode_features(rated)
    assert "motion of observation.state" in table.sources
    y = np.arange(24) % 2 == 0  # good ones
    assert auc(y, -table.column("log_duration")) == 1.0
    assert auc(y, -table.column("roughness")) > 0.9
    assert auc(y, -table.column("idle_frac")) > 0.9
    assert np.isfinite(table.values).all(axis=0).sum() >= 8


def test_train_scores_ranks_unrated_episodes(rated: Path) -> None:
    assert load_ratings(rated) == {i: 0 if i % 2 else 1 for i in range(12)}
    rep = train_scores(rated)
    assert rep["training"]["good"] == 6 and rep["training"]["bad"] == 6
    assert rep["training"]["cv_auc"] > 0.9
    eps = rep["episodes"]
    unrated = range(12, 24)
    y = np.array([p % 2 == 0 for p in unrated])
    p = np.array([eps[str(k)]["p_good"] for k in unrated])
    assert auc(y, p) > 0.9
    assert eps["0"]["rating"] == "good" and eps["13"]["rating"] is None
    assert eps["13"]["top"] and {"feature", "contribution", "z"} <= set(eps["13"]["top"][0])
    write_scores(rep, rated)
    assert load_scores(rated)["episodes"]["5"]["p_good"] == eps["5"]["p_good"]


def test_too_few_ratings(rated: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least 4 good and 4 bad"):
        train_scores(rated, ratings={0: 1, 1: 0, 2: 1})


def test_apply_model_elsewhere(rated: Path) -> None:
    rep = train_scores(rated)
    other = apply_model(rated, rep, source="x")
    assert other["training"]["auc_on_this_dataset"] > 0.9
    assert other["training"]["missing_features"] == []
    assert other["episodes"]["3"]["p_good"] == pytest.approx(rep["episodes"]["3"]["p_good"])


def test_cli_score_and_min_score(rated: Path, tmp_path: Path) -> None:
    runner = CliRunner()
    r = runner.invoke(cli_app, ["score", str(rated)])
    assert r.exit_code == 0, r.output
    assert "trained on 6 good and 6 bad ratings" in r.output
    assert (rated / "scores.json").exists()
    r = runner.invoke(cli_app, ["score", str(rated), "--select", "uncertain:3", "--no-write"])
    assert r.exit_code == 0 and len(r.output.strip().split(",")) == 3
    r = runner.invoke(cli_app, ["score", str(rated), "--select", "below:0.5", "--no-write"])
    low = [int(x) for x in r.output.strip().split(",")]
    assert low and all(p % 2 for p in low if p >= 12)
    r = runner.invoke(cli_app, ["score", str(rated), "--select", "nope:1"])
    assert r.exit_code != 0
    r = runner.invoke(
        cli_app, ["score", str(rated), "--model", str(rated / "scores.json"), "--no-write"]
    )
    assert r.exit_code == 0 and "scored with the model" in r.output

    from gripstream.tools import select_episodes

    keep = select_episodes(rated, min_score=0.5)
    assert keep and all(p % 2 == 0 for p in keep)
    out = tmp_path / "good"
    r = runner.invoke(cli_app, ["subset", str(rated), "-o", str(out), "--min-score", "0.5"])
    assert r.exit_code == 0, r.output
    assert json.loads((out / "manifest.json").read_text())["num_episodes"] == len(keep)


def test_dashboard_shows_and_retrains_scores(rated: Path, tmp_path: Path) -> None:
    import threading
    import urllib.error
    import urllib.request

    from gripstream.review.server import ReviewApp, make_server

    (rated / "scores.json").unlink(missing_ok=True)
    app = ReviewApp([rated], cache_dir=tmp_path / "cache")
    srv = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/api/datasets/d"

    def call(url: str, method: str = "GET", body: bytes | None = None) -> tuple[int, object]:
        req = urllib.request.Request(
            url, data=body, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        status, summary = call(base)
        assert status == 200 and summary["has_scores"] is False  # type: ignore[index]
        status, res = call(f"{base}/score", "POST", b"{}")
        assert status == 200, res
        assert res["training"]["good"] == 6  # type: ignore[index]
        status, summary = call(base)
        assert summary["has_scores"] and summary["scores_training"]["cv_auc"] > 0.9  # type: ignore[index]
        _, eps = call(f"{base}/episodes")
        assert all(isinstance(e["score"]["p_good"], float) for e in eps)  # type: ignore[union-attr]
        _, ep = call(f"{base}/episodes/13")
        assert ep["score"]["top"][0]["description"]  # type: ignore[index]

        Annotations.load(rated).set(0, EpisodeAnnotation())  # too few good ratings now
        ann = Annotations.load(rated)
        for p in (2, 4, 6):
            ann.set(p, EpisodeAnnotation())
        status, res = call(f"{base}/score", "POST", b"{}")
        assert status == 400 and "rate at least" in res["error"]  # type: ignore[index]
        assert call(f"{base}/nope", "POST", b"{}")[0] == 404
    finally:
        srv.shutdown()
        srv.server_close()
        app.close()
        ann = Annotations(rated)
        for i in range(12):
            ann.set(i, EpisodeAnnotation(rating="bad" if i % 2 else "good"), save=False)
        ann.save()

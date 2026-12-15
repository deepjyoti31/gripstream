from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from gripstream.cli import app as cli_app
from gripstream.embed import (
    DedupeConfig,
    DuplicatePair,
    EmbedConfig,
    EmbeddingIndex,
    build_report,
    embed_dataset,
    find_duplicates,
    group_pairs,
    load_duplicates,
    redundant_positions,
    search_text,
    similar_episodes,
    similar_moments,
    write_duplicates,
)
from gripstream.embed.pipeline import frame_times
from gripstream.schema import Episode, Stream
from gripstream.testing import make_episode
from gripstream.testing.embed_fake import ColorEmbedder

pytest.importorskip("zstandard")
pytest.importorskip("av")

BACKGROUND = {0: (200, 30, 30), 1: (30, 30, 200), 2: (30, 200, 30), 3: (200, 200, 30)}


def _coloured(i: int, colour: tuple[int, int, int], frames: int = 60) -> Episode:
    ep = make_episode(i, num_frames=frames, image_size=(32, 48), num_cameras=2)
    for name, s in ep.streams.items():
        if name.endswith("cam0"):
            s.data[:] = np.asarray(colour, dtype=np.uint8)
            # The second half turns white, so moments differ inside an episode.
            s.data[frames // 2 :] = 255
    return ep


def _pack(out: Path, episodes: list[Episode], codec: str = "ffv1", crf: int | None = None) -> Path:
    from gripstream.format import PackOptions, pack

    opts = PackOptions(profile="random_access", codec=codec)
    if crf is not None:
        opts.crf = crf
    pack(episodes, out, opts, name=out.name)
    return out


@pytest.fixture(scope="module")
def coloured(tmp_path_factory: pytest.TempPathFactory) -> Path:
    eps = [_coloured(i, c) for i, c in BACKGROUND.items()]
    return _pack(tmp_path_factory.mktemp("embed") / "coloured", eps)


def test_frame_times_cover_the_episode() -> None:
    ts = np.arange(100) / 10.0  # 9.9 s
    idx = frame_times(ts, EmbedConfig(every_s=1.0, min_frames=4, max_frames=16))
    assert idx[0] == 0 and idx[-1] == 99 and len(idx) == 11
    assert len(frame_times(ts[:3], EmbedConfig())) == 3
    assert len(frame_times(ts, EmbedConfig(every_s=0.1, max_frames=16))) == 16


def test_embed_search_and_incremental(coloured: Path) -> None:
    model = ColorEmbedder()
    index = embed_dataset(coloured, model, EmbedConfig(every_s=0.5, max_frames=8))
    assert (coloured / "embeddings.npz").exists()
    assert index.positions() == [0, 1, 2, 3]
    assert sorted(index.cameras) == ["observation.images.cam0", "observation.images.cam1"]
    assert index.vectors.dtype == np.float16 and index.dim == 48
    calls = model.image_calls

    again = embed_dataset(coloured, model)  # nothing changed: nothing embedded
    assert model.image_calls == calls
    loaded = EmbeddingIndex.load(coloured)
    assert loaded.num_frames == index.num_frames and loaded.model == model.name
    assert np.array_equal(loaded.episode, again.episode)

    hits = search_text(loaded, model, "blue", top_k=2, camera="observation.images.cam0")
    assert hits[0].position == 1
    assert hits[0].t < 3.0  # the blue half, before the frames turn white
    assert hits[0].probability is not None and 0 < hits[0].probability < 1
    white = search_text(loaded, model, "white", top_k=4, camera="observation.images.cam0")
    assert all(h.t >= 1.0 for h in white)

    like = similar_moments(loaded, 0, 0.2, "observation.images.cam0", top_k=3)
    assert 0 not in [h.position for h in like]
    sims = similar_episodes(loaded, 3, top_k=3)
    assert len(sims) == 3 and 3 not in [p for p, _ in sims]

    with pytest.raises(ValueError, match="same model"):
        search_text(loaded, ColorEmbedder("other"), "red")
    with pytest.raises(ValueError, match="holds embeddings from"):
        embed_dataset(coloured, ColorEmbedder("other"))


def test_reembeds_changed_and_new_episodes(tmp_path: Path) -> None:
    ds = _pack(tmp_path / "d", [_coloured(i, c) for i, c in list(BACKGROUND.items())[:2]])
    model = ColorEmbedder()
    embed_dataset(ds, model, EmbedConfig(max_frames=4))
    calls = model.image_calls
    # Fake a changed episode: its stored hash no longer matches the manifest.
    idx = EmbeddingIndex.load(ds)
    idx.hashes[1] = "0" * 64
    idx.save()
    embed_dataset(ds, model, EmbedConfig(max_frames=4))
    assert model.image_calls == calls + 8  # episode 1 again: 4 frames x 2 cameras


def test_signatures_are_mean_cosines(coloured: Path) -> None:
    index = EmbeddingIndex.load(coloured)
    if index.num_frames == 0:
        index = embed_dataset(coloured, ColorEmbedder())
    pos, sig = index.signatures(points=4)
    assert sig.shape == (4, 2 * 4 * 48)
    np.testing.assert_allclose(np.einsum("ij,ij->i", sig, sig), 1.0, atol=1e-3)


def _noisy_copy(ep: Episode, index: int, trim: int = 2) -> Episode:
    rng = np.random.default_rng(0)
    streams = {}
    for name, s in ep.streams.items():
        data = s.data[trim:].copy()
        if data.dtype != np.uint8:
            data = data + rng.normal(0, 0.003, size=data.shape).astype(data.dtype)
        ts = s.timestamps[trim:] - s.timestamps[trim]
        streams[name] = Stream(name, s.kind, data, ts)
    return Episode(index=index, streams=streams, task=ep.task)


def test_dedupe_finds_exact_and_near_copies(tmp_path: Path) -> None:
    base = [make_episode(i, num_frames=60, image_size=(32, 48)) for i in range(4)]
    eps = [*base, _noisy_copy(base[1], 10)]
    ds = _pack(tmp_path / "dup", eps, codec="h264", crf=30)
    from gripstream.tools import merge

    merged = tmp_path / "merged"  # merging a dataset with itself makes exact copies
    merge([ds, ds], merged)
    model = ColorEmbedder()
    embed_dataset(merged, model, EmbedConfig(max_frames=8))
    pairs, method = find_duplicates(merged)
    assert method["embeddings"] == model.name
    exact = {(p.a, p.b) for p in pairs if p.exact}
    assert exact == {(i, i + 5) for i in range(5)}
    near = {(p.a, p.b) for p in pairs if not p.exact}
    # Same pictures everywhere (the synthetic blob path ignores the seed), so only the
    # trajectory tells episodes apart: exactly the noisy copy of episode 1 matches it.
    assert {(1, 4), (1, 9), (4, 6), (6, 9)} <= near
    assert all({a, b} & {1, 4, 6, 9} == {a, b} for a, b in near)
    groups = group_pairs(pairs)
    assert [1, 4, 6, 9] in groups and [0, 5] in groups

    report = build_report(pairs, method, "merged")
    write_duplicates(report, merged)
    data = load_duplicates(merged)
    assert data["summary"]["redundant_episodes"] == 6
    assert data["episodes"]["9"]["duplicate_of"] == 1
    assert redundant_positions(data) == [4, 5, 6, 7, 8, 9]

    from gripstream.tools import select_episodes

    assert select_episodes(merged, drop_duplicates=True) == [0, 1, 2, 3]

    # Without embeddings: exact copies plus near-identical trajectories only.
    pairs2, method2 = find_duplicates(merged, DedupeConfig(), use_embeddings=False)
    assert method2["embeddings"] is None
    assert {(p.a, p.b) for p in pairs2 if p.exact} == exact
    # A strict visual threshold keeps the exact pairs and drops nothing else by accident.
    strict, _ = find_duplicates(merged, DedupeConfig(visual_threshold=1.01))
    assert {(p.a, p.b) for p in strict} == exact


def test_subset_carries_embeddings(coloured: Path, tmp_path: Path) -> None:
    from gripstream.tools import subset

    src = EmbeddingIndex.load(coloured)
    if src.num_frames == 0:
        src = embed_dataset(coloured, ColorEmbedder())
    out = tmp_path / "sub"
    subset(coloured, out, [3, 1])
    dst = EmbeddingIndex.load(out)
    assert dst.positions() == [0, 1] and dst.model == src.model
    a = src.vectors[src.episode == 3]
    b = dst.vectors[dst.episode == 0]
    assert np.array_equal(a, b)
    assert dst.stale(json.loads((out / "manifest.json").read_text())) == []


def test_cli_search_and_dedupe(coloured: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import gripstream.embed as embed_mod

    monkeypatch.setattr(embed_mod, "SiglipEmbedder", lambda *a, **k: ColorEmbedder())
    runner = CliRunner()
    r = runner.invoke(cli_app, ["embed", str(coloured), "--overwrite", "--max-frames", "6"])
    assert r.exit_code == 0, r.output
    assert "embedded 4 episodes" in r.output
    r = runner.invoke(cli_app, ["search", str(coloured), "green", "--json", "--top", "1"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)[0]["position"] == 2
    r = runner.invoke(cli_app, ["search", str(coloured), "--like", "0@0.1", "--json"])
    assert r.exit_code == 0, r.output
    r = runner.invoke(cli_app, ["search", str(coloured), "--similar", "1"])
    assert r.exit_code == 0 and "episodes like 1" in r.output
    r = runner.invoke(cli_app, ["dedupe", str(coloured)])
    assert r.exit_code == 0, r.output
    assert "0 duplicate pairs" in r.output
    assert (coloured / "duplicates.json").exists()
    r = runner.invoke(cli_app, ["dedupe", str(coloured), "--drop-list", "--no-write"])
    assert r.exit_code == 0 and r.output.strip() == ""


# -- dashboard -----------------------------------------------------------------------------


def test_dashboard_search_similar_and_duplicates(coloured: Path, tmp_path: Path) -> None:
    import threading
    import urllib.error
    import urllib.request

    from gripstream.review.server import ReviewApp, make_server

    model = ColorEmbedder()
    embed_dataset(coloured, model, EmbedConfig(max_frames=6))
    pairs = [DuplicatePair(0, 3, False, 0.97, 0.1, 1.0)]
    write_duplicates(build_report(pairs, {"embeddings": model.name}, "coloured"), coloured)
    app = ReviewApp([coloured], cache_dir=tmp_path / "cache", embedder=model)
    srv = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/api/datasets/coloured"

    def get(url: str) -> tuple[int, bytes, str]:
        try:
            with urllib.request.urlopen(url) as r:
                return r.status, r.read(), r.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            return e.code, e.read(), ""

    try:
        summary = json.loads(get(base)[1])
        assert summary["has_embeddings"] and summary["embeddings_episodes"] == 4
        assert summary["has_duplicates"] and summary["duplicates_summary"]["pairs"] == 1

        status, body, _ = get(f"{base}/search?q=green&k=2&camera=observation.images.cam0")
        assert status == 200, body
        res = json.loads(body)
        assert res["hits"][0]["position"] == 2 and res["model"] == model.name
        assert get(f"{base}/search?q=")[0] == 400

        sims = json.loads(get(f"{base}/episodes/0/similar?k=2")[1])
        assert len(sims) == 2 and all(s["position"] != 0 for s in sims)
        moments = json.loads(get(f"{base}/episodes/1/moments?t=0.1&k=3")[1])
        assert moments and all(m["position"] != 1 for m in moments)

        status, jpg, ctype = get(f"{base}/episodes/1/frame/observation.images.cam0.jpg?t=0.2&w=40")
        assert status == 200 and ctype == "image/jpeg" and jpg[:2] == b"\xff\xd8"
        assert get(f"{base}/episodes/1/frame/action.jpg")[0] == 404

        eps = json.loads(get(f"{base}/episodes")[1])
        assert eps[3]["duplicates"] == {"group": 0, "size": 2, "duplicate_of": 0}
        assert eps[1]["duplicates"] is None
        ep3 = json.loads(get(f"{base}/episodes/3")[1])
        assert ep3["duplicates"]["members"] == [0, 3] and len(ep3["duplicates"]["pairs"]) == 1
    finally:
        srv.shutdown()
        srv.server_close()
        app.close()
        (coloured / "duplicates.json").unlink()


def test_dashboard_without_embeddings_says_so(tmp_path: Path) -> None:
    from gripstream.review.server import ReviewApp

    ds = _pack(tmp_path / "plain", [_coloured(0, (1, 2, 3))])
    app = ReviewApp([ds], cache_dir=tmp_path / "c")
    try:
        assert app.datasets["plain"].summary()["has_embeddings"] is False
        with pytest.raises(LookupError, match="gripstream embed"):
            app.search("plain", "red")
    finally:
        app.close()

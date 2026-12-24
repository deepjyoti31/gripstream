from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from gripstream.annotations import Annotations, EpisodeAnnotation, Mark
from gripstream.catalog import Catalog, Query, build_subset, load_mixture, mixture_spec
from gripstream.catalog.core import episode_text, text_matches
from gripstream.cli import app
from gripstream.format import GsxDataset, PackOptions, pack
from gripstream.labels.sidecar import EpisodeLabels, Labels, Segment
from gripstream.testing import make_episode
from gripstream.tools import select_episodes, subset

pytest.importorskip("av")
pytest.importorskip("zstandard")

TASKS = ["pick the red cube", "push the T block", "open the drawer"]


def _make(root: Path, name: str, n: int, cams: int, seed: int) -> Path:
    eps = []
    for i in range(n):
        ep = make_episode(
            seed * 100 + i, num_frames=20 + 3 * i, image_size=(24, 32), num_cameras=cams
        )
        ep.index = i
        ep.task = TASKS[(i + seed) % len(TASKS)]
        eps.append(ep)
    pack(eps, root, PackOptions(profile="random_access", codec="ffv1"), name=name)
    ann = Annotations(root, name)
    for i in range(n):
        if i % 3 == 0:
            ann.set(i, EpisodeAnnotation(rating="good", tags=["clean"]), save=False)
        elif i % 3 == 1:
            ann.set(
                i,
                EpisodeAnnotation(rating="bad", notes="gripper slipped", marks=[Mark(0.1, "slip")]),
                save=False,
            )
    ann.save()
    status = ["pass", "warn", "fail"]
    (root / "quality.json").write_text(
        json.dumps(
            {
                "format": "gsx-quality",
                "version": 1,
                "profile": "standard",
                "config": {},
                "checks": {},
                "episodes": {
                    str(i): {
                        "index": i,
                        "status": status[(i + seed) % 3],
                        "score": 1.0,
                        "flags": [{"check": "frozen_frames", "severity": "warn"}] if i % 2 else [],
                    }
                    for i in range(n)
                },
            }
        )
    )
    (root / "scores.json").write_text(
        json.dumps(
            {
                "format": "gsx-scores",
                "version": 1,
                "episodes": {str(i): {"p_good": round(i / n, 3)} for i in range(n) if i != 2},
            }
        )
    )
    (root / "duplicates.json").write_text(
        json.dumps({"format": "gsx-duplicates", "version": 1, "groups": [[1, 3], [4, 0]]})
    )
    lab = Labels(root, name)
    lab.set(0, EpisodeLabels(caption="the arm grasps a cube", segments=[Segment(0, 1, "reach")]))
    return root


@pytest.fixture()
def datasets(tmp_path: Path) -> list[Path]:
    return [
        _make(tmp_path / "a", "alpha", 6, 1, 0),
        _make(tmp_path / "b", "beta", 5, 2, 1),
        _make(tmp_path / "c", "gamma", 7, 1, 2),
    ]


@pytest.fixture()
def cat(tmp_path: Path, datasets: list[Path]) -> Catalog:
    c = Catalog(tmp_path / "cat.sqlite")
    for k, d in enumerate(datasets):
        r = c.add(d, robot="so101" if k == 1 else "franka")
        assert r.status == "indexed"
    return c


FILTERS: list[dict[str, Any]] = [
    {},
    {"task": "red|drawer"},
    {"min_length": 25},
    {"max_length": 24},
    {"annotations": "good"},
    {"annotations": "not-bad+tag:clean"},
    {"annotations": "unreviewed"},
    {"quality": "pass"},
    {"quality": "warn"},
    {"min_score": 0.4},
    {"drop_duplicates": True},
    {"task": "T block", "quality": "warn", "min_length": 21},
]


@pytest.mark.parametrize("filters", FILTERS)
def test_filters_match_select_episodes(
    cat: Catalog, datasets: list[Path], filters: dict[str, Any]
) -> None:
    got = {(h.dataset, h.pos) for h in cat.search(Query(**filters))}
    want = set()
    for d in datasets:
        want |= {(str(d.resolve()), p) for p in select_episodes(d, **filters)}
    assert got == want


def test_text_matches_per_dataset(cat: Catalog, datasets: list[Path]) -> None:
    for text in [
        "cube",
        "SLIPPED gripper",
        "clean",
        "frozen_frames",
        "reach",
        "#3",
        "nothing here",
    ]:
        got = {(h.dataset, h.pos) for h in cat.search(Query(text=text))}
        want = set()
        for d in datasets:
            m = json.loads((d / "manifest.json").read_text())
            ann = json.loads((d / "annotations.json").read_text())["episodes"]
            q = json.loads((d / "quality.json").read_text())["episodes"]
            lab = json.loads((d / "labels.json").read_text())["episodes"]
            for p, e in enumerate(m["episodes"]):
                hay = episode_text(e, p, ann.get(str(p)), q.get(str(p)), lab.get(str(p)))
                if text_matches(text, hay):
                    want.add((str(d.resolve()), p))
        assert got == want, text
    assert cat.search(Query(text="cube"))


def test_dataset_filters(cat: Catalog) -> None:
    assert {h.name for h in cat.search(Query(robot="so101"))} == {"beta"}
    assert {h.name for h in cat.search(Query(camera="cam1"))} == {"beta"}
    assert {h.name for h in cat.search(Query(dataset="gamma"))} == {"gamma"}
    with pytest.raises(ValueError):
        cat.search(Query(quality="great"))
    with pytest.raises(ValueError):
        Query.from_json({"nope": 1})
    s = cat.summary()
    assert s["datasets"] == 3 and s["episodes"] == 18 and "so101" in s["robots"]


def test_incremental_update(cat: Catalog, datasets: list[Path]) -> None:
    before = {d["location"]: d["index_count"] for d in cat.datasets()}
    assert all(r.status == "unchanged" for r in cat.update())
    ann = Annotations.load(datasets[1])
    ann.set(4, EpisodeAnnotation(rating="good", tags=["new-tag"]))
    st = (datasets[1] / "annotations.json").stat()
    os.utime(datasets[1] / "annotations.json", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    results = {r.location: r.status for r in cat.update()}
    loc_b = str(datasets[1].resolve())
    assert results[loc_b] == "reindexed"
    assert [s for loc, s in results.items() if loc != loc_b] == ["unchanged", "unchanged"]
    after = {d["location"]: d["index_count"] for d in cat.datasets()}
    assert after[loc_b] == before[loc_b] + 1
    assert all(after[k] == v for k, v in before.items() if k != loc_b)
    assert [(h.name, h.pos) for h in cat.search(Query(annotations="tag:new-tag"))] == [("beta", 4)]


def test_visual_search_matches_per_dataset(tmp_path: Path, datasets: list[Path]) -> None:
    from gripstream.embed import EmbedConfig, EmbeddingIndex, embed_dataset
    from gripstream.embed.search import search_text
    from gripstream.testing.embed_fake import ColorEmbedder

    model = ColorEmbedder()
    for d in datasets:
        embed_dataset(d, model, EmbedConfig(every_s=0.2, max_frames=6))
    cat = Catalog(tmp_path / "v.sqlite")
    for d in datasets:
        cat.add(d)
    hits = cat.visual_search("red", model, top_k=100)
    want = []
    for d in datasets:
        for h in search_text(EmbeddingIndex.load(d), model, "red", 100):
            want.append((str(d.resolve()), h.position, h.score, h.t))
    got = [(h.dataset, h.pos, h.score, h.t) for h in hits]
    assert sorted(got) == sorted(want)
    assert [h.probability for h in hits] == sorted([h.probability for h in hits], reverse=True)
    # Filters narrow the visual search; a factory is called with the model name.
    some = cat.visual_search("red", lambda m: model, top_k=100, query=Query(annotations="good"))
    assert {h.pos for h in some} <= {0, 3, 6}


@pytest.mark.parametrize(
    "filters",
    [
        {"success": False},
        {"success": True},
        {"edited": False},
        {"eval_success": False},
        {"min_score": 0.0},
        {"min_length": 0, "max_length": 0},
        {"success": False, "annotations": "bad"},
    ],
)
def test_visual_search_keeps_filters_set_to_false_or_zero(
    tmp_path: Path, datasets: list[Path], filters: dict[str, Any]
) -> None:
    from gripstream.edits import Edits, EpisodeEdits
    from gripstream.embed import EmbedConfig, embed_dataset
    from gripstream.evals import tag_episodes
    from gripstream.testing.embed_fake import ColorEmbedder

    model, root = ColorEmbedder(), datasets[0]
    (datasets[1] / "scores.json").unlink()
    for d in datasets[:2]:
        embed_dataset(d, model, EmbedConfig(every_s=0.2, max_frames=2))
    labels = Labels.load(root)
    for i in range(4):
        labels.set(i, EpisodeLabels(caption="", success=i < 2))
    Edits(root).set(1, EpisodeEdits(end=0.3))
    (tmp_path / "policy.pt").write_bytes(b"w")
    outcomes = [True, False, False]
    tag_episodes(root, [0, 2, 4], checkpoint=tmp_path / "policy.pt", successes=outcomes)
    cat = Catalog(tmp_path / "v.sqlite")
    for d in datasets[:2]:
        cat.add(d)
    q = Query(**filters)
    want = {(h.dataset, h.pos) for h in cat.search(q)}
    assert len(want) < cat.summary()["episodes"]  # it does filter
    got = {(h.dataset, h.pos) for h in cat.visual_search("red", model, top_k=100, query=q)}
    assert got == want
    assert q.to_json() == filters  # a mixture file records it
    assert Query.from_json(q.to_json()) == q


def test_lineage(cat: Catalog, datasets: list[Path], tmp_path: Path) -> None:
    out = tmp_path / "a_good"
    subset(datasets[0], out, positions=[0, 3])
    cat.add(out)
    g = cat.lineage()
    names = {n["id"]: n["name"] for n in g["nodes"]}
    edges = {(names[e["from"]], names[e["to"]], e["op"]) for e in g["edges"]}
    assert ("alpha", "a_good", "subset") in edges
    assert len(g["edges"]) == 1  # alpha's own history is not repeated for a_good


def test_mixture_and_subset_from_search(cat: Catalog, tmp_path: Path) -> None:
    q = Query(annotations="good")
    hits = cat.search(q)
    spec = mixture_spec(cat, hits, query=q)
    assert len(spec["sources"]) == 3 and abs(sum(s["weight"] for s in spec["sources"]) - 1) < 1e-6
    (tmp_path / "mix.json").write_text(json.dumps(spec))
    mix = load_mixture(tmp_path / "mix.json", chunk_len=4)
    assert len(mix) == sum(h.length for h in hits)
    from gripstream.loader import MixtureSampler, NumpyLoader

    loader = NumpyLoader(mix, batch_size=8, sampler=MixtureSampler(mix, num_samples=32))
    batch = next(iter(loader))
    assert batch["action"].shape[:2] == (8, 4)
    with pytest.raises(ValueError, match="different streams"):
        build_subset(cat, hits, tmp_path / "bad")
    m = build_subset(cat, hits, tmp_path / "good", common_streams=True)
    assert m["num_episodes"] == len(hits)
    sub = GsxDataset(tmp_path / "good")
    assert sorted(e["origin"]["dataset"] for e in sub.manifest["episodes"]) == sorted(
        h.name for h in hits
    )
    one = cat.search(Query(dataset="alpha", annotations="good"))
    m1 = build_subset(cat, one, tmp_path / "alpha_good")
    assert [e["origin"]["position"] for e in m1["episodes"]] == [h.pos for h in one]


def test_cli(cat: Catalog, datasets: list[Path], tmp_path: Path) -> None:
    path = str(cat.path)
    cat.close()
    r = CliRunner()
    res = r.invoke(app, ["catalog", "add", str(tmp_path), "-c", path])
    assert res.exit_code == 0, res.output
    assert res.output.count("unchanged") == 3
    res = r.invoke(app, ["catalog", "list", "-c", path])
    assert res.exit_code == 0 and "alpha" in res.output
    res = r.invoke(app, ["catalog", "search", "cube", "-c", path, "--select", "good", "--json"])
    assert res.exit_code == 0, res.output
    hits = json.loads(res.output)
    assert hits and all(h["rating"] == "good" for h in hits)
    mix = tmp_path / "m.json"
    res = r.invoke(
        app, ["catalog", "search", "-c", path, "--task", "drawer", "--mixture", str(mix)]
    )
    assert res.exit_code == 0 and json.loads(mix.read_text())["format"] == "gsx-mixture"
    res = r.invoke(app, ["catalog", "lineage", "-c", path, "--dot"])
    assert res.exit_code == 0 and "digraph" in res.output
    res = r.invoke(app, ["catalog", "update", "-c", path])
    assert res.exit_code == 0 and "re-indexed 0 of 3" in res.output
    res = r.invoke(app, ["catalog", "remove", str(datasets[0]), "-c", path])
    assert res.exit_code == 0
    assert Catalog(path).summary()["datasets"] == 2


def test_remote_dataset(tmp_path: Path, datasets: list[Path]) -> None:
    pytest.importorskip("fsspec")
    cat = Catalog(tmp_path / "r.sqlite")
    url = f"file://{datasets[0].resolve()}"
    r = cat.add(url, storage_options={})
    assert r.status == "indexed" and r.episodes == 6
    assert cat.add(url).status == "unchanged"
    assert {h.pos for h in cat.search(Query(annotations="good"))} == {0, 3}
    assert np.isfinite(len(cat.datasets()[0]["norm_stats"]))


def _call(base: str, method: str, path: str, body: Any = None) -> tuple[int, Any]:
    import urllib.error
    import urllib.request

    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        base + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req) as r:
            raw = r.read()
            return r.status, json.loads(raw) if "json" in r.headers["Content-Type"] else raw
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_dashboard_catalog_api(cat: Catalog, datasets: list[Path]) -> None:
    import threading
    import urllib.parse

    from gripstream.review.server import ReviewApp, make_server

    review = ReviewApp([], cache_dir=cat.path.parent / "cache", catalog=cat)
    srv = make_server(review, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        status, page = _call(base, "GET", "/catalog")
        assert status == 200 and b"catalog.js" in page
        status, listing = _call(base, "GET", "/api/datasets")
        assert listing["catalog"] is True and len(listing["datasets"]) == 3

        info = _call(base, "GET", "/api/catalog")[1]
        assert info["summary"]["datasets"] == 3
        assert all(d["review_id"] for d in info["datasets"])

        params = {"task": "red|drawer", "quality": "warn", "drop_duplicates": "false"}
        status, res = _call(base, "GET", "/api/catalog/search?" + urllib.parse.urlencode(params))
        want = cat.search(Query(task="red|drawer", quality="warn"))
        assert status == 200 and res["episodes"] == len(want) > 0
        assert [(h["dataset"], h["pos"]) for h in res["hits"]] == [(h.dataset, h.pos) for h in want]
        assert all(h["review_id"] for h in res["hits"])
        assert _call(base, "GET", "/api/catalog/search?nonsense=1")[0] == 400

        status, spec = _call(base, "POST", "/api/catalog/mixture", {"task": "red"})
        assert status == 200 and spec["format"] == "gsx-mixture"
        assert len(load_mixture(spec)) == sum(h.length for h in cat.search(Query(task="red")))

        n_red = len(cat.search(Query(task="red")))
        assert _call(base, "POST", "/api/catalog/subset", {"task": "red", "name": "../x"})[0] == 400
        status, sub = _call(base, "POST", "/api/catalog/subset", {"task": "red", "name": "reds"})
        assert status == 201 and sub["episodes"] == n_red
        assert len(cat.search(Query(task="red"))) == 2 * n_red  # the subset is catalogued
        assert _call(base, "POST", "/api/catalog/subset", {"task": "red", "name": "reds"})[0] == 409

        graph = _call(base, "GET", "/api/catalog/lineage")[1]
        reds = next(n["id"] for n in graph["nodes"] if n["name"] == "reds")
        parents = {e["from"] for e in graph["edges"] if e["to"] == reds}
        assert parents == {d["fingerprint"] for d in cat.datasets() if d["name"] != "reds"}

        (datasets[0] / "annotations.json").unlink()
        upd = _call(base, "POST", "/api/catalog/update", {})[1]
        assert sorted(r["status"] for r in upd).count("reindexed") == 1
    finally:
        srv.shutdown()
        srv.server_close()
        review.close()

from __future__ import annotations

import base64
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from gripstream.annotations import Annotations, EpisodeAnnotation
from gripstream.cli import app as cli_app
from gripstream.testing import make_episode

pytest.importorskip("zstandard")
av = pytest.importorskip("av")


def _pack(out: Path, codec: str = "h264", n: int = 3) -> Path:
    from gripstream.format import PackOptions, pack

    eps = [
        make_episode(i, num_frames=40 + 5 * i, image_size=(47, 64), num_cameras=2) for i in range(n)
    ]
    pack(eps, out, PackOptions(profile="random_access", codec=codec), name="synth")
    return out


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _pack(tmp_path_factory.mktemp("review") / "synth")


# -- annotations ---------------------------------------------------------------------------


def test_annotations_roundtrip_and_select(tmp_path: Path) -> None:
    ann = Annotations(tmp_path, name="d")
    ann.set(0, EpisodeAnnotation.from_json({"rating": "good", "tags": ["a", " a ", "b b"]}))
    ann.set(2, EpisodeAnnotation.from_json({"rating": "bad", "marks": [{"t": 2}, {"t": 1}]}))
    ann.set(3, EpisodeAnnotation.from_json({"tags": ["a"], "notes": "x"}))
    data = json.loads((tmp_path / "annotations.json").read_text())
    assert data["format"] == "gsx-annotations" and data["version"] == 1
    assert sorted(data["episodes"]) == ["0", "2", "3"]

    again = Annotations.load(tmp_path)
    assert again.get(0).tags == ["a", "b b"]
    assert [m.t for m in again.get(2).marks] == [1.0, 2.0]
    assert again.get(1).rating is None
    assert again.select("good") == [0]
    assert again.select(tags=["a"]) == [0, 3]
    assert again.select(exclude_bad=True, num_episodes=5) == [0, 1, 3, 4]
    assert again.tags() == ["a", "b b"]

    again.set(3, EpisodeAnnotation())  # empty removes the entry
    assert 3 not in Annotations.load(tmp_path).episodes
    assert not list(tmp_path.glob(".annotations-*"))


@pytest.mark.parametrize(
    "bad",
    [{"rating": "ok"}, {"tags": "a"}, {"tags": [1]}, {"notes": 3}, {"marks": [{"label": "x"}]}],
)
def test_annotation_validation(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        EpisodeAnnotation.from_json(bad)


def test_annotations_pick_up_external_edits(tmp_path: Path) -> None:
    ann = Annotations(tmp_path)
    ann.set(0, EpisodeAnnotation(rating="good"))
    other = Annotations.load(tmp_path)
    other.set(1, EpisodeAnnotation(rating="bad"))
    import os

    st = (tmp_path / "annotations.json").stat()
    os.utime(tmp_path / "annotations.json", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    ann.refresh_if_changed()
    assert ann.get(1).rating == "bad"


# -- server --------------------------------------------------------------------------------


@pytest.fixture
def server(dataset: Path, tmp_path: Path) -> Iterator[str]:
    from gripstream.review.server import ReviewApp, make_server

    (dataset / "annotations.json").unlink(missing_ok=True)
    (dataset / "quality.json").write_text(
        json.dumps(
            {
                "format": "gsx-quality",
                "version": 1,
                "checks": {"frozen_frames": {"severity": "warn", "description": "d"}},
                "episodes": {
                    "1": {
                        "index": 1,
                        "status": "warn",
                        "score": 0.5,
                        "flags": [
                            {
                                "check": "frozen_frames",
                                "severity": "warn",
                                "message": "m",
                                "t_start": 0.2,
                                "t_end": 0.5,
                            }
                        ],
                    }
                },
            }
        )
    )
    review = ReviewApp([dataset.parent], cache_dir=tmp_path / "cache")
    srv = make_server(review, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()
        review.close()
        (dataset / "quality.json").unlink(missing_ok=True)


def _get(url: str, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def _put(url: str, body: Any, headers: dict[str, str] | None = None) -> tuple[int, Any]:
    h = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=h, method="PUT")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _b64(d: dict[str, Any]) -> np.ndarray[Any, Any]:
    return np.frombuffer(base64.b64decode(d["b64"]), dtype=d["dtype"]).reshape(d["shape"])


def test_api_lists_and_reads(server: str, dataset: Path) -> None:
    from gripstream.format import GsxDataset

    status, _, body = _get(f"{server}/api/datasets")
    assert status == 200
    ds = json.loads(body)["datasets"]
    assert [d["id"] for d in ds] == ["synth"]
    assert ds[0]["has_quality"] and ds[0]["num_episodes"] == 3

    eps = json.loads(_get(f"{server}/api/datasets/synth/episodes")[2])
    assert [e["pos"] for e in eps] == [0, 1, 2]
    assert eps[1]["quality"] == {"status": "warn", "score": 0.5, "checks": ["frozen_frames"]}
    assert eps[0]["quality"] is None

    ep = json.loads(_get(f"{server}/api/datasets/synth/episodes/1")[2])
    gsx = GsxDataset(dataset)
    np.testing.assert_array_equal(
        _b64(ep["lowdim"]["action"]["data"]), gsx.read(1, "action").astype(np.float32)
    )
    np.testing.assert_array_equal(
        _b64(ep["lowdim"]["action"]["timestamps"]), gsx.timestamps(1, "action")
    )
    cam = ep["cameras"]["observation.images.cam0"]
    assert (cam["height"], cam["width"]) == (47, 64)
    assert cam["fps"] == pytest.approx(30.0)
    assert ep["quality"]["flags"][0]["check"] == "frozen_frames"

    assert _get(f"{server}/api/datasets/synth/episodes/9")[0] == 404
    assert _get(f"{server}/api/datasets/nope/episodes")[0] == 404
    assert _get(f"{server}/api/datasets/synth/episodes/0/video/action.mp4")[0] == 404


def test_static_and_host_check(server: str) -> None:
    status, headers, body = _get(f"{server}/")
    assert status == 200 and b"gripstream review" in body
    assert "default-src 'self'" in headers["Content-Security-Policy"]
    assert _get(f"{server}/static/app.js")[0] == 200
    assert _get(f"{server}/static/../server.py")[0] == 404
    assert _get(f"{server}/api/datasets", {"Host": "evil.example:80"})[0] == 403


def _frames(mp4: bytes) -> np.ndarray[Any, Any]:
    import io

    with av.open(io.BytesIO(mp4)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def test_video_remux_matches_reader(server: str, dataset: Path) -> None:
    from gripstream.format import GsxDataset
    from gripstream.video import psnr

    url = f"{server}/api/datasets/synth/episodes/2/video/observation.images.cam1.mp4"
    status, headers, body = _get(url)
    assert status == 200 and headers["Content-Type"] == "video/mp4"
    assert body[4:8] == b"ftyp"
    frames = _frames(body)
    ref = GsxDataset(dataset).read(2, "observation.images.cam1")
    assert frames.shape[0] == ref.shape[0]
    # Remux keeps the packets, so frames are the reader's frames exactly (plus the pad row).
    np.testing.assert_array_equal(frames[:, :47], ref)
    assert psnr(frames[:, :47], ref) == float("inf")

    status, headers, part = _get(url, {"Range": "bytes=10-19"})
    assert status == 206 and part == body[10:20]
    assert headers["Content-Range"] == f"bytes 10-19/{len(body)}"
    status, _, tail = _get(url, {"Range": "bytes=-5"})
    assert status == 206 and tail == body[-5:]
    assert _get(url, {"Range": f"bytes={len(body) + 5}-"})[0] == 416


def test_ffv1_is_transcoded(tmp_path: Path) -> None:
    from gripstream.format import GsxDataset
    from gripstream.review.media import export_mp4
    from gripstream.video import psnr

    root = _pack(tmp_path / "lossless", codec="ffv1", n=1)
    ds = GsxDataset(root)
    out = tmp_path / "v.mp4"
    export_mp4(ds, 0, "observation.images.cam0", out)
    frames = _frames(out.read_bytes())
    ref = ds.read(0, "observation.images.cam0")
    assert frames.shape[0] == ref.shape[0]
    assert psnr(frames[:, :47], ref) > 30


def test_save_annotation(server: str, dataset: Path) -> None:
    url = f"{server}/api/datasets/synth/episodes/1/annotation"
    status, saved = _put(url, {"rating": "bad", "tags": ["slip"], "marks": [{"t": 0.3}]})
    assert status == 200 and saved["rating"] == "bad" and saved["index"] == 1
    assert saved["updated"]
    on_disk = json.loads((dataset / "annotations.json").read_text())["episodes"]["1"]
    assert on_disk["tags"] == ["slip"] and on_disk["marks"] == [{"t": 0.3, "label": ""}]
    eps = json.loads(_get(f"{server}/api/datasets/synth/episodes")[2])
    assert eps[1]["annotation"]["rating"] == "bad"

    assert _put(url, {"rating": "meh"})[0] == 400
    assert _put(url, {"rating": "good"}, {"Origin": "http://evil.example"})[0] == 403
    req = urllib.request.Request(
        url, data=b"{}", method="PUT", headers={"Content-Type": "text/plain"}
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req)
    assert exc.value.code == 415
    assert _put(f"{server}/api/datasets/synth/episodes/7/annotation", {})[0] == 404


# -- CLI -----------------------------------------------------------------------------------


def test_cli_annotations(tmp_path: Path) -> None:
    root = _pack(tmp_path / "d", n=3)
    ann = Annotations(root)
    ann.set(0, EpisodeAnnotation(rating="good", tags=["x"]))
    ann.set(2, EpisodeAnnotation(rating="bad"))
    runner = CliRunner()
    r = runner.invoke(cli_app, ["annotations", str(root)])
    assert r.exit_code == 0, r.output
    assert "1 good, 1 bad, 1 not reviewed" in r.output
    for sel, want in [("good", "0"), ("not-bad", "0,1"), ("unreviewed", "1"), ("tag:x", "0")]:
        r = runner.invoke(cli_app, ["annotations", str(root), "--select", sel])
        assert r.exit_code == 0 and r.output.strip() == want, (sel, r.output)
    r = runner.invoke(cli_app, ["review", "--help"])
    assert r.exit_code == 0 and "annotations.json" in r.output


def test_review_rejects_empty_folder(tmp_path: Path) -> None:
    r = CliRunner().invoke(cli_app, ["review", str(tmp_path), "--no-open"])
    assert r.exit_code == 1
    assert "no packed gripstream datasets" in r.output


def test_selection_feeds_the_loader(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from gripstream.loader import GsxTorchDataset

    root = _pack(tmp_path / "d", n=3)
    ann = Annotations(root)
    ann.set(1, EpisodeAnnotation(rating="bad"))
    keep = Annotations.load(root).select(exclude_bad=True, num_episodes=3)
    ds = GsxTorchDataset(root, episodes=keep)
    assert len(ds) == 40 + 50  # episodes 0 and 2


def test_edits_and_steps_api(server: str, dataset: Path) -> None:
    from gripstream.edits import Edits
    from gripstream.labels.sidecar import Labels

    url = f"{server}/api/datasets/synth/episodes/1"
    try:
        ts = _b64(json.loads(_get(url)[2])["lowdim"]["action"]["timestamps"])
        status, body = _put(f"{url}/edits", {"start": ts[3], "splits": [ts[10]]})
        assert status == 200, body
        assert [p["part"] for p in body["pieces"]] == [0, 1]
        assert Edits.load(dataset).get(1).start == ts[3]
        detail = json.loads(_get(url)[2])
        assert detail["edits"]["splits"] == [ts[10]]
        listed = json.loads(_get(f"{server}/api/datasets/synth/episodes")[2])
        assert listed[1]["edited"] and not listed[0]["edited"]
        assert _put(f"{url}/edits", {"start": 5.0, "end": 1.0})[0] == 400
        assert _put(f"{url}/edits", {"cuts": [[1.0]]})[0] == 400
        status, body = _put(f"{url}/edits", {})  # revert
        assert status == 200 and body["pieces"][0]["t_start"] is None
        assert not (dataset / "edits.json").exists()
        segs = [
            {"t_start": ts[0], "t_end": ts[6], "label": "reach"},
            {"t_start": ts[6], "t_end": ts[-1], "label": "grasp"},
        ]
        status, body = _put(f"{url}/steps", {"segments": segs})
        assert status == 200, body
        got = Labels.load(dataset).get(1)
        assert got is not None and [s.label for s in got.segments] == ["reach", "grasp"]
        assert got.model == "human"
        assert _put(f"{url}/steps", {"segments": [{"t_start": 2, "t_end": 1}]})[0] == 400
        assert _put(f"{url}/steps", {"segments": []})[0] == 200
        assert Labels.load(dataset).get(1) is None
    finally:
        (dataset / "edits.json").unlink(missing_ok=True)
        (dataset / "labels.json").unlink(missing_ok=True)

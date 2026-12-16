"""Object masks: RLE, the masks/ sidecar, tracking into it, the loader and the dashboard API.

Tracking tests use a stand-in tracker; `test_real_models` runs OWLv2 and SAM 2 (downloads).
"""

from __future__ import annotations

import json
import os
import threading
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import PackOptions
from gripstream.format.writer import pack
from gripstream.masks import EpisodeMasks, Masks, Prompt, Track, Tracker, rle, track_dataset
from gripstream.testing import make_episode

pytest.importorskip("av")
pytest.importorskip("zstandard")

CAM = "observation.images.cam0"


def test_rle_round_trip_and_coco_layout() -> None:
    rng = np.random.default_rng(0)
    for shape in ((1, 1), (5, 7), (48, 64)):
        for p in (0.0, 0.1, 0.5, 1.0):
            m = rng.random(shape) < p
            r = rle.encode(m)
            assert r["size"] == list(shape)
            np.testing.assert_array_equal(rle.decode(r), m)
            assert rle.area(r) == int(m.sum())
            assert sum(rle.from_string(r["counts"])) == m.size
    # column-major runs starting with zeros, as pycocotools writes them
    m = np.array([[0, 1], [1, 1]], bool)
    assert rle.from_string(rle.encode(m)["counts"]) == [1, 3]
    assert rle.from_string(rle.encode(~m)["counts"]) == [0, 1, 3]
    big = np.zeros((300, 300), bool)
    big[100:200, 50:250] = True
    assert (
        rle.decode({"size": [300, 300], "counts": rle.from_string(rle.encode(big)["counts"])}).sum()
        == big.sum()
    )
    assert rle.bbox(big) == [50.0, 100.0, 250.0, 200.0] and rle.bbox(~np.ones((2, 2), bool)) is None
    with pytest.raises(ValueError):
        rle.decode({"size": [2, 2], "counts": [1, 1]})
    with pytest.raises(ValueError):
        Prompt("x")
    with pytest.raises(ValueError):
        Prompt("x", text="a", box=[0, 0, 1, 1])


def _dataset(tmp_path: Path, n: int = 2) -> Path:
    eps = [make_episode(i, num_frames=12, fps=10, image_size=(24, 32)) for i in range(n)]
    pack(eps, tmp_path / "ds", PackOptions(codec="ffv1"))
    return tmp_path / "ds"


def _square(frame: int, h: int = 24, w: int = 32) -> np.ndarray:
    m = np.zeros((h, w), bool)
    m[4 : 10 + frame % 3, 2 + frame : 8 + frame] = True
    return m


class _FakeTracker(Tracker):
    """Tracks a moving square for "cube" and nothing for anything else."""

    def track(self, frames: Any, prompts: Any, progress: Any = None) -> list[Track]:  # type: ignore[override]
        out = []
        for p in prompts:
            t = Track(p, 0, box=[1.0, 2.0, 3.0, 4.0], det_score=0.9)
            if p.label == "cube":
                for f in range(len(frames)):
                    t.masks[f], t.scores[f] = _square(f), 0.95
            out.append(t)
            if progress:
                progress(len(frames))
        return out


def test_track_dataset_and_loader(tmp_path: Path) -> None:
    from gripstream.loader import GsxFrameDataset

    root = _dataset(tmp_path)
    m = track_dataset(
        root,
        CAM,
        [Prompt("cube", text="a red cube"), Prompt("ghost", text="x")],
        tracker=_FakeTracker(),
    )
    assert m.labels == ["cube"]  # the label with no mask anywhere is not listed
    again = Masks.load(root)
    assert sorted(again.index) == [0, 1] and again.cameras() == [CAM]
    ep = again.episode(1)
    assert ep is not None and ep.index == 1
    (oid,) = [k for k, o in ep.objects[CAM].items() if o.label == "cube"]
    assert ep.objects[CAM][oid].prompt == {
        "frame": 0,
        "text": "a red cube",
        "box": [1.0, 2.0, 3.0, 4.0],
        "det_score": 0.9,
    }
    np.testing.assert_array_equal(ep.mask(CAM, oid, 5), _square(5))

    # tracking again replaces the model's objects with the same label
    track_dataset(root, CAM, [Prompt("cube", text="a red cube")], tracker=_FakeTracker())
    assert [o.label for o in Masks.load(root).episode(0).objects[CAM].values()] == ["cube"]

    ds = GsxFrameDataset(root, masks=True, streams=[CAM, "observation.state", "action"])
    assert ds.mask_labels == ["cube"] and ds.mask_cameras == [CAM]
    for i in (0, 7, 15):
        item = ds[i]
        f = int(item["frame_index"])
        mask = item[f"{CAM}_mask"]
        assert mask.dtype == np.uint8 and mask.shape == (24, 32)
        np.testing.assert_array_equal(mask, _square(f).astype(np.uint8))
    small = GsxFrameDataset(root, masks=[CAM], image_size=(12, 16), streams=[CAM, "action"])
    assert small[3][f"{CAM}_mask"].shape == (12, 16)
    win = GsxFrameDataset(
        root, masks=True, delta_timestamps={CAM: [-0.1, 0.0]}, streams=[CAM, "action"]
    )
    assert win[2][f"{CAM}_mask"].shape == (2, 24, 32)
    import pickle

    clone = pickle.loads(pickle.dumps(ds))  # spawn workers pickle the dataset
    np.testing.assert_array_equal(clone[4][f"{CAM}_mask"], ds[4][f"{CAM}_mask"])
    with pytest.raises(KeyError):
        GsxFrameDataset(root, masks=["nope"])
    plain = GsxFrameDataset(root)
    assert f"{CAM}_mask" not in plain[0]


def test_label_image_order_and_empty(tmp_path: Path) -> None:
    root = _dataset(tmp_path, 1)
    masks = Masks.load(root)
    ep = masks.episode(0, create=True)
    assert isinstance(ep, EpisodeMasks)
    a = masks.add_object(ep, CAM, "table", (24, 32))
    b = masks.add_object(ep, CAM, "cup", (24, 32))
    full = np.ones((24, 32), bool)
    ep.set_mask(CAM, a, 0, full)
    ep.set_mask(CAM, b, 0, _square(0))
    ep.set_mask(CAM, b, 1, np.zeros((24, 32), bool))  # empty: not stored
    masks.save_episode(ep)
    img = Masks.load(root).episode(0).label_image(CAM, 0, ["table", "cup"])
    assert set(np.unique(img)) == {1, 2} and (img == 2).sum() == _square(0).sum()
    assert 1 not in Masks.load(root).episode(0).objects[CAM][b].frames
    with pytest.raises(ValueError):
        ep.set_mask(CAM, a, 0, np.ones((3, 3), bool))


def _serve(root: Path) -> tuple[Any, str]:
    from gripstream.review.server import ReviewApp, make_server

    srv = make_server(ReviewApp([root], cache_dir=root.parent / "cache"), "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _call(url: str, method: str = "GET", body: Any = None) -> tuple[int, Any]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_dashboard_masks_api(tmp_path: Path) -> None:
    from gripstream.loader import GsxFrameDataset

    root = _dataset(tmp_path, 1)
    track_dataset(root, CAM, [Prompt("cube", text="cube")], tracker=_FakeTracker())
    srv, base = _serve(root)
    try:
        _, info = _call(f"{base}/api/datasets")
        ds_id = info["datasets"][0]["id"]
        url = f"{base}/api/datasets/{ds_id}/episodes/0/masks"
        code, got = _call(url)
        assert code == 200 and got["labels"] == ["cube"] and got["can_edit"]
        obj = got["cameras"][CAM]["objects"][0]
        assert obj["frames"]["3"] == rle.encode(_square(3))["counts"]
        drawn = np.zeros((24, 32), bool)
        drawn[10:20, 5:9] = True
        code, got = _call(
            url,
            "PUT",
            {
                "camera": CAM,
                "objects": [
                    {
                        "id": obj["id"],
                        "label": "cube",
                        "frames": {"3": rle.encode(drawn)["counts"], "4": None},
                    },
                    {
                        "id": None,
                        "label": "hand",
                        "frames": {"6": rle.encode(_square(1))["counts"]},
                    },
                ],
            },
        )
        assert code == 200, got
        assert got["labels"] == ["cube", "hand"]
        objs = {o["label"]: o for o in got["cameras"][CAM]["objects"]}
        assert objs["cube"]["source"] == "model+human" and objs["hand"]["source"] == "human"
        assert "4" not in objs["cube"]["frames"]
        for bad in (
            {"camera": "nope", "objects": []},
            {"camera": CAM, "objects": [{"id": None, "label": "x", "frames": {"0": "zz"}}]},
            {"camera": CAM, "objects": [{"id": 99, "label": "x", "frames": {}}]},
        ):
            assert _call(url, "PUT", bad)[0] == 400
    finally:
        srv.shutdown()
    ds = GsxFrameDataset(root, masks=True, streams=[CAM, "action"])
    np.testing.assert_array_equal(ds[3][f"{CAM}_mask"], drawn.astype(np.uint8))
    assert ds[4][f"{CAM}_mask"].sum() == 0
    np.testing.assert_array_equal(
        ds[6][f"{CAM}_mask"], np.where(_square(1), 2, np.where(_square(6), 1, 0))
    )


def test_masks_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    import gripstream.masks as masks_pkg
    from gripstream.cli import app

    monkeypatch.setattr(masks_pkg, "Tracker", _FakeTracker)
    root = _dataset(tmp_path, 1)
    r = CliRunner().invoke(
        app,
        [
            "masks",
            "track",
            str(root),
            "-c",
            CAM,
            "-t",
            "cube=a red cube",
            "--click",
            "hand@2:3,4;-5,6",
            "--box",
            "cup@0:1,2,3,4",
        ],
    )
    assert r.exit_code == 0, r.output
    r = CliRunner().invoke(app, ["masks", "list", str(root), "--json"])
    assert r.exit_code == 0 and json.loads(r.output)["labels"] == ["cube"]
    r = CliRunner().invoke(app, ["masks", "track", str(root), "-c", "action", "-t", "x"])
    assert r.exit_code == 2


@pytest.mark.skipif(
    not os.environ.get("GRIPSTREAM_MODEL_TESTS"),
    reason="downloads models (set GRIPSTREAM_MODEL_TESTS=1)",
)
def test_real_models() -> None:
    """OWLv2 finds a drawn square by text and SAM 2 tracks it across frames."""
    frames = np.full((6, 128, 128, 3), 255, np.uint8)
    for i in range(6):
        frames[i, 40:80, 20 + 6 * i : 60 + 6 * i] = (220, 30, 30)
    tracker = Tracker(window=4)
    (t,) = tracker.track(frames, [Prompt("square", box=[20, 40, 60, 80], frame=0)])
    for i in range(6):
        truth = np.zeros((128, 128), bool)
        truth[40:80, 20 + 6 * i : 60 + 6 * i] = True
        iou = (t.masks[i] & truth).sum() / (t.masks[i] | truth).sum()
        assert iou > 0.8

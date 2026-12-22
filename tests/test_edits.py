from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from gripstream.annotations import Annotations, EpisodeAnnotation, Mark
from gripstream.cli import app
from gripstream.edits import EDITS_FILE, EditedView, EditPlan, Edits, EpisodeEdits
from gripstream.format import GsxDataset, PackOptions, pack
from gripstream.labels.sidecar import EpisodeLabels, Labels, Segment
from gripstream.loader import GsxFrameDataset
from gripstream.testing import make_episode
from gripstream.tools import apply_edits, subset
from gripstream.versioning import verify_hashes

pytest.importorskip("av")
pytest.importorskip("zstandard")

FPS = 30.0


def _pack(out: Path, codec: str = "ffv1", depth: int = 0, renditions: tuple[str, ...] = ()) -> Path:
    eps = []
    for i in range(4):
        ep = make_episode(
            i, num_frames=40 + 3 * i, image_size=(24, 32), num_cameras=2, depth_cameras=depth
        )
        ep.task = "pick"
        eps.append(ep)
    opts = PackOptions(
        profile="random_access",
        codec=codec,
        lowdim_chunk=8,
        gop_seconds=0.3,
        renditions=renditions,
    )
    pack(eps, out, opts, name="src")
    return out


@pytest.fixture()
def packed(tmp_path: Path) -> Path:
    return _pack(tmp_path / "src")


def _t(i: int) -> float:
    return i / FPS


def _edit(root: Path, pos: int, **kw: object) -> None:
    ed = Edits.load(root)
    ed.set(pos, EpisodeEdits(**kw))  # type: ignore[arg-type]


def _compare(a: GsxFrameDataset, b: GsxFrameDataset, exact: bool = True) -> None:
    assert len(a) == len(b)
    for i in range(len(a)):
        x, y = a[i], b[i]
        assert set(x) == set(y)
        for k in x:
            if isinstance(x[k], str):
                assert x[k] == y[k], (i, k)
            elif exact or not k.startswith("observation.images"):
                np.testing.assert_array_equal(x[k], y[k], err_msg=f"sample {i} {k}")
            else:
                diff = np.abs(x[k].astype(np.float32) - y[k].astype(np.float32)) / 255
                assert diff.mean() < 0.02, (i, k)


def test_ranges_and_normalise() -> None:
    e = EpisodeEdits(start=1.0, end=9.0, cuts=[(4.0, 5.0), (4.5, 6.0)], splits=[2.0, 7.0, 20.0])
    n = e.normalized()
    assert n.cuts == [(4.0, 6.0)]
    assert e.ranges() == [(1.0, 2.0), (2.0, 4.0), (6.0, 7.0), (7.0, 9.0)]
    assert EpisodeEdits().ranges() == [(-math.inf, math.inf)]
    assert EpisodeEdits(splits=[3.0]).ranges() == [(-math.inf, 3.0), (3.0, math.inf)]
    with pytest.raises(ValueError):
        EpisodeEdits(start=2.0, end=1.0).normalized()
    with pytest.raises(ValueError):
        EpisodeEdits.from_json({"cuts": [[1.0]]})
    with pytest.raises(ValueError):
        EpisodeEdits.from_json({"start": float("nan")})
    with pytest.raises(ValueError):
        EpisodeEdits.from_json({"splits": ["a"]})


def test_sidecar_roundtrip_and_revert(packed: Path) -> None:
    ed = Edits.load(packed)
    assert ed.is_empty()
    ed.set(1, EpisodeEdits(start=_t(5), splits=[_t(20)]))
    data = json.loads((packed / EDITS_FILE).read_text())
    assert data["format"] == "gsx-edits"
    again = Edits.load(packed)
    assert again.get(1).start == _t(5) and again.get(1).splits == [_t(20)]
    again.set(1, EpisodeEdits())
    assert not (packed / EDITS_FILE).exists()


def test_plan_pieces_and_fingerprint(packed: Path) -> None:
    ds = GsxDataset(packed)
    base = ds.manifest["fingerprint"]
    assert EditPlan(ds).fingerprint() == base
    _edit(packed, 0, start=_t(3), end=_t(30), cuts=[(_t(10), _t(14))], splits=[_t(20)])
    plan = EditPlan(ds)
    assert plan.edited and plan.renumbered
    p0 = [p for p in plan.pieces if p.pos == 0]
    assert [(p.ranges or {})["action"] for p in p0] == [(3, 10), (14, 20), (20, 30)]
    assert [p.index for p in plan.pieces] == list(range(len(plan.pieces)))
    fp = plan.fingerprint()
    assert fp != base
    _edit(packed, 0)  # revert
    assert EditPlan(ds).fingerprint() == base


def test_loader_honours_edits(packed: Path) -> None:
    full = GsxFrameDataset(packed, edits=False)
    _edit(packed, 1, start=_t(5), end=_t(35))
    _edit(packed, 2, cuts=[(_t(10), _t(20))], splits=[_t(30)])
    ds = GsxFrameDataset(packed, chunk_len=6, delta_timestamps={"observation.state": [-0.1, 0]})
    assert len(ds) == len(full) - 13 - 10
    pieces = ds.plan.pieces  # type: ignore[union-attr]
    times = {(p.pos, p.part): (p.t_start, p.t_end) for p in pieces}
    for i in range(len(ds)):
        s = ds[i]
        k, _ = ds.index.locate_piece(i)
        p = pieces[k]
        t = float(s["timestamp"])
        assert p.t_start - 1e-6 <= t < p.t_end
        if p.pos == 2:
            assert not (_t(10) - 1e-6 <= t < _t(20) - 1e-6), "sample from a cut range"
    assert times[(2, 0)][1] == _t(10) and times[(2, 1)] == (_t(20), _t(30))
    # The first frame of a piece pads its history: nothing reaches across the cut.
    first = next(i for i in range(len(ds)) if ds.index.locate_piece(i)[0] == 3)
    s = ds[first]
    assert s["frame_index"] == 0 and s["observation.state_is_pad"].tolist() == [True, False]
    np.testing.assert_array_equal(s["observation.state"][0], s["observation.state"][1])
    # chunk_len pads at the piece end, before the cut.
    last = first - 1
    assert ds[last]["action_is_pad"][1:].all()


def test_loader_edits_count_anchor_frames(tmp_path: Path) -> None:
    """A piece has one sample per anchor frame even when a camera runs faster than it."""
    from gripstream.schema import Stream

    eps = []
    for i in range(2):
        ep = make_episode(i, num_frames=60, fps=30.0, image_size=(24, 32))
        for k in ("observation.state", "action"):  # 10 Hz next to the 30 Hz camera
            s = ep.streams[k]
            ep.streams[k] = Stream(k, s.kind, s.data[::3].copy(), s.timestamps[::3].copy())
        eps.append(ep)
    pack(eps, tmp_path / "ds", PackOptions(codec="ffv1"))
    assert len(GsxFrameDataset(tmp_path / "ds")) == 40
    _edit(tmp_path / "ds", 0, start=0.5)
    ds = GsxFrameDataset(tmp_path / "ds")
    assert len(ds) == 15 + 20
    stamps = [float(ds[i]["timestamp"]) for i in range(15)]
    np.testing.assert_allclose(stamps, 0.5 + np.arange(15) / 10, atol=1e-6)


def test_apply_edits_matches_loader(packed: Path, tmp_path: Path) -> None:
    _edit(packed, 0, start=_t(4), end=_t(33))
    _edit(packed, 2, cuts=[(_t(11), _t(19))], splits=[_t(28)])
    Annotations.load(packed).set(2, EpisodeAnnotation(marks=[Mark(_t(12), "x"), Mark(_t(30))]))
    lab = Labels(packed, "src")
    lab.set(2, EpisodeLabels(segments=[Segment(0.0, _t(25), "a"), Segment(_t(25), 2.0, "b")]))
    out = tmp_path / "clean"
    m = apply_edits(packed, out)
    assert m["lineage"][-1]["op"] == "apply-edits"
    assert len(m["episodes"]) == 6
    kw = {"chunk_len": 5, "delta_timestamps": {"observation.images.cam0": [-0.1, 0.0]}}
    _compare(GsxFrameDataset(packed, **kw), GsxFrameDataset(out, **kw))  # type: ignore[arg-type]
    assert verify_hashes(out)[0] == []
    # Sidecars follow the pieces.
    ann = Annotations.load(out)
    assert [mk.t for e in ann.episodes.values() for mk in e.marks] == [_t(30)]
    segs = {p: [s.label for s in e.segments] for p, e in Labels.load(out).episodes.items()}
    assert segs == {2: ["a"], 3: ["a", "b"], 4: ["b"]}
    assert not (out / EDITS_FILE).exists()
    # Uncut episodes are copied byte for byte.
    src = GsxDataset(packed)
    assert m["episodes"][1]["hash"] == src.manifest["episodes"][1]["hash"]


def test_apply_edits_video_and_depth(tmp_path: Path) -> None:
    src = _pack(tmp_path / "h264", codec="h264", depth=1, renditions=("12x16",))
    _edit(src, 1, start=_t(5), end=_t(31))
    out = apply_edits(src, tmp_path / "clean")
    kw = {"image_size": "12x16"}
    _compare(GsxFrameDataset(src), GsxFrameDataset(tmp_path / "clean"), exact=False)
    _compare(
        GsxFrameDataset(src, **kw),  # type: ignore[arg-type]
        GsxFrameDataset(tmp_path / "clean", **kw),  # type: ignore[arg-type]
        exact=False,
    )
    assert out["episodes"][1]["length"] == 26


def test_revert_gives_original_fingerprint(packed: Path, tmp_path: Path) -> None:
    base = GsxDataset(packed).manifest["fingerprint"]
    _edit(packed, 3, start=_t(2), splits=[_t(9)])
    assert apply_edits(packed, tmp_path / "a")["fingerprint"] != base
    _edit(packed, 3)
    assert apply_edits(packed, tmp_path / "b")["fingerprint"] == base


def test_short_piece_dropped_and_tools_carry(packed: Path, tmp_path: Path) -> None:
    _edit(packed, 0, end=_t(0) + 1e-4, splits=[])  # keeps frame 0 only: still a piece
    _edit(packed, 1, cuts=[(_t(3), _t(40))])
    plan = EditPlan(GsxDataset(packed))
    assert [p.length for p in plan.pieces if p.pos == 0] == [1]
    sub = subset(packed, tmp_path / "sub", positions=[1, 3])
    assert sub["num_episodes"] == 2
    carried = Edits.load(tmp_path / "sub")
    assert list(carried.episodes) == [0] and carried.get(0).cuts == [(_t(3), _t(40))]


def test_edited_view_for_export(packed: Path) -> None:
    _edit(packed, 0, start=_t(10))
    view = EditedView(GsxDataset(packed))
    ep = view.episode(0)
    assert ep.streams["action"].num_samples == 30
    assert view.num_episodes == 4


def test_cli_apply_edits(packed: Path, tmp_path: Path) -> None:
    _edit(packed, 1, start=_t(5))
    res = CliRunner().invoke(app, ["edits", str(packed)])
    assert res.exit_code == 0, res.output
    assert "1 edited" in res.output
    out = tmp_path / "clean"
    res = CliRunner().invoke(app, ["apply-edits", str(packed), str(out)])
    assert res.exit_code == 0, res.output
    assert GsxDataset(out).manifest["episodes"][1]["length"] == 43 - 5

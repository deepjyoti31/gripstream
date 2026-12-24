from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from gripstream.cli import app as cli_app
from gripstream.labels import EpisodeLabels, LabelConfig, Labels, Segment, label_dataset
from gripstream.labels.backends import OpenAIBackend
from gripstream.labels.cli import parse_episodes
from gripstream.labels.pipeline import (
    clean_phrase,
    find_gripper,
    gripper_boundaries,
    make_segments,
    parse_yes_no,
)
from gripstream.testing import make_episode
from gripstream.testing.vlm_fake import ScriptedVLM

pytest.importorskip("zstandard")
pytest.importorskip("av")
pytest.importorskip("PIL")

FPS = 30.0


def _gripper_wave(n: int) -> np.ndarray[Any, Any]:
    """Closed (0) until 1/3, open (1) until 2/3, closed again: two boundaries."""
    g = np.zeros(n, dtype=np.float32)
    g[n // 3 : 2 * n // 3] = 1.0
    return g


def _pack(out: Path, n: int = 3, frames: int = 90, gripper: bool = True) -> Path:
    from gripstream.format import PackOptions, pack

    eps = []
    for i in range(n):
        ep = make_episode(i, num_frames=frames, fps=FPS, image_size=(48, 64), state_dim=4)
        if gripper:
            st = ep.streams["observation.state"]
            st.data[:, 3] = _gripper_wave(frames)
            ep.metadata["names"] = {"observation.state": ["j0", "j1", "j2", "gripper.pos"]}
        ep.task = "put the red cube in the bowl"
        eps.append(ep)
    pack(eps, out, PackOptions(profile="random_access"), name="synth")
    return out


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _pack(tmp_path_factory.mktemp("labels") / "synth")


# -- pieces ---------------------------------------------------------------------------------


def test_gripper_boundaries_square_wave() -> None:
    n = 300
    t = np.arange(n) / FPS
    g = _gripper_wave(n) * 20 + 1 + np.random.default_rng(0).normal(0, 0.1, n)
    b = gripper_boundaries(t, g)
    assert len(b) == 2
    assert abs(b[0] - 100 / FPS) < 0.1 and abs(b[1] - 200 / FPS) < 0.1
    assert gripper_boundaries(t, np.full(n, 3.0)) == []  # a gripper that never moves


def test_make_segments() -> None:
    assert make_segments(0, 9, [], 3.0, 8, 0.5) == [(0, 3), (3, 6), (6, 9)]
    assert make_segments(0, 100, [], 3.0, 4, 0.5)[-1] == (75.0, 100.0)  # capped
    assert make_segments(0, 9, [0.2, 4.0, 8.9], 3.0, 8, 0.5) == [(0, 4.0), (4.0, 9)]
    segs = make_segments(0, 10, [1, 2, 3, 4, 5, 6, 7, 8, 9], 3.0, 3, 0.5)
    assert len(segs) == 3 and segs[0][0] == 0 and segs[-1][1] == 10


def test_answer_parsing() -> None:
    assert clean_phrase("The robot arm grasps the cup.\nmore") == "grasps the cup"
    assert clean_phrase("1. Reach for the bowl") == "reach for the bowl"
    assert clean_phrase('"Lift it."') == "lift it"
    assert parse_yes_no("Yes, it did.") is True
    assert parse_yes_no(" no.") is False
    assert parse_yes_no("maybe") is None


def test_find_gripper() -> None:
    streams = {
        "action": {"kind": "action", "names": ["a", "gripper"]},
        "observation.state": {"kind": "state", "names": ["x", "y", "Gripper_pos"]},
        "cam": {"kind": "camera"},
    }
    assert find_gripper({"streams": streams}) == ("observation.state", 2)
    assert find_gripper({"streams": streams}, "action:1") == ("action", 1)
    assert find_gripper({"streams": {"cam": {"kind": "camera"}}}) is None
    with pytest.raises(ValueError):
        find_gripper({"streams": streams}, "nope:1")


def test_parse_episodes() -> None:
    assert parse_episodes(None, 5) is None
    assert parse_episodes("0-2,4", 5) == [0, 1, 2, 4]
    assert parse_episodes("3-", 5) == [3, 4]


def test_sidecar_roundtrip(tmp_path: Path) -> None:
    lab = Labels(tmp_path, name="d")
    lab.set(2, EpisodeLabels(index=7, caption="c", segments=[Segment(0, 1, "a")], success=False))
    data = json.loads((tmp_path / "labels.json").read_text())
    assert data["format"] == "gsx-labels" and data["version"] == 1
    again = Labels.load(tmp_path)
    assert again.get(2) is not None and again.get(2).segments == [Segment(0.0, 1.0, "a")]  # type: ignore[union-attr]
    assert again.select(False) == [2] and again.select(True) == []
    (tmp_path / "labels.json").write_text('{"format": "other"}')
    with pytest.raises(ValueError):
        Labels.load(tmp_path)


# -- end to end -----------------------------------------------------------------------------


def test_label_dataset_with_gripper(dataset: Path) -> None:
    steps = ("Reach for the red cube.", "grasp the red cube", "Grasp the red cube.")
    vlm = ScriptedVLM(steps=steps)
    labels = label_dataset(dataset, vlm, LabelConfig(), overwrite=True)
    assert sorted(labels.episodes) == [0, 1, 2]
    ep = labels.episodes[1]
    assert ep.index == 1 and ep.success is True and ep.success_answer == "Yes."
    assert ep.caption.startswith("The robot picks up the red cube")
    # Gripper switches at frames 30 and 60 -> three steps; the last two names match and merge.
    assert [s.label for s in ep.segments] == ["reach for the red cube", "grasp the red cube"]
    assert abs(ep.segments[0].t_end - 30 / FPS) < 0.1
    assert ep.segments[-1].t_end == pytest.approx(89 / FPS)
    assert ep.camera == "observation.images.cam0" and ep.model == "scripted-vlm"
    # The caption prompt carries the task hint; images arrive as full-size RGB frames.
    caption_calls = [c for c in vlm.calls if "describe what the robot does" in c[2]]
    assert caption_calls and "put the red cube in the bowl" in caption_calls[0][2]
    assert caption_calls[0][0] == 4 and caption_calls[0][1] == (48, 64, 3)
    on_disk = Labels.load(dataset)
    assert on_disk.model == "scripted-vlm" and on_disk.get(1) == ep


def test_label_resume_and_probability(dataset: Path) -> None:
    label_dataset(dataset, ScriptedVLM(), overwrite=True)
    vlm = ScriptedVLM()
    label_dataset(dataset, vlm, episodes=[0, 1])
    assert vlm.calls == []  # same model, already labelled: skipped
    other = ScriptedVLM(name="other", p_yes=0.2, success="unused")
    labels = label_dataset(dataset, other, episodes=[2])
    assert labels.episodes[2].success is False and labels.episodes[2].success_p == 0.2
    assert labels.episodes[0].model == "scripted-vlm"


def test_label_without_gripper_uses_equal_steps(tmp_path: Path) -> None:
    root = _pack(tmp_path / "nogrip", n=1, frames=181, gripper=False)
    vlm = ScriptedVLM(steps=("a", "b", "c"))
    labels = label_dataset(root, vlm, LabelConfig(segment_s=2.0, task_hint=False))
    segs = labels.episodes[0].segments
    assert [s.label for s in segs] == ["a", "b", "c"]  # 6 s at 2 s per step
    assert all("operator's instruction" not in c[2] for c in vlm.calls)


def test_review_server_shows_labels(dataset: Path, tmp_path: Path) -> None:
    from gripstream.review.server import ReviewApp

    label_dataset(dataset, ScriptedVLM(success="No"), overwrite=True)
    app = ReviewApp([dataset], cache_dir=tmp_path / "cache")
    try:
        ds = next(iter(app.datasets.values()))
        assert ds.summary()["has_labels"] and ds.summary()["labels_model"] == "scripted-vlm"
        row = ds.episodes()[0]["labels"]
        assert row["success"] is False and row["steps"][0] == "reach for the red cube"
        detail = ds.episode(0)["labels"]
        assert detail["caption"].startswith("The robot") and detail["segments"][0]["t_start"] == 0
    finally:
        app.close()


# -- OpenAI-compatible backend and CLI ------------------------------------------------------


class _FakeOpenAI(BaseHTTPRequestHandler):
    seen: list[dict[str, Any]] = []

    def log_message(self, *a: Any) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append(
            {"path": self.path, "auth": self.headers.get("Authorization"), **body}
        )
        parts = body["messages"][0]["content"]
        text = parts[-1]["text"]
        answer = (
            "Yes" if "yes or no" in text else "lift the cube" if "step" in text else "A caption."
        )
        out = json.dumps({"choices": [{"message": {"content": answer}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def test_openai_backend_and_cli(dataset: Path) -> None:
    srv = HTTPServer(("127.0.0.1", 0), _FakeOpenAI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    try:
        b = OpenAIBackend(url, "m", api_key="k")
        assert b.ask([np.zeros((10, 20, 3), np.uint8)], "Describe.") == "A caption."
        req = _FakeOpenAI.seen[-1]
        assert req["path"] == "/v1/chat/completions" and req["auth"] == "Bearer k"
        assert req["model"] == "m" and req["messages"][0]["content"][0]["image_url"][
            "url"
        ].startswith("data:image/jpeg;base64,")
        runner = CliRunner()
        res = runner.invoke(
            cli_app,
            [
                "label",
                str(dataset),
                "--server",
                url,
                "--model",
                "m",
                "--episodes",
                "0-1",
                "--overwrite",
            ],
        )
        assert res.exit_code == 0, res.output
        assert "labelled 2 episodes" in res.output
        lab = Labels.load(dataset)
        assert lab.episodes[0].caption == "A caption." and lab.episodes[0].model == "m"
        assert lab.episodes[0].segments[0].label == "lift the cube"
        res = runner.invoke(cli_app, ["labels", str(dataset), "--select", "success"])
        assert res.exit_code == 0 and res.output.strip().startswith("0,1")
        res = runner.invoke(cli_app, ["labels", str(dataset)])
        assert res.exit_code == 0 and "A caption." in res.output
        res = runner.invoke(cli_app, ["label", str(dataset), "--server", url])
        assert res.exit_code != 0  # --server needs --model
    finally:
        srv.shutdown()


def _segments(root: Path, pos: int) -> list[str]:
    ep = Labels.load(root).get(pos)
    assert ep is not None
    return [s.label for s in ep.segments]


def test_steps_that_people_marked_survive_labelling(tmp_path: Path) -> None:
    """Steps from the dashboard are kept; the model adds what they lack."""
    from gripstream.review.server import ReviewApp

    root = _pack(tmp_path / "d", n=4)
    label_dataset(root, ScriptedVLM(name="first"), episodes=[2, 3])
    app = ReviewApp([root], cache_dir=tmp_path / "cache")
    ds_id = next(iter(app.datasets))
    mine = [
        {"t_start": 0.0, "t_end": 1.0, "label": "mine"},
        {"t_start": 1.0, "t_end": 2.9, "label": "too"},
    ]

    def mark(pos: int, steps: list[dict[str, Any]]) -> None:
        app.save_steps(ds_id, pos, {"segments": steps})

    mark(0, mine)  # an episode without labels
    mark(2, mine)  # the steps of a model, corrected
    entry = Labels.load(root).get(0)
    assert entry is not None and entry.model == "human" and entry.steps_by_person

    vlm = ScriptedVLM(name="second", p_yes=0.9)
    ask = vlm.ask

    def someone_is_quicker(images: list[Any], prompt: str, tokens: int = 64) -> str:
        if "step 1 of" in prompt and Labels.load(root).get(1) is None:
            mark(1, mine)  # while the model works on that episode
        return ask(images, prompt, tokens)

    vlm.ask = someone_is_quicker  # type: ignore[method-assign]
    label_dataset(root, vlm)
    for pos in (0, 1, 2):
        ep = Labels.load(root).get(pos)
        assert ep is not None and _segments(root, pos) == ["mine", "too"], pos
        assert ep.caption and ep.success is True and ep.model == "second" and ep.steps_by_person
    assert len(_segments(root, 3)) == 3 and "mine" not in _segments(root, 3)
    asked = [p for _, _, p in vlm.calls if "step 1 of" in p]
    assert len(asked) == 2  # of episodes 1 and 3: the others had steps before the model came

    calls = len(vlm.calls)
    label_dataset(root, vlm)  # and the next run has nothing left to do
    assert len(vlm.calls) == calls
    label_dataset(root, vlm, overwrite=True)
    assert all("mine" not in _segments(root, pos) for pos in range(4))
    again = Labels.load(root).get(0)
    assert again is not None and not again.steps_by_person
    app.close()

"""Live recording: Recorder core, crash recovery, rejected episodes, appending."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import GsxDataset
from gripstream.format.writer import PackOptions, pack
from gripstream.record import EpisodeInfo, Recorder, load_spilled
from gripstream.schema import Episode, StreamKind
from gripstream.testing import make_episode

pytest.importorskip("av")


def _feed(rec: Recorder, ep: Episode, t0_ns: int = 5_000_000_000) -> None:
    """Play an episode's samples into a recorder in time order, like a live source would."""
    events = []
    for name, s in ep.streams.items():
        for i in range(s.num_samples):
            events.append((int(round(float(s.timestamps[i]) * 1e9)), name, i))
    for t_ns, name, i in sorted(events):
        rec.add(name, ep.streams[name].data[i], t_ns=t0_ns + t_ns)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)


def test_record_matches_offline_pack(tmp_path: Path) -> None:
    eps = [make_episode(i, num_frames=30, fps=15.0, image_size=(32, 48)) for i in range(3)]
    for ep in eps:  # times on the nanosecond grid a live source delivers
        for s in ep.streams.values():
            s.timestamps = np.round(s.timestamps * 1e9).astype(np.int64) / 1e9
    opts = PackOptions(profile="random_access", codec="ffv1")
    offline = tmp_path / "offline"
    pack(eps, offline, opts, name="d")

    seen: list[EpisodeInfo] = []
    out = tmp_path / "live"
    with Recorder(out, name="d", options=opts, on_event=seen.append) as rec:
        for ep in eps:
            rec.start_episode(task=ep.task)
            assert rec.recording
            _feed(rec, ep)
            info = rec.stop_episode()
            assert info is not None and info.samples["observation.state"] == 30
    assert not (out / ".recording").exists()
    packed = [e for e in seen if e.status == "packed"]
    assert [e.position for e in packed] == [0, 1, 2]
    assert all(e.quality in ("pass", "warn", "fail") for e in packed)

    a, b = GsxDataset(offline), GsxDataset(out)
    assert a.num_episodes == b.num_episodes == 3
    assert a.manifest["streams"].keys() == b.manifest["streams"].keys()
    for ep in range(3):
        for name in a.manifest["streams"]:
            x, y = a.read(ep, name), b.read(ep, name)
            assert np.array_equal(x, y), (ep, name)  # FFV1 and low-dim: bit-exact
            assert np.array_equal(a.timestamps(ep, name), b.timestamps(ep, name))
    # same stored bytes per stream, so the same content hashes
    assert [e["hash"] for e in a.manifest["episodes"]] == [
        e["hash"] for e in b.manifest["episodes"]
    ]
    q = json.loads((out / "quality.json").read_text())
    assert q["summary"]["episodes"] == 3
    assert b.manifest["lineage"][-1]["op"] == "pack"
    assert "in_progress" not in b.manifest


def test_lossy_cameras_and_threads(tmp_path: Path) -> None:
    """Cameras and joints arrive from different threads at different rates (h264)."""
    ep = make_episode(0, num_frames=40, fps=20.0, image_size=(48, 64))
    rec = Recorder(tmp_path / "d", quality=None)
    rec.start_episode()
    cam = ep.streams["observation.images.cam0"]

    def cameras() -> None:
        for i in range(cam.num_samples):
            rec.add("observation.images.cam0", cam.data[i], t=float(cam.timestamps[i]))

    th = threading.Thread(target=cameras)
    th.start()
    for i in range(ep.streams["observation.state"].num_samples):
        rec.add_frame(
            {
                "observation.state": ep.streams["observation.state"].data[i],
                "action": ep.streams["action"].data[i],
                "gripper": 0.5,
            },
            t=float(ep.streams["action"].timestamps[i]),
        )
    th.join()
    rec.stop_episode()
    m = rec.close()
    assert m["num_episodes"] == 1
    assert m["streams"]["observation.images.cam0"]["kind"] == "camera"
    assert m["streams"]["action"]["kind"] == "action"
    assert m["streams"]["gripper"]["shape"] == [1] and m["streams"]["gripper"]["dtype"] == "float32"
    ds = GsxDataset(tmp_path / "d")
    assert _psnr(ds.read(0, "observation.images.cam0"), cam.data) > 30
    assert np.array_equal(ds.read(0, "observation.state"), ep.streams["observation.state"].data)


def test_discard_reject_and_errors(tmp_path: Path) -> None:
    seen: list[EpisodeInfo] = []
    rec = Recorder(tmp_path / "d", quality=None, on_event=seen.append)
    rec.add("x", [1.0])  # outside an episode: ignored
    rec.start_episode()
    for i in range(5):
        rec.add_frame({"a": [float(i)], "b": [2.0 * i]}, t=i / 10)
    with pytest.raises(ValueError, match="shape"):
        rec.add("a", [1.0, 2.0])
    rec.stop_episode()
    rec.start_episode()
    rec.add("a", [1.0], t=0.0)
    rec.discard_episode()
    rec.start_episode()
    rec.stop_episode()  # nothing arrived
    rec.wait()
    rec.start_episode()
    for i in range(5):
        rec.add("a", [float(i)], t=i / 10)  # no "b": cannot join the dataset
    rec.stop_episode()
    rec.start_episode()
    with pytest.raises(ValueError, match="not in this dataset"):
        rec.add("c", [1.0])
    rec.discard_episode()
    m = rec.close()
    assert m["num_episodes"] == 1
    done = {e.index: e.status for e in seen if e.status not in ("recording", "closed")}
    assert done == {0: "packed", 1: "discarded", 2: "discarded", 3: "rejected", 4: "discarded"}
    rejected = tmp_path / "d" / ".recording" / "rejected"
    (folder,) = rejected.iterdir()
    assert "no samples for ['b']" in (folder / "reason.txt").read_text()
    with pytest.raises(RuntimeError):
        rec.start_episode()


def test_rejected_recordings_are_never_replaced(tmp_path: Path) -> None:
    out = tmp_path / "d"
    rejected = out / ".recording" / "rejected"

    def record(value: float, *streams: str) -> int:
        with Recorder(out, quality=None) as rec:  # the recorder is started again each time
            index = rec.start_episode()
            for i in range(5):
                rec.add_frame({s: [value + i] for s in streams}, t=i / 10)
            rec.stop_episode()
        return index

    def kept() -> dict[str, float]:
        return {f.name: float(load_spilled(f).streams["a"].data[0, 0]) for f in rejected.iterdir()}

    assert record(0.0, "a", "b") == 0
    assert [record(10.0, "a"), record(20.0, "a")] == [1, 2]  # no "b": rejected
    assert kept() == {"episode-000001": 10.0, "episode-000002": 20.0}
    # a crash left another recording with a number that is taken, from an older version
    left = out / ".recording" / "episode-000001"
    shutil.copytree(rejected / "episode-000002", left)
    (left / "reason.txt").unlink()
    Recorder(out, quality=None).close()
    assert kept() == {"episode-000001": 10.0, "episode-000001-2": 20.0, "episode-000002": 20.0}
    assert record(30.0, "a", "b") == 3
    assert [e["index"] for e in GsxDataset(out).manifest["episodes"]] == [0, 3]


def test_append_to_existing_dataset(tmp_path: Path) -> None:
    out = tmp_path / "d"
    pack(
        [make_episode(i, num_frames=20, fps=10.0, image_size=(32, 32)) for i in range(2)],
        out,
        PackOptions(profile="random_access"),
        name="d",
    )
    with Recorder(out, task="more") as rec:
        rec.start_episode()
        _feed(rec, make_episode(7, num_frames=20, fps=10.0, image_size=(32, 32)))
    ds = GsxDataset(out)
    assert ds.num_episodes == 3
    assert [e["index"] for e in ds.manifest["episodes"]] == [0, 1, 2]
    assert ds.manifest["episodes"][2]["task"] == "more"
    assert [s["op"] for s in ds.manifest["lineage"]] == ["pack", "append"]
    assert json.loads((out / "quality.json").read_text())["summary"]["episodes"] == 3


CRASH = """
import os, sys, time
from gripstream.record import Recorder, recorder
from gripstream.testing import make_episode
sys.path.insert(0, {tests!r})
from test_record import _feed
if {mode!r} == "unpacked":  # the packer never gets to them before the crash
    Recorder._pack_one = lambda self, folder: time.sleep(60)
elif {mode!r} == "kept":  # packed and checkpointed, but the spill folders were not removed
    recorder.shutil.rmtree = lambda *a, **k: None
rec = Recorder({out!r}, quality=None)
for i in range(3):
    rec.start_episode(task=f"ep{{i}}")
    _feed(rec, make_episode(i, num_frames=20, fps=10.0, image_size=(32, 32)))
    if i < 2:
        rec.stop_episode()
rec.flush()
if {mode!r} == "kept":
    rec.wait()
os._exit(3)  # die without closing: episode 2 is open, 0 and 1 may or may not be packed
"""


@pytest.mark.parametrize(
    "mode,salvage", [("normal", False), ("normal", True), ("unpacked", False), ("kept", False)]
)
def test_crash_loses_only_the_open_episode(tmp_path: Path, mode: str, salvage: bool) -> None:
    out = tmp_path / "d"
    code = CRASH.format(out=str(out), tests=str(Path(__file__).parent), mode=mode)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 3, r.stderr
    spills = sorted(p.name for p in (out / ".recording").iterdir())
    assert "episode-000002" in spills
    if mode != "normal":
        assert spills == ["episode-000000", "episode-000001", "episode-000002"]
    if mode == "kept":
        assert json.loads((out / "manifest.json").read_text())["num_episodes"] == 2
    rec = Recorder(out, quality=None, salvage=salvage)
    rec.close()
    ds = GsxDataset(out)
    n = 3 if salvage else 2
    assert ds.num_episodes == n
    assert [e["task"] for e in ds.manifest["episodes"]] == ["ep0", "ep1", "ep2"][:n]
    for i in range(n):
        want = make_episode(i, num_frames=20, fps=10.0, image_size=(32, 32))
        assert np.array_equal(ds.read(i, "action"), want.streams["action"].data)
    assert not (out / ".recording").exists()
    assert "in_progress" not in ds.manifest


def test_load_spilled_and_kinds(tmp_path: Path) -> None:
    rec = Recorder(
        tmp_path / "d",
        quality=None,
        kinds={"force": "other"},
        names={"q": ["a", "b"]},
        episodes_per_shard=2,  # the spill folder stays until the shard closes
    )
    rec.start_episode()
    rec.add("q", [1.0, 2.0], t_ns=30)
    rec.add("q", [3.0, 4.0], t_ns=10)  # out of order: sorted on load
    rec.add("force", np.ones((2, 3), np.float64), t_ns=20)
    folder = rec.spill / "episode-000000"
    rec.stop_episode()
    ep = load_spilled(folder)
    assert ep.streams["q"].data.tolist() == [[3.0, 4.0], [1.0, 2.0]]
    assert ep.streams["q"].timestamps.tolist() == [0.0, 2e-8]
    assert (
        ep.streams["force"].kind is StreamKind.OTHER
        and ep.streams["force"].data.dtype == np.float64
    )
    m = rec.close()
    assert m["streams"]["q"]["names"] == ["a", "b"]


def test_metadata_and_dropped_streams(tmp_path: Path) -> None:
    rec = Recorder(tmp_path / "d", quality=None, episodes_per_shard=2)
    rec.update_metadata({"site": "lab", "intrinsics": {"a": {"fx": 1.0}}})
    rec.start_episode(metadata={"operator": "x"})
    rec.add("q", [1.0], t_ns=0)
    rec.add("bad", [1.0, 2.0], t_ns=0)
    rec.add("q", [2.0], t_ns=10)
    rec.drop_stream("bad")  # e.g. its size changed: the episode keeps the other streams
    rec.add("late", [5.0], t_ns=10)  # a new spill file after a drop does not reuse a name
    rec.update_metadata({"intrinsics": {"b": {"fx": 2.0}}})  # arrives mid-episode
    folder = rec.spill / "episode-000000"
    rec.stop_episode()
    ep = load_spilled(folder)
    assert sorted(ep.streams) == ["late", "q"] and ep.streams["q"].data.ravel().tolist() == [1, 2]
    assert ep.streams["late"].data.ravel().tolist() == [5.0]
    assert ep.metadata["operator"] == "x" and ep.metadata["site"] == "lab"
    assert ep.metadata["intrinsics"] == {"a": {"fx": 1.0}, "b": {"fx": 2.0}}
    rec.start_episode()
    assert rec._ep is not None and rec._ep.metadata["intrinsics"]["b"] == {"fx": 2.0}
    rec.discard_episode()
    rec.close()


class FakeRobot:
    """The parts of LeRobot's `Robot` interface the record loop uses."""

    observation_features = {"shoulder.pos": float, "gripper.pos": float, "front": (24, 32, 3)}
    action_features = {"shoulder.pos": float, "gripper.pos": float}

    def __init__(self) -> None:
        self.q = np.zeros(2, np.float32)
        self.sent: list[dict[str, float]] = []

    def get_observation(self) -> dict[str, Any]:
        img = np.full((24, 32, 3), 40, np.uint8)
        img[:, : int(self.q[0] * 10) % 32] = 200
        return {"shoulder.pos": float(self.q[0]), "gripper.pos": float(self.q[1]), "front": img}

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        self.q = np.array([action["shoulder.pos"], action["gripper.pos"]], np.float32)
        self.sent.append(dict(action))
        return action


class FakeTeleop:
    def __init__(self) -> None:
        self.k = 0

    def get_action(self) -> dict[str, float]:
        self.k += 1
        return {"shoulder.pos": 0.1 * self.k, "gripper.pos": float(self.k % 2)}


def test_record_lerobot_loop(tmp_path: Path) -> None:
    from gripstream.record import record_lerobot

    robot, teleop = FakeRobot(), FakeTeleop()
    with Recorder(tmp_path / "d", task="wave") as rec:
        stats = record_lerobot(
            robot,
            rec,
            teleop=teleop,
            fps=50,
            episode_time_s=0.3,
            reset_time_s=0.1,
            num_episodes=2,
            log=lambda _m: None,
        )
    assert stats["episodes"] == 2 and stats["steps"] >= 20
    ds = GsxDataset(tmp_path / "d")
    m = ds.manifest
    assert ds.num_episodes == 2 and m["tasks"] == ["wave"]
    assert m["streams"]["observation.state"]["names"] == ["shoulder.pos", "gripper.pos"]
    assert m["streams"]["action"]["names"] == ["shoulder.pos", "gripper.pos"]
    assert m["streams"]["observation.images.front"]["shape"] == [24, 32, 3]
    assert 10 <= ds.episode_length(0) <= 16  # 0.3 s at 50 Hz
    act = ds.read(0, "action")
    state = ds.read(0, "observation.state")
    assert np.allclose(state[1:], act[:-1])  # each observation shows the previous command
    ts = ds.timestamps(0, "action")
    assert abs(float(np.median(np.diff(ts))) - 0.02) < 0.005
    assert len(robot.sent) > stats["steps"]  # the robot kept following during the reset


def test_record_lerobot_needs_an_action_source(tmp_path: Path) -> None:
    from gripstream.record import record_lerobot

    rec = Recorder(tmp_path / "d", quality=None)
    with pytest.raises(ValueError, match="teleop or a policy"):
        record_lerobot(FakeRobot(), rec)
    stats = record_lerobot(
        FakeRobot(),
        rec,
        policy=lambda obs: {"shoulder.pos": 1.0, "gripper.pos": 0.0},
        fps=100,
        episode_time_s=0.05,
        reset_time_s=0,
        num_episodes=1,
        log=lambda _m: None,
    )
    rec.close()
    assert stats["episodes"] == 1

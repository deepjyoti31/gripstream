"""Teleop operator app (M43): live warnings, prompt queue, keep or discard, operator stats."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import GsxDataset
from gripstream.format.writer import PackOptions
from gripstream.record import (
    EpisodeControl,
    LiveChecks,
    LiveMonitor,
    OperatorApp,
    PromptQueue,
    Recorder,
    RecordService,
    load_prompts,
    operator_stats,
    read_operators,
    record_lerobot,
)
from gripstream.record import service as svc

pytest.importorskip("av")

OPTS = PackOptions(profile="random_access", codec="ffv1")


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def _img(v: int) -> np.ndarray:
    a = np.zeros((48, 64, 3), np.uint8)
    a[:, : v % 64] = 200
    return a


def _checks(ws: list[dict[str, Any]]) -> set[str]:
    return {w["check"] for w in ws}


def test_live_monitor_warnings() -> None:
    clk = Clock()
    names = {"state": ["joint", "gripper"]}
    mon = LiveMonitor(
        LiveChecks(freeze_s=1.0, gripper_idle_s=3.0, min_episode_s=2.0, max_episode_s=5.0),
        names=names,
        clock=clk,
    )
    assert mon.warnings() == []
    for i in range(10):  # 10 Hz, a moving camera and a moving state
        clk.t += 0.1
        mon.sample("cam", _img(i), False)
        mon.sample("state", np.array([i, 0.5], np.float32), False)
    assert mon.warnings() == []
    assert mon.cameras() == ["cam"]
    frame, seq = mon.preview("cam")  # type: ignore[misc]
    assert frame.shape == (48, 64, 3) and seq >= 1
    assert mon.streams()["state"]["rate_hz"] == pytest.approx(10.0, rel=0.05)

    # a frozen camera: same bytes for over a second
    for i in range(12):
        clk.t += 0.1
        mon.sample("cam", _img(9), False)
        mon.sample("state", np.array([i, 0.5], np.float32), False)
    w = mon.warnings()
    assert _checks(w) == {"frozen_camera"} and w[0]["stream"] == "cam"
    clk.t += 0.1
    mon.sample("cam", _img(3), False)
    assert mon.warnings() == []

    # a dropped stream: the camera stops while the state keeps coming
    for i in range(12):
        clk.t += 0.1
        mon.sample("state", np.array([i, 0.5], np.float32), False)
    w = mon.warnings()
    assert _checks(w) == {"dropped_stream"} and w[0]["stream"] == "cam"
    clk.t += 5
    assert _checks(mon.warnings()) == {"no_data"}

    # gripper idle and too long while recording; too short after a stop
    mon.episode_started()
    for i in range(70):
        clk.t += 0.1
        mon.sample("cam", _img(i), True)
        mon.sample("state", np.array([i, 0.5], np.float32), True)
    assert _checks(mon.warnings()) == {"gripper_idle", "episode_too_long"}
    mon.sample("state", np.array([1, 0.9], np.float32), True)  # the gripper moves
    assert _checks(mon.warnings()) == {"episode_too_long"}
    mon.episode_stopped(1.0, 4)
    w = mon.warnings()
    assert _checks(w) == {"episode_too_short"} and "episode 4" in w[0]["message"]
    mon.episode_started()
    assert mon.warnings() == []


def test_prompt_queue(tmp_path: Path) -> None:
    txt = tmp_path / "p.txt"
    txt.write_text("# prompts\npick the cube\n\nopen the drawer\n")
    assert load_prompts(txt) == [("pick the cube", 1), ("open the drawer", 1)]
    js = tmp_path / "p.json"
    js.write_text(json.dumps({"prompts": ["a", {"task": "b", "repeats": 3}], "repeats": 2}))
    assert load_prompts(js) == [("a", 2), ("b", 3)]

    state = tmp_path / "state.json"
    q = PromptQueue(load_prompts(js), state_path=state)
    assert q.current == "a" and q.info()["total"] == 5 and q.info()["next"] == ["a", "b", "b"]
    q.advance()
    q.skip()
    assert q.current == "b" and q.kept == 1 and q.skipped == 1
    q.add("c")
    q2 = PromptQueue(load_prompts(js), state_path=state)  # a restart resumes, with "c"
    assert q2.current == "b" and q2.slots[-1] == "c" and q2.pos == 2
    for _ in range(4):
        q2.advance()
    assert q2.done and q2.current is None
    q3 = PromptQueue([("other", 1)], state_path=state)  # different prompts start over
    assert q3.current == "other" and q3.pos == 0


def _post(port: int, body: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/command",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return dict(json.loads(r.read()))


def _get(port: int, path: str) -> Any:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as r:
        body = r.read()
        return json.loads(body) if r.headers["Content-Type"] == "application/json" else body


def _feed(
    rec: Recorder, n: int, t0: float, frozen: bool = False, pace: float = 0.0, first: int = 0
) -> None:
    """Record n frames; the camera shows picture `first` and on, or picture 0 if frozen."""
    for i in range(n):
        time.sleep(pace)
        t = t0 + i * 0.1
        rec.add_frame(
            {
                "cam": _img(0 if frozen else first + i),
                "observation.state": np.array([i, 0.1 * (i % 4)], np.float32),
                "action": np.array([i, 0.0], np.float32),
            },
            t=t,
        )


def _wait(cond: Any, timeout: float = 30.0) -> None:
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


def test_operator_app_over_http(tmp_path: Path) -> None:
    out = tmp_path / "d"
    rec = Recorder(out, name="d", options=OPTS, quality=None, task="default")
    rec.names["observation.state"] = ["joint", "gripper"]
    control = EpisodeControl(rec, task="default")
    prompts = PromptQueue([("pick the cube", 2), ("open the drawer", 1)])
    app = OperatorApp(
        rec,
        control,
        monitor=LiveMonitor(LiveChecks(min_episode_s=0.5)),
        prompts=prompts,
        reset_s=30,
    )
    service = RecordService(rec, control, status_port=0, operator=app).start()
    assert service.server is not None
    port = service.server.port
    try:
        page = _get(port, "/")
        assert b"gripstream operator" in page
        assert b"gripstream recorder" in _get(port, "/info")
        st = _get(port, "/status")["operator"]
        assert st["state"] == "idle" and st["prompt"]["current"] == "pick the cube"

        # ana keeps one, discards one; then bo keeps two
        assert _post(port, {"command": "start", "operator": "ana"})["ok"]
        _feed(rec, 10, 1.0)
        assert _get(port, "/status")["operator"]["state"] == "recording"
        assert _post(port, {"command": "stop"})["ok"]
        st = _get(port, "/status")["operator"]
        assert st["state"] == "review" and st["pending_take"]["task"] == "pick the cube"
        assert 20 < st["reset_left_s"] <= 30
        assert _post(port, {"command": "keep"})["ok"]
        st = _get(port, "/status")["operator"]
        assert st["prompt"]["current"] == "pick the cube" and st["prompt"]["position"] == 2

        assert _post(port, {"command": "start", "operator": "ana"})["ok"]
        _feed(rec, 3, 10.0)
        assert _post(port, {"command": "stop"})["ok"]
        st = _get(port, "/status")["operator"]
        assert "episode_too_short" in {w["check"] for w in st["warnings"]}
        assert st["pending_take"]["warnings"] == ["episode_too_short"]
        assert _post(port, {"command": "discard"})["ok"]  # the queue stays on this prompt
        st = _get(port, "/status")["operator"]
        assert st["prompt"]["position"] == 2 and st["state"] == "reset"

        assert _post(port, {"command": "start", "operator": "bo"})["ok"]
        _feed(rec, 14, 20.0, frozen=True, pace=0.1)  # frozen camera for over a second
        assert "frozen_camera" in {w["check"] for w in app.monitor.warnings()}
        app.tick()
        assert _post(port, {"command": "stop"})["ok"]
        # starting the next episode keeps the waiting take
        assert _post(port, {"command": "start"})["ok"]
        _feed(rec, 8, 40.0, first=1)  # the camera works again
        assert _post(port, {"command": "keep"})["ok"]  # keep while recording: stop and keep
        st = _get(port, "/status")["operator"]
        assert st["prompt"]["done"] and st["state"] == "done"
        assert not _post(port, {"command": "start"})["ok"]

        # previews: an image of the newest frame
        img = _get(port, "/preview/cam")
        assert img[:3] in (b"\xff\xd8\xff", b"\x89PN")
        with pytest.raises(urllib.error.HTTPError):
            _get(port, "/preview/nope")
        _wait(lambda: control.done, 5)  # every prompt kept: the session ends
    finally:
        app.close()
        service.close()
    rec.close()

    ds = GsxDataset(out)
    assert ds.num_episodes == 3
    assert [e["task"] for e in ds.manifest["episodes"]] == [
        "pick the cube",
        "pick the cube",
        "open the drawer",
    ]
    log = read_operators(out)
    assert [log["episodes"][str(p)]["operator"] for p in range(3)] == ["ana", "bo", "bo"]
    assert log["episodes"]["1"]["warnings"] == ["frozen_camera"]
    assert len(log["discarded"]) == 1 and log["discarded"][0]["operator"] == "ana"
    stats = operator_stats(log)
    durations = [e["duration_s"] for e in ds.manifest["episodes"]]
    assert stats["ana"]["kept"] == 1 and stats["ana"]["discarded"] == 1
    assert stats["ana"]["kept_s"] == pytest.approx(durations[0], abs=1e-3)
    assert stats["bo"]["kept"] == 2 and stats["bo"]["with_warnings"] == 1
    assert stats["bo"]["kept_s"] == pytest.approx(durations[1] + durations[2], abs=1e-3)
    assert stats["ana"]["keep_rate"] == 0.5


@pytest.mark.parametrize("before", ["frozen", "silent"])
@pytest.mark.parametrize("lasts", [False, True])
def test_warnings_belong_to_the_episode_with_the_fault(
    tmp_path: Path, before: str, lasts: bool
) -> None:
    clk = Clock()
    rec = Recorder(tmp_path / "d", name="d", options=OPTS, quality=None)
    app = OperatorApp(rec, EpisodeControl(rec), monitor=LiveMonitor(LiveChecks(), clock=clk))

    def record(n: int, t0: float, frozen: bool) -> None:
        for i in range(n):
            clk.t += 0.1
            state = np.array([i, 0.0], np.float32)
            frame = {
                "cam": _img(0 if frozen else i + 1),
                "observation.state": state,
                "action": state,
            }
            rec.add_frame(frame, t=t0 + i * 0.1)
            app.tick()

    assert app.command({"command": "start"})["ok"]
    record(14, 1.0, frozen=before == "frozen")
    assert app.command({"command": "stop"})["ok"]
    if before == "silent":
        clk.t += 5
    assert app.command({"command": "start"})["ok"]
    app.tick()  # a check before the first frame of the new episode
    check = {"frozen": "frozen_camera", "silent": "no_data"}[before]
    assert check in {w["check"] for w in app.status()["warnings"]}  # still on the screen
    if lasts and before == "silent":
        clk.t += 1.5
        app.tick()
    record(8, 40.0, frozen=lasts and before == "frozen")
    assert app.command({"command": "keep"})["ok"]
    app.close()
    rec.close()
    log = read_operators(tmp_path / "d")["episodes"]
    assert log["0"]["warnings"] == (["frozen_camera"] if before == "frozen" else [])
    assert log["1"]["warnings"] == ([check] if lasts else [])


def test_operator_commands_token_and_buttons(tmp_path: Path) -> None:
    rec = Recorder(tmp_path / "d", name="d", options=OPTS, quality=None)
    control = EpisodeControl(rec)
    app = OperatorApp(rec, control)
    server = svc.StatusServer(
        lambda: {"operator": app.status()}, control, port=0, token="s3", operator=app
    ).start()
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(server.port, {"command": "start"})
        assert e.value.code == 403
        assert _post(server.port, {"command": "start", "token": "s3", "operator": "cy"})["ok"]
        _feed(rec, 5, 1.0)
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(server.port, "/preview/cam")
        assert e.value.code == 403
        assert _get(server.port, "/preview/cam?token=s3")[:2] in (b"\xff\xd8", b"\x89P")
        # a button's long press ("save") keeps through the app; with no prompts the
        # episode takes the default task
        assert svc.run_command(control, "stop")["ok"]
        assert svc.run_command(control, "save")["ok"]
        assert svc.run_command(control, "skip")["ok"] is True
        assert not svc.run_command(control, "bogus")["ok"]
        assert svc.run_command(control, "add", {"text": "new prompt"})["ok"]
        assert app.prompts.current == "new prompt"
    finally:
        app.close()
        server.stop()
    rec.close()
    assert GsxDataset(tmp_path / "d").num_episodes == 1
    assert read_operators(tmp_path / "d")["episodes"]["0"]["operator"] == "cy"


def test_pending_take_is_kept_on_close_and_restart(tmp_path: Path) -> None:
    out = tmp_path / "d"
    rec = Recorder(out, name="d", options=OPTS, quality=None)
    control = EpisodeControl(rec)
    app = OperatorApp(rec, control)
    app.command({"command": "start", "operator": "dee"})
    _feed(rec, 5, 1.0)
    app.command({"command": "stop"})
    assert app.state() == "review"
    app.close()  # waiting take is kept
    rec.close()
    assert GsxDataset(out).num_episodes == 1

    # a take left unsaved by a crash waits for a decision after a restart
    rec = Recorder(out, quality=None, hold_takes=True)
    rec.start_episode()
    _feed(rec, 5, 1.0)
    rec.stop_episode()
    rec.close()
    rec = Recorder(out, quality=None)
    app = OperatorApp(rec, EpisodeControl(rec))
    assert app.state() == "review"
    assert app.command({"command": "discard"})["ok"]
    app.close()
    rec.close()
    assert GsxDataset(out).num_episodes == 1


def test_auto_next_and_reset_countdown(tmp_path: Path) -> None:
    clk = Clock()
    rec = Recorder(tmp_path / "d", name="d", options=OPTS, quality=None)
    control = EpisodeControl(rec)
    app = OperatorApp(
        rec, control, prompts=PromptQueue(["a", "b"]), reset_s=5, auto_next=True, clock=clk
    )
    app.command({"command": "start"})
    _feed(rec, 5, 1.0)
    app.command({"command": "stop"})
    app.tick()
    assert app.state() == "review" and app.status()["reset_left_s"] == 5.0
    clk.t += 5.1
    app.tick()  # countdown over: the take is kept and "b" starts
    assert rec.recording and app.status()["current"]["task"] == "b"
    _feed(rec, 5, 10.0)
    app.command({"command": "keep"})
    app.tick()
    _wait(lambda: (app.tick(), control.done)[1], 10)
    app.close()
    rec.close()
    assert [e["task"] for e in GsxDataset(tmp_path / "d").manifest["episodes"]] == ["a", "b"]


class FakeRobot:
    observation_features = {"shoulder.pos": float, "gripper.pos": float, "front": (24, 32, 3)}
    action_features = {"shoulder.pos": float, "gripper.pos": float}

    def __init__(self) -> None:
        self.q = np.zeros(2, np.float32)
        self.resets = 0

    def start_episode(self) -> None:
        self.resets += 1

    def get_observation(self) -> dict[str, Any]:
        img = np.full((24, 32, 3), 40, np.uint8)
        img[:, : int(self.q[0] * 10) % 32] = 200
        return {"shoulder.pos": float(self.q[0]), "gripper.pos": float(self.q[1]), "front": img}

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        self.q = np.array([action["shoulder.pos"], action["gripper.pos"]], np.float32)
        return action


def test_record_lerobot_waits_for_the_operator(tmp_path: Path) -> None:
    robot = FakeRobot()
    rec = Recorder(tmp_path / "d", name="d", options=OPTS, quality=None)
    control = EpisodeControl(rec)
    app = OperatorApp(rec, control, prompts=PromptQueue(["wave", "point"]))
    k = {"n": 0}

    def policy(_obs: Any) -> dict[str, float]:
        k["n"] += 1
        return {"shoulder.pos": 0.1 * k["n"], "gripper.pos": float(k["n"] % 2)}

    stats: dict[str, Any] = {}

    def loop() -> None:
        stats.update(
            record_lerobot(
                robot,
                rec,
                policy=policy,
                fps=50,
                episode_time_s=30,
                num_episodes=None,
                control=control,
                wait_for_start=True,
                log=lambda _m: None,
            )
        )

    t = threading.Thread(target=loop)
    t.start()
    try:
        # previews arrive before any episode starts
        _wait(lambda: "observation.images.front" in app.monitor.cameras(), 10)
        assert not rec.recording and rec.writer.num_episodes == 0
        for _ in range(2):
            app.command({"command": "start", "operator": "eve"})
            time.sleep(0.3)
            app.command({"command": "keep"})
        _wait(lambda: (app.tick(), control.done)[1], 10)
    finally:
        control.finish()
        t.join(10)
        app.close()
    rec.close()
    ds = GsxDataset(tmp_path / "d")
    assert [e["task"] for e in ds.manifest["episodes"]] == ["wave", "point"]
    assert robot.resets == 2 and stats["episodes"] == 2
    assert all(ds.episode_length(i) >= 5 for i in range(2))

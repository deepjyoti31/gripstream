"""`record --service` pieces: unsaved takes, commands, buttons, uploads, status, ROS bridge."""

from __future__ import annotations

import ast
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import GsxDataset
from gripstream.format.writer import PackOptions
from gripstream.record import Recorder
from gripstream.record import service as svc
from gripstream.record.control import EpisodeControl
from gripstream.testing import make_episode

pytest.importorskip("av")

OPTS = PackOptions(profile="random_access", codec="ffv1")


def _record(rec: Recorder, index: int = 0, frames: int = 10) -> None:
    ep = make_episode(index, num_frames=frames, fps=10.0, image_size=(16, 24))
    rec.start_episode(task=ep.task)
    for name, s in ep.streams.items():
        for i in range(s.num_samples):
            rec.add(name, s.data[i], t_ns=1_000_000_000 + int(round(s.timestamps[i] * 1e9)))
    rec.stop_episode()


def _wait(cond: Any, timeout: float = 30.0) -> None:
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


def test_unsaved_takes_ring(tmp_path: Path) -> None:
    seen: list[str] = []
    rec = Recorder(
        tmp_path / "d",
        name="d",
        options=OPTS,
        quality=None,
        hold_takes=True,
        on_event=lambda e: seen.append(f"{e.index}:{e.status}"),
    )
    for i in range(3):
        _record(rec, i)
    takes = rec.takes()
    assert [t["index"] for t in takes] == [0, 1, 2]
    assert all(t["bytes"] > 0 and t["samples"]["observation.state"] == 10 for t in takes)
    assert "0:held" in seen and rec.writer.num_episodes == 0
    rec.take_budget_bytes = takes[-1]["bytes"] + 1  # room for one: the oldest two go
    rec._evict_takes()
    assert [t["index"] for t in rec.takes()] == [2] and "0:evicted" in seen
    rec.take_budget_bytes = 1  # the newest stays whatever its size
    rec._evict_takes()
    assert [t["index"] for t in rec.takes()] == [2]
    info = rec.save_take()
    assert info is not None and info.index == 2 and rec.takes() == []
    assert rec.save_take() is None and not rec.drop_take()
    _record(rec, 3)
    assert rec.drop_take() and rec.takes() == []
    _record(rec, 4)
    rec.close()
    assert GsxDataset(tmp_path / "d").num_episodes == 1
    # unsaved takes outlive the session, and a new one numbers after them
    rec = Recorder(tmp_path / "d", quality=None, hold_takes=True)
    _record(rec, 5)
    assert [t["index"] for t in rec.takes()] == [4, 5]
    rec.close()


def test_run_command_and_button(tmp_path: Path) -> None:
    rec = Recorder(tmp_path / "d", name="d", options=OPTS, quality=None, hold_takes=True)
    control = EpisodeControl(rec)
    assert svc.run_command(control, "stop") == {"ok": False, "message": "not recording"}
    assert svc.run_command(control, "START")["ok"] and rec.recording
    assert svc.run_command(control, "discard")["ok"] and not rec.recording
    assert not svc.run_command(control, "bogus")["ok"]
    assert svc.run_command(control, "save")["message"] == "no unsaved take"

    b = svc.Button(control, hold_s=1.0)
    b.edge(True, 0.0)
    b.edge(False, 0.2)  # short press: start
    assert rec.recording and b.presses == 1
    ep = make_episode(0, num_frames=5, fps=10.0, image_size=(16, 24))
    for name, s in ep.streams.items():
        rec.add(name, s.data[0], t_ns=1)
    b.edge(True, 1.0)
    b.edge(False, 1.1)  # short press: stop, held as a take
    assert not rec.recording and len(rec.takes()) == 1
    b.edge(True, 2.0)
    b.check_hold(2.5)
    assert len(rec.takes()) == 1
    b.check_hold(3.1)  # held while idle: save the newest take
    b.edge(False, 3.5)  # the release after a hold does nothing more
    assert rec.takes() == [] and not rec.recording and b.presses == 3
    b.edge(True, 4.0)
    b.edge(False, 4.1)
    assert rec.recording
    b.edge(True, 5.0)
    b.check_hold(6.5)  # held while recording: discard
    assert not rec.recording and rec.takes() == []
    rec.close()
    assert GsxDataset(tmp_path / "d").num_episodes == 1


def test_gpio_and_input_buttons(tmp_path: Path) -> None:
    rec = Recorder(tmp_path / "d", name="d", options=OPTS, quality=None)
    control = EpisodeControl(rec)
    value = tmp_path / "value"
    value.write_text("1\n")
    gpio = svc.ButtonPoller(control, value, poll_s=0.005, debounce_s=0.0)
    assert not gpio.read()
    gpio.start()
    try:
        value.write_text("0\n")
        _wait(lambda: gpio._down is not None)
        value.write_text("1\n")
        _wait(lambda: rec.recording)
    finally:
        gpio.stop()

    usb = svc.InputButton(control, "/dev/null", key=57)

    def ev(etype: int, code: int, val: int) -> bytes:
        return struct.pack("qqHHi", 0, 0, etype, code, val)

    usb.handle(ev(1, 30, 1) + ev(1, 30, 0), 0.0)  # another key: ignored
    assert rec.recording
    usb.handle(ev(4, 4, 7) + ev(1, 57, 1) + ev(1, 57, 2) + ev(0, 0, 0), 0.0)
    usb.handle(ev(1, 57, 0), 0.1)  # press, auto-repeat, release: one toggle
    assert not rec.recording and usb.presses == 1
    rec.close()


def test_disk_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = Recorder(tmp_path / "d", name="d", options=OPTS, quality=None)
    free = {"n": 10_000}
    monkeypatch.setattr(svc.shutil, "disk_usage", lambda p: type("U", (), {"free": free["n"]})())
    guard = svc.DiskGuard(EpisodeControl(rec), 5_000)
    control = EpisodeControl(rec, start_guard=guard.allow_start)
    guard.control = control
    assert control.start() == 0
    free["n"] = 4_000  # low: keeps recording, refuses new episodes
    guard.check()
    assert rec.recording and guard.low
    rec.discard_episode()
    assert control.start() is None and control.refused == 1
    free["n"] = 6_000
    assert control.start() is not None
    free["n"] = 2_000  # below half: the open episode is stopped
    guard.check()
    assert not rec.recording
    rec.close()


def _packed(tmp_path: Path, n: int = 2) -> Path:
    rec = Recorder(tmp_path / "d", name="d", options=OPTS, quality=None)
    for i in range(n):
        _record(rec, i)
    rec.close()
    return tmp_path / "d"


def test_uploader_resumes_and_verifies(tmp_path: Path) -> None:
    root = _packed(tmp_path)
    target = tmp_path / "server" / "d"
    up = svc.Uploader(root, str(target))
    files = up.pending()
    assert files and "manifest.json" in files
    calls: list[str] = []
    real_put = up._put

    def flaky(rel: str) -> None:
        if len(calls) == 1:
            raise OSError("network is unreachable")
        calls.append(rel)
        real_put(rel)

    up._put = flaky  # type: ignore[method-assign]
    with pytest.raises(OSError):
        up.sync()
    assert calls[0].startswith("shards/")  # shards go first, the manifest last
    assert not (target / "manifest.json").exists()
    # a new uploader (after a restart) skips what is already up
    up2 = svc.Uploader(root, str(target))
    assert calls[0] not in up2.pending() and len(up2.pending()) == len(files) - 1
    assert up2.sync() and up2.pending() == [] and not up2.sync()
    a, b = GsxDataset(root), GsxDataset(target)
    assert a.manifest["fingerprint"] == b.manifest["fingerprint"]
    assert not list(target.rglob("*.part"))

    class BadFs:  # a target that stores different bytes than it was sent
        def __getattr__(self, name: str) -> Any:
            return getattr(fs, name)

        def put_file(self, src: str, dest: str) -> None:
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(b"x")

    up3 = svc.Uploader(root, str(tmp_path / "bad"))
    fs, base = up3._fs()
    up3._fs = lambda: (BadFs(), base)  # type: ignore[method-assign]
    with pytest.raises(OSError, match="does not match"):
        up3.sync()


def test_uploader_thread_and_service_status(tmp_path: Path) -> None:
    root = tmp_path / "d"
    rec = Recorder(root, name="d", options=OPTS, quality=None)
    control = EpisodeControl(rec)
    target = tmp_path / "server"
    up = svc.Uploader(root, f"file://{target}", interval_s=0.05)
    runner = svc.RecordService(
        rec,
        control,
        uploads=[up],
        min_free_bytes=1,
        status_port=0,
        status_file=tmp_path / "status.json",
    ).start()
    try:
        _record(rec, 0)
        _wait(lambda: rec.writer.num_episodes == 1)
        runner.tick()
        _wait(lambda: (target / "manifest.json").exists() and not up.pending())
        assert GsxDataset(target).num_episodes == 1
        s = json.loads((tmp_path / "status.json").read_text())
        assert s["uploads"][0]["target"].startswith("file://") and "disk_free_bytes" in s
        assert runner.server is not None
        url = f"http://127.0.0.1:{runner.server.port}"
        page = urllib.request.urlopen(url + "/").read().decode()
        assert "gripstream recorder" in page
        st = json.loads(urllib.request.urlopen(url + "/status").read())
        assert st["recording"] is False and st["uploads"][0]["status"] in ("up to date", "idle")
        req = urllib.request.Request(
            url + "/command", data=json.dumps({"command": "start"}).encode(), method="POST"
        )
        assert json.loads(urllib.request.urlopen(req).read())["ok"] and rec.recording
        runner.server.token = "s3cret"  # now commands need it, also from this machine
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 403
        req = urllib.request.Request(
            url + "/command",
            data=json.dumps({"command": "discard", "token": "s3cret"}).encode(),
            method="POST",
        )
        assert json.loads(urllib.request.urlopen(req).read())["ok"] and not rec.recording
    finally:
        runner.close(upload_timeout=5)
        rec.close()


def test_systemd_unit_and_cli_options() -> None:
    from gripstream.record.cli import _drop_unit_options, _size

    unit = svc.systemd_unit(
        ["/data/robot", "--upload", "s3://lab/robot"],
        user="robot",
        ros_setup="/opt/ros/humble/setup.bash",
        working_dir="/home/robot",
    )
    assert "User=robot" in unit and "KillSignal=SIGINT" in unit and "Restart=always" in unit
    exec_line = next(line for line in unit.splitlines() if line.startswith("ExecStart="))
    assert "source /opt/ros/humble/setup.bash" in exec_line
    assert "record /data/robot --upload s3://lab/robot --service" in exec_line
    argv = ["d", "--unit-user", "robot", "--ros-setup=/x.bash", "--auto-start"]
    assert _drop_unit_options(argv) == ["d", "--auto-start"]
    assert _size("2GB") == 2 * 1024**3 and _size("none") is None and _size(None) is None


def test_ros_bridge_runs_on_python_38() -> None:
    from gripstream.record import ros_bridge

    src = Path(ros_bridge.__file__).read_text()
    ast.parse(src, feature_version=(3, 8))
    assert "gripstream" not in "".join(
        line for line in src.splitlines() if line.startswith(("import", "from"))
    )


FAKE_BRIDGE = r"""
import json, os, struct, sys
from rosbags.highlevel import AnyReader
from pathlib import Path

out = sys.stdout.buffer
def frame(kind, payload):
    out.write(struct.pack("<BI", kind, len(payload)) + payload); out.flush()
def event(**o):
    frame(1, json.dumps(o).encode())

bags = [Path(p) for p in os.environ["FAKE_BAGS"].split(os.pathsep)]
with AnyReader(bags[:1]) as r:
    types = {c.topic: c.msgtype for c in r.connections}
order = []
log = open(os.environ["FAKE_LOG"], "w")
for line in sys.stdin:
    req = json.loads(line)
    log.write(line)
    log.flush()
    if req["op"] == "discover":
        event(op="topics", found=types, all=types)
    elif req["op"] == "subscribe":
        order = [t for t, _, _ in req["topics"]]
        event(op="subscribed", topics=order)
        break
for bag in bags:
    with AnyReader([bag]) as r:
        for conn, ns, raw in r.messages():
            if conn.topic in order:
                frame(2, struct.pack("<HQ", order.index(conn.topic), ns) + bytes(raw))
    event(op="command", id=7, command="stop")
    reply = json.loads(sys.stdin.readline())
    log.write(json.dumps(reply) + "\n")
    log.flush()
"""


def test_ros_bridge_client_matches_offline_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("rosbags")
    pytest.importorskip("PIL")
    from gripstream.format.writer import pack
    from gripstream.ingest.ros import ROSReader
    from gripstream.record import ros2
    from gripstream.testing.ros_fake import write_fake_rosbag

    bags = [write_fake_rosbag(tmp_path / "bags" / f"run{i}", "mcap", index=i) for i in range(2)]
    pack(ROSReader(tmp_path / "bags"), tmp_path / "offline", OPTS, name="d")
    script = tmp_path / "fake_bridge.py"
    script.write_text(FAKE_BRIDGE)
    monkeypatch.setattr(ros2, "BRIDGE_SCRIPT", script)
    monkeypatch.setenv("FAKE_BAGS", os.pathsep.join(str(b) for b in bags))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "bridge.log"))
    rec = Recorder(tmp_path / "live", name="d", options=OPTS, quality=None)
    control = EpisodeControl(rec, auto_start=True)
    ticks: list[int] = []
    rtr = ros2.run_ros_bridge(
        rec,
        control,
        python=sys.executable,
        log=lambda m: None,
        status_json=lambda: {"ok": True},
        on_tick=lambda: ticks.append(1),
    )
    rec.close()
    assert rtr.stats["/joint_states"].received == 120
    a, b = GsxDataset(tmp_path / "offline"), GsxDataset(tmp_path / "live")
    assert b.num_episodes == 2 and a.manifest["fingerprint"] == b.manifest["fingerprint"]
    for name in a.manifest["streams"]:
        assert np.array_equal(a.read(1, name), b.read(1, name))
    lines = [json.loads(x) for x in (tmp_path / "bridge.log").read_text().splitlines()]
    assert lines[0]["op"] == "discover" and lines[1]["op"] == "subscribe"
    replies = [x for x in lines if x.get("op") == "reply"]
    assert [r["id"] for r in replies] == [7, 7] and all(r["ok"] for r in replies)


def _send(port: int, body: Any, **headers: str) -> tuple[int, dict[str, Any]]:
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    names = {k.replace("_", "-"): v for k, v in headers.items()}
    url = f"http://127.0.0.1:{port}/command"
    req = urllib.request.Request(url, data=data, headers=names, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_other_sites_cannot_command_the_recorder(tmp_path: Path) -> None:
    """Any page in a browser on this machine can post to localhost without being asked."""
    rec = Recorder(tmp_path / "d", options=PackOptions(codec="h264"), quality=None)
    server = svc.StatusServer(dict, EpisodeControl(rec), port=0).start()
    port = server.port
    discard = {"command": "discard"}
    try:
        assert _send(port, {"command": "start"})[1]["ok"]  # a script, as curl sends it
        for headers in (
            {"Origin": "http://evil.example", "Content_Type": "text/plain"},
            {"Origin": "null"},  # a sandboxed frame
            {"Sec_Fetch_Site": "cross-site"},
            {"Origin": f"http://evil.example:{port}", "Host": f"evil.example:{port}"},  # rebinding
            {"Host": f"evil.example:{port}"},
        ):
            status, reply = _send(port, discard, **headers)
            assert status == 403 and not reply["ok"], headers
        assert rec.recording
        assert [_send(port, b)[0] for b in (b"[1]", b"nope")] == [400, 400]
        # the page of the recorder itself, also through an SSH tunnel to another port
        for host in (f"127.0.0.1:{port}", f"localhost:{port}", "localhost:9000"):
            own = {"Origin": f"http://{host}", "Host": host, "Sec_Fetch_Site": "same-origin"}
            assert _send(port, {"command": "toggle"}, **own)[1]["ok"], host
        # with a token, whoever has it may
        server.token = "s3cret"
        evil = {"Origin": "http://robot.lab"}
        assert _send(port, discard, **evil)[0] == 403
        assert _send(port, {"command": "start", "token": "s3cret"}, **evil)[0] == 200
    finally:
        server.stop()
        rec.close()

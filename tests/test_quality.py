from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from gripstream.cli import app
from gripstream.quality import (
    CHECKS,
    QualityCollector,
    QualityConfig,
    build_report,
    check_dataset,
    load_report,
    write_report,
)
from gripstream.schema import Episode, Stream, StreamKind
from gripstream.testing import make_episode

FPS = 30.0
N = 300
NAMES = ["waist", "shoulder", "elbow", "wrist_flex", "wrist_roll", "wrist_rot", "gripper"]


def robot_episode(index: int, n: int = N, lag: int = 0) -> Episode:
    """A 7-joint arm whose camera image is driven by the joints, so motion lines up in time.

    `lag` shifts the camera by that many frames behind the robot.
    """
    rng = np.random.default_rng(index)
    t = np.arange(n) / FPS
    freqs = rng.uniform(0.15, 0.5, size=6)
    phases = rng.uniform(0, 2 * np.pi, size=6)
    arm = np.sin(2 * np.pi * freqs * t[:, None] + phases)
    gripper = (np.sin(2 * np.pi * 0.25 * t + index) > 0).astype(np.float64)
    gripper = np.convolve(gripper, np.ones(9) / 9, mode="same")  # open and close over 0.3 s
    state = np.concatenate([arm, gripper[:, None]], axis=1).astype(np.float32)
    action = np.roll(state, -1, axis=0)
    action[-1] = state[-1]

    h = w = 48
    yy, xx = np.mgrid[0:h, 0:w]
    src = np.clip(np.arange(n) - lag, 0, n - 1)
    frames = np.full((n, h, w, 3), 30, dtype=np.uint8)
    for j in range(3):  # one blob per pair of joints; the gripper sets the blob size
        cx = w / 2 + (w / 3) * state[src, 2 * j]
        cy = h / 2 + (h / 3) * state[src, 2 * j + 1]
        r2 = 16 + 20 * state[src, 6]
        for i in range(n):
            frames[i][(xx - cx[i]) ** 2 + (yy - cy[i]) ** 2 < r2[i]] = (230, 200 - 60 * j, 40)
    streams = {
        "observation.state": Stream("observation.state", StreamKind.STATE, state, t.copy()),
        "action": Stream("action", StreamKind.ACTION, action, t.copy()),
        "observation.images.top": Stream(
            "observation.images.top", StreamKind.CAMERA, frames, t.copy()
        ),
    }
    names = {"observation.state": NAMES, "action": NAMES}
    return Episode(index=index, streams=streams, task="reach", metadata={"names": names})


def run(episodes: list[Episode], config: QualityConfig | None = None) -> dict[int, set[str]]:
    collector = QualityCollector(config)
    for ep in episodes:
        collector.add(ep)
    return {r.position: {f.check for f in r.flags} for r in collector.results()}


def with_fault(fault: Episode, clean: int = 7) -> set[str]:
    """Flags raised on `fault` when it sits among `clean` clean episodes."""
    eps = [robot_episode(i) for i in range(clean)] + [fault]
    flags = run(eps)
    assert all(not flags[i] for i in range(clean)), flags
    return flags[clean]


def replace_stream(ep: Episode, name: str, data: np.ndarray, ts: np.ndarray | None = None) -> None:
    s = ep.streams[name]
    ep.streams[name] = Stream(name, s.kind, data, s.timestamps if ts is None else ts)


def test_clean_dataset_has_no_flags() -> None:
    flags = run([robot_episode(i) for i in range(8)])
    assert all(not f for f in flags.values()), flags


def test_profiles_and_config_file(tmp_path: Path) -> None:
    strict = QualityConfig.for_profile("strict")
    loose = QualityConfig.for_profile("conservative")
    assert strict.idle_seconds < QualityConfig().idle_seconds < loose.idle_seconds
    p = tmp_path / "q.json"
    p.write_text(json.dumps({"profile": "strict", "idle_seconds": 9.0, "gripper": ["action:6"]}))
    cfg = QualityConfig.from_json(p)
    assert cfg.profile == "strict" and cfg.idle_seconds == 9.0 and cfg.gripper == ["action:6"]
    p.write_text(json.dumps({"nope": 1}))
    with pytest.raises(ValueError):
        QualityConfig.from_json(p)
    with pytest.raises(ValueError):
        QualityConfig.for_profile("lenient")


def test_non_finite() -> None:
    ep = robot_episode(10)
    x = ep.streams["observation.state"].data.copy()
    x[100:103, 2] = np.nan
    replace_stream(ep, "observation.state", x)
    assert "non_finite" in with_fault(ep)


def test_too_short() -> None:
    assert "too_short" in with_fault(robot_episode(10, n=20))  # 0.67 s
    assert "too_short" in with_fault(robot_episode(10, n=60))  # 2 s vs a 10 s median


def test_dropped_frames_and_truncated_camera() -> None:
    ep = robot_episode(10)
    cam = ep.streams["observation.images.top"]
    keep = np.r_[0:120, 135 : N - 45]  # 15 frames dropped mid-episode, 1.5 s missing at the end
    replace_stream(ep, "observation.images.top", cam.data[keep], cam.timestamps[keep])
    flags = with_fault(ep)
    assert {"dropped_frames", "truncated_stream"} <= flags


def test_timestamp_gap_and_jitter() -> None:
    ep = robot_episode(10)
    ts = ep.streams["action"].timestamps.copy()
    ts[150:] += 0.5
    replace_stream(ep, "action", ep.streams["action"].data, ts)
    assert "timestamp_gap" in with_fault(ep)

    ep = robot_episode(11)
    ts = ep.streams["action"].timestamps + np.random.default_rng(0).uniform(0, 0.02, N)
    replace_stream(ep, "action", ep.streams["action"].data, np.sort(ts))
    assert "irregular_timestamps" in with_fault(ep)


def test_frozen_and_blank_frames() -> None:
    ep = robot_episode(10)
    frames = ep.streams["observation.images.top"].data.copy()
    frames[100:140] = frames[100]  # camera stalls for 1.3 s while the arm moves
    frames[200:210] = 0  # ten black frames
    replace_stream(ep, "observation.images.top", frames)
    assert {"frozen_frames", "blank_frames"} <= with_fault(ep)


def test_camera_desync() -> None:
    assert "camera_desync" in with_fault(robot_episode(10, lag=12))  # 0.4 s late
    assert "camera_desync" not in with_fault(robot_episode(10, lag=1))


def test_static_and_idle() -> None:
    ep = robot_episode(10)
    for name in ("observation.state", "action"):
        x = ep.streams[name].data.copy()
        x[:] = x[0]
        replace_stream(ep, name, x)
    assert "static_episode" in with_fault(ep)

    ep = robot_episode(11)
    for name in ("observation.state", "action"):
        x = ep.streams[name].data
        pause = np.repeat(x[100:101], 150, axis=0)  # 5 s pause mid-episode, then carry on
        replace_stream(ep, name, np.concatenate([x[:100], pause, x[100 : N - 150]]))
    flags = with_fault(ep)
    assert "idle_period" in flags and "static_episode" not in flags


def test_spikes() -> None:
    ep = robot_episode(10)
    x = ep.streams["observation.state"].data.copy()
    x[150, 2] += 1.2
    replace_stream(ep, "observation.state", x)
    u = ep.streams["action"].data.copy()
    u[80, 0] -= 1.5
    replace_stream(ep, "action", u)
    assert {"velocity_spike", "action_spike"} <= with_fault(ep)


def test_dead_channel_and_frozen_state() -> None:
    ep = robot_episode(10)
    x = ep.streams["observation.state"].data.copy()
    x[:, 4] = 0.3  # wrist_roll sensor dead
    x[150:190] = x[150]  # every reading stalls for 1.3 s; the action keeps going
    replace_stream(ep, "observation.state", x)
    assert {"dead_channel", "frozen_state"} <= with_fault(ep)


def test_gripper_never_actuates() -> None:
    ep = robot_episode(10)
    for name in ("observation.state", "action"):
        x = ep.streams[name].data.copy()
        x[:, 6] = 0.0
        replace_stream(ep, name, x)
    flags = with_fault(ep)
    assert "gripper_never_actuates" in flags
    assert "dead_channel" not in flags  # the gripper is not a joint sensor


def test_joint_limits() -> None:
    eps = [robot_episode(i) for i in range(4)]
    limits = {"observation.state": {"min": [-0.9] * 7, "max": [0.9] * 7}}
    flags = run(eps, QualityConfig(limits=limits))
    assert all("joint_limit" in f for f in flags.values())


def test_report_round_trip(tmp_path: Path) -> None:
    cfg = QualityConfig()
    collector = QualityCollector(cfg)
    for i in range(6):
        collector.add(robot_episode(i))
    collector.add(robot_episode(6, n=20))
    report = collector.report("toy", "memory")
    path = write_report(report, tmp_path)
    assert path == tmp_path / "quality.json"
    data = load_report(tmp_path)
    assert data["version"] == 1 and data["format"] == "gsx-quality"
    assert set(data["checks"]) == set(CHECKS)
    assert data["summary"] == {
        "episodes": 7,
        "pass": 6,
        "warn": 0,
        "fail": 1,
        "flag_counts": {"too_short": 1},
    }
    bad = data["episodes"]["6"]
    assert bad["status"] == "fail" and bad["score"] < 1.0
    flag = bad["flags"][0]
    for key in ("check", "severity", "message", "t_start", "t_end", "stream", "start", "end"):
        assert key in flag
    assert flag["severity"] in ("info", "warn", "fail")


def test_check_packed_dataset_matches_in_memory(tmp_path: Path) -> None:
    pytest.importorskip("av")
    pytest.importorskip("zstandard")
    from gripstream.format.writer import pack

    eps = [robot_episode(i) for i in range(6)]
    x = eps[3].streams["observation.state"].data.copy()
    x[50:53, 1] = np.inf
    replace_stream(eps[3], "observation.state", x)
    pack(eps, tmp_path / "packed", name="toy")
    manifest = json.loads((tmp_path / "packed" / "manifest.json").read_text())
    assert manifest["streams"]["observation.state"]["names"] == NAMES
    results = check_dataset(tmp_path / "packed")
    assert [r.status for r in results] == ["pass", "pass", "pass", "fail", "pass", "pass"]
    assert {f.check for f in results[3].flags} == {"non_finite"}
    report = build_report(results, QualityConfig(), "toy")
    assert report["summary"]["fail"] == 1


def test_synthetic_make_episode_streams_are_accepted() -> None:
    # the generic synthetic generator has no names and an unrelated camera: must not crash
    flags = run([make_episode(i, num_frames=60) for i in range(5)])
    assert set(flags) == set(range(5))


def test_cli_check_and_pack_check(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("av")
    from gripstream.testing.lerobot_fake import write_fake_lerobot

    runner = CliRunner()
    src = write_fake_lerobot(tmp_path / "src", version="v3.0", num_episodes=3)
    out = tmp_path / "packed"
    r = runner.invoke(app, ["pack", str(src), "-o", str(out), "--check"])
    assert r.exit_code == 0, r.output
    assert "quality (standard)" in r.output
    first = load_report(out)
    assert first["summary"]["episodes"] == 3

    (out / "quality.json").unlink()
    r = runner.invoke(app, ["check", str(out), "--profile", "strict"])
    assert r.exit_code == 0, r.output
    assert load_report(out)["profile"] == "strict"

    r = runner.invoke(app, ["check", str(src), "--no-video", "-o", str(tmp_path / "src.json")])
    assert r.exit_code == 0, r.output
    assert load_report(tmp_path / "src.json")["video_checked"] is False

    r = runner.invoke(app, ["check", str(out), "--fail-on", "warn", "--max-episodes", "2"])
    assert r.exit_code in (0, 1)
    assert load_report(out)["summary"]["episodes"] == 2


def test_readers_pass_joint_names(aloha_dir: Path, tmp_path: Path) -> None:
    from gripstream.ingest import open_dataset

    ep = open_dataset(aloha_dir).read_episode(0)
    names = ep.metadata["names"]
    assert isinstance(names, dict)
    assert names["action"][6] == "left_gripper" and len(names["observation.state"]) == 14

    pytest.importorskip("pyarrow")
    pytest.importorskip("av")
    from gripstream.testing.lerobot_fake import write_fake_lerobot

    for version in ("v2.1", "v3.0"):
        src = write_fake_lerobot(tmp_path / version, version=version, num_episodes=2)
        names = open_dataset(src).read_episode(0).metadata["names"]
        assert names == {
            "observation.state": ["joint_0", "joint_1", "joint_2", "gripper"],
            "action": ["joint_0", "joint_1", "joint_2", "gripper"],
        }


def test_review_dashboard_reads_the_report(tmp_path: Path) -> None:
    pytest.importorskip("av")
    pytest.importorskip("zstandard")
    from gripstream.format.writer import pack
    from gripstream.review.server import _Dataset

    eps = [robot_episode(i) for i in range(6)]
    eps.append(robot_episode(6, n=20))
    pack(eps, tmp_path / "packed", name="toy")
    cfg = QualityConfig()
    write_report(build_report(check_dataset(tmp_path / "packed", cfg), cfg), tmp_path / "packed")
    ds = _Dataset("toy", tmp_path / "packed")
    rows = ds.episodes()
    assert rows[6]["quality"]["status"] == "fail"
    assert rows[6]["quality"]["checks"] == ["too_short"]
    assert all(r["quality"]["status"] == "pass" for r in rows[:6])
    assert ds.summary()["has_quality"] and "too_short" in ds.summary()["quality_checks"]

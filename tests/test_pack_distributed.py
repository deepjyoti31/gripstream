"""Distributed packing (M42): work units, claims, worker deaths, merge, Slurm and Ray backends."""

from __future__ import annotations

import json
import os
import stat
import sys
import textwrap
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import PackOptions
from gripstream.format import distributed as dist
from gripstream.format.reader import GsxDataset
from gripstream.format.writer import pack_reader
from gripstream.ingest import open_dataset

pytest.importorskip("PIL")
pytest.importorskip("av")
pytest.importorskip("msgpack")

from gripstream.testing.rlds_fake import write_fake_rlds  # noqa: E402

FFV1 = dict(codec="ffv1", profile="random_access", shard_bytes=40_000)


def _source(tmp_path: Path, n: int = 9, shards: int = 3, depth: bool = True) -> str:
    write_fake_rlds(tmp_path / "src", num_episodes=n, shards=shards, depth=depth)
    return str(tmp_path / "src")


def _single(src: str, out: Path) -> dict[str, Any]:
    return pack_reader(open_dataset(src), out, PackOptions(**FFV1), source=src)


def test_plan_units() -> None:
    assert dist.plan_units(list(range(7)), 3) == [(0, 3), (3, 6), (6, 7)]
    # file boundaries at 0, 2, 5: a unit at least half full ends where a file ends
    assert dist.plan_units(list(range(8)), 4, [0, 2, 5]) == [(0, 2), (2, 5), (5, 8)]
    assert dist.plan_units(list(range(8)), 6, [0, 2, 5]) == [(0, 5), (5, 8)]
    assert dist.plan_units(list(range(9)), 2, [0, 5]) == [(0, 2), (2, 4), (4, 5), (5, 7), (7, 9)]
    assert dist.plan_units([], 3) == []
    assert dist.default_unit_episodes(100, 4) == 7


def test_local_pack_matches_single_process(tmp_path: Path) -> None:
    src = _source(tmp_path)
    single = _single(src, tmp_path / "single")
    spec = dist.SourceSpec(src)
    m = dist.pack_distributed(
        spec, tmp_path / "dist", PackOptions(**FFV1), workers=3, unit_episodes=2
    )
    assert m["fingerprint"] == single["fingerprint"]
    assert [e["hash"] for e in m["episodes"]] == [e["hash"] for e in single["episodes"]]
    assert [e["index"] for e in m["episodes"]] == [e["index"] for e in single["episodes"]]
    assert m["streams"] == single["streams"]
    assert not (tmp_path / "dist" / dist.PLAN_DIR).exists()
    step = m["lineage"][-1]
    assert step["op"] == "pack" and step["distributed"]["backend"] == "local"
    assert step["distributed"]["lost_units"] == 0
    a = json.loads((tmp_path / "single" / "norm_stats.json").read_text())
    b = json.loads((tmp_path / "dist" / "norm_stats.json").read_text())
    assert a == b
    ds1, ds2 = GsxDataset(tmp_path / "single"), GsxDataset(tmp_path / "dist")
    for ep in range(ds1.num_episodes):
        for name in ds1.stream_names:
            np.testing.assert_array_equal(ds1.read(ep, name), ds2.read(ep, name))


def test_killed_worker_loses_only_its_unit(tmp_path: Path) -> None:
    src = _source(tmp_path, n=8, depth=False)
    single = _single(src, tmp_path / "single")
    spec = dist.SourceSpec(src)
    dist.create_plan(spec, tmp_path / "dist", PackOptions(**FFV1), workers=2, unit_episodes=2)
    plan = dist.load_plan(tmp_path / "dist")
    units = len(plan["units"])
    st = dist.run_local(tmp_path / "dist", 2, env={dist.FAULT_ENV: "unit=1,after=1"}, poll_s=0.1)
    assert st["worker_deaths"] == 1
    events = dist.read_events(tmp_path / "dist")
    starts = [e["unit"] for e in events if e["event"] == "start"]
    assert sorted(starts) == sorted([*range(units), 1])  # only unit 1 ran twice
    assert sum(e["event"] == "done" for e in events) == units
    m = dist.merge(tmp_path / "dist")
    assert m["fingerprint"] == single["fingerprint"]
    assert m["lineage"][-1]["distributed"]["lost_units"] == 1


def test_stale_claims_and_resume(tmp_path: Path) -> None:
    src = _source(tmp_path, n=6, depth=False)
    out = tmp_path / "dist"
    spec = dist.SourceSpec(src)
    dist.create_plan(spec, out, PackOptions(**FFV1), workers=2, unit_episodes=2)
    # a claim by a process that no longer exists on this host is taken over
    claim = dist._claim_path(out, 0)
    claim.write_text(json.dumps({"host": os.uname().nodename, "pid": 2**22 + 12345}))
    # pack one unit, then "stop"
    res = dist.run_worker(out, worker_id="w0", max_units=1)
    assert res == {"worker": "w0", "units": 1, "failed": 0}
    assert dist.is_done(out, 0)
    # a live claim (this process) is left alone
    live = dist._claim_path(out, 1)
    live.write_text(json.dumps({"host": os.uname().nodename, "pid": os.getpid()}))
    assert dist.claim_next(out, dist.load_plan(out), "t", "w1") == 2
    dist._release(dist._claim_path(out, 2))
    assert dist.release_claims(out, os.getpid()) == [1]
    st = dist.status(out)
    assert st["done"] == 1 and st["units"] == 3
    with pytest.raises(RuntimeError, match="not packed yet"):
        dist.merge(out)
    m = dist.pack_distributed(spec, out, workers=2, resume=True)
    assert m["num_episodes"] == 6
    assert m["fingerprint"] == _single(src, tmp_path / "single")["fingerprint"]
    # resuming a finished pack is a no-op
    assert (
        dist.pack_distributed(spec, out, workers=2, resume=True)["fingerprint"] == m["fingerprint"]
    )


def test_failing_unit_is_given_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = _source(tmp_path, n=4, depth=False)
    out = tmp_path / "dist"
    dist.create_plan(dist.SourceSpec(src), out, PackOptions(**FFV1), workers=1, unit_episodes=2)
    real = dist.pack_unit

    def flaky(out_: Any, plan: Any, u: int, *a: Any) -> int:
        if u == 1:
            raise OSError("bucket said no")
        return real(out_, plan, u, *a)

    monkeypatch.setattr(dist, "pack_unit", flaky)
    res = dist.run_worker(out, worker_id="w")
    units = len(dist.load_plan(out)["units"])
    assert res["units"] == units - 1 and res["failed"] == dist.MAX_ATTEMPTS
    st = dist.status(out)
    assert st["failed"] == [1] and "bucket said no" in st["last_errors"][-1]["error"]


def test_slurm_backend_with_fake_sbatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stand-in `sbatch` runs the array tasks and then the merge job, as Slurm would."""
    src = _source(tmp_path, n=5, depth=False)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "sbatch.log"
    fake = bindir / "sbatch"
    fake.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import os, re, subprocess, sys
            args = [a for a in sys.argv[1:] if not a.startswith("--")]
            script = args[-1]
            text = open(script).read()
            with open({str(log)!r}, "a") as f:
                f.write(" ".join(sys.argv[1:]) + "\\n")
            m = re.search(r"--array=0-(\\d+)", text)
            env = dict(os.environ, SLURM_ARRAY_JOB_ID="77")
            for i in range(int(m.group(1)) + 1 if m else 1):
                env["SLURM_ARRAY_TASK_ID"] = str(i)
                subprocess.run(["bash", script], env=env, check=True, stdout=sys.stderr)
            print("77" if m else "78")
            """
        )
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    src_dir = str(Path(dist.__file__).resolve().parents[2])
    monkeypatch.setenv("PYTHONPATH", src_dir)
    out = tmp_path / "dist"
    res = dist.pack_distributed(
        dist.SourceSpec(src),
        out,
        PackOptions(**FFV1),
        backend="slurm",
        workers=2,
        unit_episodes=2,
        slurm_args=["--partition=cpu"],
    )
    assert res["array_job"] == "77" and res["merge_job"] == "78"
    calls = log.read_text().splitlines()
    assert calls[1].startswith("--parsable --dependency=afterany:77")
    m = json.loads((out / "manifest.json").read_text())
    assert m["num_episodes"] == 5 and not m.get("in_progress")
    assert m["fingerprint"] == _single(src, tmp_path / "single")["fingerprint"]


def test_slurm_scripts_without_submit(tmp_path: Path) -> None:
    src = _source(tmp_path, n=2, depth=False)
    res = dist.pack_distributed(
        dist.SourceSpec(src), tmp_path / "o", backend="slurm", workers=4, submit=False
    )
    text = Path(res["scripts"][0]).read_text()
    assert "#SBATCH --array=0-3" in text and "gripstream.format.distributed worker" in text


def test_ray_backend_with_fake_ray(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ray's task API, run in-process: checks the calls `run_ray` makes."""
    calls: dict[str, Any] = {}

    class _Remote:
        def __init__(self, fn: Any, **kw: Any) -> None:
            self.fn, calls["remote"] = fn, kw

        def remote(self, *a: Any) -> Any:
            return self.fn(*a)

    fake = types.SimpleNamespace(
        is_initialized=lambda: False,
        init=lambda **kw: calls.setdefault("init", kw),
        remote=lambda **kw: lambda fn: _Remote(fn, **kw),
        get=lambda refs: list(refs),
    )
    monkeypatch.setitem(sys.modules, "ray", fake)
    src = _source(tmp_path, n=4, depth=False)
    m = dist.pack_distributed(
        dist.SourceSpec(src), tmp_path / "o", PackOptions(**FFV1), backend="ray", workers=2
    )
    assert m["num_episodes"] == 4
    assert calls["remote"]["max_retries"] == 3
    assert m["lineage"][-1]["distributed"]["backend"] == "ray"


def test_cli_distributed(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from gripstream.cli import app

    src = _source(tmp_path, n=4, depth=False)
    out = tmp_path / "o"
    r = CliRunner().invoke(
        app,
        ["pack", src, "-o", str(out), "--codec", "ffv1", "--distributed", "local", "--procs", "2"],
    )
    assert r.exit_code == 0, r.output
    assert "4 episodes" in r.output
    assert json.loads((out / "manifest.json").read_text())["lineage"][-1]["distributed"]
    r = CliRunner().invoke(app, ["pack", src, "-o", str(out), "--distributed", "nope"])
    assert r.exit_code != 0


def test_resume_retries_units_that_were_given_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error of a failed pack says to run it with --resume once its cause is put right."""
    src = _source(tmp_path, n=4, depth=False)
    out, spec = tmp_path / "dist", dist.SourceSpec(src)
    plan = dist.create_plan(spec, out, PackOptions(**FFV1), workers=1, unit_episodes=2)
    units = len(plan["units"])

    def full(*_: Any) -> int:
        raise OSError("no space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(dist, "pack_unit", full)
        dist.run_worker(out, worker_id="w")
    assert dist.status(out)["failed"] == list(range(units))
    assert dist.run_worker(out, worker_id="w")["units"] == 0  # workers leave them alone
    m = dist.pack_distributed(spec, out, workers=1, resume=True)
    assert m["fingerprint"] == _single(src, tmp_path / "single")["fingerprint"]
    step = m["lineage"][-1]["distributed"]  # every attempt is on record
    assert step["lost_units"] == units * dist.MAX_ATTEMPTS
    assert step["attempts"] == units * (dist.MAX_ATTEMPTS + 1)


def test_cli_packs_sensors_as_one_process_does(tmp_path: Path) -> None:
    """The audio codec, the norm stats of force-torque and the sidecars of the dataset that was
    in the folder are treated the same with and without --distributed."""
    h5py = pytest.importorskip("h5py")
    from typer.testing import CliRunner

    from gripstream.annotations import Annotations, EpisodeAnnotation
    from gripstream.cli import app

    rng = np.random.default_rng(0)
    src = tmp_path / "demos.hdf5"
    with h5py.File(src, "w") as f:
        for i in range(3):
            g = f.create_group(f"data/demo_{i}")
            g["actions"] = rng.normal(size=(8, 4))
            g["obs/wrist_ft"] = rng.normal(size=(8, 6))
            tone = 9000 * np.sin(np.arange(8 * 400) / 9)
            g["obs/mic"] = tone.astype(np.int16).reshape(8, 400)  # 8 kHz at 20 steps per second
    single, out = tmp_path / "single", tmp_path / "dist"
    cmd = ["pack", str(src), "--codec", "ffv1", "--audio-codec", "opus"]
    r = CliRunner().invoke(app, [*cmd, "-o", str(single)])
    assert r.exit_code == 0, r.output
    many = [*cmd, "-o", str(out), "--distributed", "local", "--procs", "2"]
    for _ in range(2):  # the second one replaces a dataset that was reviewed
        r = CliRunner().invoke(app, many)
        assert r.exit_code == 0, r.output
        Annotations(out).set(0, EpisodeAnnotation(rating="bad"))
    assert "annotations.json moved to" in " ".join(r.output.split())
    a, b = (json.loads((d / "manifest.json").read_text()) for d in (single, out))
    assert a["pack"]["audio_codec"] == b["pack"]["audio_codec"] == "opus"
    assert a["fingerprint"] == b["fingerprint"] and a["streams"] == b["streams"]
    stats = [json.loads((d / "norm_stats.json").read_text()) for d in (single, out)]
    assert stats[0] == stats[1] and "observation.wrench.wrist_ft" in stats[1]


def test_cli_resume_keeps_the_options_of_the_plan(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from gripstream.cli import app

    src, out = _source(tmp_path, n=4, depth=False), tmp_path / "o"
    dist.create_plan(dist.SourceSpec(src), out, PackOptions(**FFV1), workers=1, unit_episodes=2)
    dist.run_worker(out, max_units=1)
    cmd = ["pack", src, "-o", str(out), "--distributed", "local", "--procs", "1", "--resume"]
    r = CliRunner().invoke(app, [*cmd, "--codec", "h264"])
    assert r.exit_code == 2 and "options differ" in " ".join(r.output.split())
    r = CliRunner().invoke(app, cmd)
    assert r.exit_code == 0, r.output
    m = json.loads((out / "manifest.json").read_text())
    assert m["num_episodes"] == 4 and m["pack"]["codec"] == "ffv1"


def test_units_keep_the_intrinsics_of_each_episode(tmp_path: Path) -> None:
    """Units are packed apart, and one can start with an episode of another camera than the first
    of the dataset, which decides what the stream table says."""
    pytest.importorskip("h5py")
    from gripstream.export import export_hdf5
    from gripstream.testing import make_episode

    name = "observation.depth.cam0"
    eps = [
        make_episode(i, num_frames=6, image_size=(16, 16), num_cameras=0, depth_cameras=1)
        for i in range(4)
    ]
    for ep in eps[2:]:
        ep.metadata["intrinsics"][name]["fx"] = 99.0
    src = export_hdf5(eps, tmp_path / "demos.hdf5")["path"]
    single = _single(src, tmp_path / "single")
    m = dist.pack_distributed(
        dist.SourceSpec(src), tmp_path / "dist", PackOptions(**FFV1), workers=2, unit_episodes=1
    )
    own = [e.get("intrinsics") for e in m["episodes"]]
    assert own[:2] == [None, None] and [o[name]["fx"] for o in own[2:]] == [99.0, 99.0]
    assert own == [e.get("intrinsics") for e in single["episodes"]]
    assert m["streams"] == single["streams"] and m["streams"][name]["intrinsics"]["fx"] == 16.0

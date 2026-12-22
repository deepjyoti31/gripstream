from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gripstream import __version__
from gripstream.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in [
        "inspect",
        "subset",
        "split",
        "merge",
        "pack",
        "export",
        "info",
        "stats",
        "verify",
        "bench",
        "review",
        "annotations",
    ]:
        assert cmd in result.stdout


def test_end_to_end_lerobot(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("av")
    from gripstream.testing.lerobot_fake import write_fake_lerobot

    src = write_fake_lerobot(tmp_path / "src", version="v3.0", num_episodes=3)
    out = tmp_path / "packed"

    r = runner.invoke(app, ["inspect", str(src)])
    assert r.exit_code == 0, r.output
    assert "observation.images.top" in r.output

    r = runner.invoke(app, ["pack", str(src), "-o", str(out), "--profile", "random_access"])
    assert r.exit_code == 0, r.output
    assert "packed 3 episodes" in r.output
    assert json.loads((out / "manifest.json").read_text())["source_format"] == "lerobot"

    for cmd in ("info", "stats", "verify"):
        r = runner.invoke(app, [cmd, str(out)])
        assert r.exit_code == 0, r.output

    r = runner.invoke(
        app, ["bench", str(out), "--batch-size", "4", "--num-workers", "0", "--batches", "5"]
    )
    assert r.exit_code == 0, r.output
    assert "samples/s" in r.output


def test_bench_on_a_few_batches(tmp_path: Path) -> None:
    pytest.importorskip("av")
    from gripstream.format import PackOptions, pack
    from gripstream.testing import make_episode

    out = tmp_path / "packed"
    pack([make_episode(i, num_frames=20) for i in range(2)], out, PackOptions(codec="ffv1"))
    base = ["bench", str(out), "--num-workers", "0", "--chunk-len", "0"]
    # 40 samples: 2 batches of 16, fewer than the warm-up and timed batches together
    r = runner.invoke(app, [*base, "--batch-size", "16", "--batches", "50"])
    assert r.exit_code == 0, r.output
    assert "samples/s over 50 batches" in r.output
    r = runner.invoke(app, [*base, "--batch-size", "64"])
    assert r.exit_code != 0 and "no full batch" in r.output


def test_pack_and_export_zarr(tmp_path: Path) -> None:
    pytest.importorskip("zarr")
    pytest.importorskip("av")
    pytest.importorskip("pyarrow")
    from gripstream.ingest.lerobot import LeRobotReader
    from gripstream.testing.zarr_fake import write_fake_zarr

    src = write_fake_zarr(tmp_path / "buf.zarr")
    packed = tmp_path / "packed"
    r = runner.invoke(app, ["pack", str(src), "-o", str(packed), "--fps", "10"])
    assert r.exit_code == 0, r.output
    assert json.loads((packed / "manifest.json").read_text())["source_format"] == "zarr"

    # from the packed dataset, and straight from the source
    for name, source in (("from_gsx", packed), ("from_src", src)):
        out = tmp_path / name
        r = runner.invoke(app, ["export", str(source), "-o", str(out), "--max-episodes", "2"])
        assert r.exit_code == 0, r.output
        assert "exported 2 episodes" in r.output
        assert LeRobotReader(out).num_episodes == 2


def test_pack_hdf5(aloha_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "aloha_packed"
    r = runner.invoke(app, ["pack", str(aloha_dir), "-o", str(out), "--max-episodes", "2"])
    assert r.exit_code == 0, r.output
    assert json.loads((out / "manifest.json").read_text())["num_episodes"] == 2


def test_verify_detects_corruption(aloha_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "p"
    assert runner.invoke(app, ["pack", str(aloha_dir), "-o", str(out)]).exit_code == 0
    shard = next((out / "shards").glob("*.gsx"))
    data = bytearray(shard.read_bytes())
    data[20:400] = b"\x00" * 380
    shard.write_bytes(bytes(data))
    r = runner.invoke(app, ["verify", str(out)])
    assert r.exit_code == 1

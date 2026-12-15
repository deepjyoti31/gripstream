"""Platform detection for Jetson boards, the memory budget, and machine-independent decoding."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from gripstream import jetson
from gripstream.cli import app

GiB = 1024**3


def fake_jetson(root: Path, total_kb: int = 7_630_000, avail_kb: int = 5_900_000) -> Path:
    (root / "etc").mkdir(parents=True)
    (root / "etc" / "nv_tegra_release").write_text(
        "# R35 (release), REVISION: 4.1, GCID: 33958178, BOARD: t186ref, EABI: aarch64, "
        "DATE: Tue Aug  1 19:57:35 UTC 2023\n"
    )
    (root / "proc" / "device-tree").mkdir(parents=True)
    (root / "proc" / "device-tree" / "model").write_text(
        "NVIDIA Jetson Xavier NX Developer Kit\x00"
    )
    (root / "proc" / "meminfo").write_text(
        f"MemTotal:        {total_kb} kB\nMemFree:          100000 kB\n"
        f"MemAvailable:    {avail_kb} kB\nSwapTotal:       3815000 kB\n"
    )
    (root / "usr" / "local" / "cuda").mkdir(parents=True)
    (root / "usr" / "local" / "cuda" / "version.json").write_text(
        json.dumps({"cuda": {"name": "CUDA SDK", "version": "11.4.19"}})
    )
    (root / "etc" / "nvpmodel.conf").write_text(
        "< POWER_MODEL ID=0 NAME=MODE_15W_2CORE >\nCPU_ONLINE CORE_0 1\n"
        "< POWER_MODEL ID=8 NAME=MODE_20W_6CORE >\nCPU_ONLINE CORE_0 1\n"
    )
    (root / "var" / "lib" / "nvpmodel").mkdir(parents=True)
    (root / "var" / "lib" / "nvpmodel" / "status").write_text("pmode:0008 fmode:quiet\n")
    return root


def test_board_info_on_a_fake_xavier_nx(tmp_path: Path) -> None:
    root = fake_jetson(tmp_path)
    info = jetson.board_info(root)
    assert info["jetson"] is True
    assert info["model"] == "NVIDIA Jetson Xavier NX Developer Kit"
    assert info["l4t"] == "35.4.1"
    assert info["jetpack"] == "5.1.2"  # from the L4T table: no nvidia-jetpack package here
    assert info["cuda"] == "11.4.19"
    assert info["power_mode"] == "MODE_20W_6CORE"
    assert info["memory_bytes"] == 7_630_000 * 1024
    assert info["swap_bytes"] == 3_815_000 * 1024


def test_jetpack_package_version_wins(tmp_path: Path) -> None:
    root = fake_jetson(tmp_path)
    (root / "var" / "lib" / "dpkg").mkdir(parents=True)
    (root / "var" / "lib" / "dpkg" / "status").write_text(
        "Package: zlib1g\nVersion: 1:1.2.11\n\n"
        "Package: nvidia-jetpack\nStatus: install ok installed\nVersion: 5.1.2-b104\n\n"
    )
    assert jetson.jetpack_release(root) == "5.1.2"


def test_not_a_jetson(tmp_path: Path) -> None:
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc" / "meminfo").write_text(
        "MemTotal:       16000000 kB\nMemAvailable:   2000000 kB\n"
    )
    info = jetson.board_info(tmp_path)
    assert info["jetson"] is False
    assert info["l4t"] is None and info["jetpack"] is None
    # Ordinary machines: 60% of physical memory, whatever is free right now.
    assert jetson.default_memory_budget(tmp_path) == int(16_000_000 * 1024 * 0.6)


def test_jetson_budget_fits_shared_memory(tmp_path: Path) -> None:
    root = fake_jetson(tmp_path)
    budget = jetson.default_memory_budget(root)
    # Half of the 7.3 GB an 8 GB Xavier NX reports: below the 60% an ordinary machine gets.
    assert budget == int(7_630_000 * 1024 * 0.5)
    assert 3.4 * GiB < budget < 3.8 * GiB
    # With little free (a desktop and a CUDA process running), 3/4 of what is free.
    busy = fake_jetson(tmp_path / "busy", avail_kb=3_000_000)
    assert jetson.default_memory_budget(busy) == int(3_000_000 * 1024 * 0.75)


def test_budget_plans_aloha_on_a_xavier_nx(tmp_path: Path) -> None:
    """A 3.8 GB decoded ALOHA episode packs with no read-ahead; pusht episodes read ahead."""
    from gripstream.format.writer import plan_read_ahead

    budget = jetson.default_memory_budget(fake_jetson(tmp_path))
    assert plan_read_ahead(int(3.8 * GiB), budget, max_workers=3) == 0
    assert plan_read_ahead(30 * 1024**2, budget, max_workers=3) == 3


def test_system_command_json() -> None:
    res = CliRunner().invoke(app, ["system", "--json"])
    assert res.exit_code == 0, res.output
    report = json.loads(res.output)
    assert report["machine"]
    assert report["default_memory_budget_bytes"] > 0
    assert report["extras"]["video"]["ok"] in (True, False)
    res = CliRunner().invoke(app, ["system"])
    assert res.exit_code == 0 and "default pack budget" in res.output


def test_to_rgb_is_the_bitexact_conversion() -> None:
    av = pytest.importorskip("av")
    from gripstream.video import BITEXACT_SWS, decode_frames, encode_frames, to_rgb

    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, size=(6, 48, 64, 3), dtype=np.uint8)
    data = encode_frames(frames, 30.0, codec="h264", crf=18)
    import io

    with av.open(io.BytesIO(data)) as c:
        yuv = list(c.decode(video=0))
    want = np.stack(
        [f.reformat(format="rgb24", interpolation=BITEXACT_SWS).to_ndarray() for f in yuv]
    )
    assert np.array_equal(np.stack([to_rgb(f) for f in yuv]), want)
    assert np.array_equal(decode_frames(data), want)

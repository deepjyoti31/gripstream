"""End-to-end check of an installed gripstream (wheel or sdist), run from outside the repo.

    python scripts/smoke_test.py [--torch]

Writes a small synthetic LeRobot v3.0 dataset, then runs the installed `gripstream` CLI to
pack, verify, check, subset, inspect and export it (LeRobot v3.0 and RLDS, then re-pack
the LeRobot export), and loads batches with the NumPy loader (and the
PyTorch one with --torch). Fails loudly if the package imports from a source checkout instead
of the installed wheel.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path


def run(*args: str) -> str:
    exe = shutil.which("gripstream")
    if exe is None:
        raise SystemExit("the gripstream command is not on PATH")
    p = subprocess.run([exe, *args], capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"gripstream {' '.join(args)} failed:\n{p.stdout}\n{p.stderr}")
    return p.stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch", action="store_true", help="also load batches with PyTorch")
    args = ap.parse_args()

    import gripstream
    from gripstream.testing.lerobot_fake import write_fake_lerobot

    where = Path(gripstream.__file__).resolve()
    if "site-packages" not in where.parts and "dist-packages" not in where.parts:
        raise SystemExit(f"gripstream imported from {where}, not from an installed package")
    print(f"gripstream {gripstream.__version__} from {where.parent}")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = write_fake_lerobot(root / "src", version="v3.0", num_episodes=4)
        out = root / "packed"
        assert gripstream.__version__ in run("version")
        run("pack", str(src), "-o", str(out), "--profile", "random_access", "--check")
        run("verify", str(out))
        run("subset", str(out), "-o", str(root / "sub"), "--episodes", "0-1")
        assert "2 episodes" in run("info", str(root / "sub"))
        assert "subset" in run("log", str(root / "sub"))
        run("export", str(out), "-o", str(root / "exp_lerobot"), "--to", "lerobot")
        run("export", str(out), "-o", str(root / "exp_rlds"), "--to", "rlds")
        run("pack", str(root / "exp_lerobot"), "-o", str(root / "repacked"))
        assert "4 episodes" in run("info", str(root / "repacked"))

        from gripstream.loader import GsxFrameDataset, NumpyLoader

        ds = GsxFrameDataset(out, chunk_len=4, image_dtype="uint8")
        loader = NumpyLoader(ds, batch_size=8, num_workers=0)
        batch = next(iter(loader))
        assert batch["action"].shape[:2] == (8, 4), batch["action"].shape
        print(f"numpy loader: {len(ds)} frames, batch keys {sorted(batch)[:4]}...")

        if args.torch:
            from gripstream.loader import GsxTorchDataset, make_dataloader

            tds = GsxTorchDataset(out, chunk_len=4, image_dtype="uint8")
            tb = next(iter(make_dataloader(tds, batch_size=8, num_workers=2, shuffle="chunk")))
            assert tuple(tb["action"].shape[:2]) == (8, 4)
            print("torch loader: ok")
    print("smoke test passed")


if __name__ == "__main__":
    main()

"""Demo data for the on-prem bundle: `python -m gripstream.server.demo /data`.

Packs two small synthetic datasets (pick_place and pusht) and a sample recorder status file,
unless they are there already, so `docker compose up` has something to show."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def make_demo(root: Path, episodes: int = 4) -> list[Path]:
    from gripstream.format import PackOptions, pack
    from gripstream.testing import make_episode

    made = []
    for k, name in enumerate(("pick_place", "pusht")):
        out = root / name
        if (out / "manifest.json").exists():
            continue
        eps = [
            make_episode(i, num_frames=90, image_size=(96, 128), seed=100 * k + i)
            for i in range(episodes)
        ]
        pack(eps, out, PackOptions(profile="random_access"), name=name)
        made.append(out)
    rec = root / "recordings" / "cell-1.json"
    if not rec.exists():
        rec.parent.mkdir(parents=True, exist_ok=True)
        rec.write_text(
            json.dumps(
                {
                    "recording": False,
                    "episode": None,
                    "packed": episodes,
                    "pending": 0,
                    "note": "sample status; point a recorder's --status-file here",
                    "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            )
        )
    return made


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "/data")
    for p in make_demo(target):
        print(f"demo dataset: {p}")

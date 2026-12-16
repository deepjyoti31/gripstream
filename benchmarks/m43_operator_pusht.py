"""M43 check: drive the teleop operator app in a real browser against LeRobot's PushT sim.

    python benchmarks/m43_operator_pusht.py --out /tmp/m43_gsx --chromium /path/to/chromium

Needs a Python with LeRobot (0.7.1 tested) and `gym-pusht`, gripstream installed (editable is
fine), and Playwright for Python (`pip install playwright`; pass `--chromium` or run
`playwright install chromium`).

The script records from the PushT simulation with the scripted sweep of
`examples/record_lerobot.py` as the teleoperator, serves the operator app as
`record --service --operator` does, and drives it in headless Chromium as two people would:
"ana" on a laptop screen, then "bo" on an emulated phone. Ten prompts are recorded; each
operator also discards one take, which the queue records again. A frozen camera is planted
(the sim's frames repeat) three times, once while recording and twice between episodes, and
the time until the page shows the warning is measured. Then it checks the M43 "Done when":

- ten kept episodes land in the dataset with their prompts as tasks, in queue order
- each planted frozen camera shows a warning on the page within 2 seconds
- the per-operator stats on the page match the dataset: kept counts and discards match what
  the script did, and kept time equals the manifest's episode durations

Results go to `benchmarks/results/m43_operator_pusht.json` and screenshots to
`benchmarks/results/m43_*.png`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

PROMPTS = [
    "push the T onto the target",
    "push the T to the left edge",
    "rotate the T a quarter turn",
    "push the T to the top",
    "nudge the T without rotating it",
    "push the T back to the middle",
    "push the T to the right edge",
    "rotate the T half a turn",
    "push the T to the bottom",
    "push the T onto the target again",
]


class Freezable:
    """Wraps a robot; while `frozen` is set, every camera repeats its last frame."""

    def __init__(self, robot: Any) -> None:
        self.robot = robot
        self.frozen = threading.Event()
        self._last: dict[str, Any] = {}
        cams = [k for k, v in dict(robot.observation_features).items() if isinstance(v, tuple)]
        self.cameras = cams

    def __getattr__(self, name: str) -> Any:
        return getattr(self.robot, name)

    def get_observation(self) -> dict[str, Any]:
        obs = dict(self.robot.get_observation())
        for c in self.cameras:
            if self.frozen.is_set() and c in self._last:
                obs[c] = self._last[c]
            else:
                self._last[c] = np.array(obs[c], copy=True)
        return obs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default="/tmp/m43_gsx")
    ap.add_argument("--chromium", default=None, help="Chromium executable (default: Playwright's)")
    ap.add_argument("--episode-seconds", type=float, default=2.5)
    ap.add_argument("--results", default=str(ROOT / "benchmarks" / "results"))
    args = ap.parse_args()

    from playwright.sync_api import sync_playwright
    from record_lerobot import make_sim

    from gripstream.format import GsxDataset
    from gripstream.record import (
        EpisodeControl,
        LiveChecks,
        LiveMonitor,
        OperatorApp,
        PromptQueue,
        Recorder,
        RecordService,
        record_lerobot,
    )

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)

    sim, policy = make_sim("pusht")
    robot = Freezable(sim)
    robot.connect()
    rec = Recorder(out, name="pusht_operator", task=None)
    control = EpisodeControl(rec)
    app = OperatorApp(
        rec,
        control,
        monitor=LiveMonitor(LiveChecks(freeze_s=1.0), names=rec.names),
        prompts=PromptQueue(PROMPTS, state_path=rec.spill / "prompts.json"),
        reset_s=1.0,
    )
    service = RecordService(rec, control, status_port=0, operator=app).start()
    assert service.server is not None
    url = f"http://127.0.0.1:{service.server.port}/"
    loop_stats: dict[str, Any] = {}

    def loop() -> None:
        loop_stats.update(
            record_lerobot(
                robot,
                rec,
                policy=policy,
                fps=10,
                episode_time_s=120,
                num_episodes=None,
                control=control,
                wait_for_start=True,
                log=lambda m: None,
            )
        )

    worker = threading.Thread(target=loop, daemon=True)
    worker.start()

    mine: list[dict[str, Any]] = []  # what the script did: kept and discarded takes
    freeze_latency: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    with sync_playwright() as pw:
        launch: dict[str, Any] = {"headless": True}
        if args.chromium:
            launch["executable_path"] = args.chromium
        browser = pw.chromium.launch(**launch)
        laptop = browser.new_context(viewport={"width": 1280, "height": 860})
        phone = browser.new_context(**pw.devices["iPhone 13"])
        pages = {"ana": laptop.new_page(), "bo": phone.new_page()}
        for who, page in pages.items():
            page.goto(url)
            page.fill("#who", who)
            page.dispatch_event("#who", "change")
            page.wait_for_selector("#banner[data-state=idle]")
        pages["ana"].wait_for_selector("#cams img[src]", timeout=15000)

        def state(page: Any, s: str, timeout: float = 15000) -> None:
            page.wait_for_selector(f"#banner[data-state={s}]", timeout=timeout)

        def plant_freeze(page: Any, where: str) -> None:
            page.wait_for_selector("#warnings li.ok", timeout=15000)
            t0 = time.perf_counter()
            robot.frozen.set()
            page.wait_for_selector("#warnings li[data-check=frozen_camera]", timeout=10000)
            took = time.perf_counter() - t0
            freeze_latency.append({"where": where, "seconds": round(took, 3)})
            if where == "recording":
                page.screenshot(path=str(results / "m43_frozen_warning_phone.png"))
            robot.frozen.clear()
            page.wait_for_selector("#warnings li.ok", timeout=15000)

        def take(who: str, keep: bool, freeze: bool = False) -> None:
            page = pages[who]
            page.wait_for_selector("#start:not([disabled])")
            prompt = page.inner_text("#prompt")
            page.click("#start")
            try:
                state(page, "recording")
            except Exception:
                print("toast:", page.inner_text("#toast"), app.status()["state"])
                raise
            if freeze:
                plant_freeze(page, "recording")
            time.sleep(args.episode_seconds)
            page.click("#stop")
            state(page, "review")
            page.click("#keep" if keep else "#discard")
            page.wait_for_selector("#banner:not([data-state=review])")
            mine.append({"operator": who, "prompt": prompt, "kept": keep})

        # ana: prompts 1 to 5 on a laptop, discarding her second take once
        take("ana", True)
        take("ana", False)
        take("ana", True)
        plant_freeze(pages["ana"], "between episodes")
        take("ana", True)
        take("ana", True)
        pages["ana"].screenshot(path=str(results / "m43_operator_laptop.png"), full_page=True)
        take("ana", True)
        # bo: prompts 6 to 10 on a phone, a frozen camera while recording, one discard
        take("bo", True)
        take("bo", True, freeze=True)
        take("bo", False)
        plant_freeze(pages["bo"], "between episodes")
        take("bo", True)
        take("bo", True)
        take("bo", True)
        state(pages["bo"], "done")
        time.sleep(1.5)  # the last episode packs and the stats refresh
        pages["bo"].screenshot(path=str(results / "m43_operator_phone.png"), full_page=True)
        page_stats = pages["bo"].evaluate(
            """() => Object.fromEntries([...document.querySelectorAll('#stats tbody tr')]
                 .filter(r => r.dataset.operator).map(r => [r.dataset.operator, {
                   kept: +r.querySelector('[data-k=kept]').textContent,
                   discarded: +r.querySelector('[data-k=discarded]').textContent,
                   kept_s: +r.querySelector('[data-k=kept_s]').dataset.v}]))"""
        )
        browser.close()

    worker.join(30)
    app.close()
    service.close()
    rec.close()
    robot.disconnect()
    wall = time.perf_counter() - t_start

    ds = GsxDataset(out)
    eps = ds.manifest["episodes"]
    kept = [m for m in mine if m["kept"]]
    tasks_ok = [e["task"] for e in eps] == PROMPTS == [m["prompt"] for m in kept]
    want: dict[str, dict[str, Any]] = {}
    for pos, m in enumerate(kept):
        w = want.setdefault(m["operator"], {"kept": 0, "discarded": 0, "kept_s": 0.0})
        w["kept"] += 1
        w["kept_s"] += float(eps[pos]["duration_s"])
    for m in mine:
        if not m["kept"]:
            want[m["operator"]]["discarded"] += 1
    stats_ok = set(page_stats) == set(want) and all(
        page_stats[k]["kept"] == want[k]["kept"]
        and page_stats[k]["discarded"] == want[k]["discarded"]
        and abs(page_stats[k]["kept_s"] - want[k]["kept_s"]) < 1e-3
        for k in want
    )
    freeze_ok = len(freeze_latency) == 3 and all(f["seconds"] < 2.0 for f in freeze_latency)
    report = {
        "episodes": ds.num_episodes,
        "frames": ds.manifest["num_frames"],
        "tasks_match_prompts": tasks_ok,
        "freeze_warning_latency": freeze_latency,
        "freeze_ok": freeze_ok,
        "page_stats": page_stats,
        "expected_stats": {k: {**v, "kept_s": round(v["kept_s"], 6)} for k, v in want.items()},
        "stats_match": stats_ok,
        "record_loop": loop_stats,
        "wall_seconds": round(wall, 1),
        "passed": ds.num_episodes == 10 and tasks_ok and freeze_ok and stats_ok,
    }
    (results / "m43_operator_pusht.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()

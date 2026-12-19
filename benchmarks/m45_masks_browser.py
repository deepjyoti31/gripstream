"""M45 check: masks edited in a real browser come back from the loader unchanged.

    python benchmarks/m45_masks_browser.py --data ../data/pusht_sim_masks --camera observation.image

`--data` is a packed dataset with a `masks/` sidecar (for example the output of
`benchmarks/m45_sim_masks.py`); without it the script packs a small synthetic dataset and
seeds one object mask per frame. A copy is served with `gripstream review` and edited in
headless Chromium (Playwright for Python) with the mouse, as a person would:

- frame A of the first object: erase a stroke through the mask, paint a new stroke beside it
- frame B of the same object: paint a stroke
- frame C of the same object: erase the whole mask (the frame loses its mask)
- a new object "cup": painted on frames A and D

Before saving, the script copies the browser's own pixel arrays of every edited mask. After
**Save masks** it checks that the `masks/` sidecar holds exactly those pixels, that
`GsxFrameDataset(masks=True)` returns label images equal to the ones those pixels make (for
every frame of the episode, edited or not), and that frames nobody touched kept their masks.
Results go to `benchmarks/results/m45_masks_browser.json` and a screenshot to
`benchmarks/results/m45_masks_browser.png`.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_up(url: str, timeout: float = 60.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except OSError:
            time.sleep(0.3)
    raise TimeoutError(url)


def synthetic(root: Path) -> tuple[Path, str]:
    """A small packed dataset with a disc mask per frame for object "block"."""
    from gripstream.format import PackOptions, pack
    from gripstream.masks.store import Masks
    from gripstream.testing import make_episode

    out = root / "synth"
    eps = [make_episode(i, num_frames=80, image_size=(96, 128)) for i in range(2)]
    pack(eps, out, PackOptions(profile="random_access"), name="synth")
    cam = next(s for s in eps[0].streams if s.startswith("observation.image"))
    m = Masks.load(out)
    yy, xx = np.mgrid[:96, :128]
    for pos in range(2):
        ep = m.episode(pos, create=True)
        assert ep is not None
        oid = m.add_object(ep, cam, "block", (96, 128), source="seed")
        for f in range(80):
            cx = 30 + f * 0.8
            ep.set_mask(cam, oid, f, (xx - cx) ** 2 + (yy - 48) ** 2 < 15**2)
        m.save_episode(ep)
    return out, cam


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=None, help="Packed dataset with masks/")
    ap.add_argument("--camera", default=None, help="Camera to edit (default: first with masks)")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--chromium", default=None, help="Chromium binary (default: Playwright's)")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "m45_masks_browser.json")
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    from gripstream.loader import GsxFrameDataset
    from gripstream.masks.store import Masks

    work = Path(tempfile.mkdtemp(prefix="m45-browser-"))
    if args.data is None:
        root, cam = synthetic(work)
    else:
        root = work / args.data.name
        shutil.copytree(args.data, root)
        cam = args.camera or Masks.load(root).cameras()[0]
    pos = args.episode
    before = Masks.load(root).episode(pos)
    assert before is not None and cam in before.objects, f"episode {pos} has no masks on {cam}"
    obj0 = min(before.objects[cam])
    have = sorted(before.objects[cam][obj0].frames)
    n_frames = GsxFrameDataset(root, streams=[cam]).ds.episode_length(pos)
    fa, fb, fc = have[len(have) // 5], have[len(have) // 2], have[(4 * len(have)) // 5]
    fd = min(n_frames - 1, fa + 7)
    h, w = before.sizes[cam]
    print(
        f"{root.name}: camera {cam} {w}x{h}, object {obj0} on {len(have)} frames; "
        f"edit {fa}, {fb}, {fc}, new object on {fa} and {fd}"
    )

    port = free_port()
    srv = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "gripstream.cli",
            "review",
            str(root),
            "--no-open",
            "--port",
            str(port),
        ],
    )
    base = f"http://127.0.0.1:{port}"
    report: dict[str, Any] = {
        "dataset": str(args.data or "synthetic"),
        "camera": cam,
        "episode": pos,
    }
    failures: list[str] = []
    try:
        wait_up(base + "/api/datasets")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=args.chromium)
            # bypass_csp: wait_for_function evaluates strings, which the dashboard CSP forbids
            page = browser.new_page(viewport={"width": 1500, "height": 1000}, bypass_csp=True)
            page.goto(f"{base}/#ds={root.name}&ep={pos}")
            page.wait_for_selector("#masks-card:not([hidden])", timeout=30000)
            page.select_option("#masks-camera", cam)
            page.click("#masks-edit")
            page.wait_for_selector("#masks-tools:not([hidden])")
            canvas = page.locator(f'canvas.mask-overlay[data-camera="{cam}"]')

            def goto_frame(f: int) -> None:
                # The cursor is a time: seek to the frame's timestamp, as the frame buttons do.
                page.evaluate(
                    """([cam, f]) => { const v = S.videos.find(x => x.name === cam);
                        setPlaying(false); seek(v.ts[f]); }""",
                    [cam, f],
                )
                page.wait_for_function(
                    "([cam, f]) => frameOf(cam) === f", arg=[cam, f], timeout=10000
                )

            def stroke(points: list[tuple[float, float]], erase: bool, brush: int) -> None:
                page.locator("#masks-erase").set_checked(erase)
                page.locator("#masks-brush").fill(str(brush))
                box = canvas.bounding_box()
                assert box is not None
                pts = [
                    (box["x"] + x * box["width"], box["y"] + y * box["height"]) for x, y in points
                ]
                page.mouse.move(*pts[0])
                page.mouse.down()
                for p in pts[1:]:
                    page.mouse.move(*p, steps=8)
                page.mouse.up()

            def select(obj_label: str | None = None, obj_id: int | None = None) -> None:
                sel = f'#masks-objects li[data-id="{obj_id}"]' if obj_id else None
                if sel is None:
                    sel = f'#masks-objects li:has-text("{obj_label}")'
                page.click(sel)

            # The first object: centroid of its mask at frame A, in 0..1 canvas coordinates.
            m_a = before.mask(cam, obj0, fa)
            ys, xs = np.nonzero(m_a)
            cx, cy = (xs.mean() + 0.5) / w, (ys.mean() + 0.5) / h
            select(obj_id=obj0)
            goto_frame(fa)
            stroke([(cx - 0.15, cy), (cx + 0.15, cy)], erase=True, brush=3)
            stroke([(min(0.95, cx + 0.25), cy - 0.1), (min(0.95, cx + 0.25), cy + 0.1)], False, 4)
            goto_frame(fb)
            stroke([(0.1, 0.1), (0.3, 0.2)], erase=False, brush=5)
            goto_frame(fc)
            stroke([(x / 10, y / 10) for y in range(0, 11, 2) for x in (0, 10)], True, 40)
            # A new object.
            page.fill("#masks-add", "cup")
            page.press("#masks-add", "Enter")
            goto_frame(fa)
            stroke([(0.6, 0.7), (0.8, 0.8), (0.7, 0.9)], erase=False, brush=6)
            goto_frame(fd)
            stroke([(0.2, 0.6), (0.4, 0.6)], erase=False, brush=6)
            page.screenshot(path=str(args.out.with_suffix(".png")))

            # What the browser holds for every edited mask, before saving.
            held = page.evaluate(
                """() => { const out = {};
                  for (const [key, frames] of Masks.dirty) {
                    const [cam, id] = key.split("|");
                    const obj = Masks.data[cam].objects.find(o => String(o.id) === id);
                    for (const f of frames) {
                      const m = Masks.decoded.get(`${cam}|${id}|${f}`);
                      let s = ""; for (const b of m) s += String.fromCharCode(b);
                      out[`${obj.label}|${id}|${f}`] = btoa(s);
                    }
                  }
                  return out; }"""
            )
            with page.expect_request(
                lambda r: r.method == "PUT" and r.url.endswith("/masks")
            ) as rq:
                page.click("#masks-save")
            body = rq.value.post_data_json
            page.wait_for_function("document.querySelector('#masks-state').textContent === 'saved'")
            browser.close()
    finally:
        srv.terminate()
        srv.wait(timeout=10)

    after = Masks.load(root)
    ep = after.episode(pos)
    assert ep is not None
    new_ids = [i for i, o in ep.objects[cam].items() if o.label == "cup"]
    report["put_objects"] = [
        {"id": o["id"], "label": o["label"], "frames": sorted(o["frames"])} for o in body["objects"]
    ]
    browser_masks: dict[tuple[int, int], np.ndarray] = {}
    for key, b64 in held.items():
        label, oid, f = key.split("|")
        arr = np.frombuffer(base64.b64decode(b64), np.uint8).reshape(h, w).astype(bool)
        real = obj0 if label != "cup" else new_ids[0]
        browser_masks[(real, int(f))] = arr
    report["edited_masks"] = len(browser_masks)
    stored_equal = 0
    for (oid, f), arr in browser_masks.items():
        got = ep.mask(cam, oid, f)
        if np.array_equal(got, arr):
            stored_equal += 1
        else:
            failures.append(
                f"object {oid} frame {f}: stored mask differs in {(got != arr).sum()} px"
            )
    report["stored_equal_browser"] = stored_equal
    if (obj0, fc) in browser_masks and browser_masks[(obj0, fc)].any():
        failures.append("frame C should have been erased completely")
    if fc in ep.objects[cam][obj0].frames:
        failures.append("the erased frame still has a mask in the sidecar")
    # Untouched frames keep their masks.
    untouched = [f for f in have if f not in (fa, fb, fc)]
    kept = sum(np.array_equal(ep.mask(cam, obj0, f), before.mask(cam, obj0, f)) for f in untouched)
    report["untouched_frames_kept"] = f"{kept}/{len(untouched)}"
    if kept != len(untouched):
        failures.append(f"only {kept} of {len(untouched)} untouched frames kept their masks")
    # The loader: label images for every frame of the episode, from what the browser held.
    ds = GsxFrameDataset(root, streams=[cam], masks=True, episodes=[pos])
    labels = ds.mask_labels
    expected_objs = {oid: o.label for oid, o in ep.objects[cam].items()}
    loader_equal = 0
    for i in range(len(ds)):
        item = ds[i]
        f = int(item["frame_index"])
        want = np.zeros((h, w), np.uint8)
        for oid in sorted(expected_objs):
            m = browser_masks.get((oid, f))
            if m is None:
                m = (
                    before.mask(cam, oid, f)
                    if oid in before.objects[cam]
                    else np.zeros((h, w), bool)
                )
            want[m] = labels.index(expected_objs[oid]) + 1
        got = item[f"{cam}_mask"]
        if np.array_equal(got, want):
            loader_equal += 1
        else:
            failures.append(f"loader frame {f}: {(got != want).sum()} px differ")
    report["loader_frames_equal"] = f"{loader_equal}/{len(ds)}"
    report["edited_pixels"] = int(sum(arr.sum() for arr in browser_masks.values()))
    report["failures"] = failures[:20]
    report["ok"] = not failures
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    shutil.rmtree(work, ignore_errors=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

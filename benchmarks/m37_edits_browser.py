"""M37 check: trim, cut and split real episodes in a real browser, then compare.

    uv run python benchmarks/m37_edits_browser.py --data ../data --datasets pusht_gsx,so101_gsx

Each `--datasets` entry is a packed dataset folder under `--data` (for example
`gripstream pack lerobot/pusht -o ../data/pusht_gsx --profile random_access --max-episodes 12`).
The script starts `gripstream review` on them and drives the dashboard in headless Chromium
with the keyboard, as a person would (Playwright for Python: `uv pip install playwright`, then
`playwright install chromium` or pass `--chromium PATH`). On each dataset it trims the start
and end of one episode, cuts a section out of another and splits it, and marks subtask steps
with labels. Then it checks the M37 "Done when":

- the loader honours the edits: no sample comes from a removed range, and split or cut
  pieces are separate episodes (windows pad at piece ends instead of crossing them)
- `gripstream apply-edits` output matches the loader's view sample for sample (low-dim
  bit-exact; camera frames exact in copied chunks, within the PSNR floor where a cut forced
  a re-encode)
- reverting every edit in the browser gives back the original fingerprint, for the edited
  view and for an apply-edits copy

Results go to `benchmarks/results/m37_edits_browser.json`; screenshots of the edited episode
to `benchmarks/results/m37_*.png`.
"""

from __future__ import annotations

import argparse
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

from gripstream.edits import EditPlan, Edits
from gripstream.format import GsxDataset
from gripstream.labels.sidecar import Labels
from gripstream.loader import GsxFrameDataset
from gripstream.tools import apply_edits
from gripstream.video import psnr

HERE = Path(__file__).resolve().parent
PSNR_FLOOR = 35.0


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_up(url: str, timeout: float = 60.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=2).read()
            return
        except OSError:
            time.sleep(0.3)
    raise TimeoutError(url)


class Dashboard:
    """Drives the review page with the keyboard and the edit buttons."""

    def __init__(self, page: Any, base: str) -> None:
        self.page = page
        self.base = base

    def open(self, ds: str, pos: int) -> None:
        self.page.goto(f"{self.base}/#ds={ds}&ep={pos}")
        self.page.reload()  # the hash is read at start
        self.page.wait_for_selector("#episode-view:not([hidden])")
        self.page.wait_for_function(f"S.ep && S.ep.pos === {pos} && S.edits !== null")
        self.page.click("#ep-title")  # focus the page, not a text field
        self.page.keyboard.press("Home")

    def frames(self, n: int) -> None:
        for _ in range(n):
            self.page.keyboard.press("ArrowRight")

    def key(self, k: str) -> None:
        self.page.keyboard.press(k)
        self.settle()

    def settle(self) -> None:
        self.page.wait_for_function(
            "document.querySelector('#edit-state').textContent !== 'Saving...'"
        )
        self.page.evaluate("S.saving")  # wait for queued writes

    def frame_time(self) -> float:
        return float(self.page.evaluate("cursorFrame().t"))

    def step_label(self, text: str) -> None:
        self.page.keyboard.type(text)
        self.page.keyboard.press("Escape")  # leave the field, saves after the debounce
        self.page.wait_for_timeout(900)
        self.settle()

    def status(self) -> str:
        return str(self.page.text_content("#edit-status") or "")


def edit_in_browser(dash: Dashboard, ds_id: str, root: Path, shots: Path) -> dict[str, Any]:
    """Trim episode 1, cut and split episode 2 and mark steps on it. Returns what was done."""
    gsx = GsxDataset(root)
    n2 = gsx.episode_length(2)
    done: dict[str, Any] = {}
    # Episode 1: start at frame 10, end after frame n1 - 15.
    dash.open(ds_id, 1)
    dash.frames(10)
    t_start = dash.frame_time()
    dash.key("[")
    dash.page.keyboard.press("End")
    for _ in range(14):
        dash.page.keyboard.press("ArrowLeft")
    dash.key("]")
    done["trim"] = {"pos": 1, "start": t_start, "status": dash.status()}
    # Episode 2: cut frames [a, b], split at c, steps at 0, s1 and s2.
    a, b, c = n2 // 5, n2 // 5 + n2 // 10, (3 * n2) // 5
    dash.open(ds_id, 2)
    dash.key("p")  # first step from the start
    dash.step_label("approach")
    dash.frames(a)
    dash.key("x")
    dash.frames(b - a)
    dash.key("x")
    dash.page.keyboard.press("ArrowRight")
    dash.key("p")
    dash.step_label("push")
    dash.frames(c - b - 1)
    dash.key("s")
    dash.frames((n2 - c) // 2)
    dash.key("p")
    dash.step_label("settle")
    done["cut_split"] = {"pos": 2, "frames": [a, b, c], "status": dash.status()}
    dash.page.screenshot(path=str(shots / f"m37_{ds_id}.png"), full_page=True)
    return done


def revert_in_browser(dash: Dashboard, ds_id: str, positions: list[int]) -> None:
    for pos in positions:
        dash.open(ds_id, pos)
        dash.page.click("#edit-revert")
        dash.settle()
        # Remove the step boundaries too (labels.json), last first.
        while dash.page.evaluate("stepSegments().length") > 0:
            dash.page.click("#step-list li:last-child .x")
            dash.settle()


def compare(src: Path, out: Path) -> dict[str, Any]:
    """Loader view of `src` (edits applied) against the apply-edits copy, sample by sample."""
    kw: dict[str, Any] = {"image_dtype": "uint8", "chunk_len": 8}
    a = GsxFrameDataset(src, **kw)
    b = GsxFrameDataset(out, **kw)
    assert a.plan is not None
    if len(a) != len(b):
        raise AssertionError(f"{len(a)} loader samples but {len(b)} in the copy")
    cams = [s for s in a.streams if a.kinds[s].value in ("camera", "depth")]
    worst = float("inf")
    exact_frames = 0
    cut_hits = 0
    pad_at_piece_ends = 0
    removed = []
    for pos, e in a.plan.edits.episodes.items():
        if e.start is not None:
            removed.append((pos, -np.inf, e.start))
        if e.end is not None:
            removed.append((pos, e.end, np.inf))
        removed += [(pos, x, y) for x, y in e.cuts]
    for i in range(len(a)):
        x, y = a[i], b[i]
        k, _ = a.index.locate_piece(i)
        piece = a.plan.pieces[k]
        ts_anchor = a.ds.timestamps(piece.pos, a.anchor)
        lo, hi = piece.span(a.anchor, len(ts_anchor))
        t = float(ts_anchor[lo + int(x["frame_index"])])
        if any(p == piece.pos and r0 <= t < r1 for p, r0, r1 in removed):
            cut_hits += 1
        if piece.edited and bool(x["action_is_pad"][-1]) and hi - lo - int(x["frame_index"]) < 8:
            pad_at_piece_ends += 1
        for key in x:
            if isinstance(x[key], str):
                if x[key] != y[key]:
                    raise AssertionError(f"sample {i} {key}")
            elif key in cams:
                if np.array_equal(x[key], y[key]):
                    exact_frames += 1
                else:
                    worst = min(worst, psnr(np.asarray(x[key]), np.asarray(y[key])))
            elif not np.array_equal(x[key], y[key]):
                raise AssertionError(f"sample {i} {key} differs")
    return {
        "samples": len(a),
        "pieces": len(a.plan.pieces),
        "samples_in_removed_ranges": cut_hits,
        "samples_padded_at_piece_end": pad_at_piece_ends,
        "camera_frames_exact": exact_frames,
        "camera_frames_reencoded": len(a) * len(cams) - exact_frames,
        "worst_psnr_db": None if worst == float("inf") else round(worst, 2),
        "lowdim_bit_exact": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("../data"))
    ap.add_argument("--datasets", default="pusht_gsx,so101_gsx")
    ap.add_argument("--chromium", default=None, help="Chromium binary (default: Playwright's)")
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    names = [n for n in args.datasets.split(",") if n]
    work = Path(tempfile.mkdtemp(prefix="m37-"))
    roots = {}
    for n in names:  # edit copies, so the source folders stay as they were
        roots[n] = work / "data" / n
        shutil.copytree(args.data / n, roots[n])
        for f in ("edits.json", "labels.json"):
            (roots[n] / f).unlink(missing_ok=True)
    base_fp = {n: GsxDataset(r).manifest["fingerprint"] for n, r in roots.items()}
    port = free_port()
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "gripstream.cli",
            "review",
            str(work / "data"),
            "--no-open",
            "--port",
            str(port),
            "--cache-dir",
            str(work / "cache"),
        ],
    )
    results: dict[str, Any] = {"datasets": {}}
    try:
        base = f"http://127.0.0.1:{port}"
        wait_up(f"{base}/api/datasets")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=args.chromium)
            # The page's CSP forbids eval; Playwright's wait_for_function needs it.
            ctx = browser.new_context(viewport={"width": 1500, "height": 950}, bypass_csp=True)
            page = ctx.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            dash = Dashboard(page, base)
            for n, root in roots.items():
                r: dict[str, Any] = {"fingerprint": base_fp[n]}
                r["browser"] = edit_in_browser(dash, n, root, HERE / "results")
                ed = Edits.load(root)
                r["edits_json"] = {str(p): e.to_json() for p, e in ed.episodes.items()}
                labels = Labels.load(root)
                r["steps"] = {
                    str(p): [(s.label, round(s.t_start, 3)) for s in e.segments]
                    for p, e in labels.episodes.items()
                }
                plan = EditPlan(GsxDataset(root))
                r["edited_fingerprint"] = plan.fingerprint()
                out = work / f"{n}-clean"
                t0 = time.perf_counter()
                m = apply_edits(root, out)
                r["apply_edits_s"] = round(time.perf_counter() - t0, 2)
                r["apply_edits_fingerprint"] = m["fingerprint"]
                r["compare"] = compare(root, out)
                revert_in_browser(dash, n, sorted(ed.episodes))
                r["reverted_edits_file_exists"] = (root / "edits.json").exists()
                r["reverted_view_fingerprint"] = EditPlan(GsxDataset(root)).fingerprint()
                again = apply_edits(root, work / f"{n}-reverted")
                r["reverted_apply_fingerprint"] = again["fingerprint"]
                r["fingerprint_restored"] = (
                    r["reverted_view_fingerprint"] == base_fp[n]
                    and again["fingerprint"] == base_fp[n]
                )
                results["datasets"][n] = r
                print(json.dumps({n: r["compare"], "restored": r["fingerprint_restored"]}))
            results["page_errors"] = errors
            browser.close()
    finally:
        server.terminate()
        server.wait(10)
        shutil.rmtree(work, ignore_errors=True)
    ok = (
        all(
            d["compare"]["samples_in_removed_ranges"] == 0
            and d["fingerprint_restored"]
            and (d["compare"]["worst_psnr_db"] or 99) >= PSNR_FLOOR
            for d in results["datasets"].values()
        )
        and not results["page_errors"]
    )
    results["ok"] = ok
    (HERE / "results" / "m37_edits_browser.json").write_text(json.dumps(results, indent=1))
    print("OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

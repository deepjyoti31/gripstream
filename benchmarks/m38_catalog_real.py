"""M38 check: catalogue five real datasets, search across them, train on a search result.

    uv run python benchmarks/m38_catalog_real.py --data ../data --chromium /opt/pw-browsers/chromium

`--data` holds packed datasets (see `--datasets`), for example
`gripstream pack lerobot/pusht -o ../data/pusht_gsx --profile random_access --max-episodes 12`.
The script links them into a scratch folder (the originals are not changed) and gives them the
sidecars a team would have: `gripstream check` quality flags, review ratings, tags, notes and
marks, a few hand-written labels, and on pusht a learned score (`gripstream score`). Then it
builds one catalog and checks the M38 "Done when":

- every filter query returns the same episodes as `select_episodes` run on each dataset on its
  own, and every text query the same episodes as the review dashboard's search box on each
  dataset on its own (typed in headless Chromium, Playwright for Python)
- after one dataset changes, `catalog update` re-indexes only that dataset
- a mixture built from a search result loads and trains: a small image + state policy runs
  optimiser steps through a torch DataLoader (spawn workers) with a MixtureSampler, and every
  sample comes from an episode of the search result

It also checks the catalog page in the browser (the same counts as the API) and the lineage of
a subset built from a search result. Results go to `benchmarks/results/m38_catalog_real.json`
and a screenshot to `benchmarks/results/m38_catalog.png`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.annotations import Annotations, EpisodeAnnotation, Mark
from gripstream.catalog import Catalog, Query, build_subset, load_mixture, mixture_spec
from gripstream.format import GsxDataset
from gripstream.labels.sidecar import EpisodeLabels, Labels, Segment
from gripstream.tools import select_episodes

HERE = Path(__file__).resolve().parent
ROBOTS = {
    "pusht_gsx": "pusht-sim",
    "so101_gsx": "so101",
    "aloha_cube_gsx": "aloha-sim",
    "aloha_insertion_gsx": "aloha-sim",
    "xarm_lift_gsx": "xarm",
}
LABELS = {
    "pusht_gsx": ("the agent pushes the grey T block onto the green target", ["approach", "push"]),
    "so101_gsx": ("the arm picks a pink brick and drops it in the box", ["reach", "grasp", "drop"]),
    "aloha_cube_gsx": ("the right arm grasps the cube and hands it over", ["grasp", "handover"]),
    "aloha_insertion_gsx": ("both arms lift peg and socket and insert", ["grasp", "insert"]),
    "xarm_lift_gsx": ("the arm grasps the cube and lifts it", ["reach", "grasp", "lift"]),
}
FILTERS: list[dict[str, Any]] = [
    {},
    {"task": "cube"},
    {"task": "(?i)^pick|insert"},
    {"min_length": 200},
    {"max_length": 120},
    {"annotations": "good"},
    {"annotations": "not-bad"},
    {"annotations": "unreviewed"},
    {"annotations": "tag:long"},
    {"quality": "pass"},
    {"quality": "warn"},
    {"min_score": 0.5},
    {"annotations": "not-bad", "quality": "warn", "min_length": 50},
]
TEXTS = [
    "cube",
    "pick cube",
    "lego",
    "push t-shaped",
    "slow",
    "regrasp",
    "clean",
    "grasp",
    "handover",
    "#3",
    "ep 5",
    "frozen",
    "jerk",
    "insert socket",
    "nothing-matches-this",
]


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


def link_copy(src: Path, dst: Path) -> None:
    """Hard-link the shards and copy the small files, so sidecar writes leave `src` alone."""
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if f.is_dir():
            link_copy(f, dst / f.name)
        elif f.suffix == ".gsx":
            os.link(f, dst / f.name)
        else:
            shutil.copy2(f, dst / f.name)


def cli(*args: str) -> str:
    cmd = [sys.executable, "-m", "gripstream.cli", *args]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode not in (0, 1):  # check exits 1 when it finds failures with --fail-on
        raise RuntimeError(f"{' '.join(args)} failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout


def add_sidecars(root: Path, key: str) -> dict[str, Any]:
    """Quality checks, review annotations, hand labels; pusht also gets a learned score."""
    t0 = time.perf_counter()
    cli("check", str(root))
    t_check = time.perf_counter() - t0
    ds = GsxDataset(root)
    eps = ds.manifest["episodes"]
    n = len(eps)
    lengths = [int(e["length"]) for e in eps]
    order = list(np.argsort(lengths, kind="stable"))
    ann = Annotations(root, ds.manifest.get("name"))
    if key == "pusht_gsx":  # rate by the recorded coverage reward, then learn a score
        best = [float(np.asarray(ds.read(pos, "next.reward")).max()) for pos in range(n)]
        cut = float(np.median(best))
        for pos in range(n):
            ok = best[pos] > cut
            ann.set(
                pos,
                EpisodeAnnotation(
                    rating="good" if ok else "bad",
                    tags=["clean"] if ok else ["slow"],
                    notes="" if ok else "slow, did not cover the target",
                ),
                save=False,
            )
    else:  # shortest third good, longest third bad (with a mark), the rest unreviewed
        third = max(1, n // 3)
        for pos in order[:third]:
            ann.set(int(pos), EpisodeAnnotation(rating="good", tags=["clean"]), save=False)
        for k, pos in enumerate(order[-third:]):
            marks = [Mark(float(lengths[int(pos)]) / 2 / 50.0, "regrasp")] if k == 0 else []
            ann.set(
                int(pos),
                EpisodeAnnotation(
                    rating="bad", tags=["long"], notes="slow approach, hesitates", marks=marks
                ),
                save=False,
            )
    ann.save()
    caption, steps = LABELS[key]
    lab = Labels(root, ds.manifest.get("name"))
    dur = float(eps[0].get("duration_s") or lengths[0] / 10)
    segs = [
        Segment(dur * k / len(steps), dur * (k + 1) / len(steps), s) for k, s in enumerate(steps)
    ]
    lab.set(0, EpisodeLabels(index=int(eps[0]["index"]), caption=caption, segments=segs))
    lab.set(1, EpisodeLabels(index=int(eps[1]["index"]), caption=caption.replace("the ", "a ")))
    scored = False
    if key == "pusht_gsx":
        cli("score", str(root), "--min-ratings", "3")
        scored = (root / "scores.json").exists()
    q = json.loads((root / "quality.json").read_text())["episodes"]
    statuses = [q[str(p)]["status"] for p in range(n) if str(p) in q]
    return {
        "episodes": n,
        "check_seconds": round(t_check, 2),
        "quality": {s: statuses.count(s) for s in sorted(set(statuses))},
        "scored": scored,
    }


def per_dataset_filter(roots: dict[str, Path], filters: dict[str, Any]) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    for root in roots.values():
        if filters.get("min_score") is not None and not (root / "scores.json").exists():
            continue  # the catalog leaves out datasets without scores for a score filter
        for pos in select_episodes(root, **filters):
            out.add((str(root), pos))
    return out


def browser_text_search(
    page: Any, base: str, ids: dict[str, str], text: str
) -> set[tuple[str, int]]:
    """Type `text` into the review dashboard's search box on each dataset on its own."""
    out: set[tuple[str, int]] = set()
    for loc, ds_id in ids.items():
        page.goto(f"{base}/#ds={urllib.parse.quote(ds_id)}")
        page.reload()
        page.wait_for_function(f"S.ds && S.ds.id === {json.dumps(ds_id)} && S.episodes.length")
        page.fill("#search", text)
        page.wait_for_timeout(50)
        for pos in page.evaluate("S.filtered"):
            out.add((loc, int(pos)))
    return out


def train_on_mixture(
    spec: dict[str, Any], hits: set[tuple[str, int]], steps: int
) -> dict[str, Any]:
    import torch
    from torch import nn

    from gripstream.loader import MixtureSampler

    key_maps = []
    for s in spec["sources"]:
        streams = GsxDataset(s["root"]).manifest["streams"]
        cams = [n for n, st in streams.items() if st.get("kind") == "camera"]
        m: dict[str, str | None] = {"next.*": None}
        for k, c in enumerate(sorted(cams)):
            m[c] = "image" if k == 0 else None
        key_maps.append(m)
    mix = load_mixture(
        spec, torch=True, key_maps=key_maps, image_size=(96, 96), normalize=True, pad=True
    )
    batch_size = 16
    sampler = MixtureSampler(mix, num_samples=steps * batch_size, seed=0)
    loader = torch.utils.data.DataLoader(
        mix,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=2,
        multiprocessing_context="spawn",
        persistent_workers=False,
    )
    torch.manual_seed(0)
    first = mix[0]
    state_dim = first["observation.state"].shape[-1]
    action_dim = first["action"].shape[-1]

    class Policy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=4),
                nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
            self.head = nn.Sequential(
                nn.Linear(32 + state_dim + len(spec["sources"]), 128),
                nn.ReLU(),
                nn.Linear(128, action_dim),
            )

        def forward(self, img: Any, state: Any, src: Any) -> Any:
            onehot = nn.functional.one_hot(src, len(spec["sources"])).float()
            return self.head(torch.cat([self.cnn(img), state, onehot], dim=-1))

    model = Policy()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    roots = [s["root"] for s in spec["sources"]]
    losses: list[float] = []
    seen: set[tuple[str, int]] = set()
    per_source = [0] * len(roots)
    t0 = time.perf_counter()
    for batch in loader:
        mask = batch["action_mask"].float()
        pred = model(
            batch["image"].float(), batch["observation.state"].float(), batch["dataset_index"]
        )
        loss = (((pred - batch["action"].float()) ** 2) * mask).sum() / mask.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        for d, ep in zip(
            batch["dataset_index"].tolist(), batch["episode_index"].tolist(), strict=True
        ):
            per_source[d] += 1
            seen.add((roots[d], int(ep)))
    seconds = time.perf_counter() - t0
    # map (root, episode index) back to positions to compare with the search result
    index_to_pos: dict[tuple[str, int], int] = {}
    for root in roots:
        for pos, e in enumerate(GsxDataset(root).manifest["episodes"]):
            index_to_pos[(root, int(e["index"]))] = pos
    seen_pos = {(r, index_to_pos[(r, i)]) for r, i in seen}
    k = max(1, len(losses) // 5)
    return {
        "steps": len(losses),
        "batch_size": batch_size,
        "seconds": round(seconds, 1),
        "loss_first": round(float(np.mean(losses[:k])), 4),
        "loss_last": round(float(np.mean(losses[-k:])), 4),
        "finite": bool(np.isfinite(losses).all()),
        "samples_per_source": dict(
            zip([s["name"] for s in spec["sources"]], per_source, strict=True)
        ),
        "weights": {s["name"]: round(s["weight"], 3) for s in spec["sources"]},
        "episodes_seen": len(seen_pos),
        "outside_result": len(seen_pos - hits),
        "state_dim": int(state_dim),
        "action_dim": int(action_dim),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--datasets", default=",".join(ROBOTS))
    ap.add_argument("--chromium", default=None, help="Chromium binary for Playwright")
    ap.add_argument("--work", type=Path, default=None, help="Scratch folder (default: a temp dir)")
    ap.add_argument("--steps", type=int, default=60, help="Training steps on the mixture")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "m38_catalog_real.json")
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    work = args.work or Path(tempfile.mkdtemp(prefix="m38_"))
    if work.exists():
        shutil.rmtree(work)
    keys = [k for k in args.datasets.split(",") if k]
    roots: dict[str, Path] = {}
    result: dict[str, Any] = {"datasets": {}, "ok": False}
    for key in keys:
        roots[key] = work / "data" / key
        link_copy(args.data / key, roots[key])
        result["datasets"][key] = add_sidecars(roots[key], key)
        print(f"{key}: {result['datasets'][key]}", flush=True)

    cat_path = work / "catalog.sqlite"
    cat = Catalog(cat_path)
    t0 = time.perf_counter()
    for key in keys:
        r = cat.add(roots[key], robot=ROBOTS.get(key))
        assert r.status == "indexed", r
    result["index_seconds"] = round(time.perf_counter() - t0, 3)
    result["summary"] = {k: v for k, v in cat.summary().items() if k != "path"}
    locs = {str(roots[k].resolve()): k for k in keys}
    by_root = {str(roots[k].resolve()): roots[k] for k in keys}

    def found(q: Query) -> set[tuple[str, int]]:
        return {(h.dataset, h.pos) for h in cat.search(q)}

    # 1. filters vs select_episodes per dataset
    rows = []
    for f in FILTERS:
        want = per_dataset_filter(by_root, f)
        got = found(Query(**f))
        rows.append({"query": f, "episodes": len(got), "same": got == want})
    for robot in sorted(set(ROBOTS[k] for k in keys)):
        want = {
            (loc, p)
            for loc, k in locs.items()
            if ROBOTS[k] == robot
            for p in range(GsxDataset(by_root[loc]).num_episodes)
        }
        got = found(Query(robot=robot))
        rows.append({"query": {"robot": robot}, "episodes": len(got), "same": got == want})
    result["filters"] = rows
    print(f"filters: {sum(r['same'] for r in rows)}/{len(rows)} same", flush=True)

    # 2. text: the dashboard search box on each dataset vs the catalog, in a real browser
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "gripstream.cli",
            "review",
            "--catalog",
            str(cat_path),
            "--no-open",
            "--port",
            str(port),
            "--cache-dir",
            str(work / "cache"),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    errors: list[str] = []
    try:
        wait_up(base + "/api/datasets")
        listing = json.loads(urllib.request.urlopen(base + "/api/catalog").read())
        ids = {d["location"]: d["review_id"] for d in listing["datasets"]}
        assert set(ids) == set(locs) and all(ids.values()), ids
        with sync_playwright() as p:
            browser = (
                p.chromium.launch(executable_path=args.chromium)
                if args.chromium
                else (p.chromium.launch())
            )
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, bypass_csp=True)
            page = ctx.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            trows = []
            for text in TEXTS:
                want = browser_text_search(page, base, ids, text)
                got = found(Query(text=text))
                trows.append(
                    {
                        "text": text,
                        "episodes": len(got),
                        "same": got == want,
                        "missing": sorted(want - got)[:3],
                        "extra": sorted(got - want)[:3],
                    }
                )
            result["texts"] = trows
            print(f"texts: {sum(r['same'] for r in trows)}/{len(trows)} same", flush=True)

            # catalog page: same counts as the API for one text and one filter query
            page_rows = []
            for params in ({"text": "grasp"}, {"annotations": "good", "quality": "warn"}):
                frag = urllib.parse.urlencode(params)
                page.goto(f"{base}/catalog#{frag}")
                page.reload()
                page.wait_for_function(
                    "document.querySelector('#cat-counts').textContent.includes('episodes')"
                )
                shown = page.text_content("#cat-counts") or ""
                n = len(found(Query(**params)))
                rows_shown = page.locator(".cat-table tr").count() - page.locator(".cat-ds").count()
                page_rows.append(
                    {
                        "query": params,
                        "counts": shown,
                        "api": n,
                        "rows": rows_shown,
                        "same": shown.startswith(f"{n} episodes") and rows_shown == n,
                    }
                )
            result["catalog_page"] = page_rows
            page.goto(f"{base}/catalog#text=grasp")
            page.reload()
            page.wait_for_function(
                "document.querySelector('#cat-counts').textContent.includes('episodes')"
            )
            page.wait_for_selector("#lineage svg")
            shot = HERE / "results" / "m38_catalog.png"
            shot.parent.mkdir(exist_ok=True)
            page.screenshot(path=str(shot), full_page=True)
            browser.close()
    finally:
        server.terminate()
        server.wait(10)
    result["page_errors"] = errors

    # 3. incremental re-index: change one dataset
    t0 = time.perf_counter()
    unchanged = cat.update()
    t_noop = time.perf_counter() - t0
    changed_key = "so101_gsx" if "so101_gsx" in keys else keys[0]
    ann = Annotations.load(roots[changed_key])
    unrated = [
        p for p in range(GsxDataset(roots[changed_key]).num_episodes) if ann.get(p).rating is None
    ]
    ann.set(unrated[0], EpisodeAnnotation(rating="good", tags=["clean"]))
    before = (
        {d["location"]: d["index_count"] for d in cat.datasets()}
        if "index_count" in cat.datasets()[0]
        else None
    )
    t0 = time.perf_counter()
    upd = cat.update()
    t_upd = time.perf_counter() - t0
    statuses = {locs[r.location]: r.status for r in upd}
    want = per_dataset_filter(by_root, {"annotations": "good"})
    result["incremental"] = {
        "noop_statuses": sorted({r.status for r in unchanged}),
        "noop_seconds": round(t_noop, 4),
        "changed": changed_key,
        "statuses": statuses,
        "seconds": round(t_upd, 4),
        "index_counts_before": before,
        "only_changed": statuses
        == {k: ("reindexed" if k == changed_key else "unchanged") for k in keys},
        "search_sees_change": found(Query(annotations="good")) == want,
    }
    print(f"incremental: {result['incremental']}", flush=True)

    # 4. mixture from a search result loads and trains; subset lineage
    q = Query(annotations="not-bad", quality="warn")
    hits = cat.search(q)
    spec = mixture_spec(cat, hits, weighting="episodes", query=q)
    (work / "mixture.json").write_text(json.dumps(spec))
    hitset = {(h.dataset, h.pos) for h in hits}
    result["mixture_query"] = q.to_json()
    result["mixture_hits"] = len(hits)
    result["training"] = train_on_mixture(
        json.loads((work / "mixture.json").read_text()), hitset, args.steps
    )
    print(f"training: {result['training']}", flush=True)

    sub_hits = cat.search(Query(robot="aloha-sim", annotations="good"))
    m = build_subset(
        cat, sub_hits, work / "subsets" / "good_aloha", name="good_aloha", common_streams=True
    )
    cat.add(work / "subsets" / "good_aloha")
    graph = cat.lineage()
    sub_id = m["fingerprint"]
    parents = {e["from"] for e in graph["edges"] if e["to"] == sub_id}
    want_parents = {
        d["fingerprint"] for d in cat.datasets() if d["location"] in {h.dataset for h in sub_hits}
    }
    result["subset"] = {
        "episodes": m["num_episodes"],
        "hits": len(sub_hits),
        "parents_ok": parents == want_parents,
        "nodes": len(graph["nodes"]),
        "edges": len(graph["edges"]),
    }

    tr = result["training"]
    result["ok"] = bool(
        all(r["same"] for r in result["filters"])
        and all(r["same"] for r in result["texts"])
        and all(r["same"] for r in result["catalog_page"])
        and not errors
        and result["incremental"]["only_changed"]
        and result["incremental"]["search_sees_change"]
        and tr["finite"]
        and tr["outside_result"] == 0
        and tr["steps"] == args.steps
        and result["subset"]["parents_ok"]
        and result["subset"]["episodes"] == len(sub_hits)
    )
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print("OK" if result["ok"] else "FAILED", args.out)
    cat.close()
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

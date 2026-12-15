"""Embedding search and near-duplicate checks on a real packed dataset with several tasks.

    uv run gripstream pack lerobot/libero_10 -o data/libero_10_gsx --profile random_access
    uv run gripstream embed data/libero_10_gsx
    uv run python benchmarks/embed_real_data.py data/libero_10_gsx --copies 20

Text search: every task string is used as a query, and the top results are checked against
the episodes' real task (precision at 10 and at the number of episodes of that task). Short
queries that name one object are checked the same way against the tasks that contain it.

Near-duplicates: `--copies` random episodes are copied the way duplicates arise in practice
(re-encoded at a different quality and profile, 0 to 5 frames trimmed off each end, tiny
noise on the low-dim streams), the copies are merged with the original dataset, and
`find_duplicates` must find every planted pair and nothing else. The margin is reported as
the shift-tolerant trajectory distance (and visual similarity) of the planted pairs against
the closest pairs of distinct demonstrations. Without embeddings.npz (low-dim datasets such
as robomimic) only the duplicate check runs, on trajectories alone.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from gripstream.embed import (
    DedupeConfig,
    EmbeddingIndex,
    SiglipEmbedder,
    embed_dataset,
    find_duplicates,
    load_trajectories,
    search_text,
    shift_distance,
)
from gripstream.format import GsxDataset, PackOptions, pack
from gripstream.schema import Episode, Stream, StreamKind
from gripstream.tools import merge

SHORT_QUERIES = {
    "moka pot": "moka",
    "microwave": "microwave",
    "basket": "basket",
    "book in a caddy": "caddy",
    "stove": "stove",
    "plate": "plate",
}


def text_search(root: Path, model: SiglipEmbedder) -> dict[str, object]:
    index = EmbeddingIndex.load(root)
    eps = json.loads((root / "manifest.json").read_text())["episodes"]
    tasks = Counter(str(e.get("task")) for e in eps)
    rows = []
    t0 = time.perf_counter()
    for task, n in sorted(tasks.items()):
        hits = search_text(index, model, task, top_k=n)
        got = [str(eps[h.position].get("task")) == task for h in hits]
        rows.append(
            {
                "task": task,
                "episodes": n,
                "p@10": float(np.mean(got[:10])),
                "p@n": float(np.mean(got)),
            }
        )
    per_query = (time.perf_counter() - t0) / max(len(tasks), 1)
    short = []
    for query, word in SHORT_QUERIES.items():
        relevant = sum(c for t, c in tasks.items() if word in t)
        if not relevant:
            continue
        hits = search_text(index, model, query, top_k=10)
        got = [word in str(eps[h.position].get("task")) for h in hits]
        short.append({"query": query, "relevant": relevant, "p@10": float(np.mean(got))})
    return {
        "tasks": rows,
        "mean_p@10": float(np.mean([r["p@10"] for r in rows])),
        "mean_p@n": float(np.mean([r["p@n"] for r in rows])),
        "chance": float(np.mean([n / len(eps) for n in tasks.values()])),
        "short_queries": short,
        "seconds_per_query": round(per_query, 3),
    }


def noisy_copy(
    ep: Episode,
    index: int,
    head: int,
    tail: int,
    rng: np.random.Generator,
    std: dict[str, np.ndarray],
) -> Episode:
    """A copy as it arises in practice: `head` and `tail` frames cut off, tiny low-dim noise
    (the cameras are re-encoded by packing the copy at a different quality)."""
    streams = {}
    for name, s in ep.streams.items():
        stop = len(s.data) - tail
        data = s.data[head:stop].copy()
        if s.kind is not StreamKind.CAMERA and name in std:
            sd = std[name].reshape(1, -1)
            data = data + (rng.normal(0, 1e-3, size=data.shape) * sd).astype(data.dtype)
        ts = s.timestamps[head:stop] - s.timestamps[head]
        streams[name] = Stream(name, s.kind, data, ts)
    return Episode(index=index, streams=streams, task=ep.task, metadata=ep.metadata)


def dedupe_check(
    root: Path, model: SiglipEmbedder | None, copies: int, work: Path, seed: int
) -> dict[str, object]:
    src = GsxDataset(root)
    rng = np.random.default_rng(seed)
    picked = sorted(rng.choice(src.num_episodes, size=copies, replace=False).tolist())
    std = {
        k: np.asarray(v["std"], dtype=np.float64) for k, v in src.norm_stats.items() if "std" in v
    }
    heads = rng.integers(0, 6, size=copies)
    tails = rng.integers(0, 6, size=copies)
    eps = [
        noisy_copy(src.episode(p), 100000 + k, int(heads[k]), int(tails[k]), rng, std)
        for k, p in enumerate(picked)
    ]
    t0 = time.perf_counter()
    pack(eps, work / "copies", PackOptions(profile="compact", crf=30), name="copies")
    merged = work / "merged"
    merge([root, work / "copies"], merged)
    pack_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    if model is not None:
        embed_dataset(merged, model)  # carried embeddings stay; only the copies are embedded
    embed_s = time.perf_counter() - t0
    n = src.num_episodes
    planted = {(p, n + k) for k, p in enumerate(picked)}

    cfg = DedupeConfig()
    t0 = time.perf_counter()
    pairs, method = find_duplicates(merged, cfg, use_embeddings=model is not None)
    find_s = time.perf_counter() - t0
    found = {(p.a, p.b) for p in pairs}
    hits = planted & found
    false = found - planted

    # Margins: planted pairs against the closest pairs of distinct demonstrations.
    mg = GsxDataset(merged)
    tr = load_trajectories(mg, cfg.stream, cfg.trajectory_points)
    lag = int(np.ceil(cfg.max_shift_s / tr.step))
    planted_traj = [shift_distance(tr.grids[a], tr.grids[b], lag) for a, b in sorted(planted)]
    sig = tr.signatures[:n]
    sq = np.einsum("ij,ij->i", sig, sig)
    grid_d = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * sig @ sig.T, 0))
    np.fill_diagonal(grid_d, np.inf)
    cand = np.argwhere(np.triu(grid_d <= cfg.candidate_radius, 1))
    cand_d = np.array([shift_distance(tr.grids[i], tr.grids[j], lag) for i, j in cand])
    nearest = np.full(n, np.inf)
    for (i, j), d in zip(cand, cand_d, strict=True):
        nearest[i] = min(nearest[i], d)
        nearest[j] = min(nearest[j], d)
    out: dict[str, object] = {
        "planted": len(planted),
        "found_planted": len(hits),
        "missed": sorted(planted - found),
        "false_pairs": sorted(false)[:20],
        "num_false_pairs": len(false),
        "planted_trajectory_max": round(max(planted_traj), 4),
        "planted_trajectory_median": round(float(np.median(planted_traj)), 4),
        "distinct_trajectory_min": round(float(cand_d.min()) if len(cand_d) else float("inf"), 4),
        "distinct_trajectory_p1_of_nearest": round(float(np.percentile(nearest, 1)), 4),
        "distinct_trajectory_median_of_nearest": round(
            float(np.median(nearest[np.isfinite(nearest)])), 4
        )
        if np.isfinite(nearest).any()
        else None,
        "distinct_pairs_passing_trajectory": int((cand_d <= cfg.trajectory_threshold).sum()),
        "trajectory_step_s": round(tr.step, 3),
    }
    if model is not None:
        index = EmbeddingIndex.load(merged)
        pos, vsig = index.signatures(cfg.points)
        row = {int(p): i for i, p in enumerate(pos)}
        sim = vsig @ vsig.T
        planted_vis = [float(sim[row[a], row[b]]) for a, b in sorted(planted)]
        s_o = sim[np.ix_([row[p] for p in range(n)], [row[p] for p in range(n)])].copy()
        np.fill_diagonal(s_o, -1)
        best_vis = s_o.max(axis=1)
        passing = cand_d <= cfg.trajectory_threshold
        both = sum(
            1
            for (i, j), ok in zip(cand, passing, strict=True)
            if ok and s_o[i, j] >= cfg.visual_threshold
        )
        out.update(
            {
                "planted_visual_min": round(min(planted_vis), 4),
                "planted_visual_median": round(float(np.median(planted_vis)), 4),
                "distinct_visual_max": round(float(best_vis.max()), 4),
                "distinct_visual_median_of_nearest": round(float(np.median(best_vis)), 4),
                "distinct_pairs_passing_visual_only": int(
                    np.triu(s_o >= cfg.visual_only_threshold, 1).sum()
                ),
                "distinct_pairs_passing_both": both,
            }
        )
    out.update(
        {
            "pack_and_merge_s": round(pack_s, 1),
            "embed_copies_s": round(embed_s, 1),
            "find_s": round(find_s, 2),
            "method": method["embeddings"] or f"trajectory only ({method['trajectory_stream']})",
        }
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="Packed dataset (with embeddings.npz for search)")
    ap.add_argument("--copies", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None, help="Write the results as JSON here")
    args = ap.parse_args()
    index = EmbeddingIndex.load(args.root)
    res: dict[str, object] = {"dataset": args.root.name, "model": index.model}
    model = None
    if index.num_frames == 0:
        print(
            "no embeddings.npz: duplicates by trajectory only (run `gripstream embed` first "
            "for search and the visual gate)"
        )
    else:
        t0 = time.perf_counter()
        model = SiglipEmbedder(index.model or "")
        print(
            f"model {index.model} loaded in {time.perf_counter() - t0:.1f} s; "
            f"{index.num_frames} frames of {len(index.positions())} episodes"
        )
        res["text_search"] = ts = text_search(args.root, model)
        print(json.dumps(ts, indent=1))
    work = args.work or Path(tempfile.mkdtemp(prefix="gs-embed-"))
    res["dedupe"] = dd = dedupe_check(args.root, model, args.copies, work, args.seed)
    print(json.dumps(dd, indent=1))
    if args.out:
        args.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

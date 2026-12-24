"""Dataset tools: subset, split and merge packed datasets without re-encoding.

Every tool copies the compressed segments of the chosen episodes byte for byte into new
shards and rewrites only the offsets in the footers, so camera streams are never decoded or
re-encoded and samples read back bit-identical to the source. Norm stats are recomputed from
the low-dim streams (zstd only, cheap). `annotations.json`, `quality.json`, `edits.json`,
`evals.json` and (for copies of one dataset) `influence.json` are carried over and re-keyed
to the new episode positions. Every episode keeps its own camera intrinsics.

`apply_edits` is the one tool that changes episodes: it writes the edited view of a dataset
(`gripstream.edits`). Chunks that lie wholly inside a kept range are still copied byte for
byte; only the chunks a cut passes through are decoded and encoded again, for the frames
that are kept.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import re
import shutil
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from gripstream.depth import episode_intrinsics, same_unit
from gripstream.edits import EditPlan, Piece, remap_edits
from gripstream.evals.sidecar import remap_evals
from gripstream.format.floor import stream_quality
from gripstream.format.reader import GsxDataset
from gripstream.format.shard import FORMAT_VERSION, ShardFileWriter, read_parts
from gripstream.influence.sidecar import remap_influence
from gripstream.schema import StreamKind
from gripstream.stats import STAT_KINDS, StatsAccumulator
from gripstream.versioning import (
    HASH_ALGO,
    StreamHasher,
    check_older_episode,
    episode_hash,
    fingerprint,
    lineage_entry,
)

DEFAULT_SHARD_BYTES = 256 * 1024 * 1024


# -- selection ---------------------------------------------------------------------------------


def parse_episode_list(spec: str) -> list[int]:
    """Parse "0,3,5-9" into [0, 3, 5, 6, 7, 8, 9] (ranges are inclusive)."""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            if hi < lo:
                raise ValueError(f"bad range {part!r}")
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    return out


def annotation_selection(root: str | Path, spec: str, num_episodes: int) -> list[int]:
    """Positions picked by an annotations selection: good, bad, unreviewed, not-bad, tag:<name>.

    Several selections joined by "+" must all match (for example "good+tag:grasp").
    """
    from gripstream.annotations import Annotations

    ann = Annotations.load(root)
    keep = set(range(num_episodes))
    for part in spec.split("+"):
        part = part.strip()
        if part in ("good", "bad"):
            picked = set(ann.select(part))
        elif part == "not-bad":
            picked = set(ann.select(exclude_bad=True, num_episodes=num_episodes))
        elif part == "unreviewed":
            picked = {p for p in range(num_episodes) if ann.get(p).rating is None}
        elif part.startswith("tag:"):
            picked = set(ann.select(tags=[part[4:]]))
        else:
            raise ValueError(
                f"unknown selection {part!r}: use good, bad, unreviewed, not-bad or tag:<name>"
            )
        keep &= picked
    return sorted(keep)


_STATUS_RANK = {"pass": 0, "warn": 1, "fail": 2}


def select_episodes(
    root: str | Path,
    *,
    episodes: Sequence[int] | None = None,
    task: str | None = None,
    annotations: str | None = None,
    quality: str | None = None,
    min_length: int | None = None,
    max_length: int | None = None,
    drop_duplicates: bool = False,
    min_score: float | None = None,
    min_influence: float | None = None,
) -> list[int]:
    """Episode positions of a packed dataset that pass every given filter, sorted.

    episodes:    explicit positions (as in manifest order)
    task:        regular expression searched in the episode task string
    annotations: review selection, see `annotation_selection`
    quality:     worst `quality.json` status to keep: "pass" keeps clean episodes, "warn"
                 keeps clean and warned ones (drops failures)
    drop_duplicates: drop every member of a `duplicates.json` group except its first
    min_score:   keep episodes whose learned P(good) in `scores.json` is at least this
    min_influence: keep episodes whose standardised influence in `influence.json` is at
                 least this (negative scores hurt the held-out loss; -2 drops the clear
                 outliers)
    """
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    eps = manifest["episodes"]
    n = len(eps)
    keep = list(range(n))
    if episodes is not None:
        bad = [p for p in episodes if not 0 <= p < n]
        if bad:
            raise ValueError(f"episode positions out of range 0..{n - 1}: {bad[:5]}")
        wanted = set(episodes)
        keep = [p for p in keep if p in wanted]
    if task is not None:
        rx = re.compile(task)
        keep = [p for p in keep if rx.search(eps[p].get("task") or "")]
    if min_length is not None:
        keep = [p for p in keep if int(eps[p]["length"]) >= min_length]
    if max_length is not None:
        keep = [p for p in keep if int(eps[p]["length"]) <= max_length]
    if annotations is not None:
        chosen = set(annotation_selection(root, annotations, n))
        keep = [p for p in keep if p in chosen]
    if quality is not None:
        if quality not in ("pass", "warn"):
            raise ValueError("quality must be 'pass' or 'warn'")
        from gripstream.quality.report import load_report

        path = root / "quality.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run `gripstream check {root}` first")
        report = load_report(root)
        limit = _STATUS_RANK[quality]
        status = {int(k): v["status"] for k, v in report["episodes"].items()}
        keep = [p for p in keep if _STATUS_RANK.get(status.get(p, "fail"), 2) <= limit]
    if drop_duplicates:
        from gripstream.embed.dedupe import DUPLICATES_FILE, load_duplicates, redundant_positions

        if not (root / DUPLICATES_FILE).exists():
            raise FileNotFoundError(
                f"{root / DUPLICATES_FILE} not found: run `gripstream dedupe {root}` first"
            )
        gone = set(redundant_positions(load_duplicates(root)))
        keep = [p for p in keep if p not in gone]
    if min_score is not None:
        from gripstream.scoring import SCORES_FILE, load_scores

        if not (root / SCORES_FILE).exists():
            raise FileNotFoundError(
                f"{root / SCORES_FILE} not found: run `gripstream score {root}` first"
            )
        sc = load_scores(root)["episodes"]
        keep = [p for p in keep if float(sc.get(str(p), {}).get("p_good", 0.0)) >= min_score]
    if min_influence is not None:
        from gripstream.influence.sidecar import INFLUENCE_FILE, influence_scores

        if not (root / INFLUENCE_FILE).exists():
            raise FileNotFoundError(
                f"{root / INFLUENCE_FILE} not found: run `gripstream influence {root}` first"
            )
        inf = influence_scores(root)
        keep = [p for p in keep if p in inf and inf[p] >= min_influence]
    return keep


# -- copying -----------------------------------------------------------------------------------


@dataclass
class Source:
    """One input dataset and the positions to take from it, in output order."""

    dataset: GsxDataset
    positions: list[int]
    rename: dict[str, str] | None = None
    pieces: list[Piece] | None = None  # apply_edits: the piece of each position to write

    @property
    def name(self) -> str:
        return str(self.dataset.manifest.get("name", self.dataset.root.name))


def _renamed(src: Source, name: str) -> str:
    return (src.rename or {}).get(name, name)


def _stream_specs(src: Source) -> dict[str, dict[str, Any]]:
    return {_renamed(src, n): dict(s) for n, s in src.dataset.manifest["streams"].items()}


def _check_compatible(
    sources: Sequence[Source], keep: Sequence[str] | None, common: bool
) -> dict[str, dict[str, Any]]:
    """Stream specs of the output; raises if sources disagree on a kept stream."""
    specs = [_stream_specs(s) for s in sources]
    names = list(specs[0])
    if common:
        names = [n for n in names if all(n in sp for sp in specs)]
    if keep is not None:
        missing = [n for n in keep if n not in names]
        if missing:
            raise ValueError(f"streams not in every source: {missing}")
        names = [n for n in names if n in keep]
    if not names:
        raise ValueError("no streams left to copy")
    for i, sp in enumerate(specs[1:], start=1):
        extra = set(sp) - set(specs[0])
        lacking = [n for n in names if n not in sp]
        if lacking or (extra and not common and keep is None):
            raise ValueError(
                f"{sources[i].name} has different streams than {sources[0].name} "
                f"(missing {lacking or '[]'}, extra {sorted(extra) or '[]'}); "
                "rename streams, pick them with streams=, or pass common=True"
            )
        for n in names:
            a, b = specs[0][n], sp[n]
            for key in ("kind", "shape", "dtype"):
                if a[key] != b[key]:
                    raise ValueError(
                        f"stream {n!r}: {key} {a[key]} in {sources[0].name} "
                        f"but {b[key]} in {sources[i].name}"
                    )
            units = a.get("depth_unit"), b.get("depth_unit")
            if not same_unit(*units):
                raise ValueError(
                    f"stream {n!r}: {units[0]:g} m per value in {sources[0].name} but "
                    f"{units[1]:g} in {sources[i].name}, and a dataset has one depth unit per "
                    "stream. Load the datasets side by side with MixtureDataset, which gives "
                    "metres for each, or leave the stream out with streams="
                )
    out = {n: specs[0][n] for n in names}
    for n, sp in out.items():  # keep the renditions every source has, in the same mode
        common_r = {
            k: v
            for k, v in (sp.get("renditions") or {}).items()
            if all(_same_rendition((other[n].get("renditions") or {}).get(k), v) for other in specs)
        }
        if common_r:
            sp["renditions"] = common_r
        else:
            sp.pop("renditions", None)
        for key in ("crf", "worst_psnr"):  # of cameras packed with a quality floor
            values = [other[n][key] for other in specs if key in other[n]]
            if len(values) == len(specs):
                sp[key] = min(values)
            else:
                sp.pop(key, None)
    return out


def _same_rendition(a: dict[str, Any] | None, b: dict[str, Any]) -> bool:
    return a is not None and (a["shape"], a.get("mode")) == (b["shape"], b.get("mode"))


def _pack_info(sources: Sequence[Source]) -> dict[str, Any]:
    packs = [s.dataset.manifest.get("pack", {}) for s in sources]
    first = dict(packs[0])
    if any(p != packs[0] for p in packs[1:]):
        first["mixed"] = True  # episodes keep their own codec settings in the shard footers
    floors = [float(p.get("min_psnr") or 0.0) for p in packs]
    if "min_psnr" in first:  # only what holds for every source
        first["min_psnr"] = min(floors)
        if not first["min_psnr"]:
            del first["min_psnr"]
    return first


def _check_output(out: Path, sources: Sequence[Source]) -> None:
    """Refuse an output folder that a source is stored in: replacing it would delete the source."""
    out = out.resolve()
    for s in sources:
        root = s.dataset.root.resolve()
        if out == root:
            raise ValueError("the output folder is one of the sources")
        if out in root.parents:
            raise ValueError(f"the output folder {out} holds the source {root}")
        if root / "shards" in (out, *out.parents):
            raise ValueError(f"the output folder {out} is among the shards of the source {root}")


def write_episodes(
    sources: Sequence[Source],
    out_dir: str | Path,
    *,
    name: str | None = None,
    streams: Sequence[str] | None = None,
    common_streams: bool = False,
    renumber: bool | None = None,
    shard_bytes: int = DEFAULT_SHARD_BYTES,
    overwrite: bool = False,
    operation: dict[str, Any] | None = None,
    progress: Callable[[int], None] | None = None,
    carry_edits: bool = True,
    chunk_hook: Callable[[int, str, str | None, int], bytes | None] | None = None,
) -> dict[str, Any]:
    """Copy the chosen episodes of `sources` into a new dataset at `out_dir`.

    streams:        keep only these (output) stream names
    common_streams: keep the streams every source has instead of requiring equal sets
    renumber:       give episodes new indices 0..N-1; default only when source indices collide
    overwrite:      replace what is in a non-empty `out_dir`. That happens once the new dataset is
                    complete, so an error leaves the old one as it was
    chunk_hook:     `(position, source stream, rendition key or None, chunk index)` returns
                    bytes to store instead of that chunk (same samples), or None to copy it
                    (one source only; not with edits)
    Returns the new manifest.
    """
    if not sources:
        raise ValueError("no sources")
    if chunk_hook is not None and (len(sources) != 1 or sources[0].pieces is not None):
        raise ValueError("chunk_hook takes one source without edits")
    out = Path(out_dir)
    _check_output(out, sources)
    spec = _check_compatible(sources, streams, common_streams)

    def copy(to: Path) -> dict[str, Any]:
        return _copy_episodes(
            sources,
            to,
            spec,
            name=name or out.name,
            renumber=renumber,
            shard_bytes=shard_bytes,
            operation=operation,
            progress=progress,
            carry_edits=carry_edits,
            chunk_hook=chunk_hook,
        )

    if not (out.exists() and any(out.iterdir())):
        return copy(out)
    if not overwrite:
        raise FileExistsError(f"{out} is not empty (pass overwrite=True to replace it)")
    with _replacing(out) as new:
        return copy(new)


@contextlib.contextmanager
def _replacing(out: Path) -> Iterator[Path]:
    """A new folder whose content takes the place of everything in `out` when the block ends
    without an error. It lies in `out`, so that nothing is copied to put it in place."""
    token = uuid.uuid4().hex[:8]
    new, old = out / f".new-{token}", out / f".old-{token}"
    try:
        yield new
    except BaseException:
        shutil.rmtree(new, ignore_errors=True)
        raise
    replaced = [p for p in out.iterdir() if p != new]
    old.mkdir()
    for p in replaced:
        os.rename(p, old / p.name)
    for p in list(new.iterdir()):
        os.rename(p, out / p.name)
    new.rmdir()
    shutil.rmtree(old)


def _copy_episodes(
    sources: Sequence[Source],
    out: Path,
    spec: dict[str, dict[str, Any]],
    *,
    name: str,
    renumber: bool | None,
    shard_bytes: int,
    operation: dict[str, Any] | None,
    progress: Callable[[int], None] | None,
    carry_edits: bool,
    chunk_hook: Callable[[int, str, str | None, int], bytes | None] | None,
) -> dict[str, Any]:
    """`write_episodes` into the empty folder `out`, once everything has been checked."""
    (out / "shards").mkdir(parents=True, exist_ok=True)
    refs = [(si, p) for si, s in enumerate(sources) for p in s.positions]
    cuts: list[Piece | None] = [
        s.pieces[j] if s.pieces is not None else None
        for s in sources
        for j in range(len(s.positions))
    ]
    if renumber is None:
        seen = [int(sources[si].dataset.manifest["episodes"][p]["index"]) for si, p in refs]
        renumber = len(set(seen)) != len(seen)

    stats = StatsAccumulator()
    # the stream kinds `pack` writes stats for
    stat_streams = [n for n, s in spec.items() if StreamKind(s["kind"]) in STAT_KINDS]
    shards: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    shard: ShardFileWriter | None = None
    shard_eps: list[dict[str, Any]] = []

    def close_shard() -> None:
        nonlocal shard
        if shard is None:
            return
        size = shard.close({"version": FORMAT_VERSION, "episodes": shard_eps})
        shards.append(
            {"file": f"shards/{shard.path.name}", "num_episodes": len(shard_eps), "bytes": size}
        )
        shard = None

    inverse = [{_renamed(s, n): n for n in s.dataset.manifest["streams"]} for s in sources]

    def source_intrinsics(si: int, pos: int) -> dict[str, dict[str, Any] | None]:
        return {n: sources[si].dataset.intrinsics(pos, inverse[si][n]) for n in spec}

    if refs:  # stream entries have what holds for the first episode, as in a pack
        for n, first_intr in source_intrinsics(*refs[0]).items():
            if first_intr is None:
                spec[n].pop("intrinsics", None)
            else:
                spec[n]["intrinsics"] = first_intr
        si, pos = refs[0]
        for n, sp in spec.items():
            audio = sp["kind"] == StreamKind.AUDIO.value
            if audio and (rate := sources[si].dataset.sample_rate(pos, inverse[si][n])):
                sp["sample_rate"] = rate
    for k, (si, pos) in enumerate(refs):
        src = sources[si]
        ds = src.dataset
        info = ds.manifest["episodes"][pos]
        footer = ds._episode_footer(pos)
        src_shard = int(info["shard"])
        check_older_episode(ds, pos)
        if shard is None:
            shard = ShardFileWriter(out / "shards" / f"shard-{len(shards):05d}.gsx")
            shard_eps = []
        metas: dict[str, Any] = {}
        hashes: dict[str, str] = {}
        rhashes: dict[str, str] = {}
        piece = cuts[k]
        ts_new: dict[tuple[int, int], list[int]] = {}  # shared timestamp segments stay shared
        for out_name in spec:
            if piece is not None and piece.ranges is not None:
                src_name = inverse[si][out_name]
                metas[out_name], hashes[out_name], got = _cut_stream(
                    ds, pos, src_name, out_name, footer["streams"][src_name], piece, spec, shard
                )
                rhashes.update(got)
                continue
            m = dict(footer["streams"][inverse[si][out_name]])
            hasher = StreamHasher()
            ts_key = (int(m["timestamps"][0]), int(m["timestamps"][1]))
            data = ds._pread(src_shard, *ts_key)
            hasher.update(data)
            if ts_key not in ts_new:
                ts_new[ts_key] = list(shard.append(data))
            m["timestamps"] = ts_new[ts_key]
            chunks = []
            src_name = inverse[si][out_name]
            for ci, (off, ln, start, count) in enumerate(m.get("chunks", [])):
                got_b = chunk_hook(pos, src_name, None, ci) if chunk_hook else None
                data = ds._pread(src_shard, off, ln) if got_b is None else got_b
                hasher.update(data)
                new_off, new_len = shard.append(data, read_parts(m["kind"], m, data))
                chunks.append([new_off, new_len, start, count])
            m["chunks"] = chunks
            keep_r = spec[out_name].get("renditions") or {}
            copied = {}
            for key, r in (m.get("renditions") or {}).items():
                if key not in keep_r:
                    continue
                rh = StreamHasher()
                rchunks = []
                for ci, (off, ln, start, count) in enumerate(r["chunks"]):
                    got_b = chunk_hook(pos, src_name, key, ci) if chunk_hook else None
                    data = ds._pread(src_shard, off, ln) if got_b is None else got_b
                    rh.update(data)
                    new_off, new_len = shard.append(data, read_parts(m["kind"], r, data))
                    rchunks.append([new_off, new_len, start, count])
                copied[key] = {**r, "chunks": rchunks}
                rhashes[f"{out_name}@{key}"] = rh.hexdigest()
            m.pop("renditions", None)
            if copied:
                m["renditions"] = copied
            metas[out_name] = m
            hashes[out_name] = hasher.hexdigest()
        for out_name in stat_streams:
            src_name = inverse[si][out_name]
            if piece is not None and piece.ranges is not None:
                arr = ds.read(pos, src_name, *piece.ranges[src_name])
            else:
                arr = ds.read(pos, src_name)
            if arr.size:
                stats.add_array(out_name, arr)
        if piece is not None:
            index = piece.index
        else:
            index = k if renumber else int(info["index"])
        # frames as the packer counts them: audio only when it is the only stream
        framed = [m for m in metas.values() if m["kind"] != StreamKind.AUDIO.value]
        length = max((int(m["length"]) for m in framed or metas.values()), default=0)
        duration = info.get("duration_s")
        if piece is not None and piece.ranges is not None:
            ends = [
                float(ds.timestamps(pos, inverse[si][n])[piece.ranges[inverse[si][n]][1] - 1])
                for n in spec
            ]
            duration = max(ends) if ends else 0.0
        shard_eps.append(
            {"index": index, "task": info.get("task"), "length": length, "streams": metas}
        )
        entry: dict[str, Any] = {
            "index": index,
            "shard": len(shards),
            "local": len(shard_eps) - 1,
            "length": length,
            "duration_s": duration,
            "task": info.get("task"),
            "origin": {
                "dataset": src.name,
                "position": pos,
                "index": int(info["index"]),
            },
        }
        if piece is not None and piece.ranges is not None:
            entry["origin"]["edit"] = piece.to_json()
        if isinstance(info.get("eval"), dict):
            entry["eval"] = dict(info["eval"])
        intrinsics = episode_intrinsics(spec, source_intrinsics(si, pos))
        if intrinsics:
            entry["intrinsics"] = intrinsics
        entry["hash"] = episode_hash(hashes)
        entry["stream_hashes"] = hashes
        if rhashes:
            entry["rendition_hashes"] = rhashes
        episodes.append(entry)
        if shard.size >= shard_bytes:
            close_shard()
        if progress:
            progress(k + 1)
    close_shard()

    first = sources[0].dataset.manifest
    manifest: dict[str, Any] = {
        "format": "gsx",
        "version": FORMAT_VERSION,
        "name": name,
        "source_format": first.get("source_format")
        if all(
            s.dataset.manifest.get("source_format") == first.get("source_format") for s in sources
        )
        else "mixed",
        "pack": _pack_info(sources),
        "streams": spec,
        "num_episodes": len(episodes),
        "num_frames": int(sum(e["length"] for e in episodes)),
        "total_bytes": int(sum(s["bytes"] for s in shards)),
        "tasks": sorted({e["task"] for e in episodes if e["task"]}),
        "episodes": episodes,
        "shards": shards,
        "hash_algo": HASH_ALGO,
    }
    manifest["fingerprint"] = fingerprint(manifest)
    if operation is not None:
        op = lineage_entry(**operation)
        if len(sources) == 1:  # one parent: continue its history
            src_m = sources[0].dataset.manifest
            op["source_fingerprint"] = src_m.get("fingerprint")
            manifest["lineage"] = [*src_m.get("lineage", []), op]
        else:
            op["inputs"] = [
                {
                    "path": str(s.dataset.root),
                    "name": s.name,
                    "fingerprint": s.dataset.manifest.get("fingerprint"),
                    "episodes": len(s.positions),
                    "lineage": s.dataset.manifest.get("lineage", []),
                }
                for s in sources
            ]
            manifest["lineage"] = [op]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "norm_stats.json").write_text(json.dumps(stats.compute(), indent=1))
    _carry_annotations(sources, refs, episodes, out, manifest["name"], cuts)
    if not any(c is not None and c.ranges is not None for c in cuts):
        _carry_quality(sources, refs, episodes, out, manifest["name"])  # flags would be stale
    _carry_embeddings(sources, refs, manifest, out, cuts)
    if len(sources) == 1 and not any(c is not None and c.ranges is not None for c in cuts):
        remap_influence(
            (
                (sources[0].dataset.root, pos, int(e["index"]))
                for (_, pos), e in zip(refs, episodes, strict=True)
            ),
            out,
            manifest["name"],
        )
    remap_evals(
        (
            (sources[si].dataset.root, pos, int(e["index"]))
            for (si, pos), e in zip(refs, episodes, strict=True)
        ),
        out,
        manifest["name"],
    )
    if carry_edits:
        remap_edits(
            (
                (sources[si].dataset.root, pos, int(e["index"]))
                for (si, pos), e in zip(refs, episodes, strict=True)
            ),
            out,
            manifest["name"],
        )
    return manifest


def _encode_like(
    frames: Any,
    meta: dict[str, Any],
    pack: dict[str, Any],
    fps: float,
    quality: tuple[int, float] | None = None,
) -> bytes:
    """Encode decoded samples the way a stream (or rendition) with footer `meta` stores them.

    Depth is stored losslessly (value tables or 16-bit) where it fits, else with the
    dataset's own quantisation step; camera frames go through the same video codec again, at
    the stream's CRF and quality floor (`quality`, from `format.floor.stream_quality`).
    """
    import numpy as np

    from gripstream.format.codecs import encode_array

    if meta.get("codec") == "zstd-shuffle" or meta.get("container") != "packets":
        return encode_array(np.ascontiguousarray(frames), int(pack.get("zstd_level", 9)))
    kind = StreamKind(meta["kind"])
    if kind is StreamKind.TACTILE and meta.get("pix_fmt"):  # FFV1 keyframes, bit-exact
        from gripstream.sensors import encode_tactile

        return encode_tactile(np.ascontiguousarray(frames), str(meta["pix_fmt"]), fps)
    if kind is StreamKind.AUDIO:
        from gripstream.sensors import encode_audio

        rate = float(meta.get("sample_rate") or 0.0) or fps
        blob = encode_audio(np.ascontiguousarray(frames), rate, str(meta["codec"]))
        if blob is None:
            raise ValueError(f"cannot store the cut audio chunk exactly with {meta['codec']}")
        return blob
    if kind is StreamKind.DEPTH:
        from gripstream.depth import fits_uint16
        from gripstream.format.writer import _depth_chunk, _DepthPlan
        from gripstream.renditions import depth_plan

        if np.dtype(frames.dtype).kind in "iu":
            plan = _DepthPlan("int" if fits_uint16(frames) else "table")
            return _depth_chunk(frames, plan, fps)[0]
        try:
            return _depth_chunk(frames, _DepthPlan("table"), fps)[0]
        except ValueError:
            return _depth_chunk(frames, depth_plan(meta, pack), fps)[0]
    from gripstream.format.floor import encode_above
    from gripstream.format.writer import _even

    t, h, w, _ = frames.shape
    codec = str(meta.get("codec") or pack.get("codec") or "h264")
    crf, floor = quality or (int(pack.get("crf", 23)), 0.0)
    coded = np.ascontiguousarray(_even(frames, codec))
    return encode_above(coded, fps, codec, crf, t, floor, (h, w)).data


def _cut_chunks(
    ds: GsxDataset,
    pos: int,
    read_name: str,
    meta: dict[str, Any],
    chunks: list[list[int]],
    lo: int,
    hi: int,
    fps: float,
    shard: ShardFileWriter,
    hasher: StreamHasher,
) -> list[list[int]]:
    """Chunks of samples [lo, hi): whole chunks copied, the ones a cut passes through
    decoded and encoded again."""
    src_shard = int(ds.manifest["episodes"][pos]["shard"])
    pack = ds.manifest.get("pack", {})
    out = []
    for off, ln, start, count in chunks:
        a, b = max(lo, start), min(hi, start + count)
        if b <= a:
            continue
        if a == start and b == start + count:
            data = ds._pread(src_shard, off, ln)
        else:
            quality = stream_quality(ds.manifest, read_name, meta.get("codec"))
            data = _encode_like(ds.read(pos, read_name, a, b), meta, pack, fps, quality)
        hasher.update(data)
        new_off, new_len = shard.append(data, read_parts(meta["kind"], meta, data))
        out.append([new_off, new_len, a - lo, b - a])
    return out


def _cut_stream(
    ds: GsxDataset,
    pos: int,
    src_name: str,
    out_name: str,
    src_meta: dict[str, Any],
    piece: Piece,
    spec: dict[str, dict[str, Any]],
    shard: ShardFileWriter,
) -> tuple[dict[str, Any], str, dict[str, str]]:
    """Footer meta, stream hash and rendition hashes of samples [lo, hi) of one stream."""
    import numpy as np

    from gripstream.format.codecs import encode_array

    assert piece.ranges is not None
    lo, hi = piece.ranges[src_name]
    m = dict(src_meta)
    fps = float(ds.manifest["streams"][src_name].get("rate_hz") or 0.0) or 30.0
    pack = ds.manifest.get("pack", {})
    hasher = StreamHasher()
    ts = ds.timestamps(pos, src_name)[lo:hi].astype(np.float64)
    m.pop("timestamp_runs", None)
    runs = None
    if src_meta.get("timestamp_runs"):  # evenly spaced audio: store the cut as runs too
        from gripstream.sensors import timestamp_runs

        rate = float(src_meta.get("sample_rate") or 0.0)
        runs = timestamp_runs(ts, rate) if rate > 0 else None
    if runs is not None:
        m["timestamp_runs"] = int(runs.shape[0])
    data = encode_array(ts if runs is None else runs, int(pack.get("zstd_level", 9)))
    hasher.update(data)
    m["timestamps"] = list(shard.append(data))
    m["length"] = hi - lo
    if "chunks" in m:
        m["chunks"] = _cut_chunks(
            ds, pos, src_name, m, src_meta["chunks"], lo, hi, fps, shard, hasher
        )
    keep_r = spec[out_name].get("renditions") or {}
    copied: dict[str, Any] = {}
    rhashes: dict[str, str] = {}
    for key, r in (src_meta.get("renditions") or {}).items():
        if key not in keep_r:
            continue
        rh = StreamHasher()
        rmeta = {**r, "kind": m["kind"]}
        rchunks = _cut_chunks(
            ds, pos, f"{src_name}@{key}", rmeta, r["chunks"], lo, hi, fps, shard, rh
        )
        copied[key] = {**r, "chunks": rchunks}
        rhashes[f"{out_name}@{key}"] = rh.hexdigest()
    m.pop("renditions", None)
    if copied:
        m["renditions"] = copied
    return m, hasher.hexdigest(), rhashes


def _carry_annotations(
    sources: Sequence[Source],
    refs: list[tuple[int, int]],
    episodes: list[dict[str, Any]],
    out: Path,
    name: str,
    cuts: Sequence[Piece | None] = (),
) -> None:
    from gripstream.annotations import Annotations

    loaded = [Annotations.load(s.dataset.root) for s in sources]
    if not any(a.episodes for a in loaded):
        return
    dst = Annotations(out, name)
    for new_pos, (si, pos) in enumerate(refs):
        ann = loaded[si].episodes.get(pos)
        if ann is not None:
            ann = replace(ann, index=episodes[new_pos]["index"])
            piece = cuts[new_pos] if cuts else None
            if piece is not None and piece.ranges is not None:  # marks inside the piece only
                ann.marks = [m for m in ann.marks if piece.t_start <= m.t < piece.t_end]
            dst.episodes[new_pos] = ann
    if dst.episodes:
        dst.save()


def _carry_embeddings(
    sources: Sequence[Source],
    refs: list[tuple[int, int]],
    manifest: dict[str, Any],
    out: Path,
    cuts: Sequence[Piece | None] = (),
) -> None:
    """Copy frame embeddings of the kept episodes (they are expensive to recompute)."""
    import numpy as np

    from gripstream.embed.store import EMBEDDINGS_FILE, EmbeddingIndex

    paths = [s.dataset.root / EMBEDDINGS_FILE for s in sources]
    if not any(p.exists() for p in paths):
        return
    loaded = [EmbeddingIndex.load(s.dataset.root) for s in sources]
    models = {i.model for i in loaded if i.num_frames}
    if len(models) != 1:
        return  # different models live in different vector spaces
    dst = EmbeddingIndex(out)
    src0 = next(i for i in loaded if i.num_frames)
    dst.model, dst.logit_scale, dst.logit_bias = src0.model, src0.logit_scale, src0.logit_bias
    dst.config, dst.dataset = src0.config, manifest["name"]
    for new_pos, (si, pos) in enumerate(refs):
        idx = loaded[si]
        if pos not in idx.hashes:
            continue
        rows = np.flatnonzero(idx.episode == pos)
        piece = cuts[new_pos] if cuts else None
        if piece is not None and piece.ranges is not None:  # frames inside the piece only
            rows = rows[(idx.t[rows] >= piece.t_start) & (idx.t[rows] < piece.t_end)]
        cams = [_renamed(sources[si], idx.cameras[int(c)]) for c in idx.camera[rows]]
        keep = [k for k, c in enumerate(cams) if c in manifest["streams"]]
        if not keep:
            continue
        rows = rows[keep]
        dst.set_episode(
            new_pos,
            idx.vectors[rows],
            [cams[k] for k in keep],
            idx.t[rows],
            idx.frac[rows],
            manifest["episodes"][new_pos].get("hash"),
        )
    if dst.num_frames:
        dst.sort()
        dst.save()


def _carry_quality(
    sources: Sequence[Source],
    refs: list[tuple[int, int]],
    episodes: list[dict[str, Any]],
    out: Path,
    name: str,
) -> None:
    from gripstream.quality.report import load_report, write_report

    paths = [s.dataset.root / "quality.json" for s in sources]
    if not all(p.exists() for p in paths):
        return  # a report that covers only some episodes would mislead
    reports = [load_report(p) for p in paths]
    if len({(r["profile"], json.dumps(r["config"], sort_keys=True)) for r in reports}) != 1:
        return  # checked with different settings: flags are not comparable
    new_eps: dict[str, Any] = {}
    for new_pos, (si, pos) in enumerate(refs):
        e = reports[si]["episodes"].get(str(pos))
        if e is None:
            return
        e = dict(e)
        e["index"] = episodes[new_pos]["index"]
        new_eps[str(new_pos)] = e
    status = Counter(e["status"] for e in new_eps.values())
    flags = Counter(f["check"] for e in new_eps.values() for f in e["flags"])
    report = dict(reports[0])
    report.update(
        {
            "dataset": name,
            "source": ", ".join(str(s.dataset.root) for s in sources),
            "video_checked": all(r.get("video_checked") for r in reports),
            "summary": {
                "episodes": len(new_eps),
                "pass": status.get("pass", 0),
                "warn": status.get("warn", 0),
                "fail": status.get("fail", 0),
                "flag_counts": dict(sorted(flags.items())),
            },
            "episodes": new_eps,
        }
    )
    write_report(report, out)


# -- the three tools ---------------------------------------------------------------------------


def subset(
    src: str | Path,
    out_dir: str | Path,
    positions: Sequence[int] | None = None,
    *,
    streams: Sequence[str] | None = None,
    name: str | None = None,
    shard_bytes: int = DEFAULT_SHARD_BYTES,
    overwrite: bool = False,
    progress: Callable[[int], None] | None = None,
    **filters: Any,
) -> dict[str, Any]:
    """Write the selected episodes of `src` to `out_dir`.

    Pass `positions` directly, or filters understood by `select_episodes` (episodes, task,
    annotations, quality, min_length, max_length). `streams` keeps only those streams.
    """
    if positions is None:
        positions = select_episodes(src, **filters)
    elif filters:
        raise ValueError("pass positions or filters, not both")
    ds = GsxDataset(src, cache_bytes=0)
    op = {"op": "subset", "source": str(src), "positions": list(positions), "filters": filters}
    if streams is not None:
        op["streams"] = list(streams)
    return write_episodes(
        [Source(ds, list(positions))],
        out_dir,
        name=name,
        streams=streams,
        renumber=False,
        shard_bytes=shard_bytes,
        overwrite=overwrite,
        operation=op,
        progress=progress,
    )


def parse_ratios(spec: str) -> dict[str, float]:
    """Parse "train=0.8,val=0.1,test=0.1"; fractions are normalised to sum to 1."""
    out: dict[str, float] = {}
    for part in spec.split(","):
        if not part.strip():
            continue
        k, _, v = part.partition("=")
        if not v:
            raise ValueError(f"bad split {part!r}: use name=fraction")
        out[k.strip()] = float(v)
    if not out or any(v < 0 for v in out.values()) or sum(out.values()) <= 0:
        raise ValueError(f"bad split ratios {spec!r}")
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


def split_positions(
    positions: Sequence[int],
    ratios: dict[str, float],
    seed: int = 0,
    groups: Sequence[str] | None = None,
) -> dict[str, list[int]]:
    """Shuffle positions with `seed` and cut them by `ratios` (largest remainder rounding).

    With `groups` (one label per position, for example the task), each group is split on its
    own so every split gets its share of every task.
    """
    rng = random.Random(seed)
    by_group: dict[str, list[int]] = {}
    for i, p in enumerate(positions):
        by_group.setdefault(groups[i] if groups is not None else "", []).append(p)
    out: dict[str, list[int]] = {k: [] for k in ratios}
    for g in sorted(by_group):
        items = list(by_group[g])
        rng.shuffle(items)
        n = len(items)
        exact = {k: r * n for k, r in ratios.items()}
        counts = {k: int(v) for k, v in exact.items()}
        left = n - sum(counts.values())
        for k in sorted(ratios, key=lambda k: exact[k] - counts[k], reverse=True)[:left]:
            counts[k] += 1
        start = 0
        for k in ratios:
            out[k].extend(items[start : start + counts[k]])
            start += counts[k]
    return {k: sorted(v) for k, v in out.items()}


def split(
    src: str | Path,
    out_root: str | Path,
    ratios: dict[str, float],
    *,
    seed: int = 0,
    stratify_task: bool = False,
    streams: Sequence[str] | None = None,
    shard_bytes: int = DEFAULT_SHARD_BYTES,
    overwrite: bool = False,
    progress: Callable[[int], None] | None = None,
    **filters: Any,
) -> dict[str, dict[str, Any]]:
    """Split `src` into one dataset per ratio under `out_root` (out_root/train, ...).

    Filters (see `select_episodes`) pick the pool first. Writes `out_root/splits.json` with the
    source positions of every split. Returns the manifests by split name.
    """
    pool = select_episodes(src, **filters)
    manifest = json.loads((Path(src) / "manifest.json").read_text())
    groups = [manifest["episodes"][p].get("task") or "" for p in pool] if stratify_task else None
    parts = split_positions(pool, ratios, seed, groups)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    ds = GsxDataset(src, cache_bytes=0)
    done = 0
    result = {}
    for k, positions in parts.items():

        def tick(i: int, base: int = done) -> None:
            if progress:
                progress(base + i)

        result[k] = write_episodes(
            [Source(ds, positions)],
            out_root / k,
            name=f"{manifest['name']}-{k}",
            streams=streams,
            renumber=False,
            shard_bytes=shard_bytes,
            overwrite=overwrite,
            operation={
                "op": "split",
                "source": str(src),
                "split": k,
                "ratios": ratios,
                "seed": seed,
                "stratify_task": stratify_task,
                "filters": filters,
                "positions": positions,
            },
            progress=tick,
        )
        done += len(positions)
    (out_root / "splits.json").write_text(
        json.dumps({"source": str(src), "seed": seed, "ratios": ratios, "splits": parts}, indent=1)
    )
    return result


def merge(
    srcs: Sequence[str | Path],
    out_dir: str | Path,
    *,
    rename: dict[str, str] | Sequence[dict[str, str] | None] | None = None,
    streams: Sequence[str] | None = None,
    common_streams: bool = False,
    renumber: bool | None = None,
    name: str | None = None,
    shard_bytes: int = DEFAULT_SHARD_BYTES,
    overwrite: bool = False,
    progress: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Concatenate packed datasets with matching streams into `out_dir`.

    rename: one {old: new} map for every source, or a list with one map per source.
    """
    if len(srcs) < 2:
        raise ValueError("merge needs at least two datasets")
    if rename is None or isinstance(rename, dict):
        renames: list[dict[str, str] | None] = [rename] * len(srcs)
    else:
        renames = list(rename)
        if len(renames) != len(srcs):
            raise ValueError("rename list needs one entry per source")
    sources = []
    for path, rn in zip(srcs, renames, strict=True):
        ds = GsxDataset(path, cache_bytes=0)
        sources.append(Source(ds, list(range(ds.num_episodes)), rn))
    return write_episodes(
        sources,
        out_dir,
        name=name,
        streams=streams,
        common_streams=common_streams,
        renumber=renumber,
        shard_bytes=shard_bytes,
        overwrite=overwrite,
        operation={"op": "merge", "rename": renames},
        progress=progress,
    )


def apply_edits(
    src: str | Path,
    out_dir: str | Path,
    *,
    name: str | None = None,
    shard_bytes: int = DEFAULT_SHARD_BYTES,
    overwrite: bool = False,
    progress: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Write the edited view of `src` (its `edits.json`, see `gripstream.edits`) to `out_dir`.

    Each kept piece becomes an episode. The copy reads back like the loaders read the edited
    source, sample for sample: low-dim streams and depth bit-exact, camera frames bit-exact
    except in the chunks a cut passes through, which are encoded again (within the codec's
    PSNR floor; FFV1 stays exact). `labels.json` steps and review marks are cut to each
    piece; `quality.json` is left out because its flags may no longer apply.
    """
    from gripstream.labels.sidecar import Labels

    ds = GsxDataset(src, cache_bytes=128 * 1024 * 1024)
    if ds.remote:
        raise ValueError("apply-edits needs a local dataset")
    plan = EditPlan(ds)
    op = {
        "op": "apply-edits",
        "source": str(src),
        "edits": {str(p): e.to_json() for p, e in sorted(plan.edits.episodes.items())},
        "pieces": len(plan.pieces),
        "dropped": plan.dropped,
    }
    manifest = write_episodes(
        [Source(ds, [p.pos for p in plan.pieces], pieces=plan.pieces)],
        out_dir,
        name=name,
        renumber=plan.renumbered,
        shard_bytes=shard_bytes,
        overwrite=overwrite,
        operation=op,
        progress=progress,
        carry_edits=False,
    )
    labels = Labels.load(ds.root)
    if labels.episodes:
        dst = Labels(out_dir, manifest["name"])
        dst.model, dst.config = labels.model, labels.config
        for new_pos, piece in enumerate(plan.pieces):
            lab = labels.episodes.get(piece.pos)
            if lab is None:
                continue
            lab = replace(lab, index=piece.index, segments=list(lab.segments))
            if piece.ranges is not None:
                lab.segments = [
                    replace(
                        s, t_start=max(s.t_start, piece.t_start), t_end=min(s.t_end, piece.t_end)
                    )
                    for s in lab.segments
                    if s.t_end > piece.t_start and s.t_start < piece.t_end
                ]
            dst.episodes[new_pos] = lab
        if dst.episodes:
            dst.save()
    return manifest

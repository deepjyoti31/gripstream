"""Content hashes, dataset fingerprints, lineage and diffs for packed datasets.

Hashes are taken over the stored (compressed) segment bytes, so they are cheap to compute (no
decode) and survive the dataset tools unchanged: a subset or merge copies segments byte for
byte, and its episodes keep their hashes. A stream's hash covers its timestamps segment and
then its chunks in footer order. An episode's hash combines its stream hashes in sorted order,
so it does not depend on stream names (renaming a stream keeps the hash).

The dataset fingerprint covers the stream layout (kind, shape, dtype per stream name) and the
ordered episode hashes. Two datasets with the same fingerprint read back the same samples.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

HASH_ALGO = "sha256"


class StreamHasher:
    """Incremental hash of one stream's segments, in the order they are written."""

    def __init__(self) -> None:
        self._h = hashlib.sha256()

    def update(self, data: bytes) -> None:
        self._h.update(len(data).to_bytes(8, "little"))
        self._h.update(data)

    def hexdigest(self) -> str:
        return self._h.hexdigest()


def episode_hash(stream_hashes: dict[str, str]) -> str:
    """Combine stream hashes (order and names do not matter)."""
    h = hashlib.sha256()
    for v in sorted(stream_hashes.values()):
        h.update(bytes.fromhex(v))
    return h.hexdigest()


def layout_of(streams: dict[str, Any]) -> dict[str, Any]:
    return {
        n: {"kind": s["kind"], "shape": list(s["shape"]), "dtype": s["dtype"]}
        for n, s in sorted(streams.items())
    }


def fingerprint(manifest: dict[str, Any]) -> str | None:
    """Dataset fingerprint, or None if any episode has no hash."""
    hashes = [e.get("hash") for e in manifest["episodes"]]
    if any(h is None for h in hashes):
        return None
    h = hashlib.sha256()
    h.update(json.dumps(layout_of(manifest["streams"]), sort_keys=True).encode())
    for v in hashes:
        h.update(bytes.fromhex(str(v)))
    return h.hexdigest()


def short(h: str | None) -> str:
    return "-" if h is None else h[:12]


def lineage_entry(op: str, **fields: Any) -> dict[str, Any]:
    from gripstream import __version__

    return {
        "op": op,
        "time": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "gripstream_version": __version__,
        **fields,
    }


def write_manifest(root: str | Path, manifest: dict[str, Any]) -> None:
    """Write manifest.json atomically (temp file and rename)."""
    root = Path(root)
    fd, tmp = tempfile.mkstemp(prefix=".manifest-", suffix=".json", dir=root)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(manifest, f, indent=1)
        os.replace(tmp, root / "manifest.json")
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# -- computing and checking ------------------------------------------------------------------


def stream_hashes(ds: Any, ep: int, check: bool = True) -> dict[str, str]:
    """Hash every stream of one episode of a `GsxDataset` from its stored bytes. `check` False
    hashes the bytes as they are, damaged or not (see `GsxDataset._pread`)."""
    footer = ds._episode_footer(ep)
    shard = int(ds.manifest["episodes"][ep]["shard"])
    out = {}
    for name, m in footer["streams"].items():
        h = StreamHasher()
        h.update(ds._pread(shard, int(m["timestamps"][0]), int(m["timestamps"][1]), check))
        for off, ln, _, _ in m.get("chunks", []):
            h.update(ds._pread(shard, int(off), int(ln), check))
        out[name] = h.hexdigest()
    return out


def rendition_hashes(ds: Any, ep: int, check: bool = True) -> dict[str, str]:
    """Hash every stored rendition of one episode: `{"<stream>@<size>": hex}`."""
    footer = ds._episode_footer(ep)
    shard = int(ds.manifest["episodes"][ep]["shard"])
    out = {}
    for name, m in footer["streams"].items():
        for key, r in (m.get("renditions") or {}).items():
            h = StreamHasher()
            for off, ln, _, _ in r["chunks"]:
                h.update(ds._pread(shard, int(off), int(ln), check))
            out[f"{name}@{key}"] = h.hexdigest()
    return out


def check_older_episode(ds: Any, ep: int) -> None:
    """Raise `CorruptShardError` if an episode in a shard from before format v7 does not match
    the manifest's hashes. Reads of newer shards are checked as they happen; the tools call
    this before copying from older ones, so they never give damaged bytes fresh checksums."""
    from gripstream.format.shard import CorruptShardError

    info = ds.manifest["episodes"][ep]
    if ds._block_sums(int(info["shard"])) is not None:
        return
    for kind, want, hashes in (
        ("stream", info.get("stream_hashes"), stream_hashes),
        ("rendition", info.get("rendition_hashes"), rendition_hashes),
    ):
        got = hashes(ds, ep) if want else {}
        bad = sorted(n for n, h in (want or {}).items() if got.get(n) != h)
        if bad:
            file = ds.manifest["shards"][int(info["shard"])]["file"]
            raise CorruptShardError(
                f"{ds.url}/{file}: episode {ep}, {kind} {bad[0]!r} does not match its content "
                "hash; the stored bytes are damaged, restore the shard from a good copy"
            )


def hash_dataset(
    root: str | Path, *, progress: Callable[[int], None] | None = None
) -> dict[str, Any]:
    """Add hashes and the fingerprint to a dataset packed without them. Returns the manifest."""
    from gripstream.format.reader import GsxDataset

    ds = GsxDataset(root, cache_bytes=0)
    manifest = ds.manifest
    for ep, info in enumerate(manifest["episodes"]):
        sh = stream_hashes(ds, ep)
        info["stream_hashes"] = sh
        info["hash"] = episode_hash(sh)
        rh = rendition_hashes(ds, ep)
        if rh:
            info["rendition_hashes"] = rh
        if progress:
            progress(ep + 1)
    manifest["hash_algo"] = HASH_ALGO
    manifest["fingerprint"] = fingerprint(manifest)
    manifest.setdefault("lineage", []).append(lineage_entry("hash"))
    ds.close()
    write_manifest(root, manifest)
    return manifest


def verify_hashes(
    root: str | Path, *, progress: Callable[[int], None] | None = None
) -> tuple[list[str], int]:
    """Recompute every stream hash; return (problems, episodes checked).

    Episodes without stored hashes are skipped (and counted as not checked).
    """
    from gripstream.format.reader import GsxDataset

    ds = GsxDataset(root, cache_bytes=0)
    problems: list[str] = []
    checked = 0
    for ep, info in enumerate(ds.manifest["episodes"]):
        want = info.get("stream_hashes")
        if want:
            checked += 1
            try:
                got = stream_hashes(ds, ep, check=False)
            except Exception as e:  # noqa: BLE001
                problems.append(f"episode {ep}: cannot read ({e})")
                got = {}
            for name, h in want.items():
                if name not in got:
                    if got:
                        problems.append(f"episode {ep} {name}: stream missing from shard")
                elif got[name] != h:
                    problems.append(f"episode {ep} {name}: content hash mismatch")
            if got and episode_hash(want) != info.get("hash"):
                problems.append(f"episode {ep}: episode hash does not match its streams")
            want_r = info.get("rendition_hashes") or {}
            if want_r:
                got_r = rendition_hashes(ds, ep, check=False) if got else {}
                for name, h in want_r.items():
                    if got and got_r.get(name) != h:
                        what = "missing from shard" if name not in got_r else "hash mismatch"
                        problems.append(f"episode {ep} rendition {name}: {what}")
        if progress:
            progress(ep + 1)
    fp = ds.manifest.get("fingerprint")
    if fp is not None and fingerprint(ds.manifest) != fp:
        problems.append("manifest fingerprint does not match the episode hashes")
    ds.close()
    return problems, checked


# -- diff and log ----------------------------------------------------------------------------


def _load(root: str | Path) -> dict[str, Any]:
    m: dict[str, Any] = json.loads((Path(root) / "manifest.json").read_text())
    return m


def diff(a: str | Path, b: str | Path) -> dict[str, Any]:
    """Compare two packed datasets by episode content hash.

    Returns {"same": bool, "fingerprints": [a, b], "streams": {...}, "only_a": [positions],
    "only_b": [positions], "common": [[pos_a, pos_b], ...], "reordered": bool}.
    """
    ma, mb = _load(a), _load(b)
    for m, p in ((ma, a), (mb, b)):
        if any("hash" not in e for e in m["episodes"]):
            raise ValueError(f"{p} has no episode hashes: run `gripstream hash {p}` first")
    la, lb = layout_of(ma["streams"]), layout_of(mb["streams"])
    streams = {
        "only_a": sorted(set(la) - set(lb)),
        "only_b": sorted(set(lb) - set(la)),
        "changed": sorted(n for n in set(la) & set(lb) if la[n] != lb[n]),
    }
    pos_b: dict[str, list[int]] = {}
    for i, e in enumerate(mb["episodes"]):
        pos_b.setdefault(e["hash"], []).append(i)
    common, only_a = [], []
    for i, e in enumerate(ma["episodes"]):
        lst = pos_b.get(e["hash"])
        if lst:
            common.append([i, lst.pop(0)])
        else:
            only_a.append(i)
    only_b = sorted(p for lst in pos_b.values() for p in lst)
    fa, fb = ma.get("fingerprint") or fingerprint(ma), mb.get("fingerprint") or fingerprint(mb)
    return {
        "same": fa == fb,
        "fingerprints": [fa, fb],
        "streams": streams,
        "only_a": only_a,
        "only_b": only_b,
        "common": common,
        "reordered": [j for _, j in common] != sorted(j for _, j in common),
    }


def blur_summary(op: dict[str, Any]) -> str:
    """One line for a `blur` lineage step."""
    what = " and ".join(w for w in ("faces", "people") if op.get(w)) or "nothing"
    models = ", ".join(m.get("name", "?") for m in (op.get("models") or {}).values())
    at = " at record time" if op.get("at") == "record" else ""
    return (
        f"{what}{at} ({models}): {op.get('frames', 0)} frames in {op.get('episodes', 0)} ep, "
        f"{op.get('chunks_blurred', 0)} chunks encoded again, "
        f"{op.get('chunks_copied', 0)} copied"
    )


def format_lineage(lineage: Iterable[dict[str, Any]], indent: int = 0) -> list[str]:
    """Readable lines for `gripstream log`, oldest first; merge inputs are nested."""
    lines = []
    pad = "  " * indent
    for op in lineage:
        name = op.get("op", "?")
        when = op.get("time", "")
        detail = ""
        if name == "pack":
            detail = f"from {op.get('source')} ({op.get('source_format')}), {op.get('episodes')} ep"
            o = op.get("options") or {}
            if o:
                detail += f", {o.get('profile')} {o.get('codec')} crf {o.get('crf')}"
                if o.get("min_psnr"):
                    detail += f", at least {o['min_psnr']:g} dB"
                if o.get("copy_video"):
                    counts = [c for v in (op.get("video") or {}).values() for c in v.items()]
                    copied = sum(n for what, n in counts if what == "copied")
                    detail += f", {copied} of {sum(n for _, n in counts)} videos copied"
        elif name == "append":
            detail = f"+{op.get('episodes')} ep from {op.get('source')}"
        elif name in ("subset", "split"):
            n = len(op.get("positions") or [])
            what = f"split {op.get('split')!r}" if name == "split" else "subset"
            detail = f"{what}: {n} ep of {op.get('source')} {short(op.get('source_fingerprint'))}"
            if op.get("filters"):
                detail += f" filters {op['filters']}"
            if op.get("streams"):
                detail += f" streams {op['streams']}"
        elif name == "merge":
            detail = f"{len(op.get('inputs') or op.get('sources') or [])} datasets"
        elif name == "hash":
            detail = "added content hashes"
        elif name == "blur":
            detail = blur_summary(op)
        lines.append(f"{pad}{when}  {name:<6} {detail}".rstrip())
        for inp in op.get("inputs") or []:
            lines.append(
                f"{pad}  input {inp.get('path')} {short(inp.get('fingerprint'))} "
                f"({inp.get('episodes')} ep):"
            )
            lines.extend(format_lineage(inp.get("lineage") or [], indent + 2))
    return lines

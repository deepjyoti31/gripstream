"""Push packed datasets to object storage and pull them back: S3, MinIO, GCS, Azure.

    gripstream push data/so101_gsx s3://lab-data/so101
    gripstream push data/so101_gsx s3://lab-data/so101 --endpoint http://minio.lab:9000
    gripstream pull gs://lab-data/so101 --out data/so101_gsx
    ds = GsxTorchDataset("s3://lab-data/so101", storage_options={"endpoint_url": ...})

The dataset folder is copied as is under the URL's prefix: the shards the manifest lists,
`manifest.json`, `norm_stats.json`, the sidecars (with the object masks in `masks/`) and any
other top-level files. Next to them the push keeps an index, `.gripstream-index.json`, with the
SHA-256, size and server ETag of every file it uploaded. A later push hashes the local files and
uploads only those whose content changed (an entry counts only while the server still reports the
ETag it recorded, so an object replaced by someone else is uploaded again). Pulls use the same
hashes to skip files already on disk and to check every download.

Order matters for readers that stream while a push runs: shards go first, then the sidecars,
then `manifest.json`, so a reader never sees a manifest that names a missing shard. Stale
shards (no longer in the manifest) are kept unless `delete=True`, and then removed last.

Large files go up in parts and an interrupted push resumes inside a file as well as between
files (see `gripstream.objstore.uploads`). Finished files are recorded in the remote index
and in `.gripstream/` inside the local dataset folder, so a push that is stopped at any point
re-sends nothing that already arrived.

Needs fsspec plus the store's own package: `pip install 'gripstream[s3]'` (s3fs, also for
MinIO), `'gripstream[gcs]'` (gcsfs) or `'gripstream[azure]'` (adlfs); `'gripstream[cloud]'`
installs all three. Credentials come from the usual places (AWS_* variables and
~/.aws, Google application default credentials, AZURE_STORAGE_* variables) or from
`storage_options`.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gripstream.objstore.uploads import DEFAULT_PART, SessionState, uploader_for
from gripstream.sidecars import MASKS_DIR

INDEX = ".gripstream-index.json"
STATE_DIR = ".gripstream"
OBJECT_PROTOCOLS = ("s3", "s3a", "gs", "gcs", "az", "abfs", "abfss")
_EXTRA = {"s3": "s3", "s3a": "s3", "gs": "gcs", "gcs": "gcs", "az": "azure", "abfs": "azure"}
_EXTRA["abfss"] = "azure"


def is_object_url(text: str) -> bool:
    """Whether `text` is a URL that `push` and `pull` send to object storage (not the Hub).

    Any fsspec URL except `hf://` and plain HTTP(S) counts, so `file://` and `memory://` work
    too (handy for tests and for a mounted network share).
    """
    if "://" not in text:
        return False
    scheme = text.split("://", 1)[0].lower()
    return scheme not in ("hf", "http", "https") and scheme.isidentifier()


def storage_options_for(
    url: str, storage_options: dict[str, Any] | None = None, endpoint: str | None = None
) -> dict[str, Any]:
    """fsspec options for `url`, with `endpoint` (MinIO and other S3-compatible servers,
    a GCS emulator, an Azure account host) put where that file system expects it."""
    opts = dict(storage_options or {})
    if endpoint:
        protocol = url.split("://", 1)[0].lower()
        if protocol in ("az", "abfs", "abfss"):
            opts.setdefault("account_host", endpoint.split("://", 1)[-1].rstrip("/"))
        else:
            opts.setdefault("endpoint_url", endpoint)
    return opts


class Target:
    """A dataset location in an object store: file system, bucket path and helpers."""

    def __init__(self, url: str, storage_options: dict[str, Any] | None = None) -> None:
        try:
            import fsspec
        except ImportError as e:  # pragma: no cover
            raise ImportError("object storage needs fsspec: pip install 'gripstream[cloud]'") from e
        self.url = url.rstrip("/")
        self.protocol = self.url.split("://", 1)[0].lower()
        try:
            self.fs = fsspec.filesystem(self.protocol, **(storage_options or {}))
        except ImportError as e:
            extra = _EXTRA.get(self.protocol, "cloud")
            raise ImportError(
                f"{self.protocol}:// needs another package: pip install 'gripstream[{extra}]'"
            ) from e
        self.root = self.fs._strip_protocol(self.url).rstrip("/")

    def path(self, rel: str) -> str:
        return f"{self.root}/{rel}"

    def rel(self, path: str) -> str:
        path = self.fs._strip_protocol(path)
        return path[len(self.root) + 1 :] if path.startswith(self.root + "/") else path

    def list(self) -> dict[str, dict[str, Any]]:
        """Every object under the dataset prefix: {relative path: fsspec info}."""
        self.fs.invalidate_cache(self.root)
        try:
            found = self.fs.find(self.root, detail=True, withdirs=False)
        except FileNotFoundError:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for path, info in found.items():
            if info.get("type", "file") != "file":
                continue
            rel = self.rel(path)
            if rel and not rel.endswith("/"):
                out[rel] = info
        return out

    def info(self, rel: str) -> dict[str, Any]:
        self.fs.invalidate_cache(self.path(rel))
        info: dict[str, Any] = self.fs.info(self.path(rel))
        return info

    def cat(self, rel: str, start: int | None = None, end: int | None = None) -> bytes:
        data: bytes = self.fs.cat_file(self.path(rel), start=start, end=end)
        return data

    def pipe(self, rel: str, data: bytes) -> None:
        self.fs.pipe_file(self.path(rel), data)

    def ensure_bucket(self) -> None:
        """Create the bucket (or local folder) when missing; ignore refusals (no rights)."""
        if self.protocol in ("file", "local"):
            self.fs.makedirs(self.root, exist_ok=True)
            return
        if self.protocol not in OBJECT_PROTOCOLS:
            return
        bucket = self.root.split("/", 1)[0]
        try:
            if not self.fs.exists(bucket):
                self.fs.mkdir(bucket)
        except (PermissionError, OSError):
            pass  # the push itself reports a missing or forbidden bucket


def etag_of(info: dict[str, Any]) -> str:
    """The server's version token of an object (ETag, GCS generation, or mtime)."""
    for k in ("ETag", "etag", "generation", "mtime", "LastModified", "last_modified", "created"):
        v = info.get(k)
        if v not in (None, ""):
            return str(v).strip('"')
    return ""


def _size_of(info: dict[str, Any]) -> int:
    return int(info.get("size") or info.get("Size") or 0)


class HashCache:
    """SHA-256 of a dataset's files, kept in `.gripstream/hashes.json` by size and mtime."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / STATE_DIR / "hashes.json"
        self._lock = threading.Lock()
        try:
            self.entries: dict[str, list[Any]] = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.entries = {}
        self.dirty = False

    def sha256(self, rel: str) -> str:
        st = (self.root / rel).stat()
        key = [st.st_size, st.st_mtime_ns]
        with self._lock:
            e = self.entries.get(rel)
            if e and e[:2] == key:
                return str(e[2])
        h = hashlib.sha256()
        with open(self.root / rel, "rb") as f:
            while block := f.read(1 << 22):
                h.update(block)
        digest = h.hexdigest()
        with self._lock:
            self.entries[rel] = [*key, digest]
            self.dirty = True
        return digest

    def save(self) -> None:
        if not self.dirty:
            return
        try:
            self.path.parent.mkdir(exist_ok=True)
            tmp = self.path.with_name(f".hashes.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(self.entries))
            os.replace(tmp, self.path)
            self.dirty = False
        except OSError:  # a read-only dataset folder: hashes are recomputed next time
            pass


def _state_name(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:16]


@dataclass
class PushResult:
    """What a push to object storage did (or, with dry_run, would do)."""

    url: str
    uploaded: list[str]
    unchanged: list[str]
    deleted: list[str]
    stale: list[str]
    bytes: int
    resumed_bytes: int = 0
    seconds: float = 0.0
    fingerprint: str | None = None
    errors: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _read_index(target: Target, listing: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if INDEX not in listing:
        return {}
    try:
        data = json.loads(target.cat(INDEX))
    except (OSError, ValueError):
        return {}
    files: dict[str, Any] = data.get("files", {})
    return files


def push(
    path: str | Path,
    url: str,
    *,
    delete: bool = False,
    dry_run: bool = False,
    jobs: int = 4,
    part_size: int = DEFAULT_PART,
    storage_options: dict[str, Any] | None = None,
    endpoint: str | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> PushResult:
    """Upload a packed dataset folder to `url` (s3://, gs://, az://, or any fsspec URL).

    Only files whose SHA-256 differs from what the last push recorded are uploaded. An
    interrupted push picks up where it stopped: finished files are skipped and a large file
    that was cut off continues from its last finished part.

    delete: remove objects under the prefix that the dataset no longer has (stale shards,
        dropped sidecars). Without it they are listed in `PushResult.stale` and left alone.
    dry_run: work out what would change; upload and delete nothing.
    jobs: files uploaded at once.
    part_size: bytes per part for large files (default 64 MiB, at least 5 MiB).
    endpoint: S3-compatible server such as MinIO (`http://host:9000`), a GCS emulator, or an
        Azure account host; same as `storage_options={"endpoint_url": ...}` for S3 and GCS.
    progress: called as progress(file, bytes_done_now, file_size) while uploading.
    """
    from gripstream.hub.core import dataset_files

    t0 = time.perf_counter()
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("format") != "gsx":
        raise ValueError(f"{root}: not a gripstream dataset")
    if manifest.get("in_progress"):
        raise ValueError(
            f"{root} is still being packed (in_progress); finish or resume the pack first"
        )
    files = dataset_files(root)
    target = Target(url, storage_options_for(url, storage_options, endpoint))
    listing = target.list()
    index = _read_index(target, listing)
    state_path = root / STATE_DIR / f"push-{_state_name(target.url)}.json"
    try:
        local_state: dict[str, Any] = json.loads(state_path.read_text())
    except (OSError, ValueError):
        local_state = {}
    hashes = HashCache(root)
    known: dict[str, dict[str, Any]] = {}  # files on the server whose content we know
    for source in (index, local_state):
        for rel, e in source.items():
            info = listing.get(rel)
            if (
                info is not None
                and e.get("etag") == etag_of(info)
                and _size_of(info) == e.get("size")
            ):
                known[rel] = e
    sha = dict(zip(files, _map(hashes.sha256, files, jobs), strict=True))
    hashes.save()
    sizes = {f: (root / f).stat().st_size for f in files}
    uploader = uploader_for(
        target.protocol,
        target.fs,
        part_size,
        SessionState(root / STATE_DIR / f"sessions-{_state_name(target.url)}.json"),
    )
    for f in files:  # on the server but not recorded (a push killed just after a file)
        info = listing.get(f)
        if f not in known and info is not None and _size_of(info) == sizes[f]:
            if uploader.matches(root / f, info):
                known[f] = {"sha256": sha[f], "size": sizes[f], "etag": etag_of(info)}
    changed = [f for f in files if known.get(f, {}).get("sha256") != sha[f]]
    unchanged = sorted(set(files) - set(changed))
    stale = sorted(r for r in listing if r not in sha and r != INDEX)
    total = sum(sizes[f] for f in changed)
    result = PushResult(
        target.url,
        changed,
        unchanged,
        stale if delete else [],
        [] if delete else stale,
        total,
        fingerprint=manifest.get("fingerprint"),
    )
    if dry_run:
        result.seconds = time.perf_counter() - t0
        return result
    if not changed and not (delete and stale):
        if any(index.get(f, {}).get("sha256") != sha[f] for f in files):
            _write_index(target, files, sha, sizes, known, manifest)  # index lagged behind
        result.seconds = time.perf_counter() - t0
        return result

    target.ensure_bucket()
    lock = threading.Lock()
    last_index = [time.monotonic()]

    def record(rel: str, resumed: int) -> None:
        info = target.info(rel)
        entry = {"sha256": sha[rel], "size": sizes[rel], "etag": etag_of(info)}
        with lock:
            known[rel] = entry
            local_state[rel] = entry
            result.resumed_bytes += resumed
            state_path.parent.mkdir(exist_ok=True)
            tmp = state_path.with_name(f".{state_path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(local_state))
            os.replace(tmp, state_path)
            due = time.monotonic() - last_index[0] > 10
            if due:
                last_index[0] = time.monotonic()
        if due:  # let a push from another machine resume too
            _write_index(target, files, sha, sizes, known, manifest)

    def send(rel: str) -> None:
        def on_bytes(n: int) -> None:
            if progress is not None:
                progress(rel, n, sizes[rel])

        resumed = uploader.upload(root / rel, target.path(rel), on_bytes)
        record(rel, resumed)

    shards = [f for f in changed if "/" in f]
    others = [f for f in changed if "/" not in f and f != "manifest.json"]
    try:
        for batch in (shards, others):
            list(_map(send, batch, jobs))
        if "manifest.json" in changed:
            send("manifest.json")
    finally:
        _write_index(target, files, sha, sizes, known, manifest)
    if delete and stale:
        target.fs.rm([target.path(r) for r in stale])
    try:
        state_path.unlink()
    except OSError:
        pass
    result.seconds = time.perf_counter() - t0
    return result


def _map(fn: Callable[[str], Any], items: list[str], jobs: int) -> list[Any]:
    if jobs <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="gsx-push") as pool:
        return list(pool.map(fn, items))


def _write_index(
    target: Target,
    files: list[str],
    sha: dict[str, str],
    sizes: dict[str, int],
    known: dict[str, dict[str, Any]],
    manifest: dict[str, Any],
) -> None:
    from gripstream import __version__

    entries = {f: dict(known[f]) for f in files if f in known and known[f]["sha256"] == sha[f]}
    doc = {
        "format": "gripstream-push-index",
        "version": 1,
        "gripstream": __version__,
        "name": manifest.get("name"),
        "fingerprint": manifest.get("fingerprint"),
        "complete": len(entries) == len(files),
        "files": entries,
    }
    target.pipe(INDEX, json.dumps(doc, indent=1, sort_keys=True).encode())


def remote_manifest(
    url: str, storage_options: dict[str, Any] | None = None, endpoint: str | None = None
) -> dict[str, Any]:
    """The manifest of a dataset in object storage, without downloading shards."""
    target = Target(url, storage_options_for(url, storage_options, endpoint))
    try:
        data: dict[str, Any] = json.loads(target.cat("manifest.json"))
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"{target.url}/manifest.json not found: is this a dataset pushed with "
            "`gripstream push`?"
        ) from e
    return data


def pull(
    url: str,
    out: str | Path,
    *,
    shards: bool = True,
    verify: bool = True,
    jobs: int = 4,
    storage_options: dict[str, Any] | None = None,
    endpoint: str | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    """Download a dataset from object storage into `out` (resumable, hash checked).

    Files already in `out` whose SHA-256 matches the push index are kept; a download that was
    cut off continues from the bytes already on disk. Each file is checked against the index
    after it arrives and `manifest.json` is written last, so `out` is never a dataset with
    missing shards. shards: False fetches only the manifest, stats and sidecars. verify:
    recompute every episode's content hash (no decode) and raise `OSError` on a mismatch.
    Returns the manifest.
    """
    target = Target(url, storage_options_for(url, storage_options, endpoint))
    listing = target.list()
    if "manifest.json" not in listing:
        raise FileNotFoundError(
            f"{target.url}/manifest.json not found: is this a dataset pushed with "
            "`gripstream push`?"
        )
    index = _read_index(target, listing)
    manifest_bytes = target.cat("manifest.json")
    manifest: dict[str, Any] = json.loads(manifest_bytes)
    files = sorted(
        r for r in listing if "/" not in r and not r.startswith(".") and r != "manifest.json"
    )
    files += sorted(r for r in listing if r.startswith(f"{MASKS_DIR}/") and r.endswith(".json"))
    if shards:
        files += [str(s["file"]) for s in manifest.get("shards", [])]
        missing = [f for f in files if f not in listing]
        if missing:
            raise FileNotFoundError(f"{target.url}: the manifest lists missing shards: {missing}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hashes = HashCache(out)

    def fetch(rel: str) -> None:
        dest = out / rel
        size = _size_of(listing[rel])
        want = index.get(rel, {}).get("sha256")
        if index.get(rel, {}).get("etag") not in (None, etag_of(listing[rel])):
            want = None  # the object changed after the push that indexed it
        if dest.is_file() and dest.stat().st_size == size:
            if want is None or hashes.sha256(rel) == want:
                if progress is not None:
                    progress(rel, size, size)
                return
        for attempt in range(2):
            _download(target, rel, dest, size, progress)
            if want is None or hashes.sha256(rel) == want:
                return
            dest.unlink()
            if attempt:
                raise OSError(f"{dest}: SHA-256 does not match the push index after download")

    try:
        list(_map(fetch, files, jobs))
    finally:
        hashes.save()
    tmp = out / f".manifest.{os.getpid()}.tmp"
    tmp.write_bytes(manifest_bytes)
    os.replace(tmp, out / "manifest.json")
    if shards and verify:
        from gripstream.versioning import verify_hashes

        problems, _ = verify_hashes(out)
        if problems:
            more = f" (and {len(problems) - 3} more)" if len(problems) > 3 else ""
            raise OSError(f"{out}: hash check failed: {'; '.join(problems[:3])}{more}")
    return manifest


def _download(
    target: Target,
    rel: str,
    dest: Path,
    size: int,
    progress: Callable[[str, int, int], None] | None,
    block: int = 16 << 20,
) -> None:
    """Copy one object to `dest` through `dest.part`, continuing a partial download."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    if progress is not None and have:
        progress(rel, have, size)
    with open(part, "ab") as f:
        while have < size:
            end = min(size, have + block)
            data = target.cat(rel, start=have, end=end)
            if len(data) != end - have:
                raise OSError(f"{target.path(rel)}: short read at byte {have}")
            f.write(data)
            have = end
            if progress is not None:
                progress(rel, len(data), size)
    os.replace(part, dest)

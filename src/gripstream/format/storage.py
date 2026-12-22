"""Where a packed dataset's bytes come from: a local folder, or a remote URL via fsspec.

`RemoteStore` reads shards with HTTP range requests (or the object-store equivalent) in
fixed-size blocks, keeps every fetched block in a sparse on-disk cache file per shard, and
reads a few blocks ahead in background threads. A warm cache is read with `os.pread`, like a
local dataset. The cache is shared by every process on the machine (DataLoader workers
included) and survives restarts; it is cleared when the remote `manifest.json` changes.

Remote URLs need `pip install 'gripstream[remote]'` (fsspec and aiohttp for http and https);
`s3://` also needs `s3fs` and `gs://` needs `gcsfs`. `hf://datasets/...` (Hugging Face Hub) needs
`pip install 'gripstream[hub]'`; its revision is pinned to a commit when the store opens (see
`gripstream.hub`).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

DEFAULT_BLOCK = 4 * 1024 * 1024
REMOTE_PREFIXES = ("http://", "https://", "s3://", "gs://", "gcs://", "az://", "abfs://", "hf://")


def is_remote(root: str | Path) -> bool:
    return isinstance(root, str) and "://" in root and not root.startswith("file://")


def default_cache_dir() -> Path:
    env = os.environ.get("GRIPSTREAM_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(Path.home(), ".cache")
    return Path(base) / "gripstream"


class LocalStore:
    """A dataset folder on a local or network file system."""

    remote = False

    def __init__(self, root: str | Path) -> None:
        if isinstance(root, str) and root.startswith("file://"):
            root = root[len("file://") :]
        self.root = Path(root)
        self.url = str(self.root)
        self._fds: dict[str, int] = {}
        self._pid = os.getpid()

    def read_bytes(self, rel: str) -> bytes:
        return (self.root / rel).read_bytes()

    def exists(self, rel: str) -> bool:
        return (self.root / rel).exists()

    def _fd(self, rel: str) -> int:
        if os.getpid() != self._pid:  # forked into a worker: reopen files
            self._fds, self._pid = {}, os.getpid()
        fd = self._fds.get(rel)
        if fd is None:
            fd = os.open(self.root / rel, os.O_RDONLY)
            self._fds[rel] = fd
        return fd

    def pread(self, rel: str, offset: int, length: int) -> bytes:
        return os.pread(self._fd(rel), length, offset)

    def size(self, rel: str) -> int:
        return (self.root / rel).stat().st_size

    def close(self) -> None:
        if os.getpid() == self._pid:
            for fd in self._fds.values():
                os.close(fd)
        self._fds = {}

    def __getstate__(self) -> dict[str, Any]:
        return {"root": self.root, "url": self.url}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.root, self.url = state["root"], state["url"]
        self._fds, self._pid = {}, os.getpid()


class _CachedFile:
    """One remote file mirrored into a sparse local file plus a one-byte-per-block bitmap."""

    def __init__(self, data_path: Path, size: int, block: int) -> None:
        self.size = size
        self.block = block
        self.num_blocks = max(1, -(-size // block))
        data_path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(data_path, os.O_RDWR | os.O_CREAT, 0o644)
        if os.fstat(self.fd).st_size != size:
            os.ftruncate(self.fd, size)
        bitmap = data_path.with_name(data_path.name + ".blocks")
        self.map_fd = os.open(bitmap, os.O_RDWR | os.O_CREAT, 0o644)
        if os.fstat(self.map_fd).st_size != self.num_blocks:
            os.ftruncate(self.map_fd, self.num_blocks)
        self.have: set[int] = set()

    def present(self, b: int) -> bool:
        if b in self.have:
            return True
        if os.pread(self.map_fd, 1, b) == b"\x01":  # another process fetched it
            self.have.add(b)
            return True
        return False

    def store(self, first: int, data: bytes) -> None:
        os.pwrite(self.fd, data, first * self.block)
        last = first + -(-len(data) // self.block)
        os.pwrite(self.map_fd, b"\x01" * (last - first), first)  # data first, then the flag
        self.have.update(range(first, last))

    def forget(self, first: int, last: int) -> None:
        os.pwrite(self.map_fd, b"\x00" * (last - first + 1), first)
        self.have.difference_update(range(first, last + 1))

    def close(self) -> None:
        os.close(self.fd)
        os.close(self.map_fd)


class RemoteStore:
    """A dataset at a URL, read through a block cache on local disk.

    block_size: bytes per range request and cache block (default 4 MB).
    readahead: blocks fetched in the background after each read (default 2); set 0 to turn
        it off.
    cache_dir: where cached blocks live (default `$GRIPSTREAM_CACHE` or ~/.cache/gripstream).
    storage_options: passed to `fsspec.filesystem` (credentials, endpoints, headers).
    """

    remote = True

    def __init__(
        self,
        url: str,
        cache_dir: str | Path | None = None,
        block_size: int = DEFAULT_BLOCK,
        readahead: int = 2,
        storage_options: dict[str, Any] | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.block_size = int(block_size)
        self.readahead = max(0, int(readahead))
        self.storage_options = dict(storage_options or {})
        key = hashlib.sha1(self.url.encode()).hexdigest()[:16]
        if self.url.startswith("hf://"):  # read one commit for the whole run, workers included
            from gripstream.hub import pin_url

            self.url = pin_url(self.url, self.storage_options)
        self.root = Path(cache_dir or default_cache_dir()) / key
        self.requests = 0  # range requests issued by this process (for tests and stats)
        self._init_runtime()
        self._check_manifest()

    def _init_runtime(self) -> None:
        self._fs: Any = None
        self._files: dict[str, _CachedFile] = {}
        self._inflight: dict[tuple[str, int], Future[None]] = {}
        self._lock = threading.Lock()
        self._pool: ThreadPoolExecutor | None = None
        self._pid = os.getpid()
        self._sizes: dict[str, int] = {}

    # -- plumbing ----------------------------------------------------------------------------

    @property
    def fs(self) -> Any:
        if os.getpid() != self._pid:
            self._init_runtime()
        if self._fs is None:
            protocol = self.url.split("://", 1)[0]
            if protocol == "hf":
                from gripstream.hub import HubFileSystem

                self._fs = HubFileSystem(**self.storage_options)
                return self._fs
            try:
                import fsspec
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "remote datasets need fsspec: pip install 'gripstream[remote]'"
                ) from e
            self._fs = fsspec.filesystem(protocol, **self.storage_options)
        return self._fs

    def _full(self, rel: str) -> str:
        return f"{self.url}/{rel}"

    def _fetch(self, rel: str, start: int, end: int) -> bytes:
        self.requests += 1
        data: bytes = self.fs.cat_file(self._full(rel), start=start, end=end)
        if len(data) != end - start:
            raise OSError(f"{self._full(rel)}: asked for {end - start} bytes, got {len(data)}")
        return data

    def _check_manifest(self) -> None:
        """Fetch the manifest; clear the cache if it no longer matches the remote dataset."""
        manifest = self.fs.cat_file(self._full("manifest.json"))
        cached = self.root / "manifest.json"
        if cached.exists() and cached.read_bytes() != manifest:
            shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        if not cached.exists():
            tmp = cached.with_name(f".manifest-{os.getpid()}.json")
            tmp.write_bytes(manifest)
            os.replace(tmp, cached)
        self._manifest = manifest
        for s in json.loads(manifest).get("shards", []):
            if "bytes" in s:
                self._sizes[s["file"]] = int(s["bytes"])

    # -- store API ---------------------------------------------------------------------------

    def read_bytes(self, rel: str) -> bytes:
        if rel == "manifest.json":
            return bytes(self._manifest)
        data: bytes = self.fs.cat_file(self._full(rel))
        return data

    def exists(self, rel: str) -> bool:
        return bool(self.fs.exists(self._full(rel)))

    def size(self, rel: str) -> int:
        n = self._sizes.get(rel)
        if n is None:
            n = int(self.fs.size(self._full(rel)))
            self._sizes[rel] = n
        return n

    def _file(self, rel: str) -> _CachedFile:
        if os.getpid() != self._pid:
            self._init_runtime()
        f = self._files.get(rel)
        if f is None:
            with self._lock:
                f = self._files.get(rel)
                if f is None:
                    f = _CachedFile(self.root / rel, self.size(rel), self.block_size)
                    self._files[rel] = f
        return f

    def _ensure(self, rel: str, f: _CachedFile, first: int, last: int) -> None:
        """Make blocks [first, last] present: wait for in-flight ones, fetch missing runs."""
        waits: list[Future[None]] = []
        missing: list[int] = []
        with self._lock:
            for b in range(first, last + 1):
                if f.present(b):
                    continue
                fut = self._inflight.get((rel, b))
                if fut is not None:
                    waits.append(fut)
                else:
                    missing.append(b)
        runs: list[tuple[int, int]] = []
        for b in missing:
            if runs and runs[-1][1] == b - 1:
                runs[-1] = (runs[-1][0], b)
            else:
                runs.append((b, b))
        for a, z in runs:
            self._fetch_run(rel, f, a, z)
        for fut in waits:
            fut.result()

    def _fetch_run(self, rel: str, f: _CachedFile, a: int, z: int) -> None:
        start = a * f.block
        end = min((z + 1) * f.block, f.size)
        f.store(a, self._fetch(rel, start, end))

    def _prefetch(self, rel: str, f: _CachedFile, after: int) -> None:
        if not self.readahead:
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gsx-readahead")
        with self._lock:
            for b in range(after + 1, min(after + 1 + self.readahead, f.num_blocks)):
                if (rel, b) in self._inflight or f.present(b):
                    continue
                fut: Future[None] = self._pool.submit(self._readahead_one, rel, f, b)
                self._inflight[(rel, b)] = fut

    def _readahead_one(self, rel: str, f: _CachedFile, b: int) -> None:
        try:
            if not f.present(b):
                self._fetch_run(rel, f, b, b)
        finally:
            with self._lock:
                self._inflight.pop((rel, b), None)

    def pread(self, rel: str, offset: int, length: int) -> bytes:
        f = self._file(rel)
        length = max(0, min(length, f.size - offset))
        if length == 0:
            return b""
        first, last = offset // f.block, (offset + length - 1) // f.block
        if not all(b in f.have for b in range(first, last + 1)):
            self._ensure(rel, f, first, last)
        self._prefetch(rel, f, last)
        return os.pread(f.fd, length, offset)

    def forget(self, rel: str, offset: int, length: int) -> None:
        """Drop the cached blocks that hold a range, so the next read fetches them again."""
        f = self._file(rel)
        if length > 0:
            with self._lock:
                f.forget(offset // f.block, (min(offset + length, f.size) - 1) // f.block)

    def warm(self, rel: str | None = None) -> None:
        """Fetch whole shards (all of them by default) into the cache."""
        names = [rel] if rel else list(self._sizes)
        for name in names:
            f = self._file(name)
            self._ensure(name, f, 0, f.num_blocks - 1)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        if os.getpid() == self._pid:
            for f in self._files.values():
                f.close()
        self._files = {}

    def __getstate__(self) -> dict[str, Any]:
        keep = ("url", "block_size", "readahead", "storage_options", "root", "_manifest")
        return {k: self.__dict__[k] for k in keep}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.requests = 0
        self._init_runtime()
        for s in json.loads(self._manifest).get("shards", []):
            if "bytes" in s:
                self._sizes[s["file"]] = int(s["bytes"])


Store = LocalStore | RemoteStore


def open_store(
    root: str | Path,
    cache_dir: str | Path | None = None,
    block_size: int = DEFAULT_BLOCK,
    readahead: int = 2,
    storage_options: dict[str, Any] | None = None,
) -> Store:
    if is_remote(root):
        return RemoteStore(str(root), cache_dir, block_size, readahead, storage_options)
    return LocalStore(root)

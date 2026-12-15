"""Resumable uploads of one file to an object store: S3 (and MinIO), GCS, Azure, any fsspec.

Each uploader sends a local file to a key in parts and, when a previous attempt was cut
short, sends only the parts that are not already on the server:

- S3 and S3-compatible servers (MinIO, Ceph, R2): a multipart upload. The unfinished upload
  is found again with `ListMultipartUploads`, its parts with `ListParts`, and a part counts as
  sent when its size and MD5 (the part's ETag) match the local bytes.
- Google Cloud Storage: a resumable upload session. Its URL is kept in a local state file
  (sessions last a week) and the server says how many bytes it holds.
- Azure Blob Storage: staged blocks. Uncommitted blocks stay on the server for a week; their
  ids carry the part number and MD5, so a resumed upload checks them without local state.
- Anything else fsspec can write (`file://`, `memory://`, ...): one `put_file` per file, so
  resuming happens per file.

Part boundaries depend only on the file size and `part_size`, so a resumed upload cuts the
file the same way as the first attempt.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

MiB = 1 << 20
DEFAULT_PART = 64 * MiB
MAX_PARTS = 10_000  # the S3 limit; Azure allows 50,000 blocks
_OCTET = "application/octet-stream"
_GCS_QUANTUM = 256 * 1024  # GCS chunks (all but the last) are multiples of 256 KiB

Progress = Callable[[int], None]


def part_size_for(size: int, part_size: int = DEFAULT_PART) -> int:
    """Part size for a file: `part_size`, raised (in whole MiB) to stay under 10,000 parts."""
    part = max(5 * MiB, int(part_size))
    if -(-size // part) > MAX_PARTS:
        part = -(-size // MAX_PARTS)
        part = -(-part // MiB) * MiB
    return part


def _parts(size: int, part: int) -> list[tuple[int, int]]:
    """(offset, length) of each part; an empty file is one empty part."""
    if size == 0:
        return [(0, 0)]
    return [(o, min(part, size - o)) for o in range(0, size, part)]


def _read(path: Path, offset: int, length: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read(length)


def _md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


class Uploader:
    """Sends a local file to `path` (a full fsspec path, without the protocol)."""

    def __init__(self, fs: Any, part_size: int = DEFAULT_PART) -> None:
        self.fs = fs
        self.part_size = int(part_size)

    def matches(self, local: Path, info: dict[str, Any]) -> bool:
        """Whether an object (its fsspec info) holds the local file's bytes, judged from the
        checksum the server reports. False when the server reports none we can check.

        This catches a file that arrived just before a push was killed, before the push
        could record it."""
        return False

    def upload(self, local: Path, path: str, on_bytes: Progress) -> int:
        """Upload; returns how many bytes were already on the server (not sent again)."""
        parent = path.rsplit("/", 1)[0]
        if parent != path:
            self.fs.makedirs(parent, exist_ok=True)  # file systems with real folders
        self.fs.put_file(str(local), path)
        on_bytes(local.stat().st_size)
        return 0


class S3Uploader(Uploader):
    """Multipart uploads through s3fs, resumed from the parts already on the server."""

    def _call(self, method: str, **kw: Any) -> Any:
        return self.fs.call_s3(method, **kw)

    def matches(self, local: Path, info: dict[str, Any]) -> bool:
        """Compare the ETag: the MD5 of a single-part object, or for a multipart one the MD5
        of the part MD5s plus "-N", which matches when the parts were cut as this uploader
        cuts them."""
        etag = str(info.get("ETag") or info.get("etag") or "").strip('"').lower()
        size = local.stat().st_size
        if not etag or int(info.get("size", -1)) != size:
            return False
        part = part_size_for(size, self.part_size)
        if "-" not in etag:
            return size <= part and _md5(local.read_bytes()) == etag
        digests = b"".join(
            hashlib.md5(_read(local, o, n), usedforsecurity=False).digest()
            for o, n in _parts(size, part)
        )
        count = -(-size // part)
        return f"{_md5(digests)}-{count}" == etag

    def upload(self, local: Path, path: str, on_bytes: Progress) -> int:
        bucket, key, _ = self.fs.split_path(path)
        size = local.stat().st_size
        part = part_size_for(size, self.part_size)
        if size <= part:  # one request; nothing to resume
            self._call("put_object", Bucket=bucket, Key=key, Body=local.read_bytes())
            on_bytes(size)
            return 0
        upload_id, done = self._find_upload(bucket, key, size, part)
        if upload_id is None:
            upload_id = self._call("create_multipart_upload", Bucket=bucket, Key=key)["UploadId"]
        etags: dict[int, str] = {}
        resumed = 0
        for n, (offset, length) in enumerate(_parts(size, part), start=1):
            data = _read(local, offset, length)
            have = done.get(n)
            if have is not None and have[0] == length and have[1] == _md5(data):
                etags[n] = have[2]
                resumed += length
                on_bytes(length)
                continue
            r = self._call(
                "upload_part",
                Bucket=bucket,
                Key=key,
                UploadId=upload_id,
                PartNumber=n,
                Body=data,
            )
            etags[n] = r["ETag"]
            on_bytes(length)
        self._call(
            "complete_multipart_upload",
            Bucket=bucket,
            Key=key,
            UploadId=upload_id,
            MultipartUpload={"Parts": [{"PartNumber": n, "ETag": e} for n, e in etags.items()]},
        )
        return resumed

    def _find_upload(
        self, bucket: str, key: str, size: int, part: int
    ) -> tuple[str | None, dict[int, tuple[int, str, str]]]:
        """An unfinished upload of `key` cut into the same parts, and its parts so far.

        Returns (upload id or None, {part number: (size, md5, etag)}). Unfinished uploads of
        the key that do not fit (another part size) are aborted, so they stop costing storage.
        """
        try:
            r = self._call("list_multipart_uploads", Bucket=bucket, Prefix=key)
        except Exception:  # some S3-compatible servers do not list uploads: start over
            return None, {}
        uploads = sorted(
            (u for u in r.get("Uploads", []) if u.get("Key") == key),
            key=lambda u: str(u.get("Initiated", "")),
            reverse=True,
        )
        expected = dict(enumerate((length for _, length in _parts(size, part)), start=1))
        chosen: str | None = None
        parts: dict[int, tuple[int, str, str]] = {}
        for u in uploads:
            uid = str(u["UploadId"])
            if chosen is None:
                found = self._list_parts(bucket, key, uid)
                if all(expected.get(n) == p[0] for n, p in found.items()):
                    chosen, parts = uid, found
                    continue
            self._call("abort_multipart_upload", Bucket=bucket, Key=key, UploadId=uid)
        return chosen, parts

    def _list_parts(self, bucket: str, key: str, upload_id: str) -> dict[int, tuple[int, str, str]]:
        out: dict[int, tuple[int, str, str]] = {}
        marker = 0
        while True:
            r = self._call(
                "list_parts",
                Bucket=bucket,
                Key=key,
                UploadId=upload_id,
                PartNumberMarker=marker,
            )
            for p in r.get("Parts", []):
                etag = str(p["ETag"])
                out[int(p["PartNumber"])] = (int(p["Size"]), etag.strip('"').lower(), etag)
            if not r.get("IsTruncated"):
                return out
            marker = int(r["NextPartNumberMarker"])


class SessionState:
    """Upload sessions that only the client can remember (GCS), in a small JSON file."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()

    def _load(self) -> dict[str, Any]:
        if self.path is None or not self.path.exists():
            return {}
        try:
            data: dict[str, Any] = json.loads(self.path.read_text())
            return data
        except (OSError, ValueError):
            return {}

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            entry: dict[str, Any] | None = self._load().get(key)
            return entry

    def set(self, key: str, value: dict[str, Any] | None) -> None:
        if self.path is None:
            return
        with self._lock:
            data = self._load()
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data, indent=1))
            os.replace(tmp, self.path)


class GCSUploader(Uploader):
    """Resumable upload sessions through gcsfs; the session URL is kept in `state`."""

    def matches(self, local: Path, info: dict[str, Any]) -> bool:
        md5 = info.get("md5Hash")
        if not md5 or int(info.get("size", -1)) != local.stat().st_size:
            return False
        return base64.b64decode(str(md5)).hex() == _md5(local.read_bytes())

    def __init__(
        self, fs: Any, part_size: int = DEFAULT_PART, state: SessionState | None = None
    ) -> None:
        super().__init__(fs, part_size)
        self.state = state or SessionState(None)

    def _sync(self, coro: Any) -> Any:
        from fsspec.asyn import sync

        return sync(self.fs.loop, lambda: coro)

    def _offset(self, location: str, size: int) -> int | None:
        """Bytes the session already holds (`size` when it finished), None when it is gone.

        This is the status query of the GCS resumable protocol: an empty PUT with
        `Content-Range: bytes */size`, answered by 308 and a `Range: bytes=0-N` header.
        """
        try:
            headers, text = self._sync(
                self.fs._call(
                    "PUT",
                    location,
                    headers={"Content-Range": f"bytes */{size}", "Content-Length": "0"},
                )
            )
        except (FileNotFoundError, OSError, ValueError):
            return None
        except Exception as e:  # gcsfs HttpError (410 Gone, 400 for a finished session)
            if type(e).__module__.startswith("gcsfs"):
                return None
            raise
        rng = headers.get("Range")
        if rng is not None:
            return int(str(rng).split("-")[1]) + 1
        if text:  # 200 or 201 with the object: the upload already finished
            try:
                done = json.loads(text)
            except ValueError:
                return None
            return size if int(done.get("size", -1)) == size else None
        return 0

    def upload(self, local: Path, path: str, on_bytes: Progress) -> int:
        from gcsfs.core import initiate_upload, upload_chunk

        bucket, key, _ = self.fs.split_path(path)
        size = local.stat().st_size
        chunk = max(_GCS_QUANTUM, part_size_for(size, self.part_size))
        chunk -= chunk % _GCS_QUANTUM
        if size <= chunk:
            self.fs.put_file(str(local), path)
            on_bytes(size)
            return 0
        skey = f"gs://{bucket}/{key}"
        mtime = local.stat().st_mtime_ns
        saved = self.state.get(skey)
        offset: int | None = None
        location = ""
        if saved and saved.get("size") == size and saved.get("mtime_ns") == mtime:
            location = str(saved["location"])
            offset = self._offset(location, size)
            if offset is not None and offset % _GCS_QUANTUM and offset != size:
                offset = None  # not on a chunk boundary: should not happen, start over
        if offset is None:
            location = self._sync(initiate_upload(self.fs, bucket, key))
            offset = 0
            self.state.set(skey, {"location": location, "size": size, "mtime_ns": mtime})
        resumed = offset
        on_bytes(offset)
        while offset < size:
            length = min(chunk, size - offset)
            data = _read(local, offset, length)
            self._sync(upload_chunk(self.fs, location, data, offset, size, _OCTET))
            offset += length
            on_bytes(length)
        self.state.set(skey, None)
        self.fs.invalidate_cache(path)
        return resumed


class AzureUploader(Uploader):
    """Staged blocks through adlfs; uncommitted blocks on the server are reused."""

    def _sync(self, coro: Any) -> Any:
        from fsspec.asyn import sync

        return sync(self.fs.loop, lambda: coro)

    @staticmethod
    def _block_id(n: int, md5: str) -> str:
        return base64.b64encode(f"gsx{n:06d}{md5}".encode()).decode()

    def upload(self, local: Path, path: str, on_bytes: Progress) -> int:
        from azure.storage.blob import BlobBlock

        container, blob, _ = self.fs.split_path(path)
        size = local.stat().st_size
        part = part_size_for(size, self.part_size)
        if size <= part:
            self.fs.put_file(str(local), path, overwrite=True)
            on_bytes(size)
            return 0
        client = self.fs.service_client.get_blob_client(container=container, blob=blob)

        async def staged() -> set[str]:
            try:
                _, uncommitted = await client.get_block_list("uncommitted")
            except Exception as e:  # no blob and no blocks yet
                if type(e).__name__ == "ResourceNotFoundError":
                    return set()
                raise
            return {b.id for b in uncommitted or []}

        have = self._sync(staged())
        ids: list[str] = []
        resumed = 0
        for n, (offset, length) in enumerate(_parts(size, part), start=1):
            data = _read(local, offset, length)
            bid = self._block_id(n, _md5(data))
            ids.append(bid)
            if bid in have:
                resumed += length
            else:
                self._sync(client.stage_block(block_id=bid, data=data, length=length))
            on_bytes(length)
        self._sync(client.commit_block_list([BlobBlock(block_id=b) for b in ids]))
        self.fs.invalidate_cache(path)
        return resumed


def uploader_for(
    protocol: str, fs: Any, part_size: int = DEFAULT_PART, state: SessionState | None = None
) -> Uploader:
    if protocol in ("s3", "s3a"):
        return S3Uploader(fs, part_size)
    if protocol in ("gs", "gcs"):
        return GCSUploader(fs, part_size, state)
    if protocol in ("az", "abfs", "abfss"):
        return AzureUploader(fs, part_size)
    return Uploader(fs, part_size)

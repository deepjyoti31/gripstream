"""M35 check: push packed datasets to a local MinIO server, pull them back, stream them.

    uv run python benchmarks/m35_object_store.py data/pusht_gsx data/aloha_sim_gsx \\
        --minio /path/to/minio

Starts a MinIO server on a free port (binary from --minio or PATH; build one with
`go install github.com/minio/minio@latest`), then for each dataset checks the M35 Done-when:

1. push to s3://gsx-check/<name> and pull back into a new folder: every file is
   byte-identical, every episode hash verifies and the fingerprint matches;
2. a second push uploads nothing (no PutObject or UploadPart request at all);
3. an interrupted push resumes: a child process pushes to a fresh prefix and is killed with
   SIGKILL halfway through the bytes; the next push sends no file that had already arrived,
   and continues an unfinished multipart upload from its last part;
4. streaming over s3:// (`GsxFrameDataset` with the MinIO endpoint) gives samples identical
   to the local folder.

Results go to `benchmarks/results/m35_object_store.json`; the exit code is 1 if a check fails.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
USER, SECRET = "gsxcheck", "gsxcheck-secret"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_minio(exe: str, data: Path) -> tuple[subprocess.Popen[bytes], str]:
    port, console = free_port(), free_port()
    env = dict(os.environ, MINIO_ROOT_USER=USER, MINIO_ROOT_PASSWORD=SECRET)
    proc = subprocess.Popen(
        [exe, "server", str(data), "--address", f"127.0.0.1:{port}"]
        + ["--console-address", f"127.0.0.1:{console}", "--quiet"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    import urllib.request

    for _ in range(200):
        try:
            urllib.request.urlopen(f"{url}/minio/health/live", timeout=1)
            return proc, url
        except OSError:
            time.sleep(0.1)
    proc.kill()
    raise RuntimeError("MinIO did not start")


def s3fs_for(endpoint: str) -> Any:
    import s3fs

    s3fs.S3FileSystem.clear_instance_cache()
    return s3fs.S3FileSystem(endpoint_url=endpoint)


class Counter:
    """Counts S3 write requests and the bytes they carry (wraps S3Uploader._call)."""

    def __init__(self) -> None:
        from gripstream.objstore import uploads

        self.up = uploads
        self.real = uploads.S3Uploader._call
        self.calls: dict[str, int] = {}
        self.bytes = 0
        counter = self

        def counted(self_: Any, method: str, **kw: Any) -> Any:
            counter.calls[method] = counter.calls.get(method, 0) + 1
            body = kw.get("Body")
            if isinstance(body, (bytes, bytearray)):
                counter.bytes += len(body)
            return counter.real(self_, method, **kw)

        uploads.S3Uploader._call = counted  # type: ignore[method-assign]

    def writes(self) -> int:
        return self.calls.get("put_object", 0) + self.calls.get("upload_part", 0)

    def close(self) -> None:
        self.up.S3Uploader._call = self.real  # type: ignore[method-assign]


CHILD = """
import os, signal, sys
from gripstream.objstore import push
done = [0]
half = int(sys.argv[4])
def progress(rel, n, size):
    done[0] += n
    if done[0] >= half:
        os.kill(os.getpid(), signal.SIGKILL)
push(sys.argv[1], sys.argv[2], endpoint=sys.argv[3], part_size=5 << 20, jobs=2, progress=progress)
"""


def same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if set(a) != set(b):
        return False
    for k, v in a.items():
        if isinstance(v, str):
            if v != b[k]:
                return False
        elif not np.array_equal(v, b[k]):
            return False
    return True


def check(path: Path, endpoint: str, work: Path, samples: int) -> dict[str, Any]:
    from gripstream.hub import dataset_files
    from gripstream.loader import GsxFrameDataset
    from gripstream.objstore import pull, push
    from gripstream.versioning import fingerprint, verify_hashes

    name = path.name
    files = dataset_files(path)
    manifest = json.loads((path / "manifest.json").read_text())
    total = sum((path / f).stat().st_size for f in files)
    res: dict[str, Any] = {
        "dataset": name,
        "episodes": manifest["num_episodes"],
        "frames": manifest["num_frames"],
        "files": len(files),
        "bytes": total,
        "largest_file": max((path / f).stat().st_size for f in files),
    }
    url = f"s3://gsx-check/{name}"
    fs = s3fs_for(endpoint)

    # 1. push and pull back
    t = time.perf_counter()
    r = push(path, url, endpoint=endpoint, part_size=5 << 20)
    res["push_seconds"] = round(time.perf_counter() - t, 2)
    res["push_uploaded"] = len(r.uploaded)
    out = work / f"{name}_pulled"
    t = time.perf_counter()
    pulled = pull(url, out, endpoint=endpoint)
    res["pull_seconds"] = round(time.perf_counter() - t, 2)
    problems, checked = verify_hashes(out)
    identical = all((out / f).read_bytes() == (path / f).read_bytes() for f in files)
    res["pull_identical_files"] = identical
    res["pull_hash_problems"] = len(problems)
    res["pull_fingerprint_equal"] = (
        fingerprint(pulled) == manifest["fingerprint"] == pulled["fingerprint"]
    )

    # 2. a second push uploads nothing
    counter = Counter()
    try:
        again = push(path, url, endpoint=endpoint, part_size=5 << 20)
    finally:
        counter.close()
    res["second_push_uploaded"] = len(again.uploaded)
    res["second_push_write_requests"] = counter.writes()

    # 3. interrupted push (SIGKILL halfway), then resume
    url2 = f"s3://gsx-check/{name}-resume"
    shutil.rmtree(path / ".gripstream", ignore_errors=True)  # no hash cache: a cold push
    child = subprocess.run(
        [sys.executable, "-c", CHILD, str(path), url2, endpoint, str(total // 2)],
        capture_output=True,
    )
    res["child_killed"] = child.returncode == -signal.SIGKILL
    fs.invalidate_cache()
    arrived = sorted(
        p.split(f"gsx-check/{name}-resume/", 1)[1]
        for p in fs.find(f"gsx-check/{name}-resume")
        if not p.endswith(".gripstream-index.json")
    )
    uploads = fs.call_s3("list_multipart_uploads", Bucket="gsx-check").get("Uploads", [])
    pending = [u for u in uploads if u["Key"].startswith(f"{name}-resume/")]
    parts_before = 0
    for u in pending:
        lp = fs.call_s3("list_parts", Bucket="gsx-check", Key=u["Key"], UploadId=u["UploadId"])
        parts_before += len(lp.get("Parts", []))
    res["files_arrived_before_kill"] = len(arrived)
    res["multipart_uploads_open_at_kill"] = len(pending)
    res["parts_on_server_at_kill"] = parts_before
    counter = Counter()
    try:
        t = time.perf_counter()
        r2 = push(path, url2, endpoint=endpoint, part_size=5 << 20)
        res["resume_seconds"] = round(time.perf_counter() - t, 2)
    finally:
        counter.close()
    resent = sorted(set(arrived) & set(r2.uploaded))
    res["resume_uploaded_files"] = len(r2.uploaded)
    res["resume_resent_finished_files"] = resent
    res["resume_resumed_bytes"] = r2.resumed_bytes
    res["resume_sent_bytes"] = counter.bytes
    res["resume_total_sent_le_remaining"] = counter.bytes <= total - sum(
        (path / f).stat().st_size for f in arrived
    )
    out2 = work / f"{name}_pulled_resume"
    pull(url2, out2, endpoint=endpoint)
    res["resume_pull_identical"] = all(
        (out2 / f).read_bytes() == (path / f).read_bytes() for f in files
    )
    left = fs.call_s3("list_multipart_uploads", Bucket="gsx-check").get("Uploads", [])
    res["multipart_uploads_left"] = len(left)

    # 4. streaming over s3:// equals the local folder
    kw: dict[str, Any] = {"chunk_len": 8}
    local = GsxFrameDataset(path, **kw)
    remote = GsxFrameDataset(
        url, storage_options={"endpoint_url": endpoint}, cache_dir=work / f"cache-{name}", **kw
    )
    rng = np.random.default_rng(0)
    picks = rng.choice(len(local), size=min(samples, len(local)), replace=False)
    t = time.perf_counter()
    mine = [local[int(i)] for i in picks]
    res["local_read_seconds"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    theirs = [remote[int(i)] for i in picks]
    res["stream_seconds_cold_cache"] = round(time.perf_counter() - t, 2)
    res["stream_samples_checked"] = len(picks)
    res["stream_identical"] = all(same(a, b) for a, b in zip(mine, theirs, strict=True))

    res["ok"] = bool(
        identical
        and not problems
        and checked == manifest["num_episodes"]
        and res["pull_fingerprint_equal"]
        and res["second_push_uploaded"] == 0
        and res["second_push_write_requests"] == 0
        and res["child_killed"]
        and not resent
        and res["resume_total_sent_le_remaining"]
        and res["resume_pull_identical"]
        and res["multipart_uploads_left"] == 0
        and res["stream_identical"]
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("datasets", nargs="+", type=Path)
    ap.add_argument("--minio", default=shutil.which("minio"), help="MinIO server binary.")
    ap.add_argument("--samples", type=int, default=300, help="Samples compared when streaming.")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "m35_object_store.json")
    args = ap.parse_args()
    if not args.minio:
        sys.exit("no MinIO binary: pass --minio or put minio on PATH")
    work = Path(tempfile.mkdtemp(prefix="gsx-m35-"))
    proc, endpoint = start_minio(args.minio, work / "minio")
    os.environ.update(AWS_ACCESS_KEY_ID=USER, AWS_SECRET_ACCESS_KEY=SECRET)
    version = subprocess.run([args.minio, "--version"], capture_output=True, text=True)
    results: dict[str, Any] = {"minio": version.stdout.splitlines()[0], "datasets": []}
    try:
        s3fs_for(endpoint).mkdir("gsx-check")
        for path in args.datasets:
            r = check(path.resolve(), endpoint, work, args.samples)
            results["datasets"].append(r)
            print(json.dumps(r, indent=1))
    finally:
        proc.terminate()
        proc.wait()
        shutil.rmtree(work, ignore_errors=True)
    results["ok"] = all(r["ok"] for r in results["datasets"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    print(f"{'PASS' if results['ok'] else 'FAIL'}: wrote {args.out}")
    sys.exit(0 if results["ok"] else 1)


if __name__ == "__main__":
    main()

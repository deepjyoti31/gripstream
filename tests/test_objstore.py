from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from gripstream.cli import app as cli_app
from gripstream.format import PackOptions, pack
from gripstream.hub import dataset_files
from gripstream.loader import GsxFrameDataset
from gripstream.objstore import INDEX, is_object_url, pull, push, storage_options_for
from gripstream.objstore import uploads as up
from gripstream.testing import make_episode
from gripstream.versioning import fingerprint, verify_hashes

pytest.importorskip("av")
pytest.importorskip("zstandard")
pytest.importorskip("fsspec")

BIG = 12 * up.MiB  # three 5 MiB parts


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    eps = [make_episode(i, num_frames=20 + 5 * i, fps=10.0, image_size=(32, 32)) for i in range(4)]
    out = tmp_path_factory.mktemp("obj") / "d"
    pack(eps, out, PackOptions(profile="random_access", shard_bytes=8000), name="d")
    (out / "labels.json").write_text(
        json.dumps({"format": "gsx-labels", "version": 1, "episodes": {}})
    )
    return out


@pytest.fixture
def copy(dataset: Path, tmp_path: Path) -> Path:
    dst = tmp_path / "d"
    shutil.copytree(dataset, dst)
    return dst


def _same(a: dict[str, Any], b: dict[str, Any]) -> None:
    assert set(a) == set(b)
    for k, v in a.items():
        if isinstance(v, str):
            assert v == b[k]
        else:
            np.testing.assert_array_equal(v, b[k], err_msg=k)


def _check_pulled(src: Path, out: Path) -> None:
    for f in dataset_files(src):
        assert (out / f).read_bytes() == (src / f).read_bytes(), f
    m = json.loads((out / "manifest.json").read_text())
    assert fingerprint(m) == json.loads((src / "manifest.json").read_text())["fingerprint"]
    problems, checked = verify_hashes(out)
    assert problems == [] and checked == m["num_episodes"]


def test_url_helpers() -> None:
    assert is_object_url("s3://b/p") and is_object_url("gs://b") and is_object_url("az://c/p")
    assert is_object_url("memory://x") and is_object_url("file:///tmp/x")
    assert not is_object_url("me/d") and not is_object_url("hf://datasets/me/d")
    assert not is_object_url("https://example.com/d")
    assert storage_options_for("s3://b", None, "http://localhost:9000") == {
        "endpoint_url": "http://localhost:9000"
    }
    assert storage_options_for("az://c", {"a": 1}, "https://acct.blob.core.windows.net") == {
        "a": 1,
        "account_host": "acct.blob.core.windows.net",
    }
    assert up.part_size_for(10, 1) == 5 * up.MiB
    assert up.part_size_for(100_000 * up.MiB) == 64 * up.MiB
    big = up.part_size_for(10**12)  # 1 TB: parts grow to stay under 10,000
    assert -(-(10**12) // big) <= up.MAX_PARTS and big % up.MiB == 0
    assert up._parts(0, 5) == [(0, 0)] and up._parts(11, 5) == [(0, 5), (5, 5), (10, 1)]


def test_push_pull_local_url(copy: Path, tmp_path: Path) -> None:
    """Round trip, unchanged re-push, sidecar change, stale shards, --delete (file://)."""
    url = f"file://{tmp_path / 'bucket' / 'd'}"
    dry = push(copy, url, dry_run=True)
    assert set(dry.uploaded) == set(dataset_files(copy)) and not (tmp_path / "bucket").exists()
    r = push(copy, url)
    assert set(r.uploaded) == set(dataset_files(copy)) and r.unchanged == []
    index = json.loads((tmp_path / "bucket" / "d" / INDEX).read_text())
    assert index["complete"] and set(index["files"]) == set(dataset_files(copy))

    again = push(copy, url)
    assert again.uploaded == [] and again.bytes == 0

    out = tmp_path / "pulled"
    m = pull(url, out)
    assert m["num_episodes"] == 4
    _check_pulled(copy, out)
    assert not (out / INDEX).exists()

    labels = json.loads((copy / "labels.json").read_text())
    labels["episodes"]["0"] = {"caption": "pick"}
    (copy / "labels.json").write_text(json.dumps(labels))
    r = push(copy, url)
    assert r.uploaded == ["labels.json"]

    # drop the last episode's shard from the dataset: the old shard is stale on the server
    manifest = json.loads((copy / "manifest.json").read_text())
    n = len(manifest["shards"]) - 1
    last = manifest["shards"].pop()
    manifest["episodes"] = [e for e in manifest["episodes"] if e["shard"] != n]
    manifest["num_episodes"] = len(manifest["episodes"])
    (copy / "manifest.json").write_text(json.dumps(manifest))
    (copy / last["file"]).unlink()
    r = push(copy, url)
    assert r.uploaded == ["manifest.json"] and r.stale == [last["file"]] and r.deleted == []
    assert (tmp_path / "bucket" / "d" / last["file"]).exists()
    r = push(copy, url, delete=True)
    assert r.uploaded == [] and r.deleted == [last["file"]]
    assert not (tmp_path / "bucket" / "d" / last["file"]).exists()

    # a pull into the old copy fetches only what changed
    calls: list[str] = []
    pull(url, out, progress=lambda f, n, s: calls.append(f), verify=False)
    assert (out / "manifest.json").read_bytes() == (copy / "manifest.json").read_bytes()


def test_masks_travel_with_the_dataset(copy: Path, tmp_path: Path) -> None:
    url = f"file://{tmp_path / 'bucket' / 'd'}"
    (copy / "masks").mkdir()
    for name in ("index.json", "0.json", ".0-x1.json"):  # the last is a save under way
        (copy / "masks" / name).write_text(json.dumps({"name": name}))
    r = push(copy, url)
    assert {"masks/index.json", "masks/0.json"} <= set(r.uploaded)
    assert "masks/.0-x1.json" not in r.uploaded
    for shards in (True, False):
        out = tmp_path / f"pulled-{shards}"
        pull(url, out, shards=shards)
        assert (out / "masks" / "0.json").read_bytes() == (copy / "masks/0.json").read_bytes()
        assert (out / "masks" / "index.json").exists() and (out / "shards").exists() == shards
    assert push(copy, url).uploaded == []


def test_pull_resumes_and_checks_hashes(copy: Path, tmp_path: Path) -> None:
    url = f"file://{tmp_path / 'bucket' / 'd'}"
    push(copy, url)
    out = tmp_path / "pulled"
    shard = json.loads((copy / "manifest.json").read_text())["shards"][0]["file"]
    data = (copy / shard).read_bytes()
    (out / "shards").mkdir(parents=True)
    (out / (shard + ".part")).write_bytes(data[:100])  # an interrupted download
    seen: dict[str, int] = {}

    def progress(f: str, n: int, size: int) -> None:
        seen[f] = seen.get(f, 0) + n

    pull(url, out, progress=progress)
    _check_pulled(copy, out)
    assert seen[shard] == len(data)  # 100 bytes counted as already there, the rest fetched

    # a damaged local file with the right size is fetched again (hash from the index)
    bad = bytearray((out / shard).read_bytes())
    bad[len(bad) // 2] ^= 0xFF
    (out / shard).write_bytes(bytes(bad))
    pull(url, out)
    assert (out / shard).read_bytes() == data

    with pytest.raises(FileNotFoundError, match="manifest.json"):
        pull(f"file://{tmp_path / 'nothing'}", tmp_path / "x")


def test_refuses_in_progress_and_non_datasets(copy: Path, tmp_path: Path) -> None:
    m = json.loads((copy / "manifest.json").read_text())
    m["in_progress"] = True
    (copy / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="in_progress"):
        push(copy, f"file://{tmp_path}/b")


# -- S3 through an in-process moto server -------------------------------------------------


@pytest.fixture(scope="module")
def s3_server() -> Iterator[str]:
    pytest.importorskip("s3fs")
    moto_server = pytest.importorskip("moto.server")
    old = {k: os.environ.get(k) for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")}
    os.environ["AWS_ACCESS_KEY_ID"] = "testing"
    os.environ["AWS_SECRET_ACCESS_KEY"] = "testing"
    server = moto_server.ThreadedMotoServer(ip_address="127.0.0.1", port=0)
    server.start()
    host, port = server.get_host_and_port()
    try:
        yield f"http://{host}:{port}"
    finally:
        server.stop()
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _s3fs(endpoint: str) -> Any:
    import s3fs

    s3fs.S3FileSystem.clear_instance_cache()
    return s3fs.S3FileSystem(endpoint_url=endpoint)


def test_s3_roundtrip_resume_and_stream(
    copy: Path, s3_server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Done-when for M35 against an S3 API: pull matches, a second push uploads nothing, an
    interrupted push resumes without re-sending finished files or parts, streaming matches."""
    (copy / "big.bin").write_bytes(np.random.default_rng(0).bytes(BIG))
    url = "s3://lab/datasets/d"
    calls: list[str] = []
    real = up.S3Uploader._call

    def flaky(self: up.S3Uploader, method: str, **kw: Any) -> Any:
        calls.append(method)
        if method == "upload_part" and calls.count("upload_part") == 3:
            raise ConnectionError("network dropped")
        return real(self, method, **kw)

    monkeypatch.setattr(up.S3Uploader, "_call", flaky)
    with pytest.raises(ConnectionError):
        push(copy, url, endpoint=s3_server, part_size=5 * up.MiB, jobs=2)
    shards = [s["file"] for s in json.loads((copy / "manifest.json").read_text())["shards"]]
    fs = _s3fs(s3_server)
    assert not fs.exists("lab/datasets/d/manifest.json")  # the manifest goes last
    assert all(fs.exists(f"lab/datasets/d/{s}") for s in shards)

    calls.clear()
    r = push(copy, url, endpoint=s3_server, part_size=5 * up.MiB)
    assert not set(shards) & set(r.uploaded)  # finished files are not sent again
    assert "big.bin" in r.uploaded and "manifest.json" in r.uploaded
    assert calls.count("upload_part") == 1  # parts 1 and 2 were already on the server
    assert r.resumed_bytes == 10 * up.MiB
    assert fs.cat_file("lab/datasets/d/big.bin") == (copy / "big.bin").read_bytes()
    assert fs.call_s3("list_multipart_uploads", Bucket="lab").get("Uploads", []) == []

    calls.clear()
    again = push(copy, url, endpoint=s3_server)
    assert again.uploaded == [] and "upload_part" not in calls and "put_object" not in calls

    out = tmp_path / "pulled"
    pull(url, out, endpoint=s3_server)
    _check_pulled(copy, out)

    local = GsxFrameDataset(copy, chunk_len=4)
    remote = GsxFrameDataset(
        url,
        chunk_len=4,
        storage_options={"endpoint_url": s3_server},
        cache_dir=tmp_path / "cache",
        block_size=4096,
    )
    for i in range(len(local)):
        _same(local[i], remote[i])


def test_s3_stale_upload_with_other_part_size_is_aborted(copy: Path, s3_server: str) -> None:
    (copy / "big.bin").write_bytes(np.random.default_rng(1).bytes(BIG))
    fs = _s3fs(s3_server)
    fs.mkdir("lab2")
    uid = fs.call_s3("create_multipart_upload", Bucket="lab2", Key="d/big.bin")["UploadId"]
    fs.call_s3(  # a 6 MiB part: does not fit 5 MiB parts, so it cannot be reused
        "upload_part", Bucket="lab2", Key="d/big.bin", UploadId=uid, PartNumber=1,
        Body=b"x" * (6 * up.MiB),
    )  # fmt: skip
    r = push(copy, "s3://lab2/d", endpoint=s3_server, part_size=5 * up.MiB)
    assert r.resumed_bytes == 0
    assert fs.cat_file("lab2/d/big.bin") == (copy / "big.bin").read_bytes()
    assert fs.call_s3("list_multipart_uploads", Bucket="lab2").get("Uploads", []) == []


def test_index_entry_ignored_when_object_replaced(copy: Path, s3_server: str) -> None:
    url = "s3://lab3/d"
    push(copy, url, endpoint=s3_server)
    fs = _s3fs(s3_server)
    fs.pipe_file("lab3/d/labels.json", b"{}")  # replaced behind gripstream's back
    r = push(copy, url, endpoint=s3_server)
    assert r.uploaded == ["labels.json"]
    assert fs.cat_file("lab3/d/labels.json") == (copy / "labels.json").read_bytes()


def test_unrecorded_objects_are_recognised_by_etag(copy: Path, s3_server: str) -> None:
    """Files that arrived before a push could record them (killed right after a file, or
    copied by another tool) are matched by their S3 ETag, multipart ones included."""
    (copy / "big.bin").write_bytes(np.random.default_rng(5).bytes(BIG))
    url = "s3://lab5/d"
    push(copy, url, endpoint=s3_server, part_size=5 * up.MiB)
    fs = _s3fs(s3_server)
    assert "-3" in fs.info("lab5/d/big.bin")["ETag"]  # a three-part upload
    fs.rm("lab5/d/.gripstream-index.json")
    shutil.rmtree(copy / ".gripstream")
    r = push(copy, url, endpoint=s3_server, part_size=5 * up.MiB)
    assert r.uploaded == [] and fs.exists("lab5/d/.gripstream-index.json")
    r = push(copy, url, endpoint=s3_server, part_size=6 * up.MiB)  # other parts: no match
    assert r.uploaded == []  # the index written above already vouches for the content


def test_cli(copy: Path, s3_server: str, tmp_path: Path) -> None:
    runner = CliRunner()
    url = "s3://lab4/d"
    r = runner.invoke(cli_app, ["push", str(copy), url, "--endpoint", s3_server, "--dry-run"])
    assert r.exit_code == 0, r.output
    assert "would upload" in r.output and "manifest.json" in r.output
    r = runner.invoke(cli_app, ["push", str(copy), url, "--endpoint", s3_server, "-j", "2"])
    assert r.exit_code == 0, r.output
    assert "pushed" in r.output
    r = runner.invoke(cli_app, ["push", str(copy), url, "--endpoint", s3_server])
    assert r.exit_code == 0 and "up to date" in r.output, r.output
    r = runner.invoke(cli_app, ["info", url, "--endpoint", s3_server])
    assert r.exit_code == 0 and "4 episodes" in r.output, r.output
    out = tmp_path / "pulled"
    r = runner.invoke(cli_app, ["pull", url, "--out", str(out), "--endpoint", s3_server])
    assert r.exit_code == 0 and "hashes of 4 episodes match" in r.output, r.output
    _check_pulled(copy, out)
    r = runner.invoke(cli_app, ["push", str(copy), url, "--create-pr"])
    assert r.exit_code == 1 and "only apply to the Hub" in r.output
    r = runner.invoke(cli_app, ["push", str(copy), "me/d", "--delete"])
    assert r.exit_code == 1 and "only apply to object storage" in r.output
    r = runner.invoke(cli_app, ["push", str(copy), url, "-S", "nokey"])
    assert r.exit_code == 1 and "KEY=VALUE" in r.output


def test_parse_storage_options() -> None:
    from gripstream.hub.cli import parse_storage_options

    assert parse_storage_options(["anon=true", "n=3", "x=1.5", "p=lab", "k=none"]) == {
        "anon": True,
        "n": 3,
        "x": 1.5,
        "p": "lab",
        "k": None,
    }


# -- GCS and Azure emulators (run when fake-gcs-server or azurite is on PATH) ---------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_port(port: int, proc: subprocess.Popen[bytes]) -> None:
    for _ in range(100):
        if proc.poll() is not None:
            pytest.skip("emulator exited")
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    pytest.skip("emulator did not start")


@pytest.fixture(scope="module")
def gcs_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    pytest.importorskip("gcsfs")
    exe = shutil.which("fake-gcs-server")
    if exe is None:
        pytest.skip("fake-gcs-server not installed")
    port = _free_port()
    data = tmp_path_factory.mktemp("gcs")
    cmd = [exe, "-scheme", "http", "-port", str(port), "-filesystem-root", str(data)]
    proc = subprocess.Popen(
        [*cmd, "-external-url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_port(port, proc)
        yield f"http://127.0.0.1:{port}"
    finally:
        proc.terminate()
        proc.wait()


def test_gcs_roundtrip_and_resume(
    copy: Path, gcs_server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gcsfs

    (copy / "big.bin").write_bytes(np.random.default_rng(2).bytes(BIG))
    gcsfs.GCSFileSystem.clear_instance_cache()
    opts = {"endpoint_url": gcs_server, "token": "anon", "project": "test"}
    fs = gcsfs.GCSFileSystem(**opts)
    fs.mkdir("lab")
    import gcsfs.core

    sent: list[int] = []
    real = gcsfs.core.upload_chunk
    drop = [True]

    async def flaky(fs_: Any, location: str, data: bytes, offset: int, *a: Any) -> Any:
        sent.append(offset)
        if len(sent) == 3 and drop[0]:
            raise ConnectionError("network dropped")
        return await real(fs_, location, data, offset, *a)

    monkeypatch.setattr(gcsfs.core, "upload_chunk", flaky)
    url = "gs://lab/d"
    with pytest.raises(ConnectionError):
        push(copy, url, storage_options=opts, part_size=5 * up.MiB, jobs=1)
    shards = [s["file"] for s in json.loads((copy / "manifest.json").read_text())["shards"]]
    sent.clear()
    drop[0] = False
    r = push(copy, url, storage_options=opts, part_size=5 * up.MiB)
    assert not set(shards) & set(r.uploaded) and "big.bin" in r.uploaded
    # fake-gcs-server does not answer the resumable status query (an empty PUT), so the
    # session restarts there; test_gcs_status_query covers the resume against GCS replies
    assert fs.cat_file("lab/d/big.bin") == (copy / "big.bin").read_bytes()
    assert push(copy, url, storage_options=opts).uploaded == []
    out = tmp_path / "pulled"
    pull(url, out, storage_options=opts)
    _check_pulled(copy, out)


def test_gcs_status_query(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resume inside a file from what GCS says it holds (308 + Range), as documented."""
    pytest.importorskip("gcsfs")
    import gcsfs.core

    local = tmp_path / "big.bin"
    local.write_bytes(np.random.default_rng(4).bytes(BIG))
    replies: list[Any] = []
    calls: list[tuple[str, dict[str, str]]] = []

    class FakeFS:
        loop: Any = None

        async def _call(self, method: str, location: str, headers: dict[str, str]) -> Any:
            calls.append((method, headers))
            r = replies.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        def split_path(self, path: str) -> tuple[str, str, None]:
            b, k = path.split("/", 1)
            return b, k, None

        def invalidate_cache(self, path: str) -> None:
            pass

    import fsspec.asyn

    fake = FakeFS()
    fake.loop = fsspec.asyn.get_loop()
    state = up.SessionState(tmp_path / "sessions.json")
    g = up.GCSUploader(fake, 5 * up.MiB, state)
    replies.append(({"Range": f"bytes=0-{10 * up.MiB - 1}"}, b""))
    assert g._offset("loc", BIG) == 10 * up.MiB
    assert calls[-1] == ("PUT", {"Content-Range": f"bytes */{BIG}", "Content-Length": "0"})
    replies.append(({}, b""))
    assert g._offset("loc", BIG) == 0
    replies.append(({}, json.dumps({"size": str(BIG)}).encode()))
    assert g._offset("loc", BIG) == BIG
    replies.append(FileNotFoundError("gone"))
    assert g._offset("loc", BIG) is None

    st = local.stat()
    state.set("gs://b/k", {"location": "loc", "size": BIG, "mtime_ns": st.st_mtime_ns})
    sent: list[int] = []

    async def chunk(fs_: Any, location: str, data: bytes, offset: int, *a: Any) -> None:
        assert location == "loc"
        sent.append(offset)

    monkeypatch.setattr(gcsfs.core, "upload_chunk", chunk)
    replies.append(({"Range": f"bytes=0-{10 * up.MiB - 1}"}, b""))
    done: list[int] = []
    resumed = g.upload(local, "b/k", done.append)
    assert resumed == 10 * up.MiB and sent == [10 * up.MiB] and sum(done) == BIG
    assert state.get("gs://b/k") is None  # the finished session is forgotten


@pytest.fixture(scope="module")
def azure_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    pytest.importorskip("adlfs")
    exe = shutil.which("azurite-blob")
    if exe is None:
        pytest.skip("azurite not installed")
    port = _free_port()
    data = tmp_path_factory.mktemp("azurite")
    args = ["--blobHost", "127.0.0.1", "--blobPort", str(port), "-l", str(data)]
    proc = subprocess.Popen(
        [exe, *args, "--skipApiVersionCheck"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_port(port, proc)
        key = (  # Azurite's published development key
            "Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/"
            "K1SZFPTOtr/KBHBeksoGMGw=="
        )
        yield (
            "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;"
            f"AccountKey={key};BlobEndpoint=http://127.0.0.1:{port}/devstoreaccount1;"
        )
    finally:
        proc.terminate()
        proc.wait()


def test_azure_roundtrip_and_resume(
    copy: Path, azure_server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import adlfs

    (copy / "big.bin").write_bytes(np.random.default_rng(3).bytes(BIG))
    adlfs.AzureBlobFileSystem.clear_instance_cache()
    opts = {"connection_string": azure_server}
    fs = adlfs.AzureBlobFileSystem(**opts)
    fs.mkdir("lab")
    staged: list[str] = []
    real = up.AzureUploader._sync

    def flaky(self: up.AzureUploader, coro: Any) -> Any:
        name = getattr(coro, "__qualname__", "")
        if "stage_block" in name:
            staged.append(name)
            if len(staged) == 3:
                coro.close()
                raise ConnectionError("network dropped")
        return real(self, coro)

    monkeypatch.setattr(up.AzureUploader, "_sync", flaky)
    url = "az://lab/d"
    with pytest.raises(ConnectionError):
        push(copy, url, storage_options=opts, part_size=5 * up.MiB, jobs=1)
    staged.clear()
    r = push(copy, url, storage_options=opts, part_size=5 * up.MiB)
    assert r.resumed_bytes == 10 * up.MiB and len(staged) == 1
    assert push(copy, url, storage_options=opts).uploaded == []
    out = tmp_path / "pulled"
    pull(url, out, storage_options=opts)
    _check_pulled(copy, out)

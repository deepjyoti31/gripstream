from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from gripstream.cli import app as cli_app
from gripstream.format import PackOptions, pack
from gripstream.hub import CARD_MARKER, HubPath, dataset_files, pull, push, remote_manifest
from gripstream.loader import GsxFrameDataset
from gripstream.testing import make_episode
from gripstream.testing.hub_fake import FakeHub, serve_fake_hub

pytest.importorskip("huggingface_hub")
pytest.importorskip("av")
pytest.importorskip("zstandard")

TOKEN = "hf_test_token"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    eps = [make_episode(i, num_frames=20 + 5 * i, fps=10.0, image_size=(32, 32)) for i in range(4)]
    out = tmp_path_factory.mktemp("hub") / "d"
    pack(eps, out, PackOptions(profile="random_access", shard_bytes=4000), name="d")
    (out / "labels.json").write_text(
        json.dumps({"format": "gsx-labels", "version": 1, "episodes": {}})
    )
    return out


@pytest.fixture
def hub() -> Any:
    with serve_fake_hub(token=TOKEN) as h:
        yield h


def _files(h: FakeHub, repo: str, rev: str = "main") -> dict[str, bytes]:
    r = h.repos[("dataset", repo)]
    return r.commits[r.resolve(rev) or ""]


def _same(a: dict[str, Any], b: dict[str, Any]) -> None:
    assert set(a) == set(b)
    for k, v in a.items():
        if isinstance(v, str):
            assert v == b[k], k
        else:
            np.testing.assert_array_equal(v, b[k], err_msg=k)


def test_hub_path_parsing() -> None:
    p = HubPath.parse("hf://datasets/me/d@v1.0/sub/dir")
    assert (p.repo_type, p.repo_id, p.revision, p.path) == ("dataset", "me/d", "v1.0", "sub/dir")
    assert p.url() == "hf://datasets/me/d@v1.0/sub/dir"
    assert HubPath.parse("me/d").repo_type == "dataset"
    assert HubPath.parse("hf://models/me/m").repo_type == "model"
    pr = HubPath.parse("hf://datasets/me/d@refs/pr/3/x")
    assert pr.revision == "refs/pr/3" and pr.path == "x"
    br = HubPath.parse("me/d@my%2Fbranch")
    assert br.revision == "my/branch" and br.url() == "hf://datasets/me/d@my%2Fbranch"
    assert HubPath.parse("hf://datasets/me/d").join("shards/a.gsx").path == "shards/a.gsx"
    for bad in ("hf://me/d", "hf://spaces/me/s", "justname", "hf://datasets/me"):
        with pytest.raises(ValueError):
            HubPath.parse(bad)


def test_dataset_files(dataset: Path, tmp_path: Path) -> None:
    files = dataset_files(dataset)
    shards = json.loads((dataset / "manifest.json").read_text())["shards"]
    assert len(shards) > 1
    assert files[:3] == ["labels.json", "manifest.json", "norm_stats.json"]
    assert files[3:] == [s["file"] for s in shards]
    copy = tmp_path / "c"
    shutil.copytree(dataset, copy)
    (copy / ".labels-tmp.json").write_text("{}")  # hidden temp files are not uploaded
    (copy / "shards" / "shard-09999.gsx").write_bytes(b"left by a crash")  # not in the manifest
    assert dataset_files(copy) == files
    (copy / "shards" / "shard-00000.gsx").unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        dataset_files(copy)


def test_push_pull_stream_roundtrip(dataset: Path, hub: FakeHub, tmp_path: Path) -> None:
    r = push(dataset, "me/d", private=True, token=TOKEN, endpoint=hub.url)
    files = _files(hub, "me/d")
    assert set(r.uploaded) == set(dataset_files(dataset)) | {"README.md"}
    for f in dataset_files(dataset):
        assert files[f] == (dataset / f).read_bytes(), f
    card = files["README.md"].decode()
    assert CARD_MARKER in card and "hf://datasets/me/d" in card and "viewer: false" in card
    assert r.commit == hub.repos[("dataset", "me/d")].branches["main"]
    assert hub.repos[("dataset", "me/d")].private

    # private: no token, no access
    with pytest.raises(FileNotFoundError, match="private"):
        remote_manifest("me/d", token=False, endpoint=hub.url)
    m, commit = remote_manifest("hf://datasets/me/d", token=TOKEN, endpoint=hub.url)
    assert m["fingerprint"] == json.loads((dataset / "manifest.json").read_text())["fingerprint"]
    assert commit == r.commit

    out = tmp_path / "pulled"
    pm = pull("me/d", out, token=TOKEN, endpoint=hub.url)
    assert pm["num_episodes"] == 4
    for f in dataset_files(dataset):
        assert (out / f).read_bytes() == (dataset / f).read_bytes(), f
    from gripstream.versioning import verify_hashes

    assert verify_hashes(out) == ([], 4)

    opts = {"endpoint": hub.url, "token": TOKEN}
    local = GsxFrameDataset(dataset, chunk_len=4)
    remote = GsxFrameDataset(
        "hf://datasets/me/d",
        chunk_len=4,
        storage_options=opts,
        cache_dir=tmp_path / "cache",
        block_size=4096,
    )
    assert remote.ds.url == f"hf://datasets/me/d@{r.commit}"  # pinned to the commit
    for i in range(len(local)):
        _same(local[i], remote[i])
    assert hub.requests["range"] > 0


def test_repush_skips_unchanged_and_deletes_stale_shards(
    dataset: Path, hub: FakeHub, tmp_path: Path
) -> None:
    first = push(dataset, "me/d", token=TOKEN, endpoint=hub.url)
    commits = len(hub.repos[("dataset", "me/d")].log)
    again = push(dataset, "me/d", token=TOKEN, endpoint=hub.url)
    assert again.commit == first.commit
    assert len(hub.repos[("dataset", "me/d")].log) == commits  # no empty commit
    assert again.uploaded == [] and again.bytes == 0
    assert set(again.unchanged) == set(first.uploaded)  # shards compared by sha256 (LFS)

    # only what changed is uploaded: a new sidecar is one small commit
    (dataset / "notes.json").write_text("{}")
    try:
        third = push(dataset, "me/d", token=TOKEN, endpoint=hub.url)
    finally:
        (dataset / "notes.json").unlink()
    assert third.uploaded == ["notes.json"] and third.commit != first.commit
    commits = len(hub.repos[("dataset", "me/d")].log)

    # repack into fewer shards: the old shard files go in the same commit
    smaller = tmp_path / "d2"
    eps = [make_episode(i, num_frames=20, fps=10.0, image_size=(32, 32)) for i in range(2)]
    pack(eps, smaller, PackOptions(profile="random_access"), name="d")
    dry = push(smaller, "me/d", token=TOKEN, endpoint=hub.url, dry_run=True)
    assert dry.commit is None and dry.deleted
    assert len(hub.repos[("dataset", "me/d")].log) == commits  # dry run changed nothing
    r = push(smaller, "me/d", token=TOKEN, endpoint=hub.url)
    files = _files(hub, "me/d")
    assert sorted(f for f in files if f.startswith("shards/")) == ["shards/shard-00000.gsx"]
    assert set(r.deleted) == {f for f in dry.deleted}
    assert "labels.json" in files  # sidecars that are gone locally are kept on the Hub
    assert "manifest.json" in r.uploaded and "norm_stats.json" in r.uploaded

    # a stream opened before a new push keeps reading its own commit
    old = GsxFrameDataset(
        f"hf://datasets/me/d@{first.commit}",
        storage_options={"endpoint": hub.url, "token": TOKEN},
        cache_dir=tmp_path / "cache",
    )
    assert old.ds.num_episodes == 4


def test_card_policy_branch_and_folder(dataset: Path, hub: FakeHub, tmp_path: Path) -> None:
    push(dataset, "me/d", token=TOKEN, endpoint=hub.url)
    repo = hub.repos[("dataset", "me/d")]
    # a README written by someone else is kept by default and replaced with card="always"
    sha = repo.commit(repo.branches["main"], {**_files(hub, "me/d"), "README.md": b"# mine"}, "x")
    repo.branches["main"] = sha
    push(dataset, "me/d", token=TOKEN, endpoint=hub.url, commit_message="again")
    assert _files(hub, "me/d")["README.md"] == b"# mine"
    push(dataset, "me/d", token=TOKEN, endpoint=hub.url, card="always")
    assert CARD_MARKER.encode() in _files(hub, "me/d")["README.md"]
    # a local README.md is uploaded as is
    copy = tmp_path / "c"
    shutil.copytree(dataset, copy)
    (copy / "README.md").write_text("# local card")
    push(copy, "me/d", token=TOKEN, endpoint=hub.url)
    assert _files(hub, "me/d")["README.md"] == b"# local card"

    # a branch and a folder inside the repo
    r = push(dataset, "me/d", token=TOKEN, endpoint=hub.url, revision="v2", path_in_repo="sub/ds")
    assert r.url == "hf://datasets/me/d@v2/sub/ds"
    assert "sub/ds/manifest.json" in _files(hub, "me/d", "v2")
    assert "sub/ds/manifest.json" not in _files(hub, "me/d", "main")
    out = tmp_path / "pulled"
    pull("me/d", out, revision="v2", path_in_repo="sub/ds", token=TOKEN, endpoint=hub.url)
    assert (out / "manifest.json").exists() and not (out / "sub").exists()
    ds = GsxFrameDataset(
        r.url, storage_options={"endpoint": hub.url, "token": TOKEN}, cache_dir=tmp_path / "c2"
    )
    assert ds.ds.num_episodes == 4


def test_pull_metadata_only_and_errors(dataset: Path, hub: FakeHub, tmp_path: Path) -> None:
    push(dataset, "me/d", token=TOKEN, endpoint=hub.url)
    meta = tmp_path / "meta"
    pull("me/d", meta, shards=False, token=TOKEN, endpoint=hub.url)
    assert (meta / "manifest.json").exists() and not (meta / "shards").exists()
    with pytest.raises(Exception, match="404|not found|Repository"):
        pull("me/missing", tmp_path / "x", token=TOKEN, endpoint=hub.url)
    unfinished = tmp_path / "u"
    shutil.copytree(dataset, unfinished)
    m = json.loads((unfinished / "manifest.json").read_text())
    m["in_progress"] = True
    (unfinished / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="still being packed"):
        push(unfinished, "me/d", token=TOKEN, endpoint=hub.url)
    with pytest.raises(ValueError, match="card"):
        push(dataset, "me/d", token=TOKEN, endpoint=hub.url, card="sometimes")


def test_cli(dataset: Path, hub: FakeHub, tmp_path: Path) -> None:
    runner = CliRunner()
    common = ["--token", TOKEN, "--endpoint", hub.url]
    r = runner.invoke(cli_app, ["push", str(dataset), "me/cli", "--dry-run", *common])
    assert r.exit_code == 0, r.output
    assert "would upload" in r.output and "manifest.json" in r.output
    assert ("dataset", "me/cli") not in hub.repos
    r = runner.invoke(cli_app, ["push", str(dataset), "me/cli", "--private", *common])
    assert r.exit_code == 0, r.output
    assert "pushed" in r.output and "hf://datasets/me/cli" in r.output
    r = runner.invoke(cli_app, ["push", str(dataset), "me/cli", *common])
    assert r.exit_code == 0 and "up to date" in r.output, r.output
    r = runner.invoke(cli_app, ["info", "hf://datasets/me/cli", *common])
    assert r.exit_code == 0, r.output
    assert "4 episodes" in r.output and "observation.state" in r.output
    out = tmp_path / "o"
    r = runner.invoke(cli_app, ["pull", "me/cli", "-o", str(out), *common])
    assert r.exit_code == 0, r.output
    assert "hashes of 4 episodes match" in r.output
    r = runner.invoke(cli_app, ["info", "hf://datasets/me/none", *common])
    assert r.exit_code == 1 and "no such dataset repo" in r.output
    r = runner.invoke(cli_app, ["info", str(out)])
    assert r.exit_code == 0 and "4 episodes" in r.output, r.output


def _corrupt(root: Path) -> None:
    shard = sorted((root / "shards").iterdir())[0]
    data = bytearray(shard.read_bytes())
    data[len(data) // 2] ^= 0xFF
    shard.write_bytes(bytes(data))


def test_pull_resume_and_hash_check(
    dataset: Path, hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gripstream.versioning import verify_hashes

    push(dataset, "me/d", token=TOKEN, endpoint=hub.url)
    out = tmp_path / "o"
    pull("me/d", out, token=TOKEN, endpoint=hub.url)
    gets = hub.requests["get"]
    pull("me/d", out, token=TOKEN, endpoint=hub.url)  # complete already: nothing downloaded
    assert hub.requests["get"] == gets

    # a partial download: one shard missing, one damaged; pulling again repairs both
    shards = sorted((out / "shards").iterdir())
    shards[-1].unlink()
    _corrupt(out)
    assert verify_hashes(out)[0]
    pull("me/d", out, token=TOKEN, endpoint=hub.url)
    assert verify_hashes(out) == ([], 4)

    # damage the download cannot fix: the hash check reports it
    import huggingface_hub

    def broken(*args: Any, local_dir: Path, **kwargs: Any) -> None:
        for s in json.loads((local_dir / "manifest.json").read_text())["shards"]:
            f = local_dir / s["file"]
            if not f.exists():
                shutil.copy(dataset / s["file"], f)
                _corrupt(local_dir)

    _corrupt(out)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", broken)
    with pytest.raises(OSError, match="hash check failed: episode"):
        pull("me/d", out, token=TOKEN, endpoint=hub.url)
    pull("me/d", out, token=TOKEN, endpoint=hub.url, verify=False)


def _with_masks_and_embeddings(root: Path) -> set[str]:
    """Sidecars that are not JSON at the top of the folder; returns what a push must send."""
    np.savez(root / "embeddings.npz", vectors=np.ones((2, 3), np.float16))
    (root / "masks").mkdir()
    (root / "masks" / "index.json").write_text('{"format": "gsx-masks", "version": 1}')
    (root / "masks" / "0.json").write_text('{"format": "gsx-masks-episode", "version": 1}')
    (root / "masks" / ".0-x1.json").write_text("half a save")
    (root / "notes [1].txt").write_text("brackets mean something in patterns")
    return {"embeddings.npz", "masks/index.json", "masks/0.json", "notes [1].txt"}


def test_a_pull_brings_back_every_file_of_a_push(
    dataset: Path, hub: FakeHub, tmp_path: Path
) -> None:
    src = tmp_path / "src"
    shutil.copytree(dataset, src)
    extra = _with_masks_and_embeddings(src)
    auth = {"token": TOKEN, "endpoint": hub.url}
    r = push(src, "me/d", **auth)
    assert extra <= set(r.uploaded) and "masks/.0-x1.json" not in r.uploaded
    push(src, "me/d", path_in_repo="nested/other", **auth)  # a second dataset in the repo
    for folder, out in (("", tmp_path / "top"), ("nested/other", tmp_path / "nested")):
        pull("me/d", out, path_in_repo=folder, **auth)
        for f in dataset_files(src):
            assert (out / f).read_bytes() == (src / f).read_bytes(), f
        assert sorted(dataset_files(out)) == sorted([*dataset_files(src), "README.md"])
    assert not (tmp_path / "top" / "nested").exists()
    meta = tmp_path / "meta"
    pull("me/d", meta, shards=False, **auth)
    assert all((meta / f).exists() for f in extra) and not (meta / "shards").exists()
    for repo_folder in ("nested", "nope"):
        with pytest.raises(FileNotFoundError, match="no manifest.json under"):
            pull("me/d", tmp_path / "x", path_in_repo=repo_folder, **auth)

"""Hugging Face Hub: push packed datasets to a dataset repo, pull them back, stream them.

    gripstream push data/so101_gsx you/so101-gsx --private
    gripstream pull you/so101-gsx --out data/so101_gsx
    ds = GsxTorchDataset("hf://datasets/you/so101-gsx", chunk_len=50)   # no download

A pushed repo holds the dataset folder as is: `manifest.json`, `norm_stats.json`, the sidecars
(`annotations.json`, `quality.json`, `labels.json`), the shards the manifest lists and a
dataset card (`README.md`). One push is one commit; shards the manifest no longer lists are
deleted in the same commit, and files whose content did not change are not uploaded again.

Streaming (`hf://datasets/<namespace>/<name>[@revision][/folder]`) goes through the same
block cache as other remote datasets (`gripstream.format.storage.RemoteStore`). The revision
is resolved to a commit when the dataset is opened, so a training run never mixes two
versions, and blocks are fetched with ranged GETs on the Hub's file endpoint (which
redirects to its CDN). Private repos need a token: `token=` (or `storage_options={"token":
...}` for streaming), `HF_TOKEN`, or `hf auth login`.

Needs `pip install 'gripstream[hub]'` (`huggingface_hub`).
"""

from __future__ import annotations

import glob
import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote, unquote

from gripstream.sidecars import MASKS_DIR

CARD_MARKER = "<!-- gripstream:card -->"
_SHA = re.compile(r"^[0-9a-f]{40}$")
_TYPES = {"datasets": "dataset", "models": "model"}


def _hub() -> Any:
    try:
        import huggingface_hub
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "the Hugging Face Hub needs huggingface_hub: pip install 'gripstream[hub]'"
        ) from e
    return huggingface_hub


def _hub_utils() -> Any:
    import importlib

    _hub()
    return importlib.import_module("huggingface_hub.utils")


def _library() -> dict[str, str]:
    from gripstream import __version__

    return {"library_name": "gripstream", "library_version": __version__}


@dataclass(frozen=True)
class HubPath:
    """A location on the Hub: repo type and id, revision (None: main) and a path in the repo."""

    repo_type: str
    repo_id: str
    revision: str | None = None
    path: str = ""

    @classmethod
    def parse(cls, text: str, default_type: str = "dataset") -> HubPath:
        """Parse `hf://datasets/ns/name@rev/folder`, `datasets/ns/name` or `ns/name`.

        A URL with the `hf://` scheme must name its repo type (`datasets/` or `models/`); a bare
        `ns/name` is a `default_type` repo. The revision follows `@` and may be a branch, a tag,
        a commit or `refs/pr/N`; a branch with a slash is written URL-encoded (`my%2Fbranch`).
        """
        s = text.strip()
        url = s.startswith("hf://")
        if url:
            s = s[len("hf://") :]
        parts = [p for p in s.split("/") if p]
        if parts and parts[0] in _TYPES:
            repo_type = _TYPES[parts.pop(0)]
        elif parts and parts[0] in ("spaces", "buckets"):
            raise ValueError(f"{text}: only dataset and model repos can hold gripstream datasets")
        elif url:
            raise ValueError(
                f"{text}: name the repo type, e.g. hf://datasets/{'/'.join(parts[:2]) or 'ns/name'}"
            )
        else:
            repo_type = default_type
        if len(parts) < 2:
            raise ValueError(f"{text}: expected a repo id like namespace/name")
        ns, name = parts[0], parts[1]
        rest = parts[2:]
        revision = None
        if "@" in name:
            name, revision = name.split("@", 1)
            if revision in ("refs",) and len(rest) >= 2 and rest[0] in ("pr", "convert"):
                revision = f"refs/{rest[0]}/{rest[1]}"
                rest = rest[2:]
            revision = unquote(revision) or None
        if not ns or not name:
            raise ValueError(f"{text}: expected a repo id like namespace/name")
        return cls(repo_type, f"{ns}/{name}", revision, "/".join(rest))

    @property
    def type_prefix(self) -> str:
        return "datasets/" if self.repo_type == "dataset" else ""

    def url(self) -> str:
        """The `hf://` URL of this location."""
        rev = f"@{quote(self.revision, safe='')}" if self.revision else ""
        if self.revision and self.revision.startswith("refs/"):
            rev = f"@{self.revision}"
        tail = f"/{self.path}" if self.path else ""
        kind = "datasets" if self.repo_type == "dataset" else "models"
        return f"hf://{kind}/{self.repo_id}{rev}{tail}"

    def join(self, rel: str) -> HubPath:
        path = str(PurePosixPath(self.path, rel)) if self.path else rel
        return HubPath(self.repo_type, self.repo_id, self.revision, path)


class HubFileSystem:
    """The few file-system calls `RemoteStore` makes, for `hf://` URLs.

    Reads are plain HTTP GETs (ranged when asked) on the Hub's file endpoint, at the revision
    in the URL. `token` and `endpoint` default to the Hub client's own (HF_TOKEN, the saved
    login, HF_ENDPOINT).
    """

    def __init__(
        self, token: str | bool | None = None, endpoint: str | None = None, timeout: float = 60
    ) -> None:
        self.token = token
        self.endpoint = endpoint
        self.timeout = timeout

    def _file_url(self, hp: HubPath) -> str:
        hub = _hub()
        url: str = hub.hf_hub_url(
            hp.repo_id,
            hp.path,
            repo_type=hp.repo_type,
            revision=hp.revision,
            endpoint=self.endpoint,
        )
        return url

    def _headers(self) -> dict[str, str]:
        utils = _hub_utils()
        headers: dict[str, str] = utils.build_hf_headers(token=self.token, **_library())
        return headers

    def cat_file(self, url: str, start: int | None = None, end: int | None = None) -> bytes:
        utils = _hub_utils()
        hp = HubPath.parse(url)
        headers = self._headers()
        ranged = start is not None or end is not None
        lo = start or 0
        if ranged:
            if end is not None and end <= lo:
                return b""
            headers["Range"] = f"bytes={lo}-{'' if end is None else end - 1}"
        r = utils.http_backoff("GET", self._file_url(hp), headers=headers, timeout=self.timeout)
        utils.hf_raise_for_status(r)
        data: bytes = r.content
        if ranged and r.status_code == 200:  # the server ignored the range
            data = data[lo : end if end is not None else None]
        return data

    def metadata(self, url: str) -> Any:
        """`huggingface_hub.HfFileMetadata` of a file (size, commit, etag)."""
        hub = _hub()
        return hub.get_hf_file_metadata(
            self._file_url(HubPath.parse(url)),
            token=self.token,
            timeout=self.timeout,
            endpoint=self.endpoint,
            **_library(),
        )

    def exists(self, url: str) -> bool:
        from huggingface_hub.errors import EntryNotFoundError

        try:
            self.metadata(url)
        except EntryNotFoundError:
            return False
        return True

    def size(self, url: str) -> int:
        size = self.metadata(url).size
        if size is None:
            raise OSError(f"{url}: the Hub did not report a size")
        return int(size)


def _manifest_metadata(fs: HubFileSystem, hp: HubPath) -> Any:
    """Metadata of a dataset's manifest.json, with plain errors when it is not there."""
    from huggingface_hub import errors

    target = hp.join("manifest.json")
    try:
        return fs.metadata(target.url())
    except errors.GatedRepoError as e:
        raise PermissionError(
            f"{hp.repo_id} is gated: accept its terms on the Hub and use a token"
        ) from e
    except errors.RepositoryNotFoundError as e:
        raise FileNotFoundError(
            f"{hp.repo_id}: no such {hp.repo_type} repo, or it is private and the token "
            "(HF_TOKEN or `hf auth login`) cannot read it"
        ) from e
    except errors.RevisionNotFoundError as e:
        raise FileNotFoundError(f"{hp.repo_id} has no revision {hp.revision!r}") from e
    except errors.EntryNotFoundError as e:
        raise FileNotFoundError(
            f"{target.url()} not found: is this a dataset pushed with `gripstream push`?"
        ) from e


def pin_url(url: str, storage_options: dict[str, Any] | None = None) -> str:
    """The `hf://` URL with its revision resolved to the current commit of that revision."""
    hp = HubPath.parse(url)
    if hp.revision and _SHA.match(hp.revision):
        return hp.url()
    opts = dict(storage_options or {})
    fs = HubFileSystem(token=opts.get("token"), endpoint=opts.get("endpoint"))
    meta = _manifest_metadata(fs, hp)
    commit = getattr(meta, "commit_hash", None)
    if not commit:
        return hp.url()
    return HubPath(hp.repo_type, hp.repo_id, commit, hp.path).url()


# -- dataset card ---------------------------------------------------------------------------


def dataset_card(manifest: dict[str, Any], repo_id: str, path_in_repo: str = "") -> str:
    """A README.md for the Hub page of a packed dataset."""
    from gripstream import __version__
    from gripstream.format.writer import human_bytes

    hp = HubPath("dataset", repo_id, None, path_in_repo)
    rows = []
    for name, s in manifest["streams"].items():
        shape = "x".join(str(d) for d in s["shape"]) or "scalar"
        rows.append(f"| `{name}` | {s['kind']} | {shape} | {s['dtype']} | {s['rate_hz']:.2f} |")
    tasks = manifest.get("tasks") or []
    task_lines = "\n".join(f"- {t}" for t in tasks[:20])
    if len(tasks) > 20:
        task_lines += f"\n- ... and {len(tasks) - 20} more"
    pack = manifest.get("pack", {})
    video = f"{pack.get('codec', 'h264')} ({pack.get('profile', 'compact')} profile)"
    if pack.get("copy_video"):
        video = f"the video of the source where it could be copied, else {video}"
    folder = f" --path-in-repo {path_in_repo}" if path_in_repo else ""
    lines = [
        "---",
        "tags:",
        "- gripstream",
        "- robotics",
        "task_categories:",
        "- robotics",
        "viewer: false",
        "---",
        CARD_MARKER,
        f"# {manifest['name']}",
        "",
        f"A robot learning dataset packed with gripstream {__version__}: "
        f"{manifest['num_episodes']} episodes, "
        f"{manifest['num_frames']} frames, {human_bytes(manifest.get('total_bytes', 0))} in "
        f"{len(manifest.get('shards', []))} shard(s). Cameras are {video}; "
        "state and action are lossless.",
        "",
        "| Stream | Kind | Shape | Dtype | Rate (Hz) |",
        "| --- | --- | --- | --- | --- |",
        *rows,
        "",
    ]
    if task_lines:
        lines += ["Tasks:", "", task_lines, ""]
    lines += [
        "## Use it",
        "",
        "```bash",
        "pip install 'gripstream[hub,video,compress,torch]'",
        f"gripstream pull {repo_id}{folder} --out {manifest['name']}   # or stream it:",
        "```",
        "",
        "```python",
        "from gripstream.loader import GsxTorchDataset",
        "",
        f'ds = GsxTorchDataset("{hp.url()}", chunk_len=16)',
        "```",
        "",
        f"Fingerprint: `{manifest.get('fingerprint', 'n/a')}`",
        "",
    ]
    return "\n".join(lines)


# -- push and pull --------------------------------------------------------------------------


def dataset_files(root: str | Path) -> list[str]:
    """The files of a packed dataset that a push uploads, relative to `root`.

    Every top-level file that is not hidden (manifest, norm stats, sidecars, README.md), the
    object masks in `masks/` and the shards the manifest lists. Shard files the manifest does not
    list (left by an interrupted pack) and caches are not uploaded.
    """
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    files = sorted(
        p.name
        for p in root.iterdir()
        if p.is_file() and not p.name.startswith(".") and not p.name.endswith((".tmp", "~"))
    )
    if (root / MASKS_DIR).is_dir():
        files += sorted(
            f"{MASKS_DIR}/{p.name}"
            for p in (root / MASKS_DIR).glob("*.json")
            if not p.name.startswith(".")
        )
    shards = [str(s["file"]) for s in manifest.get("shards", [])]
    missing = [s for s in shards if not (root / s).is_file()]
    if missing:
        raise FileNotFoundError(f"{root}: the manifest lists shards that are missing: {missing}")
    return files + shards


@dataclass
class PushResult:
    """What a push did."""

    repo_id: str
    revision: str | None
    commit: str | None
    commit_url: str | None
    uploaded: list[str]
    deleted: list[str]
    bytes: int
    url: str
    unchanged: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _join(prefix: str, rel: str) -> str:
    return f"{prefix.strip('/')}/{rel}" if prefix.strip("/") else rel


def push(
    path: str | Path,
    repo_id: str,
    *,
    private: bool | None = None,
    revision: str | None = None,
    path_in_repo: str = "",
    commit_message: str | None = None,
    token: str | bool | None = None,
    endpoint: str | None = None,
    card: str = "auto",
    create_pr: bool = False,
    dry_run: bool = False,
    api: Any = None,
) -> PushResult:
    """Upload a packed dataset folder to a Hugging Face dataset repo as one commit.

    private: visibility when the repo is created (existing repos keep theirs).
    revision: branch to commit to (created from main when missing); default main.
    path_in_repo: folder inside the repo (default: the repo root).
    card: "auto" uploads a local README.md if there is one, otherwise writes a generated card
        unless the repo already has a README that gripstream did not write; "always" writes
        the generated card; "never" leaves README.md alone.
    dry_run: list what would be uploaded and deleted without changing the repo.
    """
    hub = _hub()
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("format") != "gsx":
        raise ValueError(f"{root}: not a gripstream dataset")
    if manifest.get("in_progress"):
        raise ValueError(
            f"{root} is still being packed (in_progress); finish or resume the pack first"
        )
    if card not in ("auto", "always", "never"):
        raise ValueError("card must be auto, always or never")
    files = dataset_files(root)
    prefix = path_in_repo.strip("/")
    api = api or hub.HfApi(token=token, endpoint=endpoint, **_library())
    if not dry_run:
        api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
        if revision and revision != "main":
            api.create_branch(repo_id, branch=revision, repo_type="dataset", exist_ok=True)
    from huggingface_hub.errors import (
        EntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    tree: dict[str, Any] = {}
    try:
        for e in api.list_repo_tree(
            repo_id,
            path_in_repo=prefix or None,
            recursive=True,
            repo_type="dataset",
            revision=revision,
        ):
            if hasattr(e, "blob_id"):  # a file, not a folder
                tree[e.path] = e
    except RepositoryNotFoundError:
        if not dry_run:
            raise
    except (RevisionNotFoundError, EntryNotFoundError):
        pass
    remote = set(tree)
    card_path = _join(prefix, "README.md")
    card_bytes: bytes | None = None
    if "README.md" not in files and card != "never":
        write = card == "always" or card_path not in remote
        if not write and card == "auto":
            existing = Path(
                api.hf_hub_download(repo_id, card_path, repo_type="dataset", revision=revision)
            ).read_text(errors="replace")
            write = CARD_MARKER in existing
        if write:
            card_bytes = dataset_card(manifest, repo_id, prefix).encode()
    shard_dir = _join(prefix, "shards/")
    local = {_join(prefix, f) for f in files}
    deleted = sorted(f for f in remote if f.startswith(shard_dir) and f not in local)
    changed = [f for f in files if not _same_as_remote(root / f, tree.get(_join(prefix, f)))]
    unchanged = sorted(_join(prefix, f) for f in set(files) - set(changed))
    if card_bytes is not None and _same_as_remote(card_bytes, tree.get(card_path)):
        unchanged.append(card_path)
        card_bytes = None
    uploaded = [_join(prefix, f) for f in changed] + ([card_path] if card_bytes else [])
    total = sum((root / f).stat().st_size for f in changed) + len(card_bytes or b"")
    hp = HubPath("dataset", repo_id, revision if revision not in (None, "main") else None, prefix)
    if dry_run:
        return PushResult(
            repo_id, revision, None, None, uploaded, deleted, total, hp.url(), unchanged
        )
    if not uploaded and not deleted:  # the repo already holds this dataset: no empty commit
        head = api.repo_info(repo_id, repo_type="dataset", revision=revision or "main").sha
        return PushResult(repo_id, revision, head, None, [], [], 0, hp.url(), unchanged)
    ops: list[Any] = [
        hub.CommitOperationAdd(path_in_repo=_join(prefix, f), path_or_fileobj=str(root / f))
        for f in changed
    ]
    if card_bytes:
        ops.append(hub.CommitOperationAdd(path_in_repo=card_path, path_or_fileobj=card_bytes))
    ops += [hub.CommitOperationDelete(path_in_repo=f) for f in deleted]
    msg = commit_message or (
        f"gripstream: {manifest['name']}, {manifest['num_episodes']} episodes "
        f"(fingerprint {str(manifest.get('fingerprint', ''))[:12]})"
    )
    info = api.create_commit(
        repo_id,
        ops,
        commit_message=msg,
        repo_type="dataset",
        revision=revision,
        create_pr=create_pr,
    )
    return PushResult(
        repo_id,
        revision,
        getattr(info, "oid", None),
        getattr(info, "commit_url", None),
        uploaded,
        deleted,
        total,
        hp.url(),
        unchanged,
    )


def _same_as_remote(local: Path | bytes, entry: Any) -> bool:
    """Whether a local file (or bytes) has the content of a Hub file entry (`RepoFile`)."""
    if entry is None:
        return False
    data_size = len(local) if isinstance(local, bytes) else local.stat().st_size
    if entry.size is not None and int(entry.size) != data_size:
        return False
    lfs = getattr(entry, "lfs", None)
    if lfs is not None:  # large files: the Hub keeps their sha256
        return _digest(local, hashlib.sha256()) == str(lfs.sha256)
    git = hashlib.sha1()  # small files: compare the git blob id
    git.update(f"blob {data_size}\0".encode())
    return _digest(local, git) == str(entry.blob_id)


def _digest(local: Path | bytes, h: Any) -> str:
    if isinstance(local, bytes):
        h.update(local)
    else:
        with open(local, "rb") as f:
            while block := f.read(1 << 22):
                h.update(block)
    return str(h.hexdigest())


def pull(
    repo_id: str,
    out: str | Path,
    *,
    revision: str | None = None,
    path_in_repo: str = "",
    shards: bool = True,
    verify: bool = True,
    token: str | bool | None = None,
    endpoint: str | None = None,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Download a pushed dataset into `out` (resumable; files already there are kept): everything
    `push` uploads, which is what `dataset_files` lists.

    shards: False downloads only the manifest, norm stats, sidecars and card, for a look
        before a full download (stream the shards with `hf://` instead).
    verify: recompute every episode's content hash from the downloaded shards (no decode, so
        it is fast). Shards that fail are downloaded once more; if they still fail, raise
        `OSError`.
    Running `pull` again after an interruption downloads only the missing files. (With
    `path_in_repo` the resume works for an interrupted pull; a finished one downloads again.)
    Returns the manifest.
    """
    hub = _hub()
    out = Path(out)
    prefix = path_in_repo.strip("/")
    api = hub.HfApi(token=token, endpoint=endpoint, **_library())
    patterns = _pull_patterns(api, repo_id, prefix, revision, shards)
    stage = out / ".hub-download" if prefix else out

    def download() -> dict[str, Any]:
        hub.snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=revision,
            local_dir=stage,
            allow_patterns=patterns,
            token=token,
            endpoint=endpoint,
            max_workers=max_workers,
            **_library(),
        )
        if prefix:  # move the dataset folder up to `out`
            src = stage / prefix
            if not (src / "manifest.json").exists():
                raise FileNotFoundError(f"{repo_id}: no manifest.json under {prefix!r}")
            for item in src.iterdir():
                dest = out / item.name
                if item.is_dir() and dest.is_dir():  # shards/: merge, keep what is there
                    for f in item.iterdir():
                        shutil.move(str(f), str(dest / f.name))
                    continue
                if dest.is_dir():
                    shutil.rmtree(dest)
                elif dest.exists():
                    dest.unlink()
                shutil.move(str(item), str(dest))
            shutil.rmtree(stage, ignore_errors=True)
        mpath = out / "manifest.json"
        if not mpath.exists():
            raise FileNotFoundError(f"{repo_id}: no manifest.json; is it a gripstream dataset?")
        manifest: dict[str, Any] = json.loads(mpath.read_text())
        if shards:
            for s in manifest.get("shards", []):
                f = out / s["file"]
                if not f.is_file() or ("bytes" in s and f.stat().st_size != int(s["bytes"])):
                    raise OSError(f"{f}: missing or wrong size after download")
        return manifest

    manifest = download()
    if shards and verify:
        bad, problems = _bad_shards(out, manifest)
        if bad:  # damaged local copies the download kept: fetch those shards again
            for i in bad:
                (out / manifest["shards"][i]["file"]).unlink(missing_ok=True)
            manifest = download()
            bad, problems = _bad_shards(out, manifest)
        if problems:
            more = f" (and {len(problems) - 3} more)" if len(problems) > 3 else ""
            raise OSError(f"{out}: hash check failed: {'; '.join(problems[:3])}{more}")
    return manifest


def _pull_patterns(
    api: Any, repo_id: str, prefix: str, revision: str | None, shards: bool
) -> list[str]:
    """What to download of a dataset folder in a repo. The files at its top are named one by one,
    because `*` matches `/` too and would take in datasets in the folders below."""
    from huggingface_hub.errors import EntryNotFoundError

    base = f"{prefix}/" if prefix else ""
    try:
        tree = api.list_repo_tree(
            repo_id, path_in_repo=prefix or None, repo_type="dataset", revision=revision
        )
        top = [e.path[len(base) :] for e in tree if hasattr(e, "blob_id")]  # files, not folders
    except EntryNotFoundError:
        top = []
    if "manifest.json" not in top:
        where = f" under {prefix!r}" if prefix else "; is it a gripstream dataset?"
        raise FileNotFoundError(f"{repo_id}: no manifest.json{where}")
    names = [glob.escape(name) for name in top if not name.startswith(".")]
    folders = [f"{MASKS_DIR}/*", *(["shards/*"] if shards else [])]
    return [glob.escape(base) + name for name in names + folders]


def _bad_shards(root: Path, manifest: dict[str, Any]) -> tuple[set[int], list[str]]:
    """(indices of shards holding an episode whose hash fails, all problems)."""
    from gripstream.versioning import verify_hashes

    problems, _ = verify_hashes(root)
    bad = set()
    for p in problems:
        m = re.match(r"episode (\d+)", p)
        if m:
            bad.add(int(manifest["episodes"][int(m.group(1))]["shard"]))
    return bad, problems


def remote_manifest(
    url_or_repo: str, token: str | bool | None = None, endpoint: str | None = None
) -> tuple[dict[str, Any], str | None]:
    """(manifest, commit) of a dataset on the Hub, without downloading shards."""
    hp = HubPath.parse(url_or_repo)
    fs = HubFileSystem(token=token, endpoint=endpoint)
    target = hp.join("manifest.json")
    meta = _manifest_metadata(fs, hp)
    commit = getattr(meta, "commit_hash", None)
    if commit:
        target = HubPath(hp.repo_type, hp.repo_id, commit, target.path)
    return json.loads(fs.cat_file(target.url())), commit

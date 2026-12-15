"""`gripstream push`, `pull` and `info hf://...` (registered in gripstream.cli).

`push` and `pull` go to the Hugging Face Hub for a repo id, and to object storage
(`gripstream.objstore`) for an s3://, gs://, az:// or other fsspec URL.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

console = Console()

TokenOpt = typer.Option(
    None,
    "--token",
    envvar="HF_TOKEN",
    show_envvar=False,
    help="Hugging Face token (default: HF_TOKEN or the token saved by `hf auth login`).",
)
EndpointOpt = typer.Option(
    None,
    "--endpoint",
    help="Hub URL (default: HF_ENDPOINT or https://huggingface.co); for s3:// the server of "
    "MinIO or another S3-compatible store, e.g. http://localhost:9000.",
)
StorageOpt = typer.Option(
    None,
    "--storage-option",
    "-S",
    help="Object storage option KEY=VALUE passed to fsspec (repeatable), e.g. profile=lab "
    "or anon=true.",
)
JobsOpt = typer.Option(4, "--jobs", "-j", help="Object storage: files transferred at once.")
RevisionOpt = typer.Option(None, "--revision", help="Branch, tag or commit (default: main).")
FolderOpt = typer.Option("", "--path-in-repo", help="Folder inside the repo (default: its root).")


def _fail(e: Exception) -> typer.Exit:
    console.print(f"[red]error[/red]: {escape(str(e))}")
    return typer.Exit(code=1)


def push_cmd(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    repo_id: str = typer.Argument(
        ...,
        metavar="TARGET",
        help="Hub dataset repo, namespace/name (created if missing), or an object storage "
        "URL: s3://bucket/prefix (also MinIO), gs://..., az://container/prefix.",
    ),
    private: bool | None = typer.Option(
        None, "--private/--public", help="Visibility of a new repo (default: the Hub's)."
    ),
    revision: str | None = typer.Option(
        None, "--revision", help="Branch to commit to, created from main if missing."
    ),
    path_in_repo: str = FolderOpt,
    message: str | None = typer.Option(None, "--message", "-m", help="Commit message."),
    card: str = typer.Option(
        "auto",
        help="Dataset card: auto (keep a README.md that gripstream did not write), always, "
        "never. A README.md in the dataset folder is uploaded as is.",
    ),
    create_pr: bool = typer.Option(False, help="Open a pull request instead of committing."),
    dry_run: bool = typer.Option(False, help="List what would change; change nothing."),
    delete: bool = typer.Option(
        False,
        "--delete",
        help="Object storage: remove files under the prefix that the dataset no longer has "
        "(the Hub always drops stale shards).",
    ),
    jobs: int = JobsOpt,
    part_size: int = typer.Option(
        64, "--part-size", min=5, help="Object storage: MiB per part of a multipart upload."
    ),
    storage_option: list[str] | None = StorageOpt,
    token: str | None = TokenOpt,
    endpoint: str | None = EndpointOpt,
) -> None:
    """Upload a packed dataset to a Hugging Face dataset repo or to object storage.

    Hub: one commit with the manifest, norm stats, sidecars, a dataset card and the shards the
    manifest lists; unchanged files are skipped and shards the manifest no longer lists are
    deleted. Object storage (s3://, gs://, az://, MinIO with --endpoint): only files whose
    content hash changed are uploaded, large files go up in parts, and running the same
    command after an interruption resumes without re-sending what already arrived.
    """
    from gripstream.format.writer import human_bytes
    from gripstream.hub import push
    from gripstream.objstore import is_object_url

    if is_object_url(repo_id):
        hub_only = {
            "--private/--public": private is not None,
            "--revision": revision is not None,
            "--path-in-repo": bool(path_in_repo),
            "--message": message is not None,
            "--card": card != "auto",
            "--create-pr": create_pr,
        }
        used = [k for k, v in hub_only.items() if v]
        if used:
            raise _fail(ValueError(f"{', '.join(used)} only apply to the Hub"))
        _push_object(path, repo_id, delete, dry_run, jobs, part_size, storage_option, endpoint)
        return
    if delete or storage_option:
        raise _fail(ValueError("--delete and --storage-option only apply to object storage"))

    t0 = time.perf_counter()
    try:
        r = push(
            path,
            repo_id,
            private=private,
            revision=revision,
            path_in_repo=path_in_repo,
            commit_message=message,
            token=token,
            endpoint=endpoint,
            card=card,
            create_pr=create_pr,
            dry_run=dry_run,
        )
    except (ValueError, FileNotFoundError, OSError) as e:
        raise _fail(e) from e
    except Exception as e:
        if type(e).__module__.startswith("huggingface_hub"):
            raise _fail(e) from e
        raise
    where = r.repo_id + (f"@{r.revision}" if r.revision else "")
    if not dry_run and not r.uploaded and not r.deleted:
        console.print(f"[green]up to date[/green]: {where} already holds this dataset")
        console.print(f"commit {r.commit}; stream it: GsxTorchDataset({r.url!r})")
        return
    verb = "would upload" if dry_run else "pushed"
    console.print(
        f"[green]{verb}[/green] {len(r.uploaded)} files ({human_bytes(r.bytes)}) to {where}"
        + (f"; {len(r.unchanged)} unchanged" if r.unchanged else "")
    )
    if r.deleted:
        what = "would delete" if dry_run else "deleted"
        console.print(f"{what} {len(r.deleted)} stale shard(s): {', '.join(r.deleted[:5])}")
    if dry_run:
        for f in r.uploaded:
            console.print(f"  {escape(f)}")
        return
    console.print(f"commit {r.commit} in {time.perf_counter() - t0:.1f} s: {r.commit_url}")
    console.print(f"stream it: GsxTorchDataset({r.url!r})")


def pull_cmd(
    repo_id: str = typer.Argument(
        ...,
        metavar="SOURCE",
        help="Hub dataset repo (namespace/name) or an object storage URL (s3://, gs://, az://).",
    ),
    out: Path = typer.Option(..., "--out", "-o", help="Folder to download into."),
    revision: str | None = RevisionOpt,
    path_in_repo: str = FolderOpt,
    shards: bool = typer.Option(
        True, help="Download the shards (--no-shards: only manifest, stats and sidecars)."
    ),
    verify: bool = typer.Option(
        True, help="Check every episode's content hash and the fingerprint after the download."
    ),
    jobs: int = JobsOpt,
    storage_option: list[str] | None = StorageOpt,
    token: str | None = TokenOpt,
    endpoint: str | None = EndpointOpt,
) -> None:
    """Download a dataset pushed with `gripstream push` (resumes an interrupted pull).

    Files already in the output folder with the right size and hash are kept, so running the
    same command again after an interruption downloads only what is missing.
    """
    from gripstream.format.writer import human_bytes
    from gripstream.hub import pull
    from gripstream.objstore import is_object_url

    if is_object_url(repo_id):
        if revision is not None or path_in_repo:
            raise _fail(ValueError("--revision and --path-in-repo only apply to the Hub"))
        _pull_object(repo_id, out, shards, verify, jobs, storage_option, endpoint)
        return
    if storage_option:
        raise _fail(ValueError("--storage-option only applies to object storage"))

    t0 = time.perf_counter()
    try:
        m = pull(
            repo_id,
            out,
            revision=revision,
            path_in_repo=path_in_repo,
            shards=shards,
            verify=False,  # checked below, with a per-episode report
            token=token,
            endpoint=endpoint,
        )
    except (ValueError, FileNotFoundError, OSError) as e:
        raise _fail(e) from e
    except Exception as e:
        if type(e).__module__.startswith("huggingface_hub"):
            raise _fail(e) from e
        raise
    size = human_bytes(m.get("total_bytes", 0)) if shards else "shards not downloaded"
    console.print(
        f"[green]pulled[/green] {m['name']}: {m['num_episodes']} episodes, {m['num_frames']} "
        f"frames ({size}) to {out} in {time.perf_counter() - t0:.1f} s"
    )
    if verify and shards:
        from gripstream.versioning import verify_hashes

        problems, checked = verify_hashes(out)
        if problems:
            for p in problems[:20]:
                console.print(f"[red]x[/red] {escape(p)}")
            raise typer.Exit(code=1)
        console.print(f"[green]ok[/green]: hashes of {checked} episodes match")


def parse_storage_options(items: list[str] | None) -> dict[str, Any]:
    """`KEY=VALUE` strings to fsspec options; true/false/none and numbers are converted."""
    opts: dict[str, Any] = {}
    for item in items or []:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--storage-option {item!r}: expected KEY=VALUE")
        value: Any = raw
        low = raw.strip().lower()
        if low in ("true", "false"):
            value = low == "true"
        elif low in ("none", "null"):
            value = None
        else:
            try:
                value = int(raw)
            except ValueError:
                try:
                    value = float(raw)
                except ValueError:
                    value = raw
        opts[key.strip()] = value
    return opts


def _object_errors() -> tuple[type[Exception], ...]:
    return (ValueError, FileNotFoundError, PermissionError, OSError, ImportError)


class _Bar:
    """A byte progress bar for object storage transfers (silent when not a terminal)."""

    def __init__(self, total: int, verb: str) -> None:
        from rich.progress import (
            BarColumn,
            DownloadColumn,
            Progress,
            TransferSpeedColumn,
        )

        self.progress = Progress(
            f"[bold]{verb}",
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            console=console,
            transient=True,
            disable=not console.is_terminal,
        )
        self.task = self.progress.add_task(verb, total=total)

    def __call__(self, rel: str, n: int, size: int) -> None:
        self.progress.advance(self.task, n)

    def __enter__(self) -> _Bar:
        self.progress.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.progress.__exit__(*exc)


def _push_object(
    path: Path,
    url: str,
    delete: bool,
    dry_run: bool,
    jobs: int,
    part_size: int,
    storage_option: list[str] | None,
    endpoint: str | None,
) -> None:
    from gripstream.format.writer import human_bytes
    from gripstream.objstore import push as push_object

    try:
        opts = parse_storage_options(storage_option)
        plan = push_object(
            path, url, delete=delete, dry_run=True, storage_options=opts, endpoint=endpoint
        )
        if dry_run or not plan.uploaded and not plan.deleted:
            r = plan
        else:
            with _Bar(plan.bytes, "uploading") as bar:
                r = push_object(
                    path,
                    url,
                    delete=delete,
                    jobs=jobs,
                    part_size=part_size << 20,
                    storage_options=opts,
                    endpoint=endpoint,
                    progress=bar,
                )
    except _object_errors() as e:
        raise _fail(e) from e
    stale = (
        f"; {len(r.stale)} file(s) the dataset no longer has were kept (--delete removes them)"
        if r.stale
        else ""
    )
    if not dry_run and not r.uploaded and not r.deleted:
        console.print(f"[green]up to date[/green]: {r.url} already holds this dataset{stale}")
        return
    verb = "would upload" if dry_run else "pushed"
    sent = r.bytes if dry_run else r.bytes - r.resumed_bytes
    resumed = (
        f" ({human_bytes(r.resumed_bytes)} were already there from an interrupted push)"
        if r.resumed_bytes
        else ""
    )
    console.print(
        f"[green]{verb}[/green] {len(r.uploaded)} files ({human_bytes(sent)}) "
        f"to {r.url}" + (f"; {len(r.unchanged)} unchanged" if r.unchanged else "") + resumed
    )
    if r.deleted:
        what = "would delete" if dry_run else "deleted"
        console.print(f"{what} {len(r.deleted)} stale file(s): {', '.join(r.deleted[:5])}")
    if stale:
        console.print(stale[2:])
    if dry_run:
        for f in r.uploaded:
            console.print(f"  {escape(f)}")
        return
    console.print(f"done in {r.seconds:.1f} s; stream it: GsxTorchDataset({r.url!r})")


def _pull_object(
    url: str,
    out: Path,
    shards: bool,
    verify: bool,
    jobs: int,
    storage_option: list[str] | None,
    endpoint: str | None,
) -> None:
    from gripstream.format.writer import human_bytes
    from gripstream.objstore import pull as pull_object
    from gripstream.objstore import remote_manifest

    t0 = time.perf_counter()
    try:
        opts = parse_storage_options(storage_option)
        total = int(remote_manifest(url, opts, endpoint).get("total_bytes", 0)) if shards else 0
        with _Bar(total, "downloading") as bar:
            m = pull_object(
                url,
                out,
                shards=shards,
                verify=verify,
                jobs=jobs,
                storage_options=opts,
                endpoint=endpoint,
                progress=bar,
            )
    except _object_errors() as e:
        raise _fail(e) from e
    size = human_bytes(m.get("total_bytes", 0)) if shards else "shards not downloaded"
    console.print(
        f"[green]pulled[/green] {m['name']}: {m['num_episodes']} episodes, {m['num_frames']} "
        f"frames ({size}) to {out} in {time.perf_counter() - t0:.1f} s"
    )
    if verify and shards:
        console.print(f"[green]ok[/green]: hashes of {m['num_episodes']} episodes match")


def object_info(url: str, storage_option: list[str] | None, endpoint: str | None) -> None:
    """Print a dataset's streams and size from object storage without downloading it."""
    from gripstream.objstore import remote_manifest

    try:
        m = remote_manifest(url, parse_storage_options(storage_option), endpoint)
    except _object_errors() as e:
        raise _fail(e) from e
    _print_manifest(m)


def _print_manifest(m: dict[str, Any], commit: str | None = None) -> None:
    from gripstream.format.writer import human_bytes

    table = Table(title=f"{m['name']}: {m['num_episodes']} episodes, {m['num_frames']} frames")
    for col in ("stream", "kind", "shape", "dtype", "rate Hz"):
        table.add_column(col)
    for name, s in m["streams"].items():
        table.add_row(
            escape(name), s["kind"], str(tuple(s["shape"])), s["dtype"], f"{s['rate_hz']:.1f}"
        )
    console.print(table)
    console.print(
        f"size {human_bytes(m.get('total_bytes', 0))} in {len(m.get('shards', []))} shard(s)"
        + (f"; commit {commit}" if commit else "")
    )
    if m.get("fingerprint"):
        console.print(f"fingerprint {m['fingerprint'][:12]}")
    tasks = m.get("tasks") or []
    if tasks:
        console.print(f"tasks ({len(tasks)}): " + escape("; ".join(tasks[:5])))


def hub_info(repo: str, token: str | None = None, endpoint: str | None = None) -> None:
    """Print a Hub dataset's streams, size and commit without downloading it."""
    from gripstream.hub import remote_manifest

    try:
        m, commit = remote_manifest(repo, token=token, endpoint=endpoint)
    except Exception as e:
        if isinstance(e, (ValueError, FileNotFoundError)) or type(e).__module__.startswith(
            "huggingface_hub"
        ):
            raise _fail(e) from e
        raise
    _print_manifest(m, commit)

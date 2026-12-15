"""`gripstream push`, `pull` and `info hf://...` (registered in gripstream.cli)."""

from __future__ import annotations

import time
from pathlib import Path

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
    None, "--endpoint", help="Hub URL (default: HF_ENDPOINT or https://huggingface.co)."
)
RevisionOpt = typer.Option(None, "--revision", help="Branch, tag or commit (default: main).")
FolderOpt = typer.Option("", "--path-in-repo", help="Folder inside the repo (default: its root).")


def _fail(e: Exception) -> typer.Exit:
    console.print(f"[red]error[/red]: {escape(str(e))}")
    return typer.Exit(code=1)


def push_cmd(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    repo_id: str = typer.Argument(..., help="Dataset repo, namespace/name (created if missing)."),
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
    token: str | None = TokenOpt,
    endpoint: str | None = EndpointOpt,
) -> None:
    """Upload a packed dataset to a Hugging Face dataset repo, as one commit.

    Uploads the manifest, norm stats, sidecars, a dataset card and the shards the manifest
    lists; unchanged files are skipped and shards the manifest no longer lists are deleted.
    """
    from gripstream.format.writer import human_bytes
    from gripstream.hub import push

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
    repo_id: str = typer.Argument(..., help="Dataset repo, namespace/name."),
    out: Path = typer.Option(..., "--out", "-o", help="Folder to download into."),
    revision: str | None = RevisionOpt,
    path_in_repo: str = FolderOpt,
    shards: bool = typer.Option(
        True, help="Download the shards (--no-shards: only manifest, stats and sidecars)."
    ),
    verify: bool = typer.Option(
        True, help="Check every episode's content hash and the fingerprint after the download."
    ),
    token: str | None = TokenOpt,
    endpoint: str | None = EndpointOpt,
) -> None:
    """Download a dataset pushed with `gripstream push` (resumes an interrupted pull).

    Files already in the output folder with the right size and hash are kept, so running the
    same command again after an interruption downloads only what is missing.
    """
    from gripstream.format.writer import human_bytes
    from gripstream.hub import pull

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


def hub_info(repo: str, token: str | None = None, endpoint: str | None = None) -> None:
    """Print a Hub dataset's streams, size and commit without downloading it."""
    from gripstream.format.writer import human_bytes
    from gripstream.hub import remote_manifest

    try:
        m, commit = remote_manifest(repo, token=token, endpoint=endpoint)
    except Exception as e:
        if isinstance(e, (ValueError, FileNotFoundError)) or type(e).__module__.startswith(
            "huggingface_hub"
        ):
            raise _fail(e) from e
        raise
    table = Table(title=f"{m['name']}: {m['num_episodes']} episodes, {m['num_frames']} frames")
    for col in ("stream", "kind", "shape", "dtype", "rate Hz"):
        table.add_column(col)
    for name, s in m["streams"].items():
        table.add_row(
            escape(name), s["kind"], str(tuple(s["shape"])), s["dtype"], f"{s['rate_hz']:.1f}"
        )
    console.print(table)
    console.print(
        f"size {human_bytes(m.get('total_bytes', 0))} in {len(m.get('shards', []))} shard(s); "
        f"commit {commit}"
    )
    if m.get("fingerprint"):
        console.print(f"fingerprint {m['fingerprint'][:12]}")
    tasks = m.get("tasks") or []
    if tasks:
        console.print(f"tasks ({len(tasks)}): " + escape("; ".join(tasks[:5])))

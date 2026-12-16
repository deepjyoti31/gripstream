"""`gripstream serve`: run the on-prem server from a config file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer
from rich.console import Console

console = Console()


def serve_cmd(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        envvar="GRIPSTREAM_SERVER_CONFIG",
        help="Server config (TOML or JSON): datasets, OIDC provider, roles, recordings.",
    ),
    host: str = typer.Option("0.0.0.0", help="Address to bind."),
    port: int = typer.Option(8766, help="Port."),
    check: bool = typer.Option(
        False, "--check", help="Check the config and reach the identity provider, then exit."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Log every request."),
) -> None:
    """Run the on-prem server: catalog, team review, labels and recording status with single
    sign-on (OIDC), a role per dataset (viewer, reviewer, editor, admin) and an audit log of
    every write. Accounts live in the identity provider; roles come from the config.
    """
    from gripstream.server.config import load_config

    try:
        cfg = load_config(config)
    except (OSError, ValueError) as e:
        console.print(f"[red]error[/red]: {config}: {e}")
        raise typer.Exit(code=1) from e
    if check:
        from gripstream.server.oidc import OidcClient, OidcError

        try:
            meta = OidcClient(cfg.oidc, cfg.public_url + "/auth/callback").metadata()
        except OidcError as e:
            console.print(f"[red]error[/red]: {e}")
            raise typer.Exit(code=1) from e
        console.print(f"identity provider: {meta['issuer']} (ok)")
        console.print(f"datasets: {', '.join(str(d) for d in cfg.data) or 'from the catalog'}")
        return
    from gripstream.server.http import serve_onprem

    def ready(url: str, app: Any) -> None:
        for d in app.datasets.values():
            console.print(f"  {d.id}: {d.root} ({d.manifest['num_episodes']} episodes)")
        console.print(f"  identity provider: {cfg.oidc.issuer}")
        console.print(f"  audit log: {app.audit.path}")
        console.print(f"[green]gripstream server[/green] at {url} (port {port}, Ctrl+C to stop)")

    try:
        serve_onprem(cfg, host, port, quiet=not verbose, on_ready=ready)
    except (FileNotFoundError, ValueError) as e:
        console.print(f"[red]error[/red]: {e}")
        raise typer.Exit(code=1) from e

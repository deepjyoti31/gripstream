"""Write docs/reference/cli.md from the Typer app, so the CLI reference never drifts.

uv run python scripts/gen_cli_docs.py          # rewrite the page
uv run python scripts/gen_cli_docs.py --check  # exit 1 if the page is out of date
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import typer

from gripstream.cli import app

OUT = Path(__file__).resolve().parents[1] / "docs" / "reference" / "cli.md"


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _default(p: Any) -> str:
    if getattr(p, "is_flag", False):
        return ""
    d = p.default
    if d is None or d == () or d == []:
        return ""
    if callable(d):
        return ""
    return f"`{d}`"


def _command(lines: list[str], c: Any, path: str, parent: Any) -> None:
    """Section for one command; a command group gets one section per subcommand too."""
    sub = c.context_class(c, info_name=path.split()[-1], parent=parent)
    lines += ["", f"{'#' * (path.count(' ') + 2)} {path}", ""]
    if c.help:
        lines += [c.help.strip(), ""]
    usage = " ".join(c.collect_usage_pieces(sub)).replace("{", "").replace("}", "").upper()
    lines += ["```", f"gripstream {path} {usage}", "```"]
    args = [p for p in c.params if p.param_type_name == "argument"]
    opts = [p for p in c.params if p.param_type_name == "option" and p.name != "help"]
    if args:
        lines += ["", "| Argument | Description |", "| --- | --- |"]
        for a in args:
            help_text = getattr(a, "help", None) or ""
            lines.append(f"| `{(a.name or '').upper()}` | {_cell(help_text)} |")
    if opts:
        lines += ["", "| Option | Default | Description |", "| --- | --- | --- |"]
        for o in opts:
            flags = ", ".join(f"`{x}`" for x in [*o.opts, *o.secondary_opts])
            lines.append(f"| {flags} | {_default(o)} | {_cell(o.help or '')} |")
    if hasattr(c, "list_commands"):
        for n in c.list_commands(sub):
            _command(lines, c.get_command(sub, n), f"{path} {n}", sub)


def render() -> str:
    # duck-typed: recent Typer ships its own copy of click
    group: Any = typer.main.get_command(app)
    ctx = group.context_class(group, info_name="gripstream")
    lines = [
        "# CLI reference",
        "",
        "Generated from the command definitions by `scripts/gen_cli_docs.py`; do not edit.",
        "",
        "| Command | What it does |",
        "| --- | --- |",
    ]
    names = group.list_commands(ctx)
    cmds = {n: group.get_command(ctx, n) for n in names}
    for n in names:
        c = cmds[n]
        assert c is not None
        first = (c.help or "").strip().split("\n")[0]
        lines.append(f"| [`{n}`](#{n}) | {_cell(first)} |")
    for n in names:
        c = cmds[n]
        assert c is not None
        _command(lines, c, n, ctx)
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = render()
    if a.check:
        if not OUT.exists() or OUT.read_text() != text:
            print(f"{OUT} is out of date: run python scripts/gen_cli_docs.py")
            sys.exit(1)
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

"""The docs site covers every CLI command and every public class and function."""

from __future__ import annotations

import importlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "docs" / "reference" / "api"
PACKAGES = [
    "gripstream",
    "gripstream.format",
    "gripstream.ingest",
    "gripstream.loader",
    "gripstream.depth",
    "gripstream.sensors",
    "gripstream.renditions",
    "gripstream.edits",
    "gripstream.catalog",
    "gripstream.quality",
    "gripstream.review",
    "gripstream.export",
    "gripstream.testing",
    "gripstream.labels",
    "gripstream.embed",
    "gripstream.scoring",
    "gripstream.hub",
    "gripstream.objstore",
    "gripstream.record",
    "gripstream.masks",
    "gripstream.vla",
    "gripstream.deploy",
    "gripstream.normalize",
    "gripstream.blur",
    "gripstream.server",
    "gripstream.spaces",
    "gripstream.play",
    "gripstream.evals",
    "gripstream.influence",
]


def _documented() -> set[str]:
    names = set()
    for page in API.glob("*.md"):
        for target in re.findall(r"^::: ([\w.]+)", page.read_text(), flags=re.M):
            names.add(target.rsplit(".", 1)[-1])
    return names


def test_cli_reference_is_current() -> None:
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "gen_cli_docs.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_every_public_name_has_an_api_entry() -> None:
    documented = _documented()
    missing = []
    for pkg in PACKAGES:
        mod = importlib.import_module(pkg)
        for name in mod.__all__:
            if name.startswith("_") or name.isupper():  # constants are described in guides
                continue
            if name not in documented:
                missing.append(f"{pkg}.{name}")
    assert not missing, f"add these to docs/reference/api/*.md: {missing}"


def test_api_pages_are_in_the_nav() -> None:
    nav = (ROOT / "mkdocs.yml").read_text()
    for page in API.glob("*.md"):
        assert f"reference/api/{page.name}" in nav, page.name


def test_readme_links_work_outside_github() -> None:
    """PyPI shows the README too, where a relative link leads nowhere."""
    targets = re.findall(r"\]\(([^)\s]+)\)", (ROOT / "README.md").read_text())
    assert targets
    assert [t for t in targets if not t.startswith(("https://", "#"))] == []
    ours = r"https://[\w.]+/deepjyoti31/gripstream/(?:(?:blob|tree)/)?main/([^#]+)"
    files = [m.group(1) for t in targets if (m := re.match(ours, t))]
    assert files and [f for f in files if not (ROOT / f).exists()] == []


def test_readme_links_to_the_docs_site_lead_somewhere() -> None:
    site = r"\]\(https://deepjyoti31\.github\.io/gripstream/([^)#]*)(?:#([^)]+))?\)"
    links = re.findall(site, (ROOT / "README.md").read_text())
    assert links
    for page, anchor in links:
        md = ROOT / "docs" / f"{page.rstrip('/') or 'index'}.md"
        assert md.exists() and (not page or page.endswith("/")), page
        titles = re.findall(r"^#+ (.+)$", md.read_text(), flags=re.M)
        slugs = {re.sub(r"[^\w\s-]", "", t).strip().lower().replace(" ", "-") for t in titles}
        assert not anchor or anchor in slugs, f"{page}#{anchor}"

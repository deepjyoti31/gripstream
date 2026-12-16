"""Episode influence scores stored next to the shards in `influence.json`.

Written by `gripstream influence`, read by the review dashboard and by
`gripstream subset --min-influence`. Keys episodes by manifest position (as a string) like
the other sidecars. Layout: docs/FORMAT.md.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

INFLUENCE_FILE = "influence.json"
INFLUENCE_VERSION = 1


def write_influence(report: dict[str, Any], root: str | Path, name: str | None = None) -> Path:
    """Write `report` (from `score_dataset` or `score_with_target`) as `influence.json`."""
    root = Path(root)
    if name is None:
        try:
            name = json.loads((root / "manifest.json").read_text()).get("name")
        except (OSError, ValueError):
            name = None
    data = {
        "format": "gsx-influence",
        "version": INFLUENCE_VERSION,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "dataset": name,
        **report,
    }
    fd, tmp = tempfile.mkstemp(prefix=".influence-", suffix=".json", dir=root)
    path = root / INFLUENCE_FILE
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def load_influence(root: str | Path) -> dict[str, Any]:
    """The parsed `influence.json` (raises FileNotFoundError when there is none)."""
    path = Path(root) / INFLUENCE_FILE
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or data.get("format") != "gsx-influence":
        raise ValueError(f"{path}: not a gripstream influence file")
    if int(data.get("version") or 0) > INFLUENCE_VERSION:
        raise ValueError(f"{path}: influence version {data['version']} is newer than this reader")
    return data


def influence_scores(root: str | Path) -> dict[int, float]:
    """Episode position -> standardised influence score."""
    eps = load_influence(root).get("episodes") or {}
    return {
        int(p): float(e["score"])
        for p, e in eps.items()
        if str(p).isdigit() and isinstance(e, dict) and isinstance(e.get("score"), (int, float))
    }


def lowest(root: str | Path, n: int) -> list[int]:
    """Positions of the `n` lowest-scored (most harmful) episodes, lowest first."""
    sc = influence_scores(root)
    return sorted(sc, key=lambda p: (sc[p], p))[: max(0, n)]


def remap_influence(refs: Iterable[tuple[Path, int, int]], out: Path, name: str) -> None:
    """Carry scores to a copied dataset (`subset`, `split`): (source root, source position,
    new index) in output order. Only a copy from a single source keeps the file, since scores
    from different models do not compare."""
    refs = list(refs)
    roots = {r for r, _, _ in refs}
    if len(roots) != 1:
        return
    src = next(iter(roots))
    try:
        data = load_influence(src)
    except (OSError, ValueError):
        return
    eps = data.get("episodes") or {}
    new: dict[str, Any] = {}
    for new_pos, (_, pos, index) in enumerate(refs):
        e = eps.get(str(pos))
        if isinstance(e, dict):
            new[str(new_pos)] = {**e, "index": index}
    if not new:
        return
    data["episodes"] = new
    data["dataset"] = name
    data["copied_from"] = {"path": str(src), "episodes": len(eps)}
    data.pop("format", None)
    data.pop("version", None)
    data.pop("created", None)
    write_influence(data, out, name)

"""Append-only audit log of every write to the on-prem server (`STATE_DIR/audit.jsonl`)."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any


class AuditLog:
    """One JSON object per line: ts, user, action, method, path, dataset, episode, status,
    outcome (ok, denied, error), role, addr and the SHA-256 of the request body."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, **entry: Any) -> dict[str, Any]:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **entry}
        line = json.dumps(rec, sort_keys=True, default=str) + "\n"
        with self._lock:
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, line.encode())
                os.fsync(fd)
            finally:
                os.close(fd)
        return rec

    def read(
        self,
        datasets: set[str] | None = None,
        limit: int = 500,
        user: str | None = None,
    ) -> list[dict[str, Any]]:
        """Newest first. `datasets`: only entries of these datasets (None: all entries)."""
        if not self.path.exists():
            return []
        out = []
        with self._lock:
            lines = self.path.read_text().splitlines()
        for line in reversed(lines):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if datasets is not None and rec.get("dataset") not in datasets:
                continue
            if user is not None and rec.get("user") != user:
                continue
            out.append(rec)
            if len(out) >= limit:
                break
        return out

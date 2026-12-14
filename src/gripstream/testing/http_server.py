"""A small static HTTP server with Range support, for testing remote datasets locally.

The standard library's `http.server` ignores Range headers, so this handler adds single-range
`bytes=a-b` support and counts requests:

    with serve_directory("data/") as server:
        ds = GsxDataset(f"{server.url}/pusht_gsx", cache_dir="/tmp/gsx-cache")
        print(server.range_requests)
"""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_RANGE = re.compile(r"bytes=(\d*)-(\d*)$")


class _Handler(SimpleHTTPRequestHandler):
    server: RangeHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def do_GET(self) -> None:  # noqa: N802
        self.server.count(self.headers.get("Range") is not None)
        rng = self.headers.get("Range")
        path = Path(self.translate_path(self.path))
        if rng is None or not path.is_file():
            super().do_GET()
            return
        m = _RANGE.match(rng.strip())
        size = path.stat().st_size
        if m is None or (not m.group(1) and not m.group(2)):
            self.send_error(416)
            return
        if m.group(1):
            start = int(m.group(1))
            end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
        else:  # suffix range: last N bytes
            start, end = max(0, size - int(m.group(2))), size - 1
        if start >= size or end < start:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return
        with open(path, "rb") as f:
            f.seek(start)
            body = f.read(end - start + 1)
        self.send_response(206)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()


class RangeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, directory: str | Path, host: str = "127.0.0.1", port: int = 0) -> None:
        self.directory = os.fspath(directory)
        self.requests = 0
        self.range_requests = 0
        self._lock = threading.Lock()

        def handler(*args: Any, **kw: Any) -> _Handler:
            return _Handler(*args, directory=self.directory, **kw)

        super().__init__((host, port), handler)

    def count(self, ranged: bool) -> None:
        with self._lock:
            self.requests += 1
            self.range_requests += int(ranged)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host!s}:{port}"


@contextmanager
def serve_directory(directory: str | Path) -> Iterator[RangeHTTPServer]:
    """Serve `directory` on a free localhost port in a background thread."""
    server = RangeHTTPServer(directory)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()

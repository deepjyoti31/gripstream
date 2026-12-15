"""A small in-memory stand-in for the Hugging Face Hub, for offline tests of `gripstream.hub`.

It serves the endpoints that `huggingface_hub` calls for creating a repo, committing files,
listing them, downloading a snapshot and reading files (with HTTP ranges), so push, pull and
`hf://` streaming run against the real client code without network access:

    with serve_fake_hub(token="secret") as hub:
        push("data/d", "me/d", endpoint=hub.url, token="secret")

Every file is committed inline ("regular" upload mode), so no LFS or Xet storage is involved.
Repos named in `private` need the token; others are public.
"""

from __future__ import annotations

import base64
import hashlib
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit


def git_blob_oid(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


@dataclass
class FakeRepo:
    repo_type: str
    repo_id: str
    private: bool = False
    commits: dict[str, dict[str, bytes]] = field(default_factory=dict)
    branches: dict[str, str] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)  # commit shas, oldest first

    def resolve(self, rev: str) -> str | None:
        rev = unquote(rev)
        if rev in self.branches:
            return self.branches[rev]
        return rev if rev in self.commits else None

    def commit(self, parent: str | None, files: dict[str, bytes], message: str) -> str:
        sha = hashlib.sha1(
            json.dumps([parent, message, len(self.log), sorted(files)]).encode()
            + b"".join(files[k] for k in sorted(files))
        ).hexdigest()
        self.commits[sha] = files
        self.log.append(sha)
        return sha


class FakeHub:
    """The repos of a fake Hub server; `requests` counts requests by kind (for tests)."""

    def __init__(self, token: str | None = None) -> None:
        self.token = token
        self.repos: dict[tuple[str, str], FakeRepo] = {}
        self.lock = threading.Lock()
        self.requests: dict[str, int] = {}
        self.url = ""

    def count(self, kind: str) -> None:
        with self.lock:
            self.requests[kind] = self.requests.get(kind, 0) + 1


def _handler(hub: FakeHub) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:  # quiet
            pass

        # -- helpers -----------------------------------------------------------------------

        def _send(
            self,
            code: int,
            body: bytes = b"",
            ctype: str = "application/json",
            headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code: int, obj: Any, headers: dict[str, str] | None = None) -> None:
            self._send(code, json.dumps(obj).encode(), headers=headers)

        def _error(self, code: int, message: str, error_code: str | None = None) -> None:
            headers = {"X-Error-Message": message}
            if error_code:
                headers["X-Error-Code"] = error_code
            self._json(code, {"error": message}, headers)

        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n else b""

        def _authorized(self, repo: FakeRepo | None) -> bool:
            if hub.token is None:
                return True
            ok = self.headers.get("Authorization") == f"Bearer {hub.token}"
            return ok or (repo is not None and not repo.private and self.command in ("GET", "HEAD"))

        def _repo(self, kind: str, ns: str, name: str) -> FakeRepo | None:
            repo = hub.repos.get((kind, f"{ns}/{name}"))
            if repo is None or not self._authorized(repo):
                self._error(404, "Repository not found", "RepoNotFound")
                return None
            return repo

        # -- routing -----------------------------------------------------------------------

        def do_HEAD(self) -> None:  # noqa: N802
            self.do_GET()

        def do_GET(self) -> None:  # noqa: N802
            parts = urlsplit(self.path)
            seg = [unquote(s) for s in parts.path.split("/") if s]
            query = parse_qs(parts.query)
            if len(seg) >= 6 and seg[0] == "api" and seg[4] in ("revision", "tree"):
                return self._api_get(seg, query)
            kind, rest = ("dataset", seg[1:]) if seg[:1] == ["datasets"] else ("model", seg)
            if len(rest) >= 4 and rest[2] == "resolve":
                return self._resolve(kind, rest)
            self._error(404, "not found")

        def do_POST(self) -> None:  # noqa: N802
            seg = [unquote(s) for s in urlsplit(self.path).path.split("/") if s]
            if seg == ["api", "repos", "create"]:
                return self._create_repo()
            if seg == ["api", "validate-yaml"]:  # README.md metadata check before a commit
                self._body()
                return self._json(200, {"errors": [], "warnings": []})
            if len(seg) >= 6 and seg[0] == "api":
                kind = seg[1].rstrip("s")
                repo = self._repo(kind, seg[2], seg[3])
                if repo is None:
                    return
                if not self._authorized(None):
                    return self._error(401, "Invalid credentials")
                op, rev = seg[4], "/".join(seg[5:])
                if op == "preupload":
                    return self._preupload(repo, rev)
                if op == "commit":
                    return self._commit(repo, rev)
                if op == "branch":
                    return self._branch(repo, rev)
            self._error(404, "not found")

        # -- endpoints -----------------------------------------------------------------------

        def _create_repo(self) -> None:
            hub.count("create")
            if not self._authorized(None):
                return self._error(401, "Invalid credentials")
            d = json.loads(self._body())
            kind = d.get("type") or "model"
            repo_id = f"{d.get('organization') or 'me'}/{d['name']}"
            prefix = "datasets/" if kind == "dataset" else ""
            url = f"{hub.url}/{prefix}{repo_id}"
            with hub.lock:
                if (kind, repo_id) in hub.repos:  # the Hub answers 409 with the repo's url
                    msg = "You already created this repo"
                    return self._json(409, {"error": msg, "url": url}, {"X-Error-Message": msg})
                repo = FakeRepo(kind, repo_id, private=d.get("visibility") == "private")
                sha = repo.commit(None, {".gitattributes": b"*.gsx filter=lfs\n"}, "initial")
                repo.branches["main"] = sha
                hub.repos[(kind, repo_id)] = repo
            self._json(200, {"url": url, "name": repo_id})

        def _api_get(self, seg: list[str], query: dict[str, list[str]]) -> None:
            kind = seg[1].rstrip("s")
            repo = self._repo(kind, seg[2], seg[3])
            if repo is None:
                return
            rev = seg[5]
            rest = seg[6:]
            if rev == "refs" and len(seg) >= 8:
                rev, rest = "/".join(seg[5:8]), seg[8:]
            sha = repo.resolve(rev)
            if sha is None:
                return self._error(404, "Invalid rev id", "RevisionNotFound")
            files = repo.commits[sha]
            if seg[4] == "revision":
                hub.count("repo_info")
                return self._json(
                    200,
                    {
                        "id": repo.repo_id,
                        "_id": repo.repo_id,
                        "sha": sha,
                        "private": repo.private,
                        "siblings": [{"rfilename": p} for p in sorted(files)],
                        "lastModified": "2026-01-01T00:00:00.000Z",
                    },
                )
            hub.count("tree")
            prefix = "/".join(rest)
            recursive = query.get("recursive", ["false"])[0] in ("true", "1", "True")
            entries: dict[str, dict[str, Any]] = {}
            for p, data in sorted(files.items()):
                if prefix and not p.startswith(prefix + "/"):
                    continue
                rel = p[len(prefix) + 1 :] if prefix else p
                parts = rel.split("/")
                for depth in range(1, len(parts)):
                    d = "/".join(([prefix] if prefix else []) + parts[:depth])
                    if recursive or depth == 1:
                        entries[d] = {"type": "directory", "oid": "0" * 40, "path": d}
                    if not recursive:
                        break
                if recursive or len(parts) == 1:
                    entries[p] = {"type": "file", "oid": git_blob_oid(data), "size": len(data)}
                    entries[p]["path"] = p
                    if p.endswith(".gsx"):  # like the Hub: large binaries are LFS, by sha256
                        sha = hashlib.sha256(data).hexdigest()
                        entries[p]["lfs"] = {"oid": sha, "size": len(data), "pointerSize": 134}
            self._json(200, list(entries.values()))

        def _resolve(self, kind: str, rest: list[str]) -> None:
            repo = hub.repos.get((kind, f"{rest[0]}/{rest[1]}"))
            if repo is None or not self._authorized(repo):
                return self._error(404, "Repository not found", "RepoNotFound")
            path = rest[3:]
            rev = path.pop(0)
            if rev == "refs" and len(path) >= 2:
                rev = "/".join([rev, path.pop(0), path.pop(0)])
            sha = repo.resolve(rev)
            if sha is None:
                return self._error(404, "Invalid rev id", "RevisionNotFound")
            name = "/".join(path)
            data = repo.commits[sha].get(name)
            if data is None:
                return self._error(404, "Entry not found", "EntryNotFound")
            hub.count("head" if self.command == "HEAD" else "get")
            headers = {
                "X-Repo-Commit": sha,
                "ETag": f'"{git_blob_oid(data)}"',
                "Accept-Ranges": "bytes",
            }
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes=") and self.command == "GET":
                hub.count("range")
                a, _, b = rng[len("bytes=") :].partition("-")
                lo = int(a) if a else 0
                hi = int(b) if b else len(data) - 1
                hi = min(hi, len(data) - 1)
                if lo >= len(data):
                    return self._error(416, "Range not satisfiable")
                headers["Content-Range"] = f"bytes {lo}-{hi}/{len(data)}"
                return self._send(206, data[lo : hi + 1], "application/octet-stream", headers)
            self._send(200, data, "application/octet-stream", headers)

        def _preupload(self, repo: FakeRepo, rev: str) -> None:
            hub.count("preupload")
            d = json.loads(self._body())
            sha = repo.resolve(rev)
            files = repo.commits[sha] if sha else {}
            out = []
            for f in d["files"]:
                old = files.get(f["path"])
                out.append(
                    {
                        "path": f["path"],
                        "uploadMode": "regular",
                        "shouldIgnore": False,
                        "oid": git_blob_oid(old) if old is not None else None,
                    }
                )
            self._json(200, {"files": out})

        def _commit(self, repo: FakeRepo, rev: str) -> None:
            hub.count("commit")
            lines = [json.loads(x) for x in self._body().splitlines() if x.strip()]
            with hub.lock:
                parent = repo.resolve(rev)
                if parent is None:
                    return self._error(404, "Invalid rev id", "RevisionNotFound")
                files = dict(repo.commits[parent])
                message = ""
                for item in lines:
                    key, value = item["key"], item["value"]
                    if key == "header":
                        message = value.get("summary", "")
                    elif key == "file":
                        files[value["path"]] = base64.b64decode(value["content"])
                    elif key == "deletedFile":
                        if value["path"] not in files:
                            return self._error(404, "A file with this name doesn't exist")
                        del files[value["path"]]
                    elif key == "deletedFolder":
                        pre = value["path"].rstrip("/") + "/"
                        files = {k: v for k, v in files.items() if not k.startswith(pre)}
                    else:
                        return self._error(400, f"unsupported commit item {key}")
                sha = repo.commit(parent, files, message)
                repo.branches[unquote(rev)] = sha
            prefix = "datasets/" if repo.repo_type == "dataset" else ""
            self._json(
                200,
                {"commitUrl": f"{hub.url}/{prefix}{repo.repo_id}/commit/{sha}", "commitOid": sha},
            )

        def _branch(self, repo: FakeRepo, branch: str) -> None:
            body = self._body()
            start = (json.loads(body).get("startingPoint") if body else None) or "main"
            with hub.lock:
                if branch in repo.branches:
                    return self._error(409, "Reference already exists")
                sha = repo.resolve(start)
                if sha is None:
                    return self._error(404, "Invalid rev id", "RevisionNotFound")
                repo.branches[branch] = sha
            self._json(200, {})

    return Handler


@contextmanager
def serve_fake_hub(token: str | None = None) -> Iterator[FakeHub]:
    """Run a fake Hub on a free localhost port for the duration of the block."""
    hub = FakeHub(token)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(hub))
    server.daemon_threads = True
    hub.url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield hub
    finally:
        server.shutdown()
        server.server_close()

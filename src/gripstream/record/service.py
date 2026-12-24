"""Running `gripstream record` as a service on the robot (`gripstream record --service`).

The pieces, each usable on its own around a `Recorder` and its `EpisodeControl`:

- `Uploader`: a background thread that copies closed shards, then the manifest and sidecars,
  to a lab server folder (a mounted path, `file://`, `sftp://` and other fsspec URLs), object
  storage (`s3://`, `gs://`, ...) or a Hugging Face dataset repo (`hf://datasets/<repo>`),
  whenever the network lets it. Each file goes up as `<name>.part`, is renamed into place and
  checked against the local SHA-256 (read back from the target), and is recorded in
  `.recording/upload-<target hash>.json`, so a restart or a dropped link resumes where it
  stopped. Failures back off from 5 s to 5 minutes.
- `ButtonPoller` (a GPIO value file, e.g. `/sys/class/gpio/gpio<N>/value`) and `InputButton`
  (a USB button or keyboard, `/dev/input/event*`): a press toggles recording; holding it for
  `hold_s` saves the newest take (with `hold_takes`), else discards the open episode.
- `DiskGuard`: refuses to start episodes below `min_free_bytes` free on the dataset's disk,
  and stops the open one below half of that.
- `StatusServer`: a small page and `GET /status` (JSON) on `--status-port`; `POST
  /command` with `start`, `stop`, `discard`, `save` drives the recorder (only from the
  same machine, and not from other sites' pages there, unless a token is set).
- `systemd_unit`: the unit file that starts the service at boot.

Everything is standard library except the upload targets' own libraries (fsspec, or
huggingface_hub for `hf://`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import struct
import sys
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from gripstream.record.control import EpisodeControl
from gripstream.record.recorder import SPILL_DIR, Recorder

# -- commands, from any source ----------------------------------------------------------------

COMMANDS = ("start", "stop", "toggle", "discard", "save", "drop")


def run_command(
    control: EpisodeControl, command: str, body: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Apply one command to the recorder; returns {"ok": bool, "message": str}.

    With an operator app on the control (`OperatorApp`), its commands apply instead: `save`
    means keep and `drop` means discard, and `body` may carry the operator's name.
    """
    rec = control.recorder
    cmd = command.strip().lower()
    app = control.operator_app
    if app is not None:
        cmd = {"save": "keep", "drop": "discard"}.get(cmd, cmd)
        return dict(app.command({**(body or {}), "command": cmd}))
    if cmd == "start":
        idx = control.start()
        return {"ok": idx is not None, "message": f"episode {idx} started"}
    if cmd == "stop":
        info = control.stop()
        return {
            "ok": info is not None,
            "message": f"episode {info.index} {info.status}" if info else "not recording",
        }
    if cmd == "toggle":
        if rec.recording:
            return run_command(control, "stop")
        return run_command(control, "start")
    if cmd == "discard":
        info = control.discard()
        return {
            "ok": info is not None,
            "message": f"episode {info.index} discarded" if info else "not recording",
        }
    if cmd == "save":
        info = rec.save_take()
        return {
            "ok": info is not None,
            "message": f"take {info.index} saved" if info else "no unsaved take",
        }
    if cmd == "drop":
        ok = rec.drop_take()
        return {"ok": ok, "message": "newest take deleted" if ok else "no unsaved take"}
    return {"ok": False, "message": f"unknown command {command!r}; use {', '.join(COMMANDS)}"}


# -- buttons ----------------------------------------------------------------------------------


class Button:
    """Turns press and release edges into toggle (short press) and hold actions."""

    def __init__(self, control: EpisodeControl, hold_s: float = 2.0) -> None:
        self.control = control
        self.hold_s = hold_s
        self.presses = 0
        self._down: float | None = None
        self._held = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def edge(self, pressed: bool, now: float) -> None:
        if pressed and self._down is None:
            self._down, self._held = now, False
        elif not pressed and self._down is not None:
            if not self._held:
                self.presses += 1
                run_command(self.control, "toggle")
            self._down = None

    def check_hold(self, now: float) -> None:
        if self._down is not None and not self._held and now - self._down >= self.hold_s:
            self._held = True
            self.presses += 1
            if self.control.recorder.hold_takes and not self.control.recorder.recording:
                run_command(self.control, "save")
            else:
                run_command(self.control, "discard")

    def start(self) -> Button:
        self._thread = threading.Thread(target=self._run, name="gsx-button", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2)

    def _run(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError


class ButtonPoller(Button):
    """A button read from a file that holds "0" or "1" (sysfs GPIO `value`), polled.

    active_low: pressed reads "0" (a button to ground with a pull-up, the usual wiring).
    """

    def __init__(
        self,
        control: EpisodeControl,
        path: str | Path,
        active_low: bool = True,
        poll_s: float = 0.01,
        debounce_s: float = 0.03,
        hold_s: float = 2.0,
    ) -> None:
        super().__init__(control, hold_s)
        self.path = Path(path)
        self.active_low = active_low
        self.poll_s = poll_s
        self.debounce_s = debounce_s

    def read(self) -> bool:
        raw = self.path.read_text().strip()[:1]
        return (raw == "0") if self.active_low else (raw == "1")

    def _run(self) -> None:
        state = False
        since = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            try:
                level = self.read()
            except OSError:
                level = state
            if level != state and now - since >= self.debounce_s:
                state, since = level, now
                self.edge(state, now)
            self.check_hold(now)
            time.sleep(self.poll_s)


# struct input_event on 64-bit Linux: timeval (2 x i64), u16 type, u16 code, i32 value
_EVENT = struct.Struct("qqHHi")
EV_KEY = 1


class InputButton(Button):
    """A USB button, foot pedal or keyboard key from a Linux input device (`/dev/input/...`).

    key: the key code to react to (e.g. 57 for KEY_SPACE, 28 for KEY_ENTER); None reacts to
    any key. The user running the service needs read access (the `input` group).
    """

    def __init__(
        self,
        control: EpisodeControl,
        path: str | Path,
        key: int | None = None,
        hold_s: float = 2.0,
    ) -> None:
        super().__init__(control, hold_s)
        self.path = Path(path)
        self.key = key

    def handle(self, data: bytes, now: float) -> None:
        for off in range(0, len(data) - _EVENT.size + 1, _EVENT.size):
            _, _, etype, code, value = _EVENT.unpack_from(data, off)
            if etype != EV_KEY or (self.key is not None and code != self.key):
                continue
            if value in (0, 1):  # 2 is auto-repeat
                self.edge(value == 1, now)

    def _run(self) -> None:
        import select

        fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
        try:
            while not self._stop.is_set():
                ready, _, _ = select.select([fd], [], [], 0.05)
                now = time.monotonic()
                if ready:
                    try:
                        data = os.read(fd, _EVENT.size * 64)
                    except BlockingIOError:
                        data = b""
                    if data:
                        self.handle(data, now)
                self.check_hold(now)
        finally:
            os.close(fd)


# -- disk -------------------------------------------------------------------------------------


class DiskGuard:
    """Keeps recording from filling the disk. Call `check()` about once a second."""

    def __init__(self, control: EpisodeControl, min_free_bytes: int) -> None:
        self.control = control
        self.min_free = int(min_free_bytes)
        self.low = False
        self.free = 0

    def check(self) -> None:
        self.free = shutil.disk_usage(self.control.recorder.out).free
        self.low = self.free < self.min_free
        rec = self.control.recorder
        if rec.recording and self.free < self.min_free // 2:
            self.control.stop()

    def allow_start(self) -> bool:
        self.check()
        return not self.low


# -- uploads ----------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Uploader:
    """Copies a packed dataset to `target` in the background, resuming after failures.

    target: a folder path or fsspec URL (the dataset's files go directly in it), or
        `hf://datasets/<owner>/<repo>[/path]` (pushed with `gripstream push`).
    verify: read every uploaded file back and compare SHA-256 (fsspec targets); the Hub
        checks hashes itself.
    interval_s: how often to look for new episodes once everything is up.
    """

    def __init__(
        self,
        dataset: str | Path,
        target: str,
        *,
        verify: bool = True,
        interval_s: float = 10.0,
        storage_options: dict[str, Any] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.root = Path(dataset)
        self.target = target
        self.verify = verify
        self.interval_s = interval_s
        self.storage_options = dict(storage_options or {})
        self.log = log or (lambda m: None)
        key = hashlib.sha256(target.encode()).hexdigest()[:12]
        self.state_path = self.root / SPILL_DIR / f"upload-{key}.json"
        self.state: dict[str, Any] = {"target": target, "files": {}}
        if self.state_path.exists():
            try:
                self.state = json.loads(self.state_path.read_text())
            except ValueError:
                pass
        self.status = "idle"  # idle, uploading, up to date, offline
        self.last_error: str | None = None
        self.last_ok: float | None = None
        self.uploaded_bytes = 0
        self.failures = 0
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._hash_cache: dict[str, tuple[int, int, str]] = {}

    # -- public

    def start(self) -> Uploader:
        self._thread = threading.Thread(target=self._loop, name="gsx-uploader", daemon=True)
        self._thread.start()
        return self

    def poke(self) -> None:
        """Look for new files now (e.g. after an episode was packed)."""
        self._wake.set()

    def stop(self, finish_timeout: float | None = None) -> None:
        """Stop the thread; with `finish_timeout`, first try one last sync for that long."""
        if finish_timeout:
            done = threading.Event()

            def last() -> None:
                try:
                    self.sync()
                except Exception as e:  # noqa: BLE001
                    self.last_error = f"{type(e).__name__}: {e}"
                done.set()

            self._stop.set()
            self._wake.set()
            if self._thread is not None:
                self._thread.join(finish_timeout)
            t = threading.Thread(target=last, daemon=True)
            t.start()
            done.wait(finish_timeout)
            return
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(5)

    def pending(self) -> list[str]:
        """Local files that are not upstream yet (or changed since)."""
        files = self._local_files()
        up = self.state.get("files", {})
        return [rel for rel in files if up.get(rel) != self._hash(rel)]

    def info(self) -> dict[str, Any]:
        try:
            pending = len(self.pending())
        except (OSError, ValueError):
            pending = None
        return {
            "target": self.target,
            "status": self.status,
            "pending_files": pending,
            "uploaded_files": len(self.state.get("files", {})),
            "uploaded_bytes": self.uploaded_bytes,
            "last_ok": self.last_ok,
            "last_error": self.last_error,
        }

    # -- work

    def _loop(self) -> None:
        delay = 5.0
        while not self._stop.is_set():
            try:
                changed = self.sync()
                self.failures = 0
                delay = 5.0
                self.status = "up to date"
                wait = 0.5 if changed else self.interval_s
            except Exception as e:  # noqa: BLE001  network down, target unreachable, ...
                self.failures += 1
                self.status = "offline"
                self.last_error = f"{type(e).__name__}: {e}"[:300]
                self.log(
                    f"upload to {self.target} failed ({self.last_error}); retry in {delay:.0f} s"
                )
                wait = delay
                delay = min(300.0, delay * 2)
            self._wake.wait(wait)
            self._wake.clear()

    def _local_files(self) -> list[str]:
        if not (self.root / "manifest.json").exists():
            return []
        from gripstream.hub.core import dataset_files

        return dataset_files(self.root)

    def _hash(self, rel: str) -> str:
        p = self.root / rel
        st = p.stat()
        cached = self._hash_cache.get(rel)
        if cached and cached[0] == st.st_size and cached[1] == st.st_mtime_ns:
            return cached[2]
        h = _sha256(p)
        self._hash_cache[rel] = (st.st_size, st.st_mtime_ns, h)
        return h

    def sync(self) -> bool:
        """Upload what is new; True if anything was uploaded. Raises on failure."""
        manifest_path = self.root / "manifest.json"
        if not manifest_path.exists():
            return False
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("in_progress") and not manifest.get("shards"):
            return False
        todo = self.pending()
        if not todo:
            self.last_ok = time.time()
            return False
        self.status = "uploading"
        if self.target.startswith("hf://"):
            self._sync_hub()
        else:
            # shards first, then sidecars, the manifest last: a reader of the target never
            # sees a manifest that lists a shard that is not there yet
            order = sorted(todo, key=lambda r: (r == "manifest.json", not r.startswith("shards/")))
            for rel in order:
                self._put(rel)
        self.last_ok = time.time()
        self.last_error = None
        return True

    def _fs(self) -> tuple[Any, str]:
        target = self.target
        if "://" not in target or target.startswith("file://"):
            local = target.removeprefix("file://")
            from fsspec.implementations.local import LocalFileSystem

            return LocalFileSystem(auto_mkdir=True), str(Path(local).absolute())
        import fsspec

        fs, path = fsspec.core.url_to_fs(target, **self.storage_options)
        return fs, str(path)

    def _put(self, rel: str) -> None:
        fs, base = self._fs()
        local = self.root / rel
        digest = self._hash(rel)
        dest = f"{base.rstrip('/')}/{rel}"
        part = dest + ".part"
        parent = dest.rsplit("/", 1)[0]
        try:
            fs.makedirs(parent, exist_ok=True)
        except (OSError, NotImplementedError):
            pass
        fs.put_file(str(local), part)
        if self.verify:
            h = hashlib.sha256()
            with fs.open(part, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            if h.hexdigest() != digest:
                raise OSError(f"{rel}: uploaded copy does not match (hash differs)")
        if fs.exists(dest):
            fs.rm(dest)
        fs.mv(part, dest)
        self.uploaded_bytes += local.stat().st_size
        self.state.setdefault("files", {})[rel] = digest
        self._save_state()
        self.log(f"uploaded {rel}")

    def _sync_hub(self) -> None:
        from gripstream.hub.core import push

        rest = self.target.removeprefix("hf://datasets/").strip("/")
        parts = rest.split("/")
        repo_id = "/".join(parts[:2])
        path_in_repo = "/".join(parts[2:])
        res = push(self.root, repo_id, path_in_repo=path_in_repo, private=True)
        self.uploaded_bytes += res.bytes
        for rel in self._local_files():
            self.state.setdefault("files", {})[rel] = self._hash(rel)
        self._save_state()
        self.log(f"pushed {len(res.uploaded)} files to {self.target}")

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        os.replace(tmp, self.state_path)


# -- status page ------------------------------------------------------------------------------

_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>gripstream recorder</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{font:15px system-ui,sans-serif;margin:1.5em;max-width:44em}
pre{background:#f3f3f3;padding:1em;border-radius:6px;white-space:pre-wrap}
button{font-size:1.1em;margin:0 .4em .6em 0;padding:.4em 1em}
#rec{font-size:1.4em;font-weight:600}</style></head><body>
<h1>gripstream recorder</h1><div id="rec">...</div>
<p><button onclick="cmd('toggle')">start / stop</button><button onclick="cmd('discard')">
discard</button><button onclick="cmd('save')">save take</button></p>
<pre id="s"></pre>
<script>
async function load(){const r=await fetch('status');const s=await r.json();
document.getElementById('rec').textContent=s.recording?('recording episode '+s.episode+' ('+
s.duration_s.toFixed(1)+' s)'):'idle';document.getElementById('s').textContent=
JSON.stringify(s,null,1)}
async function cmd(c){const r=await fetch('command',{method:'POST',headers:{'Content-Type':
'application/json'},body:JSON.stringify({command:c,token:new URLSearchParams(location.search)
.get('token')})});const j=await r.json();if(!j.ok)alert(j.message);load()}
load();setInterval(load,2000);
</script></body></html>"""


def from_this_machine(client: str, headers: Any) -> bool:
    """Whether a command without a token comes from this machine, and not from the page of some
    other site that is open in a browser here.

    Browsers let every page send a POST to localhost, but they name its origin. A page that had
    its own host name point here (DNS rebinding) shows in the Host header instead. Scripts and
    `curl` send no origin."""
    if client not in ("127.0.0.1", "::1"):
        return False
    host = (headers.get("Host") or "").strip().lower()
    own = socket.gethostname().lower()
    name = re.sub(r":\d+$", "", host)
    if name not in ("", "localhost", "127.0.0.1", "[::1]", own, f"{own}.local"):
        return False
    origin = headers.get("Origin")
    if origin is not None and urlsplit(origin).netloc.lower() != host:
        return False
    return headers.get("Sec-Fetch-Site", "none") in ("same-origin", "none")


class StatusServer:
    """`GET /` (a page), `GET /status` (JSON) and `POST /command` for a running recorder.

    Commands are accepted from the same machine (`from_this_machine`: from its scripts and from
    this page, not from other web pages), or from anywhere when `token` is set and sent along
    ({"command": "save", "token": "..."}). With an `OperatorApp`, `/` is the operator app, `/info`
    the plain status page, and `GET /preview/<stream>` returns a camera preview (it also needs the
    token as `?token=` when one is set).
    """

    def __init__(
        self,
        status: Callable[[], dict[str, Any]],
        control: EpisodeControl | None,
        host: str = "127.0.0.1",
        port: int = 8765,
        token: str | None = None,
        operator: Any = None,
    ) -> None:
        self.status = status
        self.control = control
        self.token = token
        self.operator = operator
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code: int, data: Any) -> None:
                self._send(code, json.dumps(data, default=str).encode(), "application/json")

            def do_GET(self) -> None:  # noqa: N802
                path, _, query = self.path.partition("?")
                app = server.operator
                if path == "/" and app is not None:
                    from gripstream.record.operator import operator_page

                    self._send(200, operator_page(), "text/html; charset=utf-8")
                elif path in ("/", "/info"):
                    self._send(200, _PAGE.encode(), "text/html; charset=utf-8")
                elif path == "/status":
                    self._json(200, server.status())
                elif path.startswith("/preview/") and app is not None:
                    self._preview(app, path, query)
                else:
                    self._json(404, {"error": "not found"})

            def _preview(self, app: Any, path: str, query: str) -> None:
                from urllib.parse import parse_qs, unquote

                from gripstream.record.live import encode_preview

                if server.token is not None:
                    given = parse_qs(query).get("token", [""])[0]
                    if given != server.token:
                        self._json(403, {"error": "previews need the token"})
                        return
                got = app.monitor.preview(unquote(path[len("/preview/") :]))
                if got is None:
                    self._json(404, {"error": "no frame yet"})
                    return
                body, ctype = encode_preview(got[0])
                self._send(200, body, ctype)

            def do_POST(self) -> None:  # noqa: N802
                if self.path.split("?", 1)[0] != "/command" or server.control is None:
                    self._json(404, {"error": "not found"})
                    return
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(n) or b"{}")
                except ValueError:
                    body = None
                if not isinstance(body, dict):
                    self._json(400, {"ok": False, "message": "send a JSON object"})
                    return
                if server.token is None:
                    if not from_this_machine(self.client_address[0], self.headers):
                        why = (
                            "only scripts and this page on the recorder's machine may send commands"
                        )
                        self._json(403, {"ok": False, "message": f"{why}; elsewhere set a token"})
                        return
                elif body.get("token") != server.token:
                    self._json(403, {"ok": False, "message": "commands need the token"})
                    return
                cmd = str(body.get("command", ""))
                self._json(200, run_command(server.control, cmd, body))

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        self.port = int(self.httpd.server_address[1])
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> StatusServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


# -- the service ------------------------------------------------------------------------------


class RecordService:
    """Glue for `record --service`: status, disk guard, uploads and buttons around a recorder.

    Call `tick()` about once a second from the recording loop and `close()` at the end.
    """

    def __init__(
        self,
        recorder: Recorder,
        control: EpisodeControl,
        *,
        uploads: list[Uploader] | None = None,
        buttons: list[Button] | None = None,
        min_free_bytes: int | None = None,
        status_host: str | None = None,
        status_port: int | None = None,
        status_token: str | None = None,
        status_file: str | Path | None = None,
        operator: Any = None,
    ) -> None:
        self.recorder = recorder
        self.control = control
        self.operator = operator  # an OperatorApp, served at / of the status page
        self.uploads = list(uploads or [])
        self.buttons = list(buttons or [])
        self.disk = DiskGuard(control, min_free_bytes) if min_free_bytes else None
        self.started = time.time()
        self.status_file = Path(status_file) if status_file else None
        self.server = (
            StatusServer(
                self.status,
                control,
                status_host or "127.0.0.1",
                status_port,
                status_token,
                operator=operator,
            )
            if status_port is not None
            else None
        )
        self._last_packed = recorder.writer.num_episodes

    def start(self) -> RecordService:
        for u in self.uploads:
            u.start()
        for b in self.buttons:
            b.start()
        if self.operator is not None:
            self.operator.start()
        if self.server is not None:
            self.server.start()
        return self

    def allow_start(self) -> bool:
        return self.disk is None or self.disk.allow_start()

    def tick(self) -> None:
        if self.disk is not None:
            self.disk.check()
        packed = self.recorder.writer.num_episodes
        if packed != self._last_packed:
            self._last_packed = packed
            for u in self.uploads:
                u.poke()
        if self.status_file is not None:
            tmp = self.status_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.status(), default=str))
            os.replace(tmp, self.status_file)

    def status(self) -> dict[str, Any]:
        s = dict(self.recorder.status())
        s["uptime_s"] = round(time.time() - self.started, 1)
        s["encoder"] = self.recorder.live_encoder or "cpu"
        s["encoder_errors"] = self.recorder.encoder_errors[-5:]
        s["events"] = [
            {"index": e.index, "status": e.status, "quality": e.quality, "error": e.error}
            for e in self.recorder.events[-10:]
        ]
        if self.recorder.hold_takes:
            s["unsaved_takes"] = self.recorder.takes()
        if self.disk is not None:
            s["disk_free_bytes"] = self.disk.free
            s["disk_low"] = self.disk.low
        s["uploads"] = [u.info() for u in self.uploads]
        if self.operator is not None:
            s["operator"] = self.operator.status()
        return s

    def close(self, upload_timeout: float = 30.0) -> None:
        for b in self.buttons:
            b.stop()
        if self.operator is not None:
            self.operator.close()
        for u in self.uploads:
            u.stop(finish_timeout=upload_timeout)
        if self.server is not None:
            self.server.stop()


def finish_on_signals(control: EpisodeControl) -> Callable[[], None]:
    """SIGTERM and SIGINT end the session cleanly (the open episode is stopped and packed).

    Returns a function that puts the previous handlers back. Main thread only.
    """
    import signal

    def handler(signum: int, _frame: Any) -> None:
        control.finish()

    old = {s: signal.signal(s, handler) for s in (signal.SIGTERM, signal.SIGINT)}

    def restore() -> None:
        for s, h in old.items():
            signal.signal(s, h)

    return restore


def systemd_unit(
    args: list[str],
    *,
    user: str | None = None,
    ros_setup: str | None = None,
    working_dir: str | None = None,
    description: str = "gripstream robot recorder",
) -> str:
    """A systemd unit that runs `gripstream record <args> --service` at boot.

    ros_setup: a ROS 2 setup script to source first (e.g. /opt/ros/humble/setup.bash).
    The unit restarts the recorder if it exits, and stops it with SIGINT so the open
    episode is closed and packed.
    """
    exe = shutil.which("gripstream") or str(Path(sys.executable).with_name("gripstream"))
    cmd = " ".join(shlex.quote(a) for a in [exe, "record", *args, "--service"])
    if ros_setup:
        cmd = f"source {shlex.quote(ros_setup)} && exec {cmd}"
    lines = [
        "[Unit]",
        f"Description={description}",
        "After=network-online.target",
        "Wants=network-online.target",
        "",
        "[Service]",
        "Type=simple",
        *([f"User={user}"] if user else []),
        *([f"WorkingDirectory={working_dir}"] if working_dir else []),
        f"ExecStart=/bin/bash -lc {shlex.quote(cmd)}",
        "KillSignal=SIGINT",
        "TimeoutStopSec=120",
        "Restart=always",
        "RestartSec=3",
        "Environment=PYTHONUNBUFFERED=1",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
        "",
    ]
    return "\n".join(lines)

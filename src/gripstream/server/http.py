"""HTTP layer of the on-prem server: OIDC sign-in routes, per-dataset role checks before the
review dashboard's handlers run, the audit log of every write, and the status page."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import threading
import webbrowser
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from importlib import resources
from typing import Any
from urllib.parse import quote

from gripstream import __version__
from gripstream.review.server import COOKIE, Forbidden, Unauthorized, _Handler
from gripstream.server.app import VISIBLE, OnPremApp
from gripstream.server.config import Identity, ServerConfig, rank
from gripstream.server.oidc import OidcClient, OidcError, pkce_pair

LOGIN_COOKIE = "gs_login"
PAGES = {"/": "index.html", "/index.html": "index.html", "/catalog": "catalog.html"}
PAGES_OWN = {"/status": "status.html"}
STATIC_OWN = {
    "status.js": "text/javascript; charset=utf-8",
    "status.html": "text/html; charset=utf-8",
}
CSP = (
    "default-src 'self'; img-src 'self' data:; media-src 'self' blob:; style-src 'self'; "
    "script-src 'self'; connect-src 'self'"
)

# Least role per write route: (method, route pattern) -> role. "*" matches one path part.
# A route not listed here is refused (404) before the review code sees it.
WRITE_ROLES: list[tuple[str, tuple[str, ...], str]] = [
    ("PUT", ("api", "datasets", "*", "episodes", "*", "annotation"), "reviewer"),
    ("PUT", ("api", "datasets", "*", "episodes", "*", "edits"), "editor"),
    ("PUT", ("api", "datasets", "*", "episodes", "*", "steps"), "editor"),
    ("PUT", ("api", "datasets", "*", "episodes", "*", "masks"), "editor"),  # M45
    ("PUT", ("api", "datasets", "*", "episodes", "*", "final"), "admin"),
    ("POST", ("api", "datasets", "*", "queues"), "admin"),
    ("POST", ("api", "datasets", "*", "queues", "*", "next"), "reviewer"),
    ("POST", ("api", "datasets", "*", "queues", "*", "close"), "admin"),
    ("POST", ("api", "datasets", "*", "score"), "admin"),
    ("POST", ("api", "catalog", "mixture"), "viewer"),
    ("POST", ("api", "catalog", "subset"), "global-admin"),
    ("POST", ("api", "catalog", "update"), "global-admin"),
]


def required_role(method: str, parts: list[str]) -> str | None:
    for m, pat, role in WRITE_ROLES:
        if m == method and len(pat) == len(parts):
            if all(p == "*" or p == x for p, x in zip(pat, parts, strict=True)):
                return role
    return None


def local_path(text: str) -> str:
    """`text` if it is a path on this server, else "/". Browsers take `/\\` for `//`, which starts
    another host's address, and drop tabs and line breaks inside it; in a header, a line break
    would start the next one."""
    return text if re.fullmatch(r"/(?!/)[!-\[\]-~]*", text) else "/"


class SsoHandler(_Handler):
    _status: int = 0
    _pending_audit: tuple[str, list[str], str] | None = None
    app: OnPremApp
    oidc: OidcClient
    server_version = f"gripstream-server/{__version__}"

    # -- identity --------------------------------------------------------------------------

    def _cookies(self) -> dict[str, str]:
        """Cookie values by name. Parsed by hand: http.cookies gives up on the whole header
        when any cookie of the host is unusual, and the identity provider on the same host
        name (another port) sets such cookies."""
        out: dict[str, str] = {}
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, sep, v = part.strip().partition("=")
            if sep and k and k not in out:
                out[k] = v.strip().strip('"')
        return out

    def _identity(self) -> Identity | None:
        if not hasattr(self, "_who"):
            v = self._cookies().get(COOKIE)
            self._who = None if not v else self.app.identity(v)
        return self._who

    def _dataset_of(self, parts: list[str]) -> str | None:
        if len(parts) >= 3 and parts[:2] == ["api", "datasets"]:
            return parts[2]
        return None

    def _user(self) -> Any:
        """The signed-in person, with the role of the dataset this request is about.

        A dataset the person has no role on answers 404, as if it did not exist."""
        who = self._identity()
        if who is None:
            return None
        ds_id = self._dataset_of(self._route())
        user = self.app.scoped(who, ds_id)
        if user is None:
            if ds_id is not None:
                raise KeyError(f"no dataset {ds_id!r}")
            raise Forbidden("you have no role on any dataset; ask an admin for one")
        return user

    def _set_visible(self) -> None:
        who = self._identity()
        if who is None or self.app.policy.is_admin(who):
            VISIBLE.set(None)
        else:
            VISIBLE.set(set(self.app.roles(who)))

    def _cookie(self, value: str, max_age: int) -> dict[str, str]:
        # Lax: the session must arrive on the redirect back from the identity provider. Writes
        # stay safe: they need JSON bodies and a same-origin Origin header (_write_ok).
        attrs = [f"{COOKIE}={value}", "Path=/", "HttpOnly", "SameSite=Lax", f"Max-Age={max_age}"]
        if self.app.cfg.secure_cookie:
            attrs.append("Secure")
        return {"Set-Cookie": "; ".join(attrs)}

    def _redirect(self, url: str, cookies: list[str] | None = None) -> None:
        self.send_response(HTTPStatus.FOUND)
        self.send_header("Location", url)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        for c in cookies or []:
            self.send_header("Set-Cookie", c)
        self.end_headers()

    def send_response(self, code: int, message: str | None = None) -> None:
        self._status = int(code)
        if self._pending_audit is not None:
            self._flush_audit(int(code))
        super().send_response(code, message)

    # -- verbs ------------------------------------------------------------------------------

    def _reset(self) -> None:
        """Forget the last request's state: one handler serves a whole kept-alive connection."""
        for k in ("_who", "_raw"):
            self.__dict__.pop(k, None)
        self._status = 0
        self._body_hash = ""
        self._pending_audit = None

    def do_GET(self) -> None:
        self._reset()
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "unexpected Host header")
        self._set_visible()
        return self._guard(self._get)

    def do_POST(self) -> None:
        self._write("POST")

    def do_PUT(self) -> None:
        self._write("PUT")

    def _write(self, method: str) -> None:
        """Role check, then the review handler. The audit entry is written as the response
        status goes out (send_response), so a client that reads the log right after its
        answer always finds the entry."""
        self._reset()
        parts = self._route()
        is_logout = parts == ["auth", "logout"]
        if not is_logout:
            self._pending_audit = (method, parts, "")
        if not self._write_ok():
            return
        self._set_visible()
        self._guard(lambda: self._read_body(method, parts, is_logout))
        if self._pending_audit is not None:  # no response went out (client gone)
            self._flush_audit(0)

    def _flush_audit(self, status: int) -> None:
        pending, self._pending_audit = self._pending_audit, None
        if pending is None:
            return
        method, parts, note = pending
        ok = 200 <= status < 400
        outcome = "ok" if ok else ("denied" if status in (401, 403, 404, 415) else "error")
        if status >= 400 and not self._body_hash:
            note = note or "refused before reading the body (host, origin or content type)"
        self._audit(method, parts, outcome, note)

    def _read_body(self, method: str, parts: list[str], is_logout: bool) -> None:
        """Read the whole body first: it is hashed for the audit log, and a refused request
        must not leave bytes on a kept-alive connection."""
        length = int(self.headers.get("Content-Length") or 0)
        if length > self._limit(parts):
            from gripstream.review.server import TooLarge

            self.close_connection = True
            raise TooLarge("request body too large")
        self._raw = self.rfile.read(length) if length else b""
        self._body_hash = hashlib.sha256(self._raw).hexdigest()
        self._checked_write(method, parts, is_logout)

    @staticmethod
    def _limit(parts: list[str]) -> int:
        return 16_000_000 if parts[-1:] == ["masks"] else 1_000_000

    def _checked_write(self, method: str, parts: list[str], is_logout: bool) -> None:
        if is_logout:
            return self._logout()
        who = self._identity()
        if who is None:
            raise Unauthorized("sign in first")
        need = required_role(method, parts)
        if need is None:
            raise KeyError("not found")
        if need == "global-admin":
            if not self.app.policy.is_admin(who):
                raise Forbidden("only global admins change the catalog")
        else:
            user = self._user()  # 404 for a dataset without a role
            if rank(user.role) < rank(need):
                raise Forbidden(f"this needs the {need} role (you are {user.role})")
        (self._post if method == "POST" else self._put)()

    def _body(self, limit: int = 1_000_000) -> dict[str, Any]:
        body = json.loads(getattr(self, "_raw", b"") or b"{}")
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
        return body

    def _audit(self, method: str, parts: list[str], outcome: str, note: str = "") -> None:
        who = self._identity()
        ds_id = self._dataset_of(parts)
        role = None
        if who is not None:
            role = (
                self.app.global_role(who) if ds_id is None else self.app.policy.role_for(who, ds_id)
            )
        episode = None
        if ds_id is not None and len(parts) >= 5 and parts[3] == "episodes" and parts[4].isdigit():
            episode = int(parts[4])
        entry: dict[str, Any] = {
            "user": who.name if who else None,
            "role": role,
            "method": method,
            "path": "/" + "/".join(parts),
            "action": _action(parts),
            "dataset": ds_id,
            "episode": episode,
            "status": self._status,
            "outcome": outcome,
            "addr": self.client_address[0],
            "body_sha256": self._body_hash or None,
        }
        if note:
            entry["note"] = note
        self.app.audit.write(**entry)

    # -- routes -----------------------------------------------------------------------------

    def _get(self) -> None:
        path = self.path.split("?", 1)[0]
        parts = self._route()
        if path == "/healthz":
            return self._json({"ok": True, "version": __version__})
        if parts == ["auth", "login"]:
            return self._login()
        if parts == ["auth", "callback"]:
            return self._callback()
        if path in PAGES or path in PAGES_OWN:
            if self._identity() is None:
                return self._redirect("/auth/login?next=" + quote(path, safe="/"))
            if path in PAGES_OWN:
                return self._own_static(PAGES_OWN[path])
            return self._static(PAGES[path])
        if len(parts) == 2 and parts[0] == "static" and parts[1] in STATIC_OWN:
            return self._own_static(parts[1])
        if parts and parts[0] == "api":
            who = self._identity()
            if parts == ["api", "me"]:
                if who is None:
                    return self._json({"team": True, "sso": True, "user": None})
                return self._json(self.app.me_sso(who))
            if who is None:
                raise Unauthorized("sign in first")
            if parts == ["api", "datasets"]:
                vis = set(self.app.roles(who))
                return self._json(
                    {
                        "version": __version__,
                        "datasets": [d.summary() for k, d in self.app.datasets.items() if k in vis],
                        "catalog": self.app.can_use_catalog(who),
                    }
                )
            if parts == ["api", "recordings"]:
                return self._json(self.app.recordings_for(who))
            if parts == ["api", "audit"]:
                return self._audit_list(who)
            if parts[:2] == ["api", "catalog"] and not self.app.can_use_catalog(who):
                raise KeyError("no catalog")
        return super()._get()

    def _audit_list(self, who: Identity) -> None:
        q = self._query()
        limit = max(1, min(int(q.get("limit") or 200), 5000))
        if self.app.policy.is_admin(who):
            dsets = None
        else:
            dsets = {d for d, r in self.app.roles(who).items() if r == "admin"}
            if not dsets:
                raise Forbidden("the audit log is for admins")
        if q.get("dataset"):
            if dsets is not None and q["dataset"] not in dsets:
                raise Forbidden("not an admin of that dataset")
            dsets = {q["dataset"]}
        self._json(self.app.audit.read(dsets, limit, q.get("user") or None))

    def _own_static(self, name: str) -> None:
        body = resources.files("gripstream.server").joinpath("static").joinpath(name).read_bytes()
        self._send(200, body, STATIC_OWN[name], {"Content-Security-Policy": CSP})

    # -- sign-in ----------------------------------------------------------------------------

    def _login(self) -> None:
        state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
        verifier, challenge = pkce_pair()
        try:
            url = self.oidc.authorize_url(state, nonce, challenge)
        except OidcError as e:
            return self._error(HTTPStatus.BAD_GATEWAY, str(e))
        after = local_path(self._query().get("next") or "/")
        value = self.app.signer.sign(
            "login", {"s": state, "n": nonce, "v": verifier, "next": after}, 600
        )
        secure = "; Secure" if self.app.cfg.secure_cookie else ""
        cookie = f"{LOGIN_COOKIE}={value}; Path=/auth; HttpOnly; SameSite=Lax; Max-Age=600{secure}"
        self._redirect(url, [cookie])

    def _callback(self) -> None:
        q = self._query()
        clear = f"{LOGIN_COOKIE}=; Path=/auth; HttpOnly; SameSite=Lax; Max-Age=0"
        m = self._cookies().get(LOGIN_COOKIE)
        st = None if not m else self.app.signer.verify("login", m)
        addr = self.client_address[0]
        if q.get("error"):
            self.app.audit.write(
                user=None, action="login", outcome="denied", addr=addr, note=q["error"][:200]
            )
            return self._error(HTTPStatus.UNAUTHORIZED, f"sign-in refused: {q['error'][:200]}")
        if st is None or not secrets.compare_digest(str(st["s"]), q.get("state", "")):
            self.app.audit.write(
                user=None, action="login", outcome="denied", addr=addr, note="state mismatch"
            )
            return self._error(HTTPStatus.BAD_REQUEST, "sign-in expired or state mismatch; retry")
        try:
            tok = self.oidc.exchange(q.get("code", ""), str(st["v"]))
            claims = self.oidc.verify_id_token(tok["id_token"], str(st["n"]))
            who = self.oidc.identity(claims)
        except OidcError as e:
            self.app.audit.write(
                user=None, action="login", outcome="denied", addr=addr, note=str(e)
            )
            return self._error(HTTPStatus.UNAUTHORIZED, str(e))
        self.app.users.seen(who)
        self.app.audit.write(
            user=who.name,
            action="login",
            outcome="ok",
            addr=addr,
            groups=list(who.groups),
            roles=self.app.roles(who),
        )
        max_age = int(self.app.cfg.session_hours * 3600)
        session = self._cookie(self.app.session_cookie(who), max_age)["Set-Cookie"]
        self._redirect(local_path(str(st.get("next") or "/")), [session, clear])

    def _logout(self) -> None:
        who = self._identity()
        self.app.audit.write(
            user=who.name if who else None,
            action="logout",
            outcome="ok",
            addr=self.client_address[0],
        )
        after = self.app.cfg.public_url + "/"
        try:
            url = self.oidc.logout_url(after) or after
        except OidcError:
            url = after
        body = json.dumps({"ok": True, "redirect": url}).encode()
        self._send(200, body, "application/json", self._cookie("", 0))


def _action(parts: list[str]) -> str:
    """Short name of a write route for the audit log, e.g. "annotation" or "catalog.subset"."""
    if parts[:2] == ["api", "datasets"] and len(parts) >= 4:
        rest = parts[3:]
        if rest[0] == "episodes" and len(rest) >= 3:
            return rest[2]
        if rest[0] == "queues":
            return "queue." + (rest[2] if len(rest) >= 3 else "create")
        return rest[0]
    return ".".join(parts[1:]) or "/"


def make_onprem_server(
    app: OnPremApp, host: str = "0.0.0.0", port: int = 8766, quiet: bool = True
) -> ThreadingHTTPServer:
    oidc = OidcClient(app.cfg.oidc, app.cfg.public_url + "/auth/callback")
    handler = type(
        "Handler",
        (SsoHandler,),
        {"app": app, "oidc": oidc, "allowed_hosts": {"*"}, "quiet": quiet},
    )
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def serve_onprem(
    cfg: ServerConfig,
    host: str = "0.0.0.0",
    port: int = 8766,
    quiet: bool = True,
    on_ready: Any = None,
    open_browser: bool = False,
) -> None:
    app = OnPremApp(cfg)
    server = make_onprem_server(app, host, port, quiet)
    if on_ready is not None:
        on_ready(cfg.public_url + "/", app)
    if open_browser:
        threading.Timer(0.3, webbrowser.open, args=(cfg.public_url + "/",)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.close()

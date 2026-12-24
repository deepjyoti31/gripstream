"""On-prem server (M48): OIDC sign-in against a fake provider, per-dataset roles, audit log."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import random
import secrets
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from gripstream.cli import app as cli_app
from gripstream.server.config import Identity, Policy, ServerConfig, load_config
from gripstream.server.oidc import (
    _SHA256_PREFIX,
    OidcClient,
    OidcError,
    b64url,
    rsa_verify_sha256,
)
from gripstream.testing import make_episode

# -- a tiny RSA key and a fake OpenID provider ----------------------------------------------------


def _is_prime(n: int, rng: random.Random) -> bool:
    if n < 4:
        return n in (2, 3)
    for p in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for _ in range(24):
        x = pow(rng.randrange(2, n - 2), d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _prime(bits: int, rng: random.Random) -> int:
    while True:
        c = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if _is_prime(c, rng):
            return c


def rsa_key(seed: int, bits: int = 1024) -> tuple[int, int, int]:
    rng = random.Random(seed)
    e = 65537
    while True:
        p, q = _prime(bits // 2, rng), _prime(bits // 2, rng)
        phi = (p - 1) * (q - 1)
        if p != q and phi % e:
            return p * q, e, pow(e, -1, phi)


def sign_rs256(key: tuple[int, int, int], message: bytes) -> bytes:
    n, _, d = key
    k = (n.bit_length() + 7) // 8
    t = _SHA256_PREFIX + hashlib.sha256(message).digest()
    em = b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t
    return pow(int.from_bytes(em, "big"), d, n).to_bytes(k, "big")


def make_jwt(key: tuple[int, int, int], claims: dict[str, Any], kid: str = "k1") -> str:
    h = b64url(json.dumps({"alg": "RS256", "typ": "JWT", "kid": kid}).encode())
    p = b64url(json.dumps(claims).encode())
    return f"{h}.{p}.{b64url(sign_rs256(key, f'{h}.{p}'.encode()))}"


KEY = rsa_key(7)
OTHER_KEY = rsa_key(8)


class FakeIdP:
    """Discovery, JWKS and a token endpoint; `authorize` stands in for the login page."""

    def __init__(self) -> None:
        self.codes: dict[str, dict[str, Any]] = {}
        self.client_id, self.secret = "gripstream", "s3cret"
        idp = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def _json(self, obj: Any, status: int = 200) -> None:
                b = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self) -> None:
                if self.path == "/.well-known/openid-configuration":
                    return self._json(
                        {
                            "issuer": idp.issuer,
                            "authorization_endpoint": idp.issuer + "/auth",
                            "token_endpoint": idp.issuer + "/token",
                            "jwks_uri": idp.issuer + "/jwks",
                            "end_session_endpoint": idp.issuer + "/logout",
                        }
                    )
                if self.path == "/jwks":
                    n, e, _ = KEY
                    return self._json(
                        {
                            "keys": [
                                {
                                    "kty": "RSA",
                                    "kid": "k1",
                                    "use": "sig",
                                    "n": b64url(n.to_bytes((n.bit_length() + 7) // 8, "big")),
                                    "e": b64url(e.to_bytes(3, "big")),
                                }
                            ]
                        }
                    )
                self._json({"error": "nope"}, 404)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                form = dict(urllib.parse.parse_qsl(self.rfile.read(n).decode()))
                auth = self.headers.get("Authorization", "")
                want = base64.b64encode(f"{idp.client_id}:{idp.secret}".encode()).decode()
                if auth != "Basic " + want:
                    return self._json({"error": "invalid_client"}, 401)
                c = idp.codes.pop(form.get("code", ""), None)
                if c is None:
                    return self._json({"error": "invalid_grant"}, 400)
                v = form.get("code_verifier", "")
                if b64url(hashlib.sha256(v.encode()).digest()) != c["challenge"]:
                    return self._json({"error": "invalid_grant", "d": "pkce"}, 400)
                now = int(time.time())
                claims = {
                    "iss": idp.issuer,
                    "aud": idp.client_id,
                    "sub": c["user"],
                    "preferred_username": c["user"],
                    "name": c["user"].title(),
                    "groups": c["groups"],
                    "nonce": c["nonce"],
                    "iat": now,
                    "exp": now + 300,
                }
                self._json({"id_token": make_jwt(KEY, claims), "access_token": "x"})

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.issuer = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def authorize(self, url: str, user: str, groups: list[str]) -> str:
        """What the provider's login page does: returns the redirect back to the app."""
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        assert q["code_challenge_method"] == "S256" and q["client_id"] == self.client_id
        code = secrets.token_urlsafe(8)
        self.codes[code] = {
            "user": user,
            "groups": groups,
            "nonce": q["nonce"],
            "challenge": q["code_challenge"],
        }
        return q["redirect_uri"] + "?" + urllib.parse.urlencode({"code": code, "state": q["state"]})

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


# -- unit checks -----------------------------------------------------------------------------------


def test_rsa_verify() -> None:
    n, e, _ = KEY
    sig = sign_rs256(KEY, b"hello")
    assert rsa_verify_sha256(n, e, b"hello", sig)
    assert not rsa_verify_sha256(n, e, b"hellO", sig)
    assert not rsa_verify_sha256(n, e, b"hello", sign_rs256(OTHER_KEY, b"hello"))
    assert not rsa_verify_sha256(n, e, b"hello", sig[1:])


def test_policy_roles() -> None:
    pol = Policy.from_json(
        {
            "admins": {"groups": ["gs-admins"], "users": ["Root"]},
            "grants": [
                {"datasets": ["pick_*"], "groups": ["pick"], "role": "reviewer"},
                {"datasets": "pick_place", "users": ["bob"], "role": "editor"},
                {"datasets": ["*"], "groups": ["all"], "role": "viewer"},
            ],
        }
    )
    bob = Identity("bob", groups=("pick",))
    assert pol.role_for(bob, "pick_place") == "editor"  # the highest matching grant wins
    assert pol.role_for(bob, "pick_cube") == "reviewer"
    assert pol.role_for(bob, "pusht") is None
    assert pol.role_for(Identity("x", groups=("all",)), "pusht") == "viewer"
    assert pol.role_for(Identity("root"), "pusht") == "admin"
    assert pol.roles(bob, ["pick_place", "pusht"]) == {"pick_place": "editor"}
    with pytest.raises(ValueError, match="unknown role"):
        Policy.from_json({"grants": [{"role": "owner", "users": ["a"]}]})
    with pytest.raises(ValueError, match="users or groups"):
        Policy.from_json({"grants": [{"role": "viewer"}]})


def test_id_token_checks(tmp_path: Path) -> None:
    idp = FakeIdP()
    try:
        cfg = ServerConfig.from_json(_raw(idp, tmp_path, [str(tmp_path)]), tmp_path)
        c = OidcClient(cfg.oidc, "http://app/auth/callback")
        now = int(time.time())
        good = {"iss": idp.issuer, "aud": "gripstream", "sub": "a", "nonce": "n1"}
        good |= {"iat": now, "exp": now + 60, "preferred_username": "Ann", "groups": ["/g1"]}
        claims = c.verify_id_token(make_jwt(KEY, good), "n1")
        who = c.identity(claims)
        assert who.name == "ann" and who.groups == ("g1",)
        bad = [
            (make_jwt(KEY, good), "n2", "nonce"),
            (make_jwt(KEY, good | {"aud": "other"}), "n1", "another client"),
            (make_jwt(KEY, good | {"iss": "http://evil"}), "n1", "another issuer"),
            (make_jwt(KEY, good | {"exp": now - 600}), "n1", "expired"),
            (make_jwt(OTHER_KEY, good), "n1", "signature"),
            (make_jwt(KEY, good, kid="nope"), "n1", "unknown signing key"),
        ]
        for tok, nonce, msg in bad:
            with pytest.raises(OidcError, match=msg):
                c.verify_id_token(tok, nonce)
        h = b64url(json.dumps({"alg": "none"}).encode())
        with pytest.raises(OidcError, match="not supported"):
            c.verify_id_token(f"{h}.{b64url(json.dumps(good).encode())}.", "n1")
    finally:
        idp.close()


# -- the server over HTTP --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def datasets(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("zstandard")
    pytest.importorskip("av")
    from gripstream.format import PackOptions, pack

    root = tmp_path_factory.mktemp("onprem")
    for name in ("pick_place", "pusht"):
        eps = [make_episode(i, num_frames=20, image_size=(32, 32)) for i in range(3)]
        pack(eps, root / name, PackOptions(profile="random_access"), name=name)
    return root


def _raw(idp: FakeIdP, tmp: Path, data: list[str]) -> dict[str, Any]:
    return {
        "data": data,
        "state_dir": str(tmp / "state"),
        "public_url": "http://127.0.0.1:0",
        "oidc": {"issuer": idp.issuer, "client_id": "gripstream", "client_secret": "s3cret"},
        "roles": {
            "admins": {"groups": ["gs-admins"]},
            "grants": [
                {"datasets": ["pick_place"], "groups": ["pick-team"], "role": "reviewer"},
                {"datasets": ["pusht"], "users": ["carol"], "role": "editor"},
                {"datasets": ["pick_place"], "users": ["carol"], "role": "viewer"},
            ],
        },
        "recordings": [
            {"name": "cell-1", "status_file": str(tmp / "cell1.json"), "dataset": "pick_place"}
        ],
    }


class Browser:
    """Follows redirects by hand and keeps cookies per path, like a browser would."""

    def __init__(self, base: str, idp: FakeIdP) -> None:
        self.base, self.idp = base, idp
        self.cookies: dict[str, str] = {}

    def _open(
        self, method: str, url: str, body: Any = None, headers: dict[str, str] | None = None
    ) -> tuple[int, Any, Any]:
        h = dict(headers or {})
        data = None
        if method != "GET":
            data = json.dumps(body or {}).encode()
            h.setdefault("Content-Type", "application/json")
        if self.cookies:
            h["Cookie"] = "; ".join(f"{k}={v}" for k, v in self.cookies.items())

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a: Any, **k: Any) -> None:
                return None

        opener = urllib.request.build_opener(NoRedirect)
        req = urllib.request.Request(url, data=data, headers=h, method=method)
        try:
            with opener.open(req) as r:
                status, raw, hdrs = r.status, r.read(), r.headers
        except urllib.error.HTTPError as e:
            status, raw, hdrs = e.code, e.read(), e.headers
        for c in hdrs.get_all("Set-Cookie") or []:
            k, v = c.split(";", 1)[0].split("=", 1)
            if len(c) > 4096:  # browsers ignore it, and what they had stays
                continue
            if v:
                self.cookies[k] = v
            else:
                self.cookies.pop(k, None)
        try:
            return status, json.loads(raw), hdrs
        except ValueError:
            return status, raw, hdrs

    def call(self, method: str, path: str, body: Any = None, **kw: Any) -> tuple[int, Any]:
        st, out, _ = self._open(method, self.base + path, body, **kw)
        return st, out

    def sign_in(self, user: str, groups: list[str], start: str = "/") -> str:
        st, _, h = self._open("GET", self.base + start)
        assert st == 302 and h["Location"].startswith("/auth/login")
        st, _, h = self._open("GET", self.base + h["Location"])
        assert st == 302 and h["Location"].startswith(self.idp.issuer + "/auth?")
        back = self.idp.authorize(h["Location"], user, groups)
        st, out, h = self._open("GET", back.replace("http://127.0.0.1:0", self.base))
        assert st == 302, out
        return str(h["Location"])


@contextlib.contextmanager
def _running(raw: dict[str, Any], tmp: Path) -> Iterator[str]:
    """The server with this config; yields its address."""
    from gripstream.server.app import OnPremApp
    from gripstream.server.http import make_onprem_server

    cfg_path = tmp / "server.json"
    cfg_path.write_text(json.dumps(raw))
    app = OnPremApp(load_config(cfg_path))
    srv = make_onprem_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()
        app.close()


@pytest.fixture
def idp() -> Iterator[FakeIdP]:
    provider = FakeIdP()
    try:
        yield provider
    finally:
        provider.close()


@pytest.fixture
def server(datasets: Path, tmp_path: Path, idp: FakeIdP) -> Iterator[tuple[str, FakeIdP, Path]]:
    data = tmp_path / "data"
    shutil.copytree(datasets, data)
    with _running(_raw(idp, tmp_path, [str(data)]), tmp_path) as base:
        yield base, idp, tmp_path


def _audit(tmp: Path) -> list[dict[str, Any]]:
    path = tmp / "state" / "audit.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_sign_in_and_dataset_visibility(server: tuple[str, FakeIdP, Path]) -> None:
    base, idp, tmp = server
    anon = Browser(base, idp)
    assert anon.call("GET", "/api/datasets")[0] == 401
    assert anon.call("GET", "/api/me")[1]["user"] is None
    assert anon.call("GET", "/healthz")[0] == 200

    alice, bob, carol = (Browser(base, idp) for _ in range(3))
    assert alice.sign_in("alice", ["gs-admins"], "/status") == "/status"
    bob.sign_in("bob", ["pick-team"])
    carol.sign_in("carol", [])
    ids = {
        n: [d["id"] for d in b.call("GET", "/api/datasets")[1]["datasets"]]
        for n, b in (("alice", alice), ("bob", bob), ("carol", carol))
    }
    assert ids == {
        "alice": ["pick_place", "pusht"],
        "bob": ["pick_place"],
        "carol": ["pick_place", "pusht"],
    }
    me = carol.call("GET", "/api/me")[1]
    assert me["roles"] == {"pick_place": "viewer", "pusht": "editor"}
    assert not me["global_admin"]
    # Unusual cookies of other apps on the same host name (an IdP on another port) are fine.
    bob.cookies = {"KC_RESTART": 'a"b,c d', "AUTH@X": "1:2/3", **bob.cookies}
    assert bob.call("GET", "/api/datasets")[0] == 200
    # A dataset without a role does not exist for that person.
    assert bob.call("GET", "/api/datasets/pusht")[0] == 404
    assert bob.call("GET", "/api/datasets/pusht/episodes/0/video/cam_high.mp4")[0] == 404
    # A stranger with no role at all sees nothing.
    dave = Browser(base, idp)
    dave.sign_in("dave", ["other"])
    assert dave.call("GET", "/api/datasets")[1]["datasets"] == []
    # A forged or tampered session cookie is not a session.
    forged = Browser(base, idp)
    # Change the signature's first character: all of its bits count (the last character's low
    # bits do not, so changing only the tail could leave the signature as it was).
    data, mac = alice.cookies["gs_session"].split(".")
    forged.cookies["gs_session"] = f"{data}.{'B' if mac[0] == 'A' else 'A'}{mac[1:]}"
    assert forged.call("GET", "/api/datasets")[0] == 401
    logins = [e for e in _audit(tmp) if e.get("action") == "login"]
    assert {e["user"] for e in logins} == {"alice", "bob", "carol", "dave"}


def test_role_checks_and_audit(server: tuple[str, FakeIdP, Path]) -> None:
    base, idp, tmp = server
    alice, bob, carol = (Browser(base, idp) for _ in range(3))
    alice.sign_in("alice", ["gs-admins"])
    bob.sign_in("bob", ["pick-team"])
    carol.sign_in("carol", [])
    rate = {"rating": "good", "tags": [], "notes": "", "marks": []}
    trim = {"start": 0.1, "end": None, "cuts": [], "splits": []}
    ep = "/api/datasets/{}/episodes/0/{}"
    cases = [
        (bob, "PUT", ep.format("pick_place", "annotation"), rate, 200),  # reviewer rates
        (bob, "PUT", ep.format("pick_place", "edits"), trim, 403),  # but does not edit
        (bob, "PUT", ep.format("pick_place", "final"), {"rating": "bad"}, 403),
        (bob, "PUT", ep.format("pusht", "annotation"), rate, 404),  # no role: hidden
        (carol, "PUT", ep.format("pick_place", "annotation"), rate, 403),  # viewer
        (carol, "PUT", ep.format("pusht", "annotation"), rate, 200),
        (carol, "PUT", ep.format("pusht", "edits"), trim, 200),  # editor edits
        (carol, "PUT", ep.format("pusht", "final"), {"rating": "bad"}, 403),
        (alice, "PUT", ep.format("pick_place", "final"), {"rating": "bad"}, 200),
        (alice, "PUT", ep.format("pusht", "edits"), {}, 200),
        (bob, "PUT", "/api/me/password", {"old": "a", "new": "b" * 9}, 404),
        (alice, "POST", "/api/users", {"name": "x", "password": "y" * 9}, 404),
        (bob, "POST", "/api/datasets/pick_place/queues", {"name": "q"}, 403),
        (alice, "POST", "/api/datasets/pick_place/queues", {"name": "q1", "episodes": [0, 1]}, 201),
    ]
    for who, method, path, body, want in cases:
        st, out = who.call(method, path, body)
        assert st == want, (method, path, st, out)
    # Writes without a session are refused and still logged.
    anon = Browser(base, idp)
    assert anon.call("PUT", ep.format("pick_place", "annotation"), rate)[0] == 401
    # A cross-site page cannot write with someone's cookie.
    st, _ = bob.call(
        "PUT", ep.format("pick_place", "annotation"), rate, headers={"Origin": "http://evil"}
    )
    assert st == 403

    writes = [e for e in _audit(tmp) if e.get("method") in ("PUT", "POST")]
    assert len(writes) == len(cases) + 2  # every write, allowed or not
    for (_who, method, path, _, want), e in zip(cases, writes, strict=False):
        assert (e["method"], e["path"], e["status"]) == (method, path, want)
        assert e["outcome"] == ("ok" if want < 400 else "denied")
        assert e["body_sha256"]
    assert writes[0]["user"] == "bob" and writes[0]["role"] == "reviewer"
    assert writes[0]["dataset"] == "pick_place" and writes[0]["episode"] == 0
    assert writes[0]["action"] == "annotation"
    assert writes[-2]["user"] is None and writes[-2]["outcome"] == "denied"

    # Reading the audit log: global admin all, dataset admins their datasets, others nobody.
    st, log = alice.call("GET", "/api/audit?limit=1000")
    assert st == 200 and len(log) == len(_audit(tmp))
    assert bob.call("GET", "/api/audit")[0] == 403
    st, log = alice.call("GET", "/api/audit?dataset=pusht")
    assert {e["dataset"] for e in log} == {"pusht"}


def test_recordings_status(server: tuple[str, FakeIdP, Path]) -> None:
    base, idp, tmp = server
    (tmp / "cell1.json").write_text(json.dumps({"recording": True, "episode": 4, "packed": 3}))
    bob, dave = Browser(base, idp), Browser(base, idp)
    bob.sign_in("bob", ["pick-team"])
    dave.sign_in("dave", ["other"])
    st, recs = bob.call("GET", "/api/recordings")
    assert st == 200 and recs[0]["name"] == "cell-1" and recs[0]["status"]["episode"] == 4
    assert not recs[0]["stale"]
    assert dave.call("GET", "/api/recordings") == (200, [])  # no role on its dataset
    st, page = bob.call("GET", "/status")
    assert st == 200 and b"Recordings" in page


def test_logout(server: tuple[str, FakeIdP, Path]) -> None:
    base, idp, tmp = server
    b = Browser(base, idp)
    b.sign_in("bob", ["pick-team"])
    st, out = b.call("POST", "/auth/logout", {})
    assert st == 200 and out["redirect"].startswith(idp.issuer + "/logout?")
    assert b.call("GET", "/api/datasets")[0] == 401
    assert _audit(tmp)[-1]["action"] == "logout"


def test_callback_rejects_bad_state(server: tuple[str, FakeIdP, Path]) -> None:
    base, idp, tmp = server
    b = Browser(base, idp)
    st, _, h = b._open("GET", base + "/auth/login")
    back = idp.authorize(h["Location"], "alice", ["gs-admins"])
    other = Browser(base, idp)  # no login cookie: a login started elsewhere
    st, _, _ = other._open("GET", back.replace("http://127.0.0.1:0", base))
    assert st == 400
    assert other.call("GET", "/api/datasets")[0] == 401
    assert _audit(tmp)[-1]["outcome"] == "denied"


def test_serve_check_cli(tmp_path: Path) -> None:
    idp = FakeIdP()
    try:
        cfg = tmp_path / "server.json"
        cfg.write_text(json.dumps(_raw(idp, tmp_path, [str(tmp_path)])))
        r = CliRunner().invoke(cli_app, ["serve", "--config", str(cfg), "--check"])
        assert r.exit_code == 0, r.output
        assert "(ok)" in r.output
        raw = _raw(idp, tmp_path, [str(tmp_path)])
        raw["roles"] = {}
        cfg.write_text(json.dumps(raw))
        r = CliRunner().invoke(cli_app, ["serve", "--config", str(cfg), "--check"])
        assert r.exit_code == 1 and "admins" in r.output
        raw = _raw(idp, tmp_path, [str(tmp_path)])
        del raw["oidc"]["client_secret"]
        raw["oidc"]["client_secret_env"] = "GS_TEST_NO_SUCH_SECRET"
        cfg.write_text(json.dumps(raw))
        r = CliRunner().invoke(cli_app, ["serve", "--config", str(cfg), "--check"])
        assert r.exit_code == 1 and "GS_TEST_NO_SUCH_SECRET" in r.output
    finally:
        idp.close()


@pytest.mark.skipif(sys.version_info < (3, 11), reason="TOML needs Python 3.11+")
def test_example_configs_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRIPSTREAM_OIDC_SECRET", "x")
    deploy = Path(__file__).resolve().parent.parent / "deploy"
    cfg = load_config(deploy / "server.toml")
    assert cfg.oidc.internal_url and cfg.policy.admin_groups


def test_kept_alive_connection_rechecks_the_session(server: tuple[str, FakeIdP, Path]) -> None:
    import http.client

    base, idp, _ = server
    b = Browser(base, idp)
    b.sign_in("bob", ["pick-team"])
    conn = http.client.HTTPConnection(base.split("//")[1])
    try:
        conn.request("GET", "/api/datasets")
        r = conn.getresponse()
        r.read()
        assert r.status == 401
        conn.request(
            "GET", "/api/datasets", headers={"Cookie": f"gs_session={b.cookies['gs_session']}"}
        )
        r = conn.getresponse()
        assert r.status == 200 and json.loads(r.read())["datasets"]
        conn.request("GET", "/api/datasets")  # and the next request does not inherit it
        r = conn.getresponse()
        r.read()
        assert r.status == 401
    finally:
        conn.close()


@pytest.mark.parametrize(
    "after",
    [
        "/\\evil.example",  # browsers read it as //evil.example
        "//evil.example",
        "/\t/evil.example",  # and leave the tab out
        "https://evil.example/",
        "/x\r\nX-Injected: yes",
        "/x\nSet-Cookie: gs_session=stolen",
        "/caf\u00e9",
        "",
    ],
)
def test_sign_in_only_returns_to_this_server(server: tuple[str, FakeIdP, Path], after: str) -> None:
    base, idp, _ = server
    b = Browser(base, idp)
    st, _, h = b._open("GET", f"{base}/auth/login?{urllib.parse.urlencode({'next': after})}")
    back = idp.authorize(h["Location"], "bob", ["pick-team"])
    st, _, h = b._open("GET", back.replace("http://127.0.0.1:0", base))
    assert st == 302 and h["Location"] == "/"
    assert "X-Injected" not in h and len(h.get_all("Set-Cookie")) == 2


def test_local_path() -> None:
    from gripstream.server.http import local_path

    for path in ("/", "/status", "/catalog", "/a//b?c=d&e=%20#f"):
        assert local_path(path) == path


def test_lineage_and_evals_follow_the_roles(datasets: Path, tmp_path: Path, idp: FakeIdP) -> None:
    """The catalog shows nobody the name, place, sources or results of a dataset they have no
    role on, not even as the parent of one they may see."""
    from gripstream.catalog import Catalog
    from gripstream.evals import tag_episodes
    from gripstream.format import PackOptions, pack
    from gripstream.tools import merge, subset

    data = tmp_path / "data"
    pick, pusht = data / "pick_place", data / "pusht"
    shutil.copytree(datasets / "pick_place", pick)
    eps = [make_episode(10 + i, num_frames=20, image_size=(32, 32)) for i in range(3)]
    pack(eps, pusht, PackOptions(profile="random_access"), name="pusht")
    ckpt = tmp_path / "policy.pt"
    ckpt.write_bytes(b"weights")
    subset(pusht, data / "secret_part", [0, 1])  # hidden, and so is what it was made from
    merge([pick, data / "secret_part"], data / "mixed")
    subset(pick, data / "picks", [0, 1])
    subset(data / "picks", data / "moved_on", [0])
    tag_episodes(data / "picks", [0], checkpoint=ckpt, successes=[True], name="moved on")
    m = json.loads((data / "picks" / "manifest.json").read_text())
    m["fingerprint"] = "f" * 64  # the hidden parent of moved_on has changed since
    (data / "picks" / "manifest.json").write_text(json.dumps(m))
    tag_episodes(pick, [0, 1], checkpoint=ckpt, successes=[True, False], train_data=pusht)
    tag_episodes(pusht, [0], checkpoint=ckpt, successes=[True], name="secret-run")

    raw = _raw(idp, tmp_path, [str(data)])
    raw["catalog"] = str(tmp_path / "catalog.sqlite")
    seen = {"datasets": ["mixed", "moved_on"], "groups": ["pick-team"], "role": "viewer"}
    raw["roles"]["grants"].append(seen)
    with Catalog(raw["catalog"]) as cat:
        for d in sorted(data.iterdir()):
            cat.add(str(d))
    with _running(raw, tmp_path) as base:
        alice, bob = Browser(base, idp), Browser(base, idp)
        alice.sign_in("alice", ["gs-admins"])
        bob.sign_in("bob", ["pick-team"])

        full = alice.call("GET", "/api/catalog/lineage")[1]
        assert {n["name"] for n in full["nodes"]} == {
            *("pick_place", "pusht", "secret_part", "mixed", "picks", "moved_on"),
        }
        runs = alice.call("GET", "/api/catalog/evals")[1]["runs"]
        assert {r["name"] for r in runs} == {"", "secret-run", "moved on"}
        assert {(r["train_dataset"] or {}).get("name") for r in runs} == {"pusht", None}

        graph = bob.call("GET", "/api/catalog/lineage")[1]
        names = {n["id"]: n["name"] for n in graph["nodes"]}
        assert sorted(names.values()) == [
            *("(no access)", "(no access)"),
            *("mixed", "moved_on", "pick_place"),
        ]
        made = {(names[e["from"]], e["op"], names[e["to"]]) for e in graph["edges"]}
        assert made == {
            ("pick_place", "merge", "mixed"),
            ("(no access)", "merge", "mixed"),
            ("(no access)", "subset", "moved_on"),
        }
        (run,) = bob.call("GET", "/api/catalog/evals")[1]["runs"]
        assert run["dataset_name"] == "pick_place" and run["train_dataset"] is None
        info = bob.call("GET", "/api/catalog")[1]
        assert {d["name"] for d in info["datasets"]} == {"pick_place", "mixed", "moved_on"}
        for secret in ("secret", str(pusht), str(data / "picks")):
            assert secret not in json.dumps([graph, info])
        assert "secret" not in json.dumps(run)


def test_many_groups_still_sign_in(datasets: Path, tmp_path: Path, idp: FakeIdP) -> None:
    """Directory accounts can be in more groups than fit a cookie; a session outlives a
    restart, and has the groups of the latest sign-in."""
    groups = [f"CN=team-{i:03},OU=Groups,DC=lab,DC=example" for i in range(150)]
    raw = _raw(idp, tmp_path, [str(datasets)])
    with _running(raw, tmp_path) as base:
        bob = Browser(base, idp)
        bob.sign_in("bob", [*groups, "pick-team"])
        assert [d["id"] for d in bob.call("GET", "/api/datasets")[1]["datasets"]] == ["pick_place"]
        assert bob.call("GET", "/api/me")[1]["user"]["groups"] == [*groups, "pick-team"]
    with _running(raw, tmp_path) as base:
        bob.base = base
        assert bob.call("GET", "/api/datasets")[1]["datasets"]
        later = Browser(base, idp)
        later.sign_in("bob", groups)  # no longer in the team
        assert bob.call("GET", "/api/datasets")[1]["datasets"] == []


def test_a_session_does_not_pass_to_the_next_owner_of_a_name(
    datasets: Path, tmp_path: Path, idp: FakeIdP
) -> None:
    from gripstream.server.app import OnPremApp

    app = OnPremApp(ServerConfig.from_json(_raw(idp, tmp_path, [str(datasets)])))
    try:
        first = Identity("ann", groups=("pick-team",), sub="1")
        assert app.identity(app.session_cookie(first)) is None  # never signed in here
        app.users.seen(first)
        cookie = app.session_cookie(first)
        assert app.identity(cookie) == first
        second = Identity("ann", groups=("gs-admins",), sub="2")
        app.users.seen(second)
        assert app.identity(cookie) is None and app.identity(app.session_cookie(second)) == second
    finally:
        app.close()

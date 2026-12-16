"""OpenID Connect sign-in (authorization code flow with PKCE) using only the standard library.

ID tokens are checked here: RS256 signature against the provider's JWKS (PKCS#1 v1.5, done with
Python integers), issuer, audience, authorized party, expiry and the nonce from the login.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import ssl
import threading
import time
import urllib.parse
import urllib.request
from typing import Any

from gripstream.server.config import Identity, OidcConfig

# DER prefix of DigestInfo for SHA-256 (RFC 8017, section 9.2).
_SHA256_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")
LEEWAY_S = 60


class OidcError(Exception):
    """The provider refused, or a token did not check out."""


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def b64url_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def rsa_verify_sha256(n: int, e: int, message: bytes, signature: bytes) -> bool:
    """RSASSA-PKCS1-v1_5 verification with SHA-256."""
    k = (n.bit_length() + 7) // 8
    if len(signature) != k:
        return False
    s = int.from_bytes(signature, "big")
    if s >= n:
        return False
    em = pow(s, e, n).to_bytes(k, "big")
    t = _SHA256_PREFIX + hashlib.sha256(message).digest()
    expected = b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t
    return hmac.compare_digest(em, expected)


def pkce_pair() -> tuple[str, str]:
    """(code_verifier, S256 code_challenge)."""
    verifier = b64url(secrets.token_bytes(32))
    return verifier, b64url(hashlib.sha256(verifier.encode()).digest())


class OidcClient:
    """Talks to one OpenID provider; discovery and keys are fetched lazily and cached."""

    def __init__(self, cfg: OidcConfig, redirect_uri: str, timeout: float = 10.0) -> None:
        self.cfg = cfg
        self.redirect_uri = cfg.redirect_uri or redirect_uri
        self.timeout = timeout
        self._meta: dict[str, Any] | None = None
        self._keys: dict[str, tuple[int, int]] = {}
        self._keys_at = 0.0
        self._lock = threading.Lock()
        self._ssl = ssl.create_default_context(cafile=cfg.ca_file) if cfg.ca_file else None

    # -- transport -----------------------------------------------------------------------------

    def _internal(self, url: str) -> str:
        """Server-side URL for an issuer endpoint (the browser keeps the public one)."""
        if self.cfg.internal_url and url.startswith(self.cfg.issuer):
            return self.cfg.internal_url + url[len(self.cfg.issuer) :]
        return url

    def _fetch(self, url: str, data: dict[str, str] | None = None) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        body = None
        if data is not None:
            body = urllib.parse.urlencode(data).encode()
            headers["Content-Type"] = "application/x-www-form-urlencoded"
            if self.cfg.client_secret:
                cred = f"{_q(self.cfg.client_id)}:{_q(self.cfg.client_secret)}"
                headers["Authorization"] = "Basic " + base64.b64encode(cred.encode()).decode()
        req = urllib.request.Request(self._internal(url), data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=self._ssl) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read()[:300].decode(errors="replace")
            raise OidcError(f"{url}: HTTP {e.code} {detail}") from e
        except (urllib.error.URLError, OSError) as e:
            raise OidcError(f"cannot reach the identity provider at {url}: {e}") from e
        if not isinstance(out, dict):
            raise OidcError(f"{url}: expected a JSON object")
        return out

    def metadata(self) -> dict[str, Any]:
        with self._lock:
            if self._meta is None:
                meta = self._fetch(self.cfg.issuer + "/.well-known/openid-configuration")
                if meta.get("issuer", "").rstrip("/") != self.cfg.issuer:
                    raise OidcError(
                        f"the provider says its issuer is {meta.get('issuer')!r}, "
                        f"not {self.cfg.issuer!r} (set KC_HOSTNAME or fix [oidc] issuer)"
                    )
                self._meta = meta
            return self._meta

    def _key(self, kid: str | None) -> tuple[int, int]:
        now = time.time()
        with self._lock:
            have = kid in self._keys if kid else bool(self._keys)
            if have:
                return self._keys[kid] if kid else next(iter(self._keys.values()))
            if now - self._keys_at < 10:  # a key rotation refetches, an unknown kid does not loop
                raise OidcError(f"unknown signing key {kid!r}")
        jwks = self._fetch(self.metadata()["jwks_uri"])
        keys = {}
        for k in jwks.get("keys", []):
            if k.get("kty") == "RSA" and k.get("use", "sig") == "sig":
                n = int.from_bytes(b64url_decode(k["n"]), "big")
                e = int.from_bytes(b64url_decode(k["e"]), "big")
                keys[k.get("kid") or ""] = (n, e)
        with self._lock:
            self._keys, self._keys_at = keys, now
        if kid and kid in keys:
            return keys[kid]
        if not kid and keys:
            return next(iter(keys.values()))
        raise OidcError(f"unknown signing key {kid!r}")

    # -- the flow ------------------------------------------------------------------------------

    def authorize_url(self, state: str, nonce: str, challenge: str) -> str:
        q = {
            "response_type": "code",
            "client_id": self.cfg.client_id,
            "redirect_uri": self.redirect_uri,
            "scope": self.cfg.scopes,
            "state": state,
            "nonce": nonce,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        return str(self.metadata()["authorization_endpoint"]) + "?" + urllib.parse.urlencode(q)

    def logout_url(self, after: str) -> str | None:
        end = self.metadata().get("end_session_endpoint")
        if not end:
            return None
        q = {"client_id": self.cfg.client_id, "post_logout_redirect_uri": after}
        return str(end) + "?" + urllib.parse.urlencode(q)

    def exchange(self, code: str, verifier: str) -> dict[str, Any]:
        data = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self.redirect_uri,
            "code_verifier": verifier,
        }
        if not self.cfg.client_secret:
            data["client_id"] = self.cfg.client_id  # public client
        tok = self._fetch(self.metadata()["token_endpoint"], data)
        if "id_token" not in tok:
            raise OidcError("the token response has no id_token (is 'openid' in scopes?)")
        return tok

    def verify_id_token(self, token: str, nonce: str, now: float | None = None) -> dict[str, Any]:
        try:
            h64, p64, s64 = token.split(".")
            header = json.loads(b64url_decode(h64))
            claims = json.loads(b64url_decode(p64))
            sig = b64url_decode(s64)
        except (ValueError, json.JSONDecodeError) as e:
            raise OidcError("malformed ID token") from e
        if header.get("alg") != "RS256":
            raise OidcError(f"ID token algorithm {header.get('alg')!r} is not supported (RS256)")
        mod, exp = self._key(header.get("kid"))
        if not rsa_verify_sha256(mod, exp, f"{h64}.{p64}".encode(), sig):
            raise OidcError("bad ID token signature")
        now = time.time() if now is None else now
        if str(claims.get("iss", "")).rstrip("/") != self.cfg.issuer:
            raise OidcError("ID token from another issuer")
        aud = claims.get("aud")
        auds = aud if isinstance(aud, list) else [aud]
        if self.cfg.client_id not in auds:
            raise OidcError("ID token for another client")
        if len(auds) > 1 and claims.get("azp") not in (None, self.cfg.client_id):
            raise OidcError("ID token authorized for another party")
        if float(claims.get("exp", 0)) + LEEWAY_S < now:
            raise OidcError("ID token expired")
        if float(claims.get("iat", now)) - LEEWAY_S > now:
            raise OidcError("ID token issued in the future")
        if not hmac.compare_digest(str(claims.get("nonce", "")), nonce):
            raise OidcError("ID token nonce does not match this login")
        return dict(claims)

    def identity(self, claims: dict[str, Any]) -> Identity:
        name = str(claims.get(self.cfg.username_claim) or claims.get("sub") or "").strip()
        if not name:
            raise OidcError(f"the ID token has no {self.cfg.username_claim!r} claim")
        groups = claims.get(self.cfg.groups_claim) or []
        if isinstance(groups, str):
            groups = [groups]
        return Identity(
            name=name.lower()[:128],
            display=str(claims.get("name") or name)[:128],
            email=str(claims.get("email") or "")[:256],
            groups=tuple(str(g).lstrip("/") for g in groups)[:200],
            sub=str(claims.get("sub", "")),
        )


def _q(s: str) -> str:
    return urllib.parse.quote(s, safe="")

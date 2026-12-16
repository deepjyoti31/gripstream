"""Settings of the on-prem server (`gripstream serve --config FILE`) and its role policy.

The config file is TOML (Python 3.11+) or JSON with the same keys::

    data = ["/data/datasets"]          # packed datasets, or folders that hold them
    state_dir = "/state"               # session key, audit log, known users
    public_url = "http://localhost:8766"
    catalog = "/data/catalog.db"       # optional: adds /catalog

    [oidc]
    issuer = "http://localhost:8080/realms/gripstream"
    internal_url = "http://keycloak:8080/realms/gripstream"   # optional, server-side calls
    client_id = "gripstream"
    client_secret_env = "GRIPSTREAM_OIDC_SECRET"
    groups_claim = "groups"

    [roles]
    admins = { groups = ["gs-admins"] }
    [[roles.grants]]
    datasets = ["pick_*"]
    groups = ["pick-team"]
    role = "reviewer"

    [[recordings]]
    name = "cell-1"
    status_file = "/data/recordings/cell-1.json"
    dataset = "pick_place"

Roles, lowest first: viewer (browse and play), reviewer (+ rate and tag, review queues),
editor (+ trims, cuts, splits and subtask steps), admin (+ final ratings, queues, agreement,
audit log of the dataset). Global admins are admin on every dataset and also run catalog
writes and see the whole audit log.
"""

from __future__ import annotations

import fnmatch
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROLES = ("viewer", "reviewer", "editor", "admin")
RANK = {r: i for i, r in enumerate(ROLES)}


def rank(role: str | None) -> int:
    """Position of a role (-1 for none), for comparisons."""
    return -1 if role is None else RANK[role]


@dataclass
class Identity:
    """Who a signed-in person is, from the identity provider's ID token."""

    name: str  # the username claim, lower case
    display: str = ""
    email: str = ""
    groups: tuple[str, ...] = ()
    sub: str = ""


@dataclass
class Grant:
    role: str
    datasets: tuple[str, ...] = ("*",)
    users: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()

    def matches(self, who: Identity, ds_id: str) -> bool:
        if not any(fnmatch.fnmatchcase(ds_id, p) for p in self.datasets):
            return False
        return who.name in self.users or bool(set(who.groups) & set(self.groups))


@dataclass
class Policy:
    """Maps an identity and a dataset id to a role, or None (the dataset stays hidden)."""

    admin_users: tuple[str, ...] = ()
    admin_groups: tuple[str, ...] = ()
    grants: list[Grant] = field(default_factory=list)

    def is_admin(self, who: Identity) -> bool:
        return who.name in self.admin_users or bool(set(who.groups) & set(self.admin_groups))

    def role_for(self, who: Identity, ds_id: str) -> str | None:
        if self.is_admin(who):
            return "admin"
        best: str | None = None
        for g in self.grants:
            if g.matches(who, ds_id) and rank(g.role) > rank(best):
                best = g.role
        return best

    def roles(self, who: Identity, ds_ids: list[str]) -> dict[str, str]:
        """Role per dataset, only for the datasets the person may see."""
        out = {}
        for d in ds_ids:
            r = self.role_for(who, d)
            if r is not None:
                out[d] = r
        return out

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> Policy:
        admins = raw.get("admins") or {}
        grants = []
        for g in raw.get("grants") or []:
            role = str(g.get("role", ""))
            if role not in RANK:
                raise ValueError(f"unknown role {role!r} (use one of {', '.join(ROLES)})")
            ds = g.get("datasets", ["*"])
            grants.append(
                Grant(
                    role=role,
                    datasets=tuple([ds] if isinstance(ds, str) else ds),
                    users=tuple(str(u).lower() for u in g.get("users") or []),
                    groups=tuple(str(x) for x in g.get("groups") or []),
                )
            )
            if not grants[-1].users and not grants[-1].groups:
                raise ValueError("a role grant needs users or groups")
        return cls(
            admin_users=tuple(str(u).lower() for u in admins.get("users") or []),
            admin_groups=tuple(str(x) for x in admins.get("groups") or []),
            grants=grants,
        )


@dataclass
class OidcConfig:
    issuer: str
    client_id: str
    client_secret: str | None = None
    internal_url: str | None = None  # where the server reaches the issuer (Docker networks)
    scopes: str = "openid profile email"
    username_claim: str = "preferred_username"
    groups_claim: str = "groups"
    ca_file: str | None = None  # CA bundle for an IdP with a private certificate
    redirect_uri: str | None = None  # default: <public_url>/auth/callback


@dataclass
class Recording:
    """A recorder that writes its status JSON (`gripstream record --status-file`)."""

    name: str
    status_file: Path
    dataset: str | None = None  # dataset id: who may see it; None: global admins only


@dataclass
class ServerConfig:
    data: list[Path]
    state_dir: Path
    oidc: OidcConfig
    policy: Policy
    public_url: str = "http://localhost:8766"
    catalog: Path | None = None
    cache_dir: Path | None = None
    recordings: list[Recording] = field(default_factory=list)
    blind: bool = True
    min_votes: int = 1
    session_hours: float = 12.0

    @property
    def secure_cookie(self) -> bool:
        return self.public_url.startswith("https://")

    @classmethod
    def from_json(cls, raw: dict[str, Any], base: Path | None = None) -> ServerConfig:
        base = base or Path.cwd()

        def path(v: Any) -> Path:
            p = Path(os.path.expandvars(str(v))).expanduser()
            return p if p.is_absolute() else base / p

        o = raw.get("oidc")
        if not isinstance(o, dict) or not o.get("issuer") or not o.get("client_id"):
            raise ValueError("the config needs [oidc] with issuer and client_id")
        secret = o.get("client_secret")
        if o.get("client_secret_env"):
            env = str(o["client_secret_env"])
            secret = os.environ.get(env) or secret
            if not secret:
                raise ValueError(f"set {env} (the OIDC client secret) in the environment")
        oidc = OidcConfig(
            issuer=str(o["issuer"]).rstrip("/"),
            client_id=str(o["client_id"]),
            client_secret=secret or None,
            internal_url=str(o["internal_url"]).rstrip("/") if o.get("internal_url") else None,
            scopes=str(o.get("scopes", "openid profile email")),
            username_claim=str(o.get("username_claim", "preferred_username")),
            groups_claim=str(o.get("groups_claim", "groups")),
            ca_file=str(path(o["ca_file"])) if o.get("ca_file") else None,
            redirect_uri=o.get("redirect_uri"),
        )
        data = raw.get("data")
        if isinstance(data, str):
            data = [data]
        if not data and not raw.get("catalog"):
            raise ValueError("the config needs data (dataset folders) or catalog")
        if not raw.get("state_dir"):
            raise ValueError("the config needs state_dir (sessions, audit log)")
        recs = []
        for r in raw.get("recordings") or []:
            if not r.get("name") or not r.get("status_file"):
                raise ValueError("a recording needs name and status_file")
            recs.append(Recording(str(r["name"]), path(r["status_file"]), r.get("dataset")))
        cfg = cls(
            data=[path(d) for d in data or []],
            state_dir=path(raw["state_dir"]),
            oidc=oidc,
            policy=Policy.from_json(raw.get("roles") or {}),
            public_url=str(raw.get("public_url", "http://localhost:8766")).rstrip("/"),
            catalog=path(raw["catalog"]) if raw.get("catalog") else None,
            cache_dir=path(raw["cache_dir"]) if raw.get("cache_dir") else None,
            recordings=recs,
            blind=bool(raw.get("blind", True)),
            min_votes=int(raw.get("min_votes", 1)),
            session_hours=float(raw.get("session_hours", 12.0)),
        )
        if not cfg.policy.admin_users and not cfg.policy.admin_groups:
            raise ValueError("the config needs [roles] admins (users or groups)")
        return cfg


def load_config(path: str | Path) -> ServerConfig:
    """Read a TOML (Python 3.11+) or JSON config file."""
    path = Path(path)
    text = path.read_text()
    if path.suffix == ".json":
        raw = json.loads(text)
    else:
        if sys.version_info >= (3, 11):
            import tomllib
        else:  # pragma: no cover - Python 3.10
            try:
                import tomli as tomllib  # type: ignore[import-not-found,no-redef,unused-ignore]
            except ImportError as e:
                raise ValueError("TOML configs need Python 3.11+ (or tomli); use JSON") from e
        raw = tomllib.loads(text)
    return ServerConfig.from_json(raw, base=path.resolve().parent)

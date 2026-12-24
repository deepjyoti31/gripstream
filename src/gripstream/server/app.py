"""The on-prem app: the review dashboard's datasets, team review, labels and catalog, with
people signed in through OIDC and a role per dataset instead of local accounts."""

from __future__ import annotations

import contextvars
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gripstream.review.server import Forbidden, ReviewApp, TeamConfig, Unauthorized, _Dataset
from gripstream.server.audit import AuditLog
from gripstream.server.config import Identity, ServerConfig, rank
from gripstream.server.oidc import b64url, b64url_decode

# Dataset ids the current request may see (None: no filter). Set by the HTTP handler.
VISIBLE: contextvars.ContextVar[set[str] | None] = contextvars.ContextVar("visible", default=None)


@dataclass
class SsoUser:
    """A signed-in person as the review code sees them, scoped to one dataset's role.

    The review code checks `is_admin`, `name` and `public()`; `role` is the role on the
    dataset of the current request (or the person's global role for other routes).
    """

    name: str
    display: str
    role: str
    groups: tuple[str, ...] = ()
    email: str = ""
    disabled: bool = False
    created: str = ""
    sub: str = ""  # the identity provider's id of the account

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def public(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display": self.display or self.name,
            "role": self.role,
            "disabled": False,
            "created": self.created,
        }


class SessionSigner:
    """HMAC-signed cookies: the session (who) and the short-lived login state (PKCE)."""

    def __init__(self, state_dir: Path) -> None:
        key_path = state_dir / "session.key"
        if not key_path.exists():
            state_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(secrets.token_bytes(32))
        self._key = key_path.read_bytes()

    def sign(self, kind: str, payload: dict[str, Any], max_age_s: float) -> str:
        body = dict(payload, k=kind, exp=int(time.time() + max_age_s))
        data = b64url(json.dumps(body, separators=(",", ":")).encode())
        mac = hmac.new(self._key, data.encode(), hashlib.sha256).digest()
        return f"{data}.{b64url(mac)}"

    def verify(self, kind: str, value: str) -> dict[str, Any] | None:
        try:
            data, mac = value.split(".")
            good = hmac.new(self._key, data.encode(), hashlib.sha256).digest()
            if not hmac.compare_digest(b64url_decode(mac), good):
                return None
            body = json.loads(b64url_decode(data))
        except (ValueError, json.JSONDecodeError):
            return None
        if not isinstance(body, dict) or body.get("k") != kind or body.get("exp", 0) < time.time():
            return None
        return body


class KnownUsers:
    """People who signed in at least once (`STATE_DIR/known_users.json`), with what the identity
    provider said about them the last time: their groups, which the policy turns into roles, and
    names for display, queue assignees and the admin's user list."""

    def __init__(self, state_dir: Path) -> None:
        self.path = state_dir / "known_users.json"
        self._lock = threading.Lock()
        self.users: dict[str, SsoUser] = {}
        self.last: dict[str, str] = {}
        if self.path.exists():
            for name, u in json.loads(self.path.read_text()).items():
                self.users[name] = SsoUser(
                    name,
                    u.get("display", name),
                    "viewer",
                    tuple(u.get("groups", [])),
                    u.get("email", ""),
                    created=u.get("first_login", ""),
                    sub=u.get("sub", ""),
                )
                self.last[name] = u.get("last_login", "")

    def seen(self, who: Identity) -> None:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock:
            old = self.users.get(who.name)
            self.users[who.name] = SsoUser(
                who.name,
                who.display,
                "viewer",
                who.groups,
                who.email,
                created=old.created if old else now,
                sub=who.sub,
            )
            self.last[who.name] = now
            out = {
                n: {
                    "display": u.display,
                    "groups": list(u.groups),
                    "email": u.email,
                    "sub": u.sub,
                    "first_login": u.created,
                    "last_login": self.last.get(n, ""),
                }
                for n, u in self.users.items()
            }
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(out, indent=2))
            os.replace(tmp, self.path)

    def get(self, name: str) -> SsoUser | None:
        return self.users.get(name)


class OnPremApp(ReviewApp):
    """ReviewApp in team mode with SSO identities and per-dataset roles."""

    def __init__(self, cfg: ServerConfig, embedder: Any = None) -> None:
        self.cfg = cfg
        cfg.state_dir.mkdir(parents=True, exist_ok=True)
        team = TeamConfig(
            cfg.state_dir,
            blind=cfg.blind,
            min_votes=cfg.min_votes,
            session_hours=cfg.session_hours,
            secure_cookie=cfg.secure_cookie,
        )
        catalog = cfg.catalog if cfg.catalog is not None and cfg.catalog.exists() else None
        super().__init__(cfg.data, cfg.cache_dir, embedder=embedder, team=team, catalog=catalog)
        self.policy = cfg.policy
        self.signer = SessionSigner(cfg.state_dir)
        self.audit = AuditLog(cfg.state_dir / "audit.jsonl")

    def _start_team(self, team: TeamConfig) -> None:
        from gripstream.review.team import Queues, Reviews

        self.users = KnownUsers(team.state_dir)
        for ds in self.datasets.values():
            ds.blind = team.blind
            ds.reviews = Reviews(ds.root, ds.annotations.name, team.min_votes)
            ds.queues = Queues(ds.root)
            self._import_single_user_edits(ds)
            ds.reviews.write_consensus(ds.annotations)

    # -- identities and roles ------------------------------------------------------------------

    def session_cookie(self, who: Identity) -> str:
        """Says who is signed in, and no more: with a few dozen groups in it a cookie passes the
        4096 bytes that browsers take. The rest is kept here (`KnownUsers.seen`)."""
        body = {"name": who.name, "sub": who.sub}
        return self.signer.sign("session", body, self.cfg.session_hours * 3600)

    def identity(self, cookie: str) -> Identity | None:
        """Who a session cookie belongs to, with the groups of their latest sign-in."""
        body = self.signer.verify("session", cookie)
        user = None if body is None else self.users.get(str(body["name"]))
        if body is None or user is None:
            return None
        if user.sub and body.get("sub") != user.sub:  # the name has gone to another account
            return None
        return Identity(user.name, user.display, user.email, user.groups, user.sub)

    def roles(self, who: Identity) -> dict[str, str]:
        return self.policy.roles(who, list(self.datasets))

    def global_role(self, who: Identity) -> str | None:
        """admin for global admins, else viewer if the person may see any dataset."""
        if self.policy.is_admin(who):
            return "admin"
        return "viewer" if self.roles(who) else None

    def scoped(self, who: Identity, ds_id: str | None) -> SsoUser | None:
        role = self.global_role(who) if ds_id is None else self.policy.role_for(who, ds_id)
        if role is None:
            return None
        return SsoUser(who.name, who.display or who.name, role, who.groups, who.email)

    def can_use_catalog(self, who: Identity) -> bool:
        return self.catalog is not None and self.global_role(who) is not None

    def recordings_for(self, who: Identity) -> list[dict[str, Any]]:
        out = []
        is_admin = self.policy.is_admin(who)
        for r in self.cfg.recordings:
            if not (is_admin or (r.dataset and self.policy.role_for(who, r.dataset))):
                continue
            item: dict[str, Any] = {"name": r.name, "dataset": r.dataset}
            try:
                st = r.status_file.stat()
                item["status"] = json.loads(r.status_file.read_text())
                item["age_s"] = round(time.time() - st.st_mtime, 1)
                item["stale"] = item["age_s"] > 10
            except FileNotFoundError:
                item["status"], item["stale"], item["error"] = None, True, "no status file yet"
            except (OSError, json.JSONDecodeError) as e:
                item["status"], item["stale"], item["error"] = None, True, str(e)
            out.append(item)
        return out

    def me_sso(self, who: Identity) -> dict[str, Any]:
        roles = self.roles(who)
        grole = self.global_role(who)
        return {
            "team": True,
            "sso": True,
            "user": {
                "name": who.name,
                "display": who.display or who.name,
                "role": grole or "none",
                "email": who.email,
                "groups": list(who.groups),
            },
            "global_admin": self.policy.is_admin(who),
            "roles": roles,
            "catalog": self.can_use_catalog(who),
            "recordings": bool(self.recordings_for(who)),
            "blind": self.cfg.blind,
            "min_votes": self.cfg.min_votes,
        }

    # -- overrides of the review app -----------------------------------------------------------

    def _may_edit(self, ds: _Dataset, user: Any) -> None:
        if user is None:
            raise Unauthorized("sign in first")
        if rank(user.role) < rank("editor"):
            raise Forbidden("editing episodes needs the editor or admin role on this dataset")

    def users_list(self) -> list[dict[str, Any]]:
        counts: dict[str, int] = {}
        for ds in self.datasets.values():
            for votes in ds.reviews.all_votes().values():
                for u in votes:
                    counts[u] = counts.get(u, 0) + 1
        out = []
        for n, u in sorted(self.users.users.items()):
            who = Identity(n, u.display, u.email, u.groups)
            out.append(
                {
                    **u.public(),
                    "role": self.global_role(who) or "none",
                    "roles": self.roles(who),
                    "groups": list(u.groups),
                    "last_login": self.users.last.get(n, ""),
                    "reviews": counts.get(n, 0),
                }
            )
        return out

    def add_user(self, body: dict[str, Any]) -> dict[str, Any]:
        raise KeyError("accounts live in the identity provider")

    def update_user(self, name: str, body: dict[str, Any]) -> dict[str, Any]:
        raise KeyError("accounts live in the identity provider")

    def change_password(self, user: Any, body: dict[str, Any]) -> str:
        raise KeyError("passwords live in the identity provider")

    # The catalog lists every catalogued dataset; people only get the ones they may see.

    def _visible_ids(self) -> set[str] | None:
        return VISIBLE.get()

    def catalog_info(self) -> dict[str, Any]:
        out = super().catalog_info()
        vis = self._visible_ids()
        if vis is not None:
            out["datasets"] = [d for d in out["datasets"] if d.get("review_id") in vis]
            for d in out["datasets"]:
                d.pop("lineage", None)  # names the datasets it was made from: catalog_lineage()
            out["summary"] = _summary(out["summary"], out["datasets"])
        return out

    def catalog_lineage(self) -> dict[str, Any]:
        vis = self._visible_ids()
        if vis is None:
            return super().catalog_lineage()
        cat, ids = self._need_catalog(), self._review_ids()
        ds = cat.datasets()
        shown = {d["location"] for d in ds if ids.get(d["location"]) in vis}
        return _hide_parents(cat.lineage(shown), [d for d in ds if d["location"] not in shown])

    def catalog_evals(self) -> dict[str, Any]:
        out = super().catalog_evals()
        vis = self._visible_ids()
        if vis is not None:
            out["runs"] = [r for r in out["runs"] if r["review_id"] in vis]
            for r in out["runs"]:
                if r["train_dataset"] and r["train_dataset"]["review_id"] not in vis:
                    r["train_dataset"] = None  # as if it were not catalogued
        return out

    def catalog_search(self, params: dict[str, Any]) -> dict[str, Any]:
        out = super().catalog_search(params)
        vis = self._visible_ids()
        if vis is not None:
            hits = [h for h in out["hits"] if h.get("review_id") in vis]
            per: dict[str, int] = {}
            for h in hits:
                per[h["dataset"]] = per.get(h["dataset"], 0) + 1
            out.update(
                hits=hits,
                episodes=len(hits),
                frames=int(sum(h.get("length", 0) for h in hits)),
                per_dataset=per,
            )
        return out

    def _catalog_hits(self, params: dict[str, Any]) -> tuple[Any, list[Any], dict[str, Any]]:
        vis = self._visible_ids()
        if vis is None:
            return super()._catalog_hits(params)
        ids = self._review_ids()
        q, hits, opts = super()._catalog_hits(params)
        hits = [h for h in hits if ids.get(h.dataset) in vis]
        if not hits:
            raise ValueError("the search found no episodes")
        return q, hits, opts


def _hide_parents(graph: dict[str, Any], hidden: list[dict[str, Any]]) -> dict[str, Any]:
    """A lineage graph without the names and places of `hidden` datasets, nor what they were made
    from. That something was made from one of them stays visible."""
    prints = {d["fingerprint"] for d in hidden if d["fingerprint"]}
    names = {d["name"] for d in hidden} | {Path(d["location"]).name for d in hidden}
    nodes = {n["id"]: n for n in graph["nodes"]}

    def is_hidden(n: dict[str, Any]) -> bool:
        if n["catalogued"] or n["source"]:  # one of theirs, or raw data that is no dataset
            return False
        # one that has changed since is not found by its fingerprint, but by the name of its folder
        return n["id"] in prints or n["name"] in names or Path(n["location"]).name in names

    parents: dict[str, list[dict[str, Any]]] = {}
    for e in graph["edges"]:
        parents.setdefault(e["to"], []).append(e)
    out: dict[str, dict[str, Any]] = {}
    edges = []
    todo = [n["id"] for n in graph["nodes"] if n["catalogued"]]
    label: dict[str, str] = {}
    while todo:
        key = todo.pop(0)
        if key in out:
            continue
        out[key] = nodes[key]
        for e in parents.get(key, []):
            start = e["from"]
            if is_hidden(nodes[start]):
                start = label.setdefault(start, f"hidden-{len(label) + 1}")
                out[start] = {
                    "id": start,
                    "name": "(no access)",
                    "location": "",
                    "catalogued": False,
                    "source": False,
                }
            else:
                todo.append(start)
            edges.append({**e, "from": start})
    return {"nodes": list(out.values()), "edges": edges}


def _summary(full: dict[str, Any], dsets: list[dict[str, Any]]) -> dict[str, Any]:
    """The catalog summary counted over the visible datasets only."""
    tasks: dict[str, int] = {}
    for d in dsets:
        for t in d.get("tasks") or []:
            if isinstance(t, dict) and t.get("task"):
                tasks[t["task"]] = tasks.get(t["task"], 0) + int(t.get("episodes") or 0)
            elif isinstance(t, str):
                tasks[t] = tasks.get(t, 0) + 1
    return {
        "path": full.get("path"),
        "datasets": len(dsets),
        "episodes": sum(int(d.get("num_episodes") or 0) for d in dsets),
        "frames": sum(int(d.get("num_frames") or 0) for d in dsets),
        "robots": sorted({d["robot"] for d in dsets if d.get("robot")}),
        "cameras": sorted({c["name"] for d in dsets for c in d.get("cameras") or []}),
        "source_formats": sorted({d["source_format"] for d in dsets if d.get("source_format")}),
        "tasks": [
            {"task": t, "episodes": n} for t, n in sorted(tasks.items(), key=lambda x: -x[1])
        ],
        "embedding_models": sorted({d["embed_model"] for d in dsets if d.get("embed_model")}),
    }

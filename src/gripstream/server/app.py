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
from dataclasses import asdict, dataclass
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
    """People who signed in at least once (`STATE_DIR/known_users.json`), for display names,
    queue assignees and the admin's user list. Roles come from the policy, not from here."""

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
            )
            self.last[who.name] = now
            out = {
                n: {
                    "display": u.display,
                    "groups": list(u.groups),
                    "email": u.email,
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
        return self.signer.sign("session", asdict(who), self.cfg.session_hours * 3600)

    def identity(self, cookie: str) -> Identity | None:
        body = self.signer.verify("session", cookie)
        if body is None:
            return None
        return Identity(
            name=str(body["name"]),
            display=str(body.get("display", "")),
            email=str(body.get("email", "")),
            groups=tuple(body.get("groups", [])),
            sub=str(body.get("sub", "")),
        )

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
            out["summary"] = _summary(out["summary"], out["datasets"])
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

"""Team review: accounts, sessions, per-reviewer reviews, review queues and consensus.

`gripstream review --team STATE_DIR` turns the dashboard into a small multi-user server:

- **Accounts** live in `STATE_DIR/users.json` (scrypt password hashes, roles admin or
  reviewer); sessions are signed cookies (HMAC with `STATE_DIR/secret.key`), so a restart
  keeps people logged in and a password change logs out that user's other sessions.
- **Reviews**: every reviewer keeps their own rating, tags, notes and marks per episode, in a
  `reviews.json` sidecar next to the dataset's manifest.
- **Consensus** goes to `annotations.json`, so training code and the dataset tools read team
  reviews exactly like single-user ones: an admin's final rating if there is one, else the
  majority rating once an episode has `min_votes` ratings, else no rating (a tie stays
  unrated); tags are the union, notes are joined with the author's name, marks are merged.
- **Queues** (`queues.json`): an admin picks episodes and how many reviewers each needs;
  "next" hands each reviewer an episode they have not rated that still needs ratings, holding
  it for them for a while so two people are not sent the same one.
"""

from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from gripstream.annotations import Annotations, EpisodeAnnotation, Mark

USERS_FILE = "users.json"
SECRET_FILE = "secret.key"
REVIEWS_FILE = "reviews.json"
QUEUES_FILE = "queues.json"
ROLES = ("admin", "reviewer")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,31}$")
MIN_PASSWORD = 8
SCRYPT = {"n": 2**14, "r": 8, "p": 1}
LEASE_S = 20 * 60


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, data: Any, private: bool = False) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".json", dir=path.parent)
    try:
        if private:
            os.chmod(tmp, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=1)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# -- passwords -----------------------------------------------------------------------------------


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, dklen=32, **SCRYPT)
    params = f"{SCRYPT['n']}${SCRYPT['r']}${SCRYPT['p']}"
    return f"scrypt${params}${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def check_password(password: str, stored: str) -> bool:
    try:
        kind, n, r, p, salt, digest = stored.split("$")
        if kind != "scrypt":
            return False
        got = hashlib.scrypt(
            password.encode(),
            salt=base64.b64decode(salt),
            dklen=32,
            n=int(n),
            r=int(r),
            p=int(p),
        )
        return hmac.compare_digest(got, base64.b64decode(digest))
    except (ValueError, TypeError):
        return False


_DUMMY = hash_password(secrets.token_hex(8))  # equal work for unknown user names


# -- users and sessions --------------------------------------------------------------------------


@dataclass
class User:
    name: str
    role: str = "reviewer"
    display: str = ""
    password: str = ""
    created: str = ""
    epoch: int = 0  # bumped on password change: older session cookies stop working
    disabled: bool = False

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def public(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display": self.display or self.name,
            "role": self.role,
            "disabled": self.disabled,
            "created": self.created,
        }


class UserStore:
    """Accounts in `STATE_DIR/users.json`. Thread-safe; saves atomically with mode 0600."""

    def __init__(self, state_dir: str | Path) -> None:
        self.dir = Path(state_dir).expanduser()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / USERS_FILE
        self.lock = threading.Lock()
        self.users: dict[str, User] = {}
        if self.path.exists():
            data = json.loads(self.path.read_text())
            if data.get("format") != "gsx-review-users":
                raise ValueError(f"{self.path}: not a gripstream users file")
            for name, u in (data.get("users") or {}).items():
                self.users[name] = User(name=name, **{k: v for k, v in u.items() if k != "name"})

    def _save(self) -> None:
        data = {
            "format": "gsx-review-users",
            "version": 1,
            "users": {
                n: {k: v for k, v in asdict(u).items() if k != "name"}
                for n, u in sorted(self.users.items())
            },
        }
        _write_json(self.path, data, private=True)

    @staticmethod
    def _check_password(password: str) -> None:
        if len(password) < MIN_PASSWORD:
            raise ValueError(f"passwords need at least {MIN_PASSWORD} characters")

    def add(self, name: str, password: str, role: str = "reviewer", display: str = "") -> User:
        name = name.strip().lower()
        if not NAME_RE.match(name):
            raise ValueError(
                "user names are 1 to 32 of a-z, 0-9, _, . and -, starting with a letter or digit"
            )
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        self._check_password(password)
        with self.lock:
            if name in self.users:
                raise ValueError(f"user {name!r} already exists")
            u = User(name, role, display.strip()[:64], hash_password(password), _now())
            self.users[name] = u
            self._save()
            return u

    def update(
        self,
        name: str,
        *,
        password: str | None = None,
        role: str | None = None,
        display: str | None = None,
        disabled: bool | None = None,
    ) -> User:
        with self.lock:
            u = self.users.get(name)
            if u is None:
                raise KeyError(f"no user {name!r}")
            if password is not None:
                self._check_password(password)
                u.password = hash_password(password)
                u.epoch += 1
            if role is not None:
                if role not in ROLES:
                    raise ValueError(f"role must be one of {ROLES}")
                if u.is_admin and role != "admin" and self._admins() == [name]:
                    raise ValueError("keep at least one admin")
                u.role = role
            if display is not None:
                u.display = display.strip()[:64]
            if disabled is not None:
                if disabled and u.is_admin and self._admins() == [name]:
                    raise ValueError("keep at least one active admin")
                u.disabled = bool(disabled)
                u.epoch += 1 if disabled else 0
            self._save()
            return u

    def remove(self, name: str) -> None:
        with self.lock:
            if name not in self.users:
                raise KeyError(f"no user {name!r}")
            if self.users[name].is_admin and self._admins() == [name]:
                raise ValueError("keep at least one admin")
            del self.users[name]
            self._save()

    def _admins(self) -> list[str]:
        return [n for n, u in self.users.items() if u.is_admin and not u.disabled]

    def get(self, name: str) -> User | None:
        return self.users.get(name)

    def authenticate(self, name: str, password: str) -> User | None:
        u = self.users.get(name.strip().lower())
        ok = check_password(password, u.password if u else _DUMMY)
        return u if ok and u is not None and not u.disabled else None


class Sessions:
    """Signed session cookies: `base64(json).hmac`, checked against the user's epoch."""

    def __init__(self, state_dir: str | Path, max_age_s: float = 12 * 3600) -> None:
        path = Path(state_dir).expanduser() / SECRET_FILE
        if not path.exists():
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(secrets.token_bytes(32))
        self.secret = path.read_bytes()
        self.max_age_s = max_age_s

    def _sign(self, payload: bytes) -> str:
        return hmac.new(self.secret, payload, hashlib.sha256).hexdigest()

    def issue(self, user: User) -> str:
        body = json.dumps(
            {"u": user.name, "e": user.epoch, "x": int(time.time() + self.max_age_s)},
            separators=(",", ":"),
        ).encode()
        payload = base64.urlsafe_b64encode(body).decode().rstrip("=")
        return f"{payload}.{self._sign(payload.encode())}"

    def verify(self, value: str, users: UserStore) -> User | None:
        payload, _, sig = value.partition(".")
        if not payload or not hmac.compare_digest(sig, self._sign(payload.encode())):
            return None
        try:
            body = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        except ValueError:
            return None
        if not isinstance(body, dict) or float(body.get("x", 0)) < time.time():
            return None
        u = users.get(str(body.get("u")))
        if u is None or u.disabled or u.epoch != body.get("e"):
            return None
        return u


class LoginLimiter:
    """At most `attempts` failed logins per address and user name in `window_s`."""

    def __init__(self, attempts: int = 8, window_s: float = 300.0) -> None:
        self.attempts = attempts
        self.window_s = window_s
        self.failures: dict[tuple[str, str], list[float]] = {}
        self.lock = threading.Lock()

    def blocked(self, addr: str, name: str) -> bool:
        now = time.monotonic()
        with self.lock:
            hits = [t for t in self.failures.get((addr, name), []) if now - t < self.window_s]
            self.failures[(addr, name)] = hits
            return len(hits) >= self.attempts

    def failed(self, addr: str, name: str) -> None:
        with self.lock:
            self.failures.setdefault((addr, name), []).append(time.monotonic())

    def clear(self, addr: str, name: str) -> None:
        with self.lock:
            self.failures.pop((addr, name), None)


# -- per-reviewer reviews and consensus ----------------------------------------------------------


@dataclass
class Final:
    rating: str | None
    by: str
    time: str
    note: str = ""


class Reviews:
    """Every reviewer's review of every episode of one dataset (`reviews.json`)."""

    def __init__(self, root: str | Path, name: str | None = None, min_votes: int = 1) -> None:
        self.root = Path(root)
        self.path = self.root / REVIEWS_FILE
        self.name = name
        self.min_votes = max(1, min_votes)
        self.lock = threading.Lock()
        self.episodes: dict[int, dict[str, EpisodeAnnotation]] = {}
        self.final: dict[int, Final] = {}
        self.index: dict[int, int] = {}
        if self.path.exists():
            data = json.loads(self.path.read_text())
            if data.get("format") != "gsx-reviews":
                raise ValueError(f"{self.path}: not a gripstream reviews file")
            for k, e in (data.get("episodes") or {}).items():
                p = int(k)
                self.episodes[p] = {
                    u: EpisodeAnnotation.from_json(r, limits=False)
                    for u, r in (e.get("reviews") or {}).items()
                }
                if isinstance(e.get("index"), int):
                    self.index[p] = e["index"]
                f = e.get("final")
                if isinstance(f, dict) and f.get("by"):
                    self.final[p] = Final(
                        f.get("rating"),
                        str(f["by"]),
                        str(f.get("time", "")),
                        str(f.get("note", "")),
                    )

    def import_annotations(self, ann: Annotations, as_user: str = "imported") -> int:
        """Take over a single-user `annotations.json` as one reviewer's reviews."""
        with self.lock:
            for p, a in ann.episodes.items():
                self.episodes.setdefault(p, {})[as_user] = a
                if a.index is not None:
                    self.index[p] = a.index
            self._save()
        return len(ann.episodes)

    def _save(self) -> None:
        eps: dict[str, Any] = {}
        for p in sorted(set(self.episodes) | set(self.final)):
            revs = self.episodes.get(p, {})
            if not revs and p not in self.final:
                continue
            f = self.final.get(p)
            eps[str(p)] = {
                "index": self.index.get(p),
                "reviews": {u: revs[u].to_json() for u in sorted(revs)},
                "final": None if f is None else asdict(f),
            }
        _write_json(
            self.path,
            {"format": "gsx-reviews", "version": 1, "dataset": self.name, "episodes": eps},
        )

    def of(self, pos: int) -> dict[str, EpisodeAnnotation]:
        with self.lock:  # a copy: other threads may be saving reviews meanwhile
            return dict(self.episodes.get(pos, {}))

    def mine(self, pos: int, user: str) -> EpisodeAnnotation:
        return self.episodes.get(pos, {}).get(user) or EpisodeAnnotation()

    def set(
        self, pos: int, user: str, ann: EpisodeAnnotation, index: int | None = None
    ) -> EpisodeAnnotation:
        with self.lock:
            ann.updated = _now()
            if index is not None:
                ann.index = index
                self.index[pos] = index
            revs = self.episodes.setdefault(pos, {})
            if ann.is_empty:
                revs.pop(user, None)
            else:
                revs[user] = ann
            self._save()
        return ann

    def set_final(self, pos: int, rating: str | None, by: str, note: str = "") -> Final | None:
        if rating not in (None, "good", "bad"):
            raise ValueError("final rating must be good, bad or null")
        with self.lock:
            if rating is None and not note:
                self.final.pop(pos, None)
                out = None
            else:
                out = Final(rating, by, _now(), note[:2000])
                self.final[pos] = out
            self._save()
        return out

    def votes(self, pos: int) -> dict[str, str]:
        return {u: a.rating for u, a in self.of(pos).items() if a.rating}

    def all_votes(self) -> dict[int, dict[str, str]]:
        with self.lock:
            positions = list(self.episodes)
        return {p: v for p in positions if (v := self.votes(p))}

    def consensus(self, pos: int) -> dict[str, Any]:
        """{"rating", "source", "votes": {good, bad}, "disputed", "final"} of one episode."""
        v = Counter(self.votes(pos).values())
        f = self.final.get(pos)
        n = v["good"] + v["bad"]
        if f is not None and f.rating is not None:
            rating, source = f.rating, "final"
        elif n >= self.min_votes and v["good"] != v["bad"]:
            rating, source = ("good" if v["good"] > v["bad"] else "bad"), "majority"
        else:
            rating, source = None, "tie" if n and v["good"] == v["bad"] else "open"
        return {
            "rating": rating,
            "source": source,
            "votes": {"good": v["good"], "bad": v["bad"]},
            "disputed": v["good"] > 0 and v["bad"] > 0,
            "final": None if f is None else asdict(f),
        }

    def merged(self, pos: int) -> EpisodeAnnotation:
        """The consensus annotation written to `annotations.json`."""
        revs = self.of(pos)
        tags: list[str] = []
        marks: list[Mark] = []
        notes: list[str] = []
        for u in sorted(revs):
            a = revs[u]
            tags += [t for t in a.tags if t not in tags]
            for m in a.marks:
                if not any(abs(m.t - o.t) < 1e-3 and m.label == o.label for o in marks):
                    marks.append(Mark(m.t, m.label))
            if a.notes.strip():
                notes.append(f"{u}: {a.notes.strip()}")
        f = self.final.get(pos)
        if f is not None and f.note:
            notes.append(f"final ({f.by}): {f.note}")
        marks.sort(key=lambda m: m.t)
        return EpisodeAnnotation(
            index=self.index.get(pos),
            rating=self.consensus(pos)["rating"],
            tags=tags,
            notes="\n".join(notes),
            marks=marks,
        )

    def write_consensus(self, ann: Annotations, positions: list[int] | None = None) -> None:
        """Write the consensus of `positions` (default: all) into `annotations.json`."""
        todo = sorted(set(self.episodes) | set(self.final)) if positions is None else positions
        for p in todo:
            ann.set(p, self.merged(p), save=False)
        ann.save()


# -- queues ----------------------------------------------------------------------------------------


@dataclass
class Queue:
    id: str
    name: str
    episodes: list[int]
    reviews_per_episode: int = 1
    assignees: list[str] | None = None  # None: every reviewer
    created: str = ""
    created_by: str = ""
    closed: bool = False

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Leases:
    """Episodes handed out by "next" and not yet rated: (queue, pos) -> {user: expiry}."""

    held: dict[tuple[str, int], dict[str, float]] = field(default_factory=dict)

    def active(self, qid: str, pos: int, now: float) -> dict[str, float]:
        cur = {u: t for u, t in self.held.get((qid, pos), {}).items() if t > now}
        self.held[(qid, pos)] = cur
        return cur

    def release_user(self, qid: str, user: str) -> None:
        for (q, _p), holders in self.held.items():
            if q == qid:
                holders.pop(user, None)


class Queues:
    """Review queues of one dataset (`queues.json`)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.path = self.root / QUEUES_FILE
        self.lock = threading.Lock()
        self.queues: dict[str, Queue] = {}
        self.leases = Leases()
        if self.path.exists():
            data = json.loads(self.path.read_text())
            if data.get("format") != "gsx-queues":
                raise ValueError(f"{self.path}: not a gripstream queues file")
            for qid, q in (data.get("queues") or {}).items():
                self.queues[qid] = Queue(
                    **{k: v for k, v in q.items() if k in Queue.__dataclass_fields__}
                )

    def _save(self) -> None:
        _write_json(
            self.path,
            {
                "format": "gsx-queues",
                "version": 1,
                "queues": {k: q.to_json() for k, q in self.queues.items()},
            },
        )

    def create(
        self,
        name: str,
        episodes: list[int],
        by: str,
        reviews_per_episode: int = 1,
        assignees: list[str] | None = None,
    ) -> Queue:
        name = " ".join(str(name).split())[:80]
        if not name:
            raise ValueError("a queue needs a name")
        eps = list(dict.fromkeys(int(p) for p in episodes))
        if not eps:
            raise ValueError("a queue needs at least one episode")
        k = int(reviews_per_episode)
        if not 1 <= k <= 10:
            raise ValueError("reviews per episode must be 1 to 10")
        with self.lock:
            qid = secrets.token_hex(4)
            q = Queue(qid, name, eps, k, assignees or None, _now(), by)
            self.queues[qid] = q
            self._save()
            return q

    def get(self, qid: str) -> Queue:
        q = self.queues.get(qid)
        if q is None:
            raise KeyError(f"no queue {qid!r}")
        return q

    def set_closed(self, qid: str, closed: bool) -> Queue:
        with self.lock:
            q = self.get(qid)
            q.closed = bool(closed)
            self._save()
            return q

    def delete(self, qid: str) -> None:
        with self.lock:
            self.get(qid)
            del self.queues[qid]
            self._save()

    def allowed(self, q: Queue, user: str) -> bool:
        return q.assignees is None or user in q.assignees

    def progress(self, q: Queue, reviews: Reviews, user: str | None = None) -> dict[str, Any]:
        counts = [len(reviews.votes(p)) for p in q.episodes]
        need = q.reviews_per_episode
        done_eps = sum(c >= need for c in counts)
        out: dict[str, Any] = {
            "episodes": len(q.episodes),
            "done_episodes": done_eps,
            "reviews_done": sum(min(c, need) for c in counts),
            "reviews_needed": need * len(q.episodes),
        }
        if user is not None:
            out["mine"] = sum(user in reviews.votes(p) for p in q.episodes)
            out["left_for_me"] = sum(
                1
                for p, c in zip(q.episodes, counts, strict=True)
                if c < need and user not in reviews.votes(p)
            )
        by_user: Counter[str] = Counter()
        for p in q.episodes:
            for u in reviews.votes(p):
                by_user[u] += 1
        out["by_reviewer"] = dict(sorted(by_user.items()))
        return out

    def next_for(
        self, qid: str, user: str, reviews: Reviews, skip: Iterable[int] = ()
    ) -> int | None:
        """The next episode for `user` in queue order, held for them for LEASE_S seconds.

        An episode is handed out while its ratings plus the other reviewers' live holds are
        fewer than the queue's `reviews_per_episode`; `skip` passes over episodes this
        reviewer chose to skip for now.
        """
        now = time.time()
        skipped = set(skip)
        with self.lock:
            q = self.get(qid)
            if q.closed or not self.allowed(q, user):
                return None
            self.leases.release_user(qid, user)
            for p in q.episodes:
                votes = reviews.votes(p)
                if user in votes or p in skipped:
                    continue
                held = [u for u in self.leases.active(qid, p, now) if u not in votes]
                if len(votes) + len(held) >= q.reviews_per_episode:
                    continue
                self.leases.held.setdefault((qid, p), {})[user] = now + LEASE_S
                return p
            return None

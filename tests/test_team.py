"""Team mode of the review dashboard: accounts, sessions, reviews, queues, agreement."""

from __future__ import annotations

import json
import shutil
import stat
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from gripstream.annotations import Annotations, EpisodeAnnotation
from gripstream.cli import app as cli_app
from gripstream.review.agreement import agreement, cohen_kappa, krippendorff_alpha
from gripstream.review.server import ReviewApp, TeamConfig
from gripstream.review.team import (
    Queues,
    Reviews,
    Sessions,
    UserStore,
    check_password,
    hash_password,
)
from gripstream.testing import make_episode

PW = "correct horse"


# -- accounts and sessions ------------------------------------------------------------------


def test_password_hashing() -> None:
    h = hash_password(PW)
    assert h.startswith("scrypt$") and PW not in h
    assert check_password(PW, h)
    assert not check_password("wrong password", h)
    assert not check_password(PW, "garbage")
    assert hash_password(PW) != h  # salted


def test_user_store_rules(tmp_path: Path) -> None:
    users = UserStore(tmp_path)
    users.add("Ada", PW, "admin", display="Ada L.")
    users.add("bob", PW)
    assert stat.S_IMODE((tmp_path / "users.json").stat().st_mode) == 0o600
    assert PW not in (tmp_path / "users.json").read_text()
    again = UserStore(tmp_path)
    assert again.get("ada") is not None and again.get("ada").is_admin  # type: ignore[union-attr]
    assert again.authenticate("ADA ", PW) is not None
    assert again.authenticate("ada", "nope nope") is None
    assert again.authenticate("nobody", PW) is None
    for bad in [("bob", PW), ("x y", PW), ("-x", PW), ("carl", "short")]:
        with pytest.raises(ValueError):
            again.add(*bad)
    with pytest.raises(ValueError, match="at least one admin"):
        again.update("ada", role="reviewer")
    with pytest.raises(ValueError, match="at least one active admin"):
        again.update("ada", disabled=True)
    with pytest.raises(ValueError, match="at least one admin"):
        again.remove("ada")
    again.update("bob", disabled=True)
    assert again.authenticate("bob", PW) is None
    again.remove("bob")
    with pytest.raises(KeyError):
        again.update("bob", role="admin")


def test_sessions(tmp_path: Path) -> None:
    users = UserStore(tmp_path)
    ada = users.add("ada", PW, "admin")
    sessions = Sessions(tmp_path, max_age_s=60)
    cookie = sessions.issue(ada)
    assert sessions.verify(cookie, users) is ada
    assert Sessions(tmp_path).verify(cookie, users) is ada  # the key survives restarts
    payload, _, sig = cookie.partition(".")
    assert sessions.verify(payload + "." + "0" * len(sig), users) is None
    assert sessions.verify("", users) is None
    users.update("ada", password="another password")  # bumps the epoch
    assert sessions.verify(cookie, users) is None
    assert sessions.verify(sessions.issue(ada), users) is ada
    expired = Sessions(tmp_path, max_age_s=-1).issue(ada)
    assert sessions.verify(expired, users) is None


# -- reviews and consensus -------------------------------------------------------------------


def _ann(rating: str | None = None, **kw: Any) -> EpisodeAnnotation:
    return EpisodeAnnotation.from_json({"rating": rating, **kw})


def test_reviews_consensus(tmp_path: Path) -> None:
    rev = Reviews(tmp_path, "d", min_votes=2)
    rev.set(0, "a", _ann("good", tags=["x"], notes="fine"))
    c = rev.consensus(0)
    assert c["rating"] is None and c["source"] == "open"  # 1 vote < min_votes
    rev.set(0, "b", _ann("bad", tags=["y"], marks=[{"t": 1.0, "label": "slip"}]))
    c = rev.consensus(0)
    assert c["rating"] is None and c["source"] == "tie" and c["disputed"]
    rev.set(0, "c", _ann("good"))
    c = rev.consensus(0)
    assert c["rating"] == "good" and c["source"] == "majority"
    assert c["votes"] == {"good": 2, "bad": 1}
    m = rev.merged(0)
    assert m.rating == "good" and m.tags == ["x", "y"] and m.notes == "a: fine"
    assert [(k.t, k.label) for k in m.marks] == [(1.0, "slip")]

    rev.set_final(0, "bad", "boss", "gripper slipped")
    assert rev.consensus(0)["rating"] == "bad" and rev.consensus(0)["source"] == "final"
    assert rev.merged(0).notes.endswith("final (boss): gripper slipped")
    rev.set_final(0, None, "boss")
    assert rev.consensus(0)["source"] == "majority"
    with pytest.raises(ValueError):
        rev.set_final(0, "meh", "boss")

    rev.set(0, "c", EpisodeAnnotation())  # an empty review removes it
    assert rev.votes(0) == {"a": "good", "b": "bad"}

    again = Reviews(tmp_path, "d", min_votes=2)
    assert again.votes(0) == {"a": "good", "b": "bad"}
    ann = Annotations(tmp_path, "d")
    again.write_consensus(ann)
    assert Annotations.load(tmp_path).get(0).tags == ["x", "y"]


def test_the_reviews_of_a_team_may_pass_the_limits_of_one_person(tmp_path: Path) -> None:
    """Together they can hold more tags, marks and text than one review: annotations.json must
    still load, whole, and a restart must not take it for somebody's own work."""
    from gripstream.format import PackOptions, pack

    root, state = tmp_path / "d", tmp_path / "state"
    pack([make_episode(0, num_frames=8, image_size=(16, 16))], root, PackOptions(codec="ffv1"))
    UserStore(state).add("ada", PW, "admin")

    def app() -> ReviewApp:
        return ReviewApp([root], cache_dir=tmp_path / "cache", team=TeamConfig(state))

    first = app()
    rev = next(iter(first.datasets.values())).reviews
    for who in ("ada", "bob"):
        marks = [{"t": i / 100, "label": f"{who} {i}"} for i in range(600)]
        tags = [f"{who}-{i}" for i in range(40)]
        rev.set(0, who, _ann("good", tags=tags, marks=marks, notes=who * 3000))
    rev.write_consensus(next(iter(first.datasets.values())).annotations)
    first.close()
    got = Annotations.load(root).get(0)
    assert (len(got.tags), len(got.marks), len(got.notes)) == (80, 1200, 18011)
    assert Annotations.load(root).select(tags=["bob-39"]) == [0]
    again = app()
    reviews = next(iter(again.datasets.values())).reviews
    assert sorted(reviews.of(0)) == ["ada", "bob"]  # nobody was "imported"
    again.close()

    alone = tmp_path / "alone"  # a single-user dataset that such a file was copied to
    shutil.copytree(root, alone)
    (alone / "reviews.json").unlink()
    team = ReviewApp([alone], cache_dir=tmp_path / "cache2", team=TeamConfig(state))
    assert list(next(iter(team.datasets.values())).reviews.of(0)) == ["imported"]
    team.close()
    assert len(Reviews(alone).of(0)["imported"].tags) == 80  # and that loads again too

    (alone / "reviews.json").unlink()  # one person goes on with it, without a team
    solo = ReviewApp([alone], cache_dir=tmp_path / "cache3")
    (ds_id,) = solo.datasets
    had = Annotations.load(alone).get(0)
    assert len(had.tags) == 80 and len(had.marks) == 1200 and len(had.notes) > 18000
    body = {**had.to_json(), "rating": "bad"}  # what the dashboard sends for another rating
    solo.save_annotation(ds_id, 0, body)
    got = Annotations.load(alone).get(0)
    assert (got.rating, got.tags, got.marks, got.notes) == ("bad", had.tags, had.marks, had.notes)
    with pytest.raises(ValueError, match="at most 80"):
        solo.save_annotation(ds_id, 0, {**body, "tags": [*body["tags"], "one more"]})
    solo.close()
    with pytest.raises(ValueError, match="at most 64"):  # one person's limits stay
        _ann("good", tags=[str(i) for i in range(65)])


# -- queues ----------------------------------------------------------------------------------


def test_queue_hands_out_episodes(tmp_path: Path) -> None:
    rev = Reviews(tmp_path)
    queues = Queues(tmp_path)
    q = queues.create("first pass", [3, 1, 2, 3], "boss", reviews_per_episode=2)
    assert q.episodes == [3, 1, 2]
    with pytest.raises(ValueError):
        queues.create("", [1], "boss")
    with pytest.raises(ValueError):
        queues.create("x", [], "boss")

    assert queues.next_for(q.id, "a", rev) == 3
    assert queues.next_for(q.id, "b", rev) == 3  # two reviews wanted
    assert queues.next_for(q.id, "c", rev) == 1  # 3 is held twice
    assert queues.next_for(q.id, "c", rev, skip=[1]) == 2
    rev.set(3, "a", _ann("good"))
    assert queues.next_for(q.id, "a", rev) == 1  # 1 is free again: c moved to 2
    rev.set(3, "b", _ann("bad"))
    rev.set(1, "a", _ann("good"))
    p = queues.progress(q, rev, "a")
    assert p["episodes"] == 3 and p["done_episodes"] == 1 and p["mine"] == 2
    assert p["reviews_done"] == 3 and p["reviews_needed"] == 6 and p["left_for_me"] == 1
    assert p["by_reviewer"] == {"a": 2, "b": 1}

    only = queues.create("for c", [0], "boss", assignees=["c"])
    assert queues.next_for(only.id, "a", rev) is None
    assert queues.next_for(only.id, "c", rev) == 0
    queues.set_closed(only.id, True)
    assert queues.next_for(only.id, "c", rev) is None
    assert sorted(Queues(tmp_path).queues) == sorted([q.id, only.id])


# -- agreement -------------------------------------------------------------------------------


def test_agreement_statistics() -> None:
    assert cohen_kappa(["good", "good", "bad", "bad"], ["good", "bad", "bad", "bad"]) == 0.5
    assert cohen_kappa(["good"] * 3, ["good"] * 3) == 1.0
    assert cohen_kappa([], []) is None
    # Coincidence matrix good-good 2, bad-bad 2, good-bad 2: alpha = 1 - 5 * 2 / 18.
    alpha = krippendorff_alpha([["good", "good"], ["bad", "bad"], ["good", "bad"]])
    assert alpha == pytest.approx(1 - 10 / 18)
    assert krippendorff_alpha([["good", "good"], ["good", "good"]]) == 1.0
    assert krippendorff_alpha([["good"]]) is None

    votes = {
        0: {"a": "good", "b": "good", "c": "good"},
        1: {"a": "bad", "b": "bad", "c": "good"},
        2: {"a": "good", "b": "bad"},
        3: {"a": "good"},
    }
    out = agreement(votes)
    assert out["reviewers"] == ["a", "b", "c"]
    assert out["episodes_rated"] == 4 and out["episodes_multi"] == 3
    assert out["disputed"] == [1, 2]
    ab = next(p for p in out["pairs"] if p["a"] == "a" and p["b"] == "b")
    assert ab["episodes"] == 3 and ab["agreement"] == pytest.approx(2 / 3, abs=1e-4)
    c = next(p for p in out["people"] if p["reviewer"] == "c")
    assert c["compared"] == 2 and c["agrees_with_others"] == 0.5
    # 3 + 3 + 1 rated pairs, 3 + 1 + 0 of them agree
    assert out["pairwise_agreement"] == pytest.approx(4 / 7, abs=1e-4)


# -- HTTP ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("zstandard")
    pytest.importorskip("av")
    from gripstream.format import PackOptions, pack

    out = tmp_path_factory.mktemp("team") / "synth"
    eps = [make_episode(i, num_frames=20, image_size=(32, 32)) for i in range(6)]
    pack(eps, out, PackOptions(profile="random_access"), name="synth")
    return out


class Client:
    """A browser stand-in: keeps the session cookie and sends JSON."""

    def __init__(self, base: str) -> None:
        self.base = base
        self.cookie: str | None = None
        self.last_set_cookie = ""

    def call(
        self, method: str, path: str, body: Any = None, headers: dict[str, str] | None = None
    ) -> tuple[int, Any]:
        h = dict(headers or {})
        data = None
        if body is not None or method != "GET":
            data = json.dumps(body or {}).encode()
            h.setdefault("Content-Type", "application/json")
        if self.cookie:
            h["Cookie"] = f"gs_session={self.cookie}"
        req = urllib.request.Request(self.base + path, data=data, headers=h, method=method)
        try:
            with urllib.request.urlopen(req) as r:
                status, raw, hdrs = r.status, r.read(), r.headers
        except urllib.error.HTTPError as e:
            status, raw, hdrs = e.code, e.read(), e.headers
        set_cookie = hdrs.get("Set-Cookie")
        if set_cookie:
            self.last_set_cookie = set_cookie
            value = set_cookie.split(";", 1)[0].split("=", 1)[1]
            self.cookie = value or None
        try:
            return status, json.loads(raw)
        except ValueError:
            return status, raw

    def login(self, name: str, password: str = PW) -> int:
        return self.call("POST", "/api/login", {"name": name, "password": password})[0]


@pytest.fixture
def team(dataset: Path, tmp_path: Path) -> Iterator[tuple[str, Path]]:
    from gripstream.review.server import ReviewApp, TeamConfig, make_server

    for f in ("annotations.json", "reviews.json", "queues.json", "scores.json"):
        (dataset / f).unlink(missing_ok=True)
    state = tmp_path / "team"
    users = UserStore(state)
    users.add("boss", PW, "admin")
    for n in ("ann", "ben", "cat"):
        users.add(n, PW)
    app = ReviewApp(
        [dataset], cache_dir=tmp_path / "cache", team=TeamConfig(state, blind=True, min_votes=2)
    )
    srv = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}", state
    finally:
        srv.shutdown()
        srv.server_close()
        app.close()


def test_team_login_required(team: tuple[str, Path]) -> None:
    base, _ = team
    anon = Client(base)
    assert anon.call("GET", "/api/me") == (
        200,
        {"team": True, "user": None, "blind": True, "min_votes": 2},
    )
    assert anon.call("GET", "/api/datasets")[0] == 401
    assert anon.call("GET", "/api/datasets/synth/episodes/0/video/cam0.mp4")[0] == 401
    assert (
        anon.call("PUT", "/api/datasets/synth/episodes/0/annotation", {"rating": "good"})[0] == 401
    )
    status, _ = anon.call("GET", "/")
    assert status == 200  # the page itself loads and shows the login form
    assert anon.call("GET", "/static/team.js")[0] == 200

    assert anon.login("ann", "wrong password") == 401
    assert anon.login("nobody") == 401
    assert anon.call("POST", "/api/login", {"name": "ann"})[0] == 400
    evil = anon.call(
        "POST", "/api/login", {"name": "ann", "password": PW}, {"Origin": "http://evil.example"}
    )
    assert evil[0] == 403
    assert anon.login("ann") == 200
    assert "HttpOnly" in anon.last_set_cookie and "SameSite=Strict" in anon.last_set_cookie
    status, me = anon.call("GET", "/api/me")
    assert me["user"]["name"] == "ann" and me["user"]["role"] == "reviewer"
    assert anon.call("GET", "/api/datasets", headers={"Host": "review.example.com"})[0] == 200

    assert anon.call("POST", "/api/logout")[0] == 200
    assert "Max-Age=0" in anon.last_set_cookie and anon.cookie is None
    assert anon.call("GET", "/api/datasets")[0] == 401


def test_team_rate_limit(team: tuple[str, Path]) -> None:
    c = Client(team[0])
    for _ in range(8):
        assert c.login("ben", "wrong password") == 401
    assert c.login("ben") == 429  # even the right password, until the window passes
    assert c.login("cat") == 200  # other accounts are not affected


def test_team_reviews_blind_and_consensus(team: tuple[str, Path], dataset: Path) -> None:
    base, _ = team
    ann, ben, cat, boss = (Client(base) for _ in range(4))
    for c, n in ((ann, "ann"), (ben, "ben"), (cat, "cat"), (boss, "boss")):
        assert c.login(n) == 200
    url = "/api/datasets/synth/episodes/0"

    status, saved = ann.call("PUT", url + "/annotation", {"rating": "good", "notes": "clean"})
    assert status == 200 and saved["rating"] == "good" and saved["team"]["n"] == 1
    # ben has not rated episode 0: ann's rating is hidden from him (blind mode)
    status, ep = ben.call("GET", url)
    assert ep["annotation"]["rating"] is None
    assert ep["team"] == {"hidden": True, "n": 1}
    eps = ben.call("GET", "/api/datasets/synth/episodes")[1]
    assert eps[0]["team"] == {"hidden": True, "n": 1} and eps[0]["annotation"]["rating"] is None
    # the admin sees everything
    ep = boss.call("GET", url)[1]
    assert ep["team"]["hidden"] is False and ep["team"]["reviews"][0]["reviewer"] == "ann"

    ben.call("PUT", url + "/annotation", {"rating": "bad", "tags": ["slip"]})
    ep = ben.call("GET", url)[1]
    assert ep["annotation"]["rating"] == "bad"  # his own review
    assert ep["team"]["votes"] == {"good": 1, "bad": 1} and ep["team"]["disputed"]
    assert [r["reviewer"] for r in ep["team"]["reviews"]] == ["ann"]
    assert Annotations.load(dataset).get(0).rating is None  # a tie stays unrated

    cat.call("PUT", url + "/annotation", {"rating": "good"})
    consensus = Annotations.load(dataset).get(0)
    assert consensus.rating == "good" and consensus.tags == ["slip"]
    assert "ann: clean" in consensus.notes
    reviews = json.loads((dataset / "reviews.json").read_text())
    assert sorted(reviews["episodes"]["0"]["reviews"]) == ["ann", "ben", "cat"]

    # final ratings and other admin routes
    assert ann.call("PUT", url + "/final", {"rating": "bad"})[0] == 403
    status, detail = boss.call("PUT", url + "/final", {"rating": "bad", "note": "drops it"})
    assert status == 200 and detail["final"]["rating"] == "bad" and detail["source"] == "final"
    assert Annotations.load(dataset).get(0).rating == "bad"
    assert ann.call("GET", "/api/users")[0] == 403
    assert ann.call("GET", "/api/datasets/synth/agreement")[0] == 403
    assert ann.call("POST", "/api/datasets/synth/score")[0] == 403

    status, users = boss.call("GET", "/api/users")
    assert status == 200 and {u["name"]: u["reviews"] for u in users}["ann"] == 1
    status, agr = boss.call("GET", "/api/datasets/synth/agreement")
    assert status == 200 and agr["reviewers"] == ["ann", "ben", "cat"]
    assert agr["disputed"] == [0] and agr["final"] == [0]


def test_team_queues(team: tuple[str, Path]) -> None:
    base, _ = team
    ann, ben, cat, boss = (Client(base) for _ in range(4))
    for c, n in ((ann, "ann"), (ben, "ben"), (cat, "cat"), (boss, "boss")):
        c.login(n)
    body = {"name": "pass 1", "episodes": [4, 5], "reviews_per_episode": 2}
    assert ann.call("POST", "/api/datasets/synth/queues", body)[0] == 403
    assert boss.call("POST", "/api/datasets/synth/queues", {**body, "episodes": [99]})[0] == 400
    status, q = boss.call("POST", "/api/datasets/synth/queues", body)
    assert status == 201 and q["progress"]["reviews_needed"] == 4
    nxt = f"/api/datasets/synth/queues/{q['id']}/next"

    assert ann.call("POST", nxt)[1]["pos"] == 4
    assert ben.call("POST", nxt)[1]["pos"] == 4
    assert cat.call("POST", nxt)[1]["pos"] == 5
    assert cat.call("POST", nxt, {"skip": [5]})[1]["pos"] is None
    ann.call("PUT", "/api/datasets/synth/episodes/4/annotation", {"rating": "good"})
    status, out = ann.call("POST", nxt)
    assert out["pos"] == 5 and out["progress"]["mine"] == 1

    private = {"name": "cat only", "episodes": [1], "assignees": ["cat"]}
    q2 = boss.call("POST", "/api/datasets/synth/queues", private)[1]
    assert (
        boss.call("POST", "/api/datasets/synth/queues", {**private, "assignees": ["zed"]})[0] == 400
    )
    assert [x["name"] for x in ann.call("GET", "/api/datasets/synth/queues")[1]] == ["pass 1"]
    assert len(cat.call("GET", "/api/datasets/synth/queues")[1]) == 2
    assert ann.call("POST", f"/api/datasets/synth/queues/{q2['id']}/next")[0] == 403
    assert ann.call("POST", f"/api/datasets/synth/queues/{q2['id']}/close")[0] == 403
    closed = boss.call("POST", f"/api/datasets/synth/queues/{q2['id']}/close", {"closed": True})
    assert closed[1]["closed"] is True
    assert cat.call("POST", f"/api/datasets/synth/queues/{q2['id']}/next")[1]["pos"] is None
    assert cat.call("POST", "/api/datasets/synth/queues/nope/next")[0] == 404


def test_team_accounts_over_http(team: tuple[str, Path]) -> None:
    base, state = team
    boss, ann = Client(base), Client(base)
    boss.login("boss")
    ann.login("ann")
    status, u = boss.call("POST", "/api/users", {"name": "dee", "password": PW, "display": "Dee"})
    assert status == 201 and u == {**u, "name": "dee", "role": "reviewer", "display": "Dee"}
    assert boss.call("POST", "/api/users", {"name": "dee", "password": PW})[0] == 400
    assert ann.call("POST", "/api/users", {"name": "eve", "password": PW})[0] == 403
    assert boss.call("PUT", "/api/users/dee", {"role": "admin"})[1]["role"] == "admin"
    assert boss.call("PUT", "/api/users/nobody", {"role": "admin"})[0] == 404

    # changing your own password ends your other sessions but keeps this one
    other = Client(base)
    other.login("ann")
    bad = ann.call("PUT", "/api/me/password", {"old": "not it at all", "new": "new password 1"})
    assert bad[0] == 403
    status, me = ann.call("PUT", "/api/me/password", {"old": PW, "new": "new password 1"})
    assert status == 200 and me["user"]["name"] == "ann"
    assert ann.call("GET", "/api/datasets")[0] == 200
    assert other.call("GET", "/api/datasets")[0] == 401
    assert Client(base).login("ann", "new password 1") == 200

    # an admin disabling an account logs it out
    assert boss.call("PUT", "/api/users/ann", {"disabled": True})[0] == 200
    assert ann.call("GET", "/api/datasets")[0] == 401
    assert UserStore(state).get("ann").disabled  # type: ignore[union-attr]


def test_team_imports_single_user_annotations(dataset: Path, tmp_path: Path) -> None:
    from gripstream.review.server import ReviewApp, TeamConfig

    for f in ("annotations.json", "reviews.json", "queues.json"):
        (dataset / f).unlink(missing_ok=True)
    solo = Annotations(dataset, "synth")
    solo.set(2, _ann("bad", tags=["old"]))
    state = tmp_path / "team"
    UserStore(state).add("boss", PW, "admin")
    app = ReviewApp([dataset], cache_dir=tmp_path / "c", team=TeamConfig(state))
    try:
        assert app.datasets["synth"].reviews.votes(2) == {"imported": "bad"}
        assert Annotations.load(dataset).get(2).rating == "bad"  # consensus of one vote
    finally:
        app.close()
    time.sleep(0.01)
    # restarting does not import the consensus it wrote itself
    app = ReviewApp([dataset], cache_dir=tmp_path / "c", team=TeamConfig(state))
    try:
        assert app.datasets["synth"].reviews.votes(2) == {"imported": "bad"}
    finally:
        app.close()
    (dataset / "annotations.json").unlink()
    (dataset / "reviews.json").unlink()


def test_team_needs_an_admin(dataset: Path, tmp_path: Path) -> None:
    from gripstream.review.server import ReviewApp, TeamConfig

    with pytest.raises(ValueError, match="no admin account"):
        ReviewApp([dataset], team=TeamConfig(tmp_path / "empty"))


def test_review_users_cli(tmp_path: Path) -> None:
    runner = CliRunner()
    state = str(tmp_path / "team")
    r = runner.invoke(
        cli_app, ["review-users", "add", state, "boss", "--admin", "--password-stdin"], input=PW
    )
    assert r.exit_code == 0, r.output
    r = runner.invoke(
        cli_app, ["review-users", "add", state, "ann", "--password-stdin"], input=PW + "\n"
    )
    assert r.exit_code == 0, r.output
    r = runner.invoke(cli_app, ["review-users", "list", state])
    assert "boss" in r.output and "admin" in r.output and "ann" in r.output
    r = runner.invoke(
        cli_app, ["review-users", "add", state, "x", "--password-stdin"], input="short"
    )
    assert r.exit_code == 1 and "8 characters" in r.output
    assert runner.invoke(cli_app, ["review-users", "role", state, "ann", "--admin"]).exit_code == 0
    assert UserStore(state).get("ann").is_admin  # type: ignore[union-attr]
    assert runner.invoke(cli_app, ["review-users", "disable", state, "ann"]).exit_code == 0
    assert runner.invoke(cli_app, ["review-users", "remove", state, "ann"]).exit_code == 0
    assert runner.invoke(cli_app, ["review-users", "remove", state, "boss"]).exit_code == 1
    assert runner.invoke(cli_app, ["review-users", "frob", state, "boss"]).exit_code == 2
    r = runner.invoke(
        cli_app,
        ["review-users", "passwd", state, "boss", "--password-stdin"],
        input="new password 2",
    )
    assert r.exit_code == 0 and UserStore(state).authenticate("boss", "new password 2")


def test_team_concurrent_reviewers_lose_no_writes(team: tuple[str, Path], dataset: Path) -> None:
    """Two reviewers rate every episode at the same time, each from several threads."""
    from concurrent.futures import ThreadPoolExecutor

    base, _ = team
    plan = {
        "ann": ["good", "bad", "good", "good", "bad", "good"],
        "ben": ["good", "good", "good", "bad", "bad", "bad"],
    }
    clients = {}
    for name in plan:
        c = Client(base)
        assert c.login(name) == 200
        clients[name] = c

    def rate(job: tuple[str, int, int]) -> int:
        name, pos, round_ = job
        # every reviewer first writes a throwaway note, then the real rating
        body: dict[str, Any] = {"notes": f"pass {round_}"}
        if round_ == 1:
            body = {"rating": plan[name][pos], "tags": [f"by-{name}"]}
        return clients[name].call("PUT", f"/api/datasets/synth/episodes/{pos}/annotation", body)[0]

    # A PUT replaces the reviewer's annotation, so each round finishes before the next starts:
    # in one pool, a round-0 note could land after the same reviewer's round-1 rating.
    for r in (0, 1):
        jobs = [(n, p, r) for p in range(6) for n in plan]
        with ThreadPoolExecutor(8) as pool:
            assert set(pool.map(rate, jobs)) == {200}

    reviews = json.loads((dataset / "reviews.json").read_text())["episodes"]
    for name, ratings in plan.items():
        got = [reviews[str(p)]["reviews"][name]["rating"] for p in range(6)]
        assert got == ratings
    consensus = Annotations.load(dataset)
    assert all(sorted(consensus.get(p).tags) == ["by-ann", "by-ben"] for p in range(6))

    boss = Client(base)
    boss.login("boss")
    agr = boss.call("GET", "/api/datasets/synth/agreement")[1]
    disagree = [p for p in range(6) if plan["ann"][p] != plan["ben"][p]]
    assert agr["disputed"] == disagree
    pair = agr["pairs"][0]
    assert pair["episodes"] == 6 and pair["agreement"] == pytest.approx(
        1 - len(disagree) / 6, abs=1e-4
    )


def test_team_edits_need_admin(team: tuple[str, Path], dataset: Path) -> None:
    base, _ = team
    anon, ann, boss = Client(base), Client(base), Client(base)
    assert ann.login("ann") == 200 and boss.login("boss") == 200
    url = "/api/datasets/synth/episodes/0"
    try:
        assert anon.call("PUT", url + "/edits", {"start": 0.1})[0] == 401
        assert ann.call("PUT", url + "/edits", {"start": 0.1})[0] == 403
        assert ann.call("PUT", url + "/steps", {"segments": []})[0] == 403
        status, body = boss.call("PUT", url + "/edits", {"start": 0.1})
        assert status == 200 and body["by"] == "boss"
    finally:
        (dataset / "edits.json").unlink(missing_ok=True)

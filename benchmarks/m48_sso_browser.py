"""M48 check: sign in through a local Keycloak as three people with different roles.

    export GS_DEMO_PASSWORD=... GRIPSTREAM_OIDC_SECRET=... KC_BOOTSTRAP_ADMIN_PASSWORD=...
    docker compose -f deploy/compose.yaml up -d --build
    python benchmarks/m48_sso_browser.py            # Playwright for Python in any venv

The script drives the running stack (http://localhost:8766, Keycloak on :8080) in headless
Chromium. Each demo user signs in on Keycloak's own login page, then the script checks the
"Done when" of M48:

- each person sees only the datasets their role allows (the dataset picker and the API)
- the dashboard offers only the actions the role allows (rate, edit, final rating, status)
- allowed actions done in the page succeed; the same person's forbidden writes, sent from the
  page with their session, are refused (403, or 404 for a dataset they have no role on)
- every write, allowed or refused, is in the audit log with the right user, path and status

Results go to `benchmarks/results/m48_sso_browser.json`, screenshots to
`benchmarks/results/m48_*.png`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

USERS = {
    # name: expected roles per dataset; every demo user's password is $GS_DEMO_PASSWORD
    "alice": {"pick_place": "admin", "pusht": "admin"},
    "bob": {"pick_place": "reviewer"},
    "carol": {"pick_place": "viewer", "pusht": "editor"},
}
RANK = {"viewer": 0, "reviewer": 1, "editor": 2, "admin": 3}
NEED = {"annotation": "reviewer", "edits": "editor", "final": "admin"}
BODIES = {
    "annotation": {"rating": "good", "tags": ["sso-check"], "notes": "", "marks": []},
    "edits": {"start": 0.2, "end": None, "cuts": [], "splits": []},
    "final": {"rating": "good", "note": "sso check"},
}


def wait_up(url: str, timeout: float = 180.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError(f"{url} did not come up")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default="http://localhost:8766")
    ap.add_argument("--keycloak", default="http://localhost:8080/realms/gripstream")
    ap.add_argument("--chromium", default=None, help="Chromium binary (default: Playwright's)")
    ap.add_argument("--up", action="store_true", help="Run docker compose up first")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "m48_sso_browser.json")
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    password = os.environ.get("GS_DEMO_PASSWORD")
    if not password:
        ap.error("set GS_DEMO_PASSWORD (the demo users' password the stack was started with)")
    if args.up:
        t = time.time()
        subprocess.run(
            ["docker", "compose", "-f", str(ROOT / "deploy" / "compose.yaml"), "up", "-d"],
            check=True,
        )
        print(f"compose up returned in {time.time() - t:.1f} s")
    t0 = time.time()
    wait_up(args.keycloak + "/.well-known/openid-configuration")
    wait_up(args.base + "/healthz")
    print(f"stack ready after {time.time() - t0:.1f} s")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "base": args.base,
        "stack_ready_s": round(time.time() - t0, 1),
        "users": {},
        "failures": [],
    }
    writes: list[dict[str, Any]] = []  # every write the browsers sent, with the answer
    t_start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 1))

    def fail(msg: str) -> None:
        print("FAIL", msg)
        report["failures"].append(msg)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chromium)
        for name, roles in USERS.items():
            # bypass_csp: Playwright evaluates its wait conditions as strings, which the CSP
            # forbids.
            ctx = browser.new_context(viewport={"width": 1400, "height": 900}, bypass_csp=True)
            page = ctx.new_page()

            def on_response(r: Any, who: str = name) -> None:
                req = r.request
                if req.method in ("PUT", "POST") and "/api/" in r.url:
                    writes.append(
                        {
                            "user": who,
                            "method": req.method,
                            "path": r.url.split(args.base, 1)[-1].split("?")[0],
                            "status": r.status,
                        }
                    )

            page.on("response", on_response)
            page.goto(args.base + "/")
            # Keycloak's own login page.
            page.wait_for_selector("#username", timeout=30000)
            on_keycloak = page.url.startswith(args.keycloak.rsplit("/realms", 1)[0])
            page.fill("#username", name)
            page.fill("#password", password)
            page.click("#kc-login")
            page.wait_for_url(args.base + "/**", timeout=30000)
            page.wait_for_selector("#dataset option", state="attached", timeout=30000)
            page.wait_for_function("document.querySelector('#me-btn').textContent.length > 0")
            u: dict[str, Any] = {"signed_in_via_keycloak_page": on_keycloak, "datasets": {}}
            options = page.eval_on_selector_all(
                "#dataset option", "os => os.map(o => o.value || o.textContent)"
            )
            u["picker"] = sorted(options)
            api_ids = page.evaluate(
                "fetch('/api/datasets').then(r => r.json()).then(d => d.datasets.map(x => x.id))"
            )
            u["api_datasets"] = sorted(api_ids)
            if sorted(options) != sorted(roles) or sorted(api_ids) != sorted(roles):
                fail(f"{name} sees {options} / {api_ids}, expected {sorted(roles)}")
            me = page.evaluate("fetch('/api/me').then(r => r.json())")
            if me.get("roles") != roles:
                fail(f"{name} roles {me.get('roles')} != {roles}")
            u["status_link_shown"] = page.is_visible("#status-link")
            want_status = True  # all three have a role on pick_place, which has a recorder
            if u["status_link_shown"] != want_status:
                fail(f"{name}: status link shown={u['status_link_shown']}")

            for ds in sorted(roles):
                role = roles[ds]
                page.select_option("#dataset", ds)
                page.wait_for_function(
                    f"document.querySelector('#me-btn').textContent.includes('({role})')",
                    timeout=15000,
                )
                page.wait_for_selector("#panel:not([hidden])", timeout=15000)
                time.sleep(0.5)
                ui = {
                    "me": page.text_content("#me-btn"),
                    "rate_enabled": page.is_enabled("#rate-good"),
                    "edit_enabled": page.is_enabled("#edit-start"),
                    "final_shown": page.is_visible("#team-final"),
                    "team_button_shown": page.is_visible("#team-btn"),
                }
                want = {
                    "rate_enabled": RANK[role] >= RANK["reviewer"],
                    "edit_enabled": RANK[role] >= RANK["editor"],
                    "final_shown": role == "admin",
                    "team_button_shown": role == "admin",
                }
                for k, v in want.items():
                    if ui[k] != v:
                        fail(f"{name} on {ds} ({role}): {k}={ui[k]}, expected {v}")
                # Allowed actions through the page's own controls.
                done = []
                if want["rate_enabled"]:
                    with page.expect_response(lambda r: r.url.endswith("/annotation")) as resp:
                        page.click("#rate-good")
                    done.append(("annotation", resp.value.status))
                if want["edit_enabled"]:
                    page.click("#panel")  # keyboard focus away from inputs
                    with page.expect_response(lambda r: r.url.endswith("/edits")) as resp:
                        page.click("#edit-start")
                    done.append(("edits", resp.value.status))
                if want["final_shown"]:
                    with page.expect_response(lambda r: r.url.endswith("/final")) as resp:
                        page.click("#final-good")
                    done.append(("final", resp.value.status))
                for what, st in done:
                    if st != 200:
                        fail(f"{name} on {ds}: allowed {what} answered {st}")
                # Forbidden writes, sent from the page with this person's session.
                refused = []
                for what, need in NEED.items():
                    if RANK[role] >= RANK[need]:
                        continue
                    st = page.evaluate(
                        """([url, body]) => fetch(url, {method: 'PUT',
                            headers: {'Content-Type': 'application/json'},
                            body: JSON.stringify(body)}).then(r => r.status)""",
                        [f"/api/datasets/{ds}/episodes/0/{what}", BODIES[what]],
                    )
                    refused.append((what, st))
                    if st != 403:
                        fail(f"{name} on {ds}: forbidden {what} answered {st}")
                page.screenshot(path=str(args.out.parent / f"m48_{name}_{ds}.png"))
                u["datasets"][ds] = {"role": role, "ui": ui, "done": done, "refused": refused}
            # A dataset with no role: invisible, and writes to it are 404.
            for ds in ("pick_place", "pusht"):
                if ds in roles:
                    continue
                st_get = page.evaluate(f"fetch('/api/datasets/{ds}').then(r => r.status)")
                st_put = page.evaluate(
                    """(url) => fetch(url, {method: 'PUT', headers: {'Content-Type':
                        'application/json'}, body: '{"rating": "bad"}'}).then(r => r.status)""",
                    f"/api/datasets/{ds}/episodes/0/annotation",
                )
                u["hidden"] = {ds: {"get": st_get, "put": st_put}}
                if (st_get, st_put) != (404, 404):
                    fail(f"{name}: dataset {ds} without a role answered {st_get}/{st_put}")
            # Status page: recorder status for everyone with a role on its dataset, the audit
            # log only for admins.
            page.goto(args.base + "/status")
            page.wait_for_selector("#rec-table tr:nth-child(2)", timeout=15000)
            u["status_page"] = {
                "recorders": page.eval_on_selector_all(
                    "#rec-table tr td:first-child", "tds => tds.map(t => t.textContent)"
                ),
                "audit_shown": page.is_visible("#audit-card"),
                "audit_api": page.evaluate("fetch('/api/audit').then(r => r.status)"),
            }
            if u["status_page"]["recorders"] != ["cell-1"]:
                fail(f"{name}: recorders on the status page {u['status_page']['recorders']}")
            want_audit = (True, 200) if name == "alice" else (False, 403)
            got_audit = (u["status_page"]["audit_shown"], u["status_page"]["audit_api"])
            if got_audit != want_audit:
                fail(f"{name}: audit log shown/api {got_audit}, expected {want_audit}")
            if name == "alice":
                page.wait_for_selector("#audit-table tr:nth-child(2)", timeout=15000)
            page.screenshot(path=str(args.out.parent / f"m48_{name}_status.png"), full_page=True)
            report["users"][name] = u
            ctx.close()
        browser.close()

    # Every write the browsers sent is in the audit log (read again as alice via the API).
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chromium)
        page = browser.new_page()
        page.goto(args.base + "/status")
        page.wait_for_selector("#username", timeout=30000)
        page.fill("#username", "alice")
        page.fill("#password", password)
        page.click("#kc-login")
        page.wait_for_url(args.base + "/**", timeout=30000)
        audit = page.evaluate("fetch('/api/audit?limit=5000').then(r => r.json())")
        browser.close()
    run = [e for e in audit if e.get("ts", "") >= t_start and e.get("method") in ("PUT", "POST")]
    unmatched = []
    pool = list(run)
    for w in writes:
        hit = next(
            (
                e
                for e in pool
                if (e["user"], e["method"], e["path"], e["status"])
                == (w["user"], w["method"], w["path"], w["status"])
            ),
            None,
        )
        if hit is None:
            unmatched.append(w)
        else:
            pool.remove(hit)
    report["writes_sent"] = len(writes)
    report["writes_in_audit"] = len(writes) - len(unmatched)
    report["writes_allowed"] = sum(1 for w in writes if w["status"] < 400)
    report["writes_refused"] = sum(1 for w in writes if w["status"] >= 400)
    report["logins_in_audit"] = sorted(
        {e["user"] for e in audit if e.get("action") == "login" and e.get("ts", "") >= t_start}
    )
    if unmatched:
        fail(f"{len(unmatched)} writes missing from the audit log: {unmatched[:5]}")
    if report["logins_in_audit"] != sorted(USERS):
        fail(f"logins in the audit log: {report['logins_in_audit']}")
    report["ok"] = not report["failures"]
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "users"}, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

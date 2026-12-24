# On-prem server

```bash
export GS_DEMO_PASSWORD=$(openssl rand -hex 12) GRIPSTREAM_OIDC_SECRET=$(openssl rand -hex 24) \
       KC_BOOTSTRAP_ADMIN_PASSWORD=$(openssl rand -hex 12)
docker compose -f deploy/compose.yaml up -d --build
# open http://localhost:8766 and sign in as alice, bob or carol with $GS_DEMO_PASSWORD
```

The repository holds no passwords or secrets: set these three in the environment or in
`deploy/.env` before the first start. The compose file passes them through without values,
and Keycloak fills them into the demo realm when it imports it on its first start.

`gripstream serve` runs the review dashboard, team review, labels, the catalog page and a
recording status page as one service for a lab. People sign in through your identity
provider (OpenID Connect: Keycloak, Authentik, Okta, Entra ID, Google Workspace and others),
each dataset gives each person a role, and every write is kept in an audit log. Accounts and
passwords stay in the identity provider; gripstream stores no passwords.

## The Docker bundle

`deploy/` holds:

- `Dockerfile`: one image (Python 3.12, gripstream with the `video` and `compress` extras),
  running as an unprivileged user, with a `/healthz` health check.
- `compose.yaml`: the server, a one-shot `demo-data` service that packs two small synthetic
  datasets the first time, and a local Keycloak with a demo realm (`keycloak/`) holding three
  users. One command starts it all; the stack answers in about 30 seconds, most
  of it Keycloak starting.
- `server.toml`: the server config the compose file mounts.
- `gripstream.service`: a systemd unit for a non-Docker install.

Data lives on volumes, never in the image: `/data` holds the packed datasets (the server
writes reviews, edits and steps next to them, so it must be writable) and `/state` holds the
session key, `audit.jsonl` and the browser video cache. To serve your own datasets, point
`GRIPSTREAM_DATA` at the folder that holds them and, if the files belong to another user,
set `GRIPSTREAM_UID` to that user's id:

```bash
GRIPSTREAM_DATA=/srv/robot-data GRIPSTREAM_UID=$(id -u) \
  docker compose -f deploy/compose.yaml up -d
```

For a real deployment, replace the demo Keycloak with your own identity provider (or keep
Keycloak and manage users there), put the server behind an
HTTPS reverse proxy and set `public_url` to the `https://` address (cookies then get the
`Secure` flag).

## Without Docker

```bash
python3 -m venv /opt/gripstream/venv
/opt/gripstream/venv/bin/pip install "gripstream[video,compress]"
/opt/gripstream/venv/bin/gripstream serve --config /etc/gripstream/server.toml --check
/opt/gripstream/venv/bin/gripstream serve --config /etc/gripstream/server.toml
```

`--check` reads the config and fetches the identity provider's discovery document, then
exits. `deploy/gripstream.service` runs the server under systemd. The server needs nothing
beyond the standard library on top of the extras the dashboard already uses.

## Config

TOML (Python 3.11 or newer) or JSON with the same keys. `deploy/server.toml` is a complete
example:

| Key | Meaning |
|-----|---------|
| `data` | packed datasets, or folders holding them (searched 2 levels deep) |
| `state_dir` | session key, `audit.jsonl`, `known_users.json` |
| `public_url` | the address browsers open; the OIDC redirect is `<public_url>/auth/callback` |
| `catalog` | optional catalog file (`gripstream catalog`): adds `/catalog` |
| `cache_dir` | browser-ready MP4s, kept between restarts |
| `blind`, `min_votes` | team review settings, as in `gripstream review --team` |
| `session_hours` | how long a sign-in lasts (default 12) |
| `[oidc]` | `issuer`, `client_id`, `client_secret` or `client_secret_env`, `scopes`, `username_claim` (default `preferred_username`), `groups_claim` (default `groups`), `ca_file` for a private CA, `internal_url` when the server reaches the issuer at another address than browsers do (a Docker network) |
| `[roles]` | `admins` (`users`, `groups`) and `[[roles.grants]]` |
| `[[recordings]]` | `name`, `status_file`, `dataset` |

Register the server at your identity provider as a confidential OIDC client with the
redirect URI `<public_url>/auth/callback`, PKCE S256, and a groups claim in the ID token if
you grant roles by group.

## Roles

Each dataset gives each person at most one role. Higher roles include the lower ones.

| Role | Can |
|------|-----|
| viewer | see the dataset: episodes, videos, plots, labels, the team's ratings once blind review allows |
| reviewer | rate, tag, note and mark episodes; take episodes from review queues |
| editor | trim, cut and split episodes; edit subtask steps |
| admin | set final ratings, create and close queues, see agreement, retrain the learned score, read the dataset's audit log |

People in `admins` are admin on every dataset; they also build catalog subsets, re-index the
catalog, see everyone who signed in (**Team**, **Accounts**) and read the whole audit log,
sign-ins included. Grants match datasets by id with shell patterns (`pick_*`) and people by
user name or identity provider group; when several grants match, the highest role wins:

```toml
[roles]
admins = { groups = ["gs-admins"] }

[[roles.grants]]
datasets = ["pick_*"]
groups = ["pick-team"]
role = "reviewer"
```

A dataset nobody granted you does not exist for you: it is missing from the dataset list and the
catalog, its evaluations included, and its URLs answer 404. In the lineage of a dataset made from
it, it shows as "(no access)". Roles are worked out on every request from the config and the groups
in the person's latest sign-in, which the server keeps in `known_users.json`, so a change to the
config applies after a restart and a change of groups at the identity provider applies at the next
sign-in. The dashboard hides what a role cannot do; the server checks every write either way.

## Audit log

`STATE_DIR/audit.jsonl` gets one JSON line per write, whether it was allowed or not, and per
sign-in and sign-out: time (UTC), user, role on the dataset, method, path, action (for
example `annotation`, `edits`, `final`, `queue.create`, `catalog.subset`), dataset, episode,
HTTP status, outcome (`ok`, `denied`, `error`), client address and the SHA-256 of the
request body. The file is append-only and synced after each line. Admins read it on the
**Status** page or from `GET /api/audit?dataset=&user=&limit=`.

## Recording status

Recorders started with `gripstream record --status-file FILE` write their status once a
second. List those files under `[[recordings]]`; the **Status** page shows each recorder
(recording or idle, current episode, packed and pending episodes, last update) to everyone
with a role on its dataset.

## How it was checked

`benchmarks/m48_sso_browser.py` drives the compose stack in headless Chromium: alice, bob
and carol sign in on Keycloak's own login page; the script checks the datasets each one
sees, which controls the dashboard offers, that the actions the role allows succeed from
the page's own buttons, that forbidden writes sent with the same session get 403 (404 for a
dataset without a role), and that every write is in the audit log. Results are in
`benchmarks/results/m48_sso_browser.json`.

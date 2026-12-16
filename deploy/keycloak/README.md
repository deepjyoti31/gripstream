# Demo Keycloak realm

`gripstream-realm.json` is imported by `deploy/compose.yaml` on Keycloak's first start. It holds
the `gripstream` client (confidential, PKCE S256, groups in the ID token) and three demo users.
No password or secret is stored here: Keycloak fills `${GS_DEMO_PASSWORD}` (every demo user's
password) and `${GRIPSTREAM_OIDC_SECRET}` (the client secret) from the environment when it
imports the realm, so set both before the first `docker compose up`.

| User  | Groups    | Roles in `deploy/server.toml`              |
|-------|-----------|--------------------------------------------|
| alice | gs-admins | admin on every dataset, audit log          |
| bob   | pick-team | reviewer on pick_place, nothing else       |
| carol | (none)    | editor on pusht, viewer on pick_place      |

The realm is imported only once (into Keycloak's database). To change a password later, use
the Keycloak admin console. For real use, connect your own identity provider instead.

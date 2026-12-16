"""On-prem server (`gripstream serve --config FILE`): the catalog, team review, labels and
recording status behind OIDC single sign-on, with a role per dataset and an audit log.

See `docs/guide/server.md`; the Docker image and compose file are in `deploy/`.
"""

from gripstream.server.audit import AuditLog
from gripstream.server.config import (
    ROLES,
    Grant,
    Identity,
    OidcConfig,
    Policy,
    Recording,
    ServerConfig,
    load_config,
)

__all__ = [
    "ROLES",
    "AuditLog",
    "Grant",
    "Identity",
    "OidcConfig",
    "Policy",
    "Recording",
    "ServerConfig",
    "load_config",
]

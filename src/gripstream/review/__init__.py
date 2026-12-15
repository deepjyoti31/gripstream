"""Review dashboard: browse packed datasets, play cameras, plot streams, annotate.

Start it with `gripstream review PATH`. The server binds to 127.0.0.1 by default and serves
everything from this package, so no data or request leaves the machine. `--team STATE_DIR`
turns it into a multi-user review server with logins, per-reviewer reviews, review queues
and reviewer agreement (see `gripstream.review.team`).
"""

from gripstream.review.agreement import agreement
from gripstream.review.server import ReviewApp, TeamConfig, serve
from gripstream.review.team import Queues, Reviews, UserStore

__all__ = ["Queues", "ReviewApp", "Reviews", "TeamConfig", "UserStore", "agreement", "serve"]

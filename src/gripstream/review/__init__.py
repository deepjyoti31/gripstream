"""Local review dashboard: browse packed datasets, play cameras, plot streams, annotate.

Start it with `gripstream review PATH`. The server binds to 127.0.0.1 by default and serves
everything from this package, so no data or request leaves the machine.
"""

from gripstream.review.server import ReviewApp, serve

__all__ = ["ReviewApp", "serve"]

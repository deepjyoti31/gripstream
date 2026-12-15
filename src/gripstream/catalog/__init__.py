"""Dataset catalog: one SQLite index over many packed datasets (`gripstream catalog`)."""

from gripstream.catalog.core import (
    CATALOG_VERSION,
    Catalog,
    Hit,
    IndexResult,
    Query,
    build_subset,
    episode_text,
    group_hits,
    load_mixture,
    mixture_spec,
    normalize_location,
    text_matches,
)

__all__ = [
    "CATALOG_VERSION",
    "Catalog",
    "Hit",
    "IndexResult",
    "Query",
    "build_subset",
    "episode_text",
    "group_hits",
    "load_mixture",
    "mixture_spec",
    "normalize_location",
    "text_matches",
]

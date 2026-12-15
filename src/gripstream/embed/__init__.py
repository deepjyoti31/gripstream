"""Frame embeddings of episodes: text search, similar moments and near-duplicate detection.

Typical use::

    from gripstream.embed import SiglipEmbedder, embed_dataset, search_text, EmbeddingIndex

    model = SiglipEmbedder()                      # google/siglip2-base-patch16-224
    index = embed_dataset("packed/", model)       # writes packed/embeddings.npz
    hits = search_text(index, model, "gripper drops the cube", top_k=10)

`gripstream embed`, `gripstream search` and `gripstream dedupe` wrap these; the review
dashboard uses the same index for its visual search and duplicate filters.
"""

from gripstream.embed.backends import (
    DEFAULT_EMBED_MODEL,
    Embedder,
    SiglipEmbedder,
    match_probability,
)
from gripstream.embed.dedupe import (
    DUPLICATES_FILE,
    DedupeConfig,
    DuplicatePair,
    Trajectories,
    build_report,
    find_duplicates,
    group_pairs,
    load_duplicates,
    load_trajectories,
    redundant_positions,
    shift_distance,
    write_duplicates,
)
from gripstream.embed.pipeline import EmbedConfig, embed_dataset
from gripstream.embed.search import (
    Hit,
    search_text,
    search_vector,
    similar_episodes,
    similar_moments,
)
from gripstream.embed.store import EMBEDDINGS_FILE, EmbeddingIndex

__all__ = [
    "DEFAULT_EMBED_MODEL",
    "DUPLICATES_FILE",
    "EMBEDDINGS_FILE",
    "DedupeConfig",
    "DuplicatePair",
    "EmbedConfig",
    "Embedder",
    "EmbeddingIndex",
    "Hit",
    "SiglipEmbedder",
    "Trajectories",
    "build_report",
    "embed_dataset",
    "find_duplicates",
    "group_pairs",
    "load_duplicates",
    "load_trajectories",
    "match_probability",
    "redundant_positions",
    "search_text",
    "search_vector",
    "shift_distance",
    "similar_episodes",
    "similar_moments",
    "write_duplicates",
]

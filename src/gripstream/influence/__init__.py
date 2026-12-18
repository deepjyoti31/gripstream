"""Which episodes help or hurt a policy: influence on its held-out loss.

`gripstream influence` (or `score_dataset`) scores every training episode by how a training
step on it changes a policy's loss on held-out data, estimated from gradients at a few
checkpoints (TracIn-style gradient similarity), together with the episode's own loss at
those checkpoints (the second-order part, which catches noisy actions that cancel out of an
episode's mean gradient). Scores go to `influence.json`; low scores are the episodes to look
at first, `gripstream subset --min-influence` leaves them out, and `confirm=` retrains
without the lowest-scored group and without random groups to check the scores on real
retraining.

Typical use::

    from gripstream.influence import score_dataset, write_influence

    report = score_dataset("packed/", confirm=20)
    write_influence(report, "packed/")
"""

from __future__ import annotations

from gripstream.influence.core import (
    CheckpointScores,
    adam_preconditioner,
    gradient_scores,
    loss_term,
    per_sample_grads,
    self_influence,
    standardize,
    tracin,
)
from gripstream.influence.probe import ProbeConfig, ProbeData, load_probe_data, score_dataset
from gripstream.influence.sidecar import (
    INFLUENCE_FILE,
    INFLUENCE_VERSION,
    influence_scores,
    load_influence,
    lowest,
    remap_influence,
    write_influence,
)
from gripstream.influence.target import InfluenceTarget, score_with_target

__all__ = [
    "INFLUENCE_FILE",
    "INFLUENCE_VERSION",
    "CheckpointScores",
    "InfluenceTarget",
    "ProbeConfig",
    "ProbeData",
    "adam_preconditioner",
    "gradient_scores",
    "influence_scores",
    "load_influence",
    "load_probe_data",
    "loss_term",
    "lowest",
    "per_sample_grads",
    "remap_influence",
    "score_dataset",
    "score_with_target",
    "self_influence",
    "standardize",
    "tracin",
    "write_influence",
]

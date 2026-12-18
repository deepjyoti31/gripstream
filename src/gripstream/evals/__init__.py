"""Policy evaluation tracking: rollouts recorded as packed datasets, linked to what made them.

`gripstream eval run` (or `run_env_eval`) runs a checkpoint in a gym-style simulator;
`EvalSession` records rollouts on a real robot through the live recorder; `gripstream eval
tag` attaches results to episodes recorded some other way. Each rollout's manifest entry
links to the checkpoint hash, the training dataset fingerprint and the preprocessor, and
`evals.json` holds the runs, outcomes and metrics. The catalog and the review dashboard read
it to compare checkpoints and training datasets side by side.

Typical use::

    from gripstream.evals import run_env_eval

    run = run_env_eval("rollouts/", env, policy, checkpoint="pusht.pt",
                       preprocessor="pusht.preprocessor.json", episodes=50)
    print(run.summary["success_rate"])
"""

from __future__ import annotations

from gripstream.evals.runner import (
    EvalSession,
    default_observation_map,
    describe_checkpoint,
    describe_preprocessor,
    describe_training,
    run_env_eval,
)
from gripstream.evals.sidecar import (
    EVALS_FILE,
    EVALS_VERSION,
    EpisodeResult,
    EvalRun,
    Evals,
    compare,
    file_sha256,
    remap_evals,
    summarize,
    wilson_interval,
)
from gripstream.evals.tag import tag_episodes

__all__ = [
    "EVALS_FILE",
    "EVALS_VERSION",
    "EpisodeResult",
    "EvalRun",
    "EvalSession",
    "Evals",
    "compare",
    "default_observation_map",
    "describe_checkpoint",
    "describe_preprocessor",
    "describe_training",
    "file_sha256",
    "remap_evals",
    "run_env_eval",
    "summarize",
    "tag_episodes",
    "wilson_interval",
]

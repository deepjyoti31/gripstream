"""Run trained policies on a robot with the same input transforms as training.

- `Preprocessor`: the training loader's transforms (resizing, layout, normalisation,
  observation history, language tokens) applied to live observations, plus action
  un-normalisation and chunk handling. NumPy only, so it runs on a Jetson without PyTorch.
- `ActionQueue`: run predicted action chunks open-loop or blend them (ACT's temporal
  ensembling).
- `replay_inputs`: feed a recorded episode through a preprocessor step by step, to check that
  it reproduces the training samples.
"""

from __future__ import annotations

from gripstream.deploy.actions import ActionQueue
from gripstream.deploy.preprocess import Preprocessor, replay_inputs

__all__ = ["ActionQueue", "Preprocessor", "replay_inputs"]

"""Action chunk handling at deploy time: run a chunk open-loop, or blend chunks over time."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import numpy.typing as npt

CHUNK_MODES = ("queue", "ensemble")


def _numpy(x: Any) -> npt.NDArray[np.float32]:
    if hasattr(x, "detach"):  # a torch tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


class ActionQueue:
    """Turns predicted action chunks into one action per control step.

    mode "queue" (Diffusion Policy, ACT without ensembling, pi0, SmolVLA): when the queue is
        empty the policy predicts a chunk, and its `n_action_steps` actions from `start` on
        run one per step before the next query.
    mode "ensemble" (ACT's temporal ensembling): the policy is queried every step, and every
        step's action is a weighted mean of all chunks that predicted it, with weights
        `exp(-coeff * k)` where k = 0 is the oldest prediction (LeRobot's formula).

    start: index in the chunk of the current step. A policy trained on action offsets that
        begin in the past (Diffusion Policy predicts from `1 - n_obs_steps`) skips those.
    """

    def __init__(
        self,
        n_action_steps: int | None = None,
        start: int = 0,
        mode: str = "queue",
        coeff: float = 0.01,
    ) -> None:
        if mode not in CHUNK_MODES:
            raise ValueError(f"mode must be one of {CHUNK_MODES}")
        self.mode = mode
        self.n_action_steps = n_action_steps
        self.start = int(start)
        self.coeff = float(coeff)
        self.reset()

    def reset(self) -> None:
        self._queue: deque[npt.NDArray[np.float32]] = deque()
        self._sum: npt.NDArray[np.float64] | None = None  # ensemble: weighted means per step
        self._count: npt.NDArray[np.int64] | None = None

    @property
    def needs_chunk(self) -> bool:
        """True when the next step needs a new prediction."""
        return self.mode == "ensemble" or not self._queue

    def push(self, chunk: Any) -> None:
        """Add one predicted chunk, shape `(horizon, action_dim)` (a leading batch axis of 1 is
        dropped)."""
        c = _numpy(chunk)
        if c.ndim == 3 and c.shape[0] == 1:
            c = c[0]
        if c.ndim != 2:
            raise ValueError(f"an action chunk has shape (horizon, dim), got {c.shape}")
        c = c[self.start :]
        if self.mode == "queue":
            n = self.n_action_steps or c.shape[0]
            if n > c.shape[0]:
                raise ValueError(f"n_action_steps {n} is longer than the chunk ({c.shape[0]})")
            self._queue.extend(c[:n])
            return
        self._ensemble(c)

    def _ensemble(self, c: npt.NDArray[np.float32]) -> None:
        w = np.exp(-self.coeff * np.arange(c.shape[0], dtype=np.float64))
        cum = np.cumsum(w)
        if self._sum is None or self._count is None:
            self._sum = c.astype(np.float64)
            self._count = np.ones(c.shape[0], dtype=np.int64)
            return
        n = min(self._sum.shape[0], c.shape[0])
        k = self._count[:n]
        # running weighted mean: the k-th prediction of a step gets weight w[k]
        self._sum[:n] = (self._sum[:n] * cum[k - 1, None] + c[:n] * w[k, None]) / cum[k, None]
        self._count[:n] = np.minimum(k + 1, c.shape[0])
        if c.shape[0] > n:
            self._sum = np.concatenate([self._sum, c[n:].astype(np.float64)])
            self._count = np.concatenate([self._count, np.ones(c.shape[0] - n, np.int64)])

    def pop(self) -> npt.NDArray[np.float32]:
        """The action for the current step."""
        if self.mode == "queue":
            if not self._queue:
                raise RuntimeError("the action queue is empty: push a chunk first")
            return self._queue.popleft()
        if self._sum is None or self._count is None or not self._sum.shape[0]:
            raise RuntimeError("no action predicted yet: push a chunk first")
        a: npt.NDArray[np.float32] = self._sum[0].astype(np.float32)
        self._sum, self._count = self._sum[1:], self._count[1:]
        return a

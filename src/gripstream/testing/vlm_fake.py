"""A scripted stand-in for a vision-language model, so labelling tests need no download."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import numpy.typing as npt


class ScriptedVLM:
    """Answers by prompt type: a caption, step names in turn, and a yes/no outcome.

    `steps` are returned in order for successive step questions (the last one repeats);
    `p_yes`, when set, is exposed through `yes_probability` like a model with logits.
    Every call is recorded in `calls` as (number of images, image shape, prompt).
    """

    def __init__(
        self,
        caption: str = "The robot picks up the red cube and puts it in the bowl.",
        steps: tuple[str, ...] = ("Reach for the red cube.", "grasp the red cube", "place it"),
        success: str = "Yes.",
        p_yes: float | None = None,
        name: str = "scripted-vlm",
    ) -> None:
        self.caption = caption
        self.steps = list(steps)
        self.success = success
        self.p_yes = p_yes
        self.name = name
        self.calls: list[tuple[int, tuple[int, ...], str]] = []
        self._step = 0
        if p_yes is None:
            self.yes_probability = None  # type: ignore[assignment]

    def ask(
        self, images: list[npt.NDArray[np.uint8]], prompt: str, max_new_tokens: int = 64
    ) -> str:
        shape = tuple(images[0].shape) if images else ()
        self.calls.append((len(images), shape, prompt))
        if "Answer yes or no" in prompt:
            return self.success
        if re.search(r"step \d+ of \d+", prompt):
            if re.search(r"step 1 of", prompt):
                self._step = 0
            s = self.steps[min(self._step, len(self.steps) - 1)]
            self._step += 1
            return s
        return self.caption

    def yes_probability(self, images: list[Any], prompt: str) -> float:
        self.calls.append((len(images), tuple(images[0].shape), prompt))
        assert self.p_yes is not None
        return self.p_yes

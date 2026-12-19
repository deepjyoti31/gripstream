"""Boxes and masks from a text prompt or a click: OWLv2 finds the object, SAM 2 tracks it.

- A text prompt ("red cube") is given to OWLv2 (Apache-2.0) on the prompt frame (by default
  a few frames spread over the episode are tried and the best-scoring box wins); its box
  seeds SAM 2.
- A click (`points`, positive or negative) or a `box` seeds SAM 2 directly.

SAM 2.1 (Apache-2.0, `facebook/sam2.1-hiera-tiny` by default, through `transformers`) then
tracks every object forwards and backwards from the prompt frame. Long episodes are tracked
in windows of `window` frames, each seeded with the last mask of the one before, so memory
stays bounded. Runs on CPU (a few seconds per frame for the tiny model on 4 cores) or CUDA.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["DEFAULT_DETECTOR", "DEFAULT_SAM", "Prompt", "Tracker", "Track"]

DEFAULT_SAM = "facebook/sam2.1-hiera-tiny"
DEFAULT_DETECTOR = "google/owlv2-base-patch16-ensemble"


@dataclass
class Prompt:
    """What to track. Give `text`, `points` (with `point_labels`, 1 = on the object,
    0 = not), or `box` `[x0, y0, x1, y1]`, in pixels of the camera frame.

    frame: the frame the click or box is on; for text, None tries a few frames and keeps
           the best detection
    """

    label: str
    text: str | None = None
    points: list[list[float]] | None = None
    point_labels: list[int] | None = None
    box: list[float] | None = None
    frame: int | None = None

    def __post_init__(self) -> None:
        given = [x is not None for x in (self.text, self.points, self.box)]
        if sum(given) != 1:
            raise ValueError("a prompt takes exactly one of text, points or box")
        if self.points is not None:
            if self.point_labels is None:
                self.point_labels = [1] * len(self.points)
            if len(self.point_labels) != len(self.points):
                raise ValueError("points and point_labels differ in length")

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {"frame": self.frame}
        if self.text is not None:
            d["text"] = self.text
        if self.points is not None:
            d["points"] = self.points
            d["labels"] = self.point_labels
        if self.box is not None:
            d["box"] = self.box
        return d


@dataclass
class Track:
    """The result for one prompt: masks and scores per frame (frames with an empty mask are
    left out), the prompt frame and, for text, the detector's box and score."""

    prompt: Prompt
    frame: int
    masks: dict[int, npt.NDArray[np.bool_]] = field(default_factory=dict)
    scores: dict[int, float] = field(default_factory=dict)
    box: list[float] | None = None
    det_score: float | None = None


_log = logging.getLogger(__name__)


def _mask_box(mask: npt.NDArray[np.bool_]) -> list[float]:
    """The bounding box `[x0, y0, x1, y1]` of a non-empty mask."""
    ys, xs = np.nonzero(mask)
    return [float(np.min(xs)), float(np.min(ys)), float(np.max(xs) + 1), float(np.max(ys) + 1)]


class Tracker:
    """OWLv2 + SAM 2 video. Models load on first use and are reused across episodes."""

    def __init__(
        self,
        sam: str = DEFAULT_SAM,
        detector: str = DEFAULT_DETECTOR,
        *,
        device: str = "cpu",
        window: int = 64,
        det_threshold: float = 0.1,
        det_frames: int = 10,
        max_box_frac: float = 0.5,
        mask_threshold: float = 0.0,
        threads: int | None = None,
    ) -> None:
        self.sam_name = sam
        self.detector_name = detector
        self.device = device
        self.window = max(2, int(window))
        self.det_threshold = float(det_threshold)
        self.det_frames = max(1, int(det_frames))
        self.max_box_frac = float(max_box_frac)
        self.mask_threshold = float(mask_threshold)
        self.threads = threads
        self._sam: Any = None
        self._owl: Any = None

    def describe(self) -> dict[str, Any]:
        return {
            "sam": self.sam_name,
            "detector": self.detector_name,
            "window": self.window,
            "det_threshold": self.det_threshold,
            "max_box_frac": self.max_box_frac,
            "mask_threshold": self.mask_threshold,
        }

    # -- models -------------------------------------------------------------------------------

    def _torch(self) -> Any:
        try:
            import torch
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError(
                "masks need the 'masks' extra: pip install 'gripstream[masks]'"
            ) from e
        if self.threads:
            torch.set_num_threads(int(self.threads))
        return torch

    def _load_sam(self) -> tuple[Any, Any]:
        if self._sam is None:
            self._torch()
            from transformers import Sam2VideoModel, Sam2VideoProcessor

            proc = Sam2VideoProcessor.from_pretrained(self.sam_name)
            sam_cls: Any = Sam2VideoModel  # transformers types from_pretrained oddly
            model = sam_cls.from_pretrained(self.sam_name).to(self.device).eval()
            self._sam = (proc, model)
        return self._sam  # type: ignore[no-any-return]

    def _load_owl(self) -> tuple[Any, Any]:
        if self._owl is None:
            self._torch()
            from transformers import Owlv2ForObjectDetection, Owlv2Processor

            proc = Owlv2Processor.from_pretrained(self.detector_name)
            owl_cls: Any = Owlv2ForObjectDetection
            model = owl_cls.from_pretrained(self.detector_name)
            self._owl = (proc, model.to(self.device).eval())
        return self._owl  # type: ignore[no-any-return]

    # -- detection ----------------------------------------------------------------------------

    def detect(
        self, frame: npt.NDArray[np.uint8], texts: Sequence[str]
    ) -> list[tuple[list[float], float] | None]:
        """Best box `[x0, y0, x1, y1]` and score for each text in one RGB frame (None when
        nothing scores above `det_threshold`). Boxes covering more than `max_box_frac` of the
        frame are skipped: OWLv2 often scores the whole frame as the object."""
        torch = self._torch()
        proc, model = self._load_owl()
        h, w = frame.shape[:2]
        inputs = proc(text=[list(texts)], images=frame, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = model(**inputs)
        side = max(h, w)  # OWLv2 pads to a square: boxes come back in the padded frame
        res = proc.post_process_grounded_object_detection(
            out, threshold=self.det_threshold, target_sizes=torch.tensor([[side, side]])
        )[0]
        best: list[tuple[list[float], float] | None] = [None] * len(texts)
        for box, score, lab in zip(res["boxes"], res["scores"], res["labels"], strict=True):
            i, s = int(lab), float(score)
            cur = best[i]
            if cur is None or s > cur[1]:
                b = box.tolist()
                b = [max(0.0, b[0]), max(0.0, b[1]), min(float(w), b[2]), min(float(h), b[3])]
                if (b[2] - b[0]) * (b[3] - b[1]) > self.max_box_frac * h * w:
                    continue
                best[i] = (b, s)
        return best

    def _resolve_text(
        self, frames: npt.NDArray[np.uint8], prompts: list[Prompt]
    ) -> list[tuple[int, list[float], float] | None]:
        """Frame, box and score for every text prompt."""
        out: list[tuple[int, list[float], float] | None] = [None] * len(prompts)
        n = len(frames)
        free = [i for i, p in enumerate(prompts) if p.frame is None]
        fixed = [i for i, p in enumerate(prompts) if p.frame is not None]
        for i in fixed:
            p = prompts[i]
            f = min(max(int(p.frame or 0), 0), n - 1)
            hit = self.detect(frames[f], [str(p.text)])[0]
            if hit is not None:
                out[i] = (f, hit[0], hit[1])
        if free:
            cands = sorted({int(round(x)) for x in np.linspace(0, n - 1, min(n, self.det_frames))})
            texts = [str(prompts[i].text) for i in free]
            for f in cands:
                for i, hit in zip(free, self.detect(frames[f], texts), strict=True):
                    cur = out[i]
                    if hit is not None and (cur is None or hit[1] > cur[2]):
                        out[i] = (f, hit[0], hit[1])
        return out

    # -- tracking -----------------------------------------------------------------------------

    def _run(
        self,
        frames: npt.NDArray[np.uint8],
        seeds: dict[int, dict[str, Any]],
        progress: Callable[[int], None] | None,
    ) -> dict[int, dict[int, tuple[npt.NDArray[np.bool_], float]]]:
        """Track objects through `frames` from seeds on frame 0, window by window."""
        torch = self._torch()
        proc, model = self._load_sam()
        h, w = frames.shape[1:3]
        out: dict[int, dict[int, tuple[npt.NDArray[np.bool_], float]]] = {o: {} for o in seeds}
        start = 0
        cur = dict(seeds)
        mode = 0  # 0: seeds as given, 1: masks as boxes, 2: everything as a centre click
        while start < len(frames):
            stop = min(len(frames), start + self.window)
            sess = proc.init_video_session(
                video=list(frames[start:stop]),
                inference_device=self.device,
                dtype=torch.float32,
            )
            ids = sorted(cur)
            for o in ids:
                s = cur[o]
                if "mask" in s and mode >= 1:
                    s = {"box": _mask_box(s["mask"])}
                if "box" in s and mode >= 2:
                    x0, y0, x1, y1 = s["box"]
                    s = {"points": [[(x0 + x1) / 2, (y0 + y1) / 2]], "labels": [1]}
                if "mask" in s:
                    proc.add_inputs_to_inference_session(
                        inference_session=sess,
                        frame_idx=0,
                        obj_ids=o,
                        input_masks=s["mask"].astype(np.float32),
                    )
                else:
                    kw: dict[str, Any] = {}
                    if "box" in s:
                        kw["input_boxes"] = [[s["box"]]]
                    if "points" in s:
                        kw["input_points"] = [[s["points"]]]
                        kw["input_labels"] = [[s["labels"]]]
                    proc.add_inputs_to_inference_session(
                        inference_session=sess, frame_idx=0, obj_ids=o, **kw
                    )
            with torch.no_grad():
                try:
                    model(inference_session=sess, frame_idx=0)
                except ValueError as e:
                    # SAM 2 (transformers) sometimes keeps no memory for a seed and then
                    # refuses the frame; seed the window again in a simpler way
                    _log.warning(
                        "SAM 2 refused seeds %s on frames %d to %d (mode %d): %s",
                        {o: sorted(cur[o]) for o in ids},
                        start,
                        stop,
                        mode,
                        e,
                    )
                    if mode >= 2:
                        break
                    mode += 1
                    continue
                mode = 0
                for res in model.propagate_in_video_iterator(sess, start_frame_idx=0):
                    m = (
                        proc.post_process_masks(
                            [res.pred_masks],
                            original_sizes=[[h, w]],
                            binarize=True,
                            mask_threshold=self.mask_threshold,
                        )[0][:, 0]
                        .cpu()
                        .numpy()
                    )
                    logits = getattr(res, "object_score_logits", None)
                    for k, o in enumerate(res.object_ids):
                        sc = float(torch.sigmoid(logits[k]).max()) if logits is not None else 1.0
                        out[int(o)][start + int(res.frame_idx)] = (m[k].astype(bool), sc)
                    if progress:
                        progress(1)
            last = stop - 1
            if stop >= len(frames):
                break
            # seed the next window (which starts on this window's last frame) with its masks
            cur = {
                o: {"mask": out[o][last][0]}
                for o in ids
                if out[o].get(last) is not None and out[o][last][0].any()
            }
            if not cur:
                break
            start = last
        return out

    def track(
        self,
        frames: npt.NDArray[np.uint8],
        prompts: Sequence[Prompt],
        progress: Callable[[int], None] | None = None,
    ) -> list[Track]:
        """Track every prompt through `frames` (T, H, W, 3) RGB uint8."""
        frames = np.asarray(frames)
        n = len(frames)
        prompts = list(prompts)
        tracks = [Track(p, 0) for p in prompts]
        texts = [i for i, p in enumerate(prompts) if p.text is not None]
        found = self._resolve_text(frames, [prompts[i] for i in texts]) if texts else []
        seeds: dict[int, dict[int, dict[str, Any]]] = {}  # prompt frame -> {track: seed}
        for i, p in enumerate(prompts):
            if p.text is not None:
                hit = found[texts.index(i)]
                if hit is None:
                    continue  # the detector found nothing: an empty track
                f, box, score = hit
                tracks[i].box, tracks[i].det_score = box, score
                seed: dict[str, Any] = {"box": box}
            elif p.box is not None:
                f, seed = int(p.frame or 0), {"box": list(p.box)}
            else:
                f = int(p.frame or 0)
                seed = {"points": p.points, "labels": p.point_labels}
            f = min(max(f, 0), n - 1)
            tracks[i].frame = f
            seeds.setdefault(f, {})[i + 1] = seed
        # one object per SAM 2 session: two objects seeded on the same frame make the
        # transformers SAM 2 video model drop the memory of the first frame and fail
        runs = [(f, {o: seed}) for f, group in sorted(seeds.items()) for o, seed in group.items()]
        for f, group in runs:
            fwd = self._run(frames[f:], group, progress)
            for o, per in fwd.items():
                for k, (m, s) in per.items():
                    tracks[o - 1].masks[f + k], tracks[o - 1].scores[f + k] = m, s
            if f > 0:
                back = self._run(frames[f::-1], group, progress)
                for o, per in back.items():
                    for k, (m, s) in per.items():
                        if k > 0:
                            tracks[o - 1].masks[f - k], tracks[o - 1].scores[f - k] = m, s
        for t in tracks:
            for k in [k for k, m in t.masks.items() if not m.any()]:
                del t.masks[k]
                t.scores.pop(k, None)
        return tracks

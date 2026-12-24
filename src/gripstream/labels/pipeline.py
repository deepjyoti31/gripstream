"""Label episodes of a packed dataset with a vision-language model.

Per episode, from one camera:

1. **Caption.** A few frames spread over the episode, in time order, are described in one
   sentence.
2. **Segments.** Step boundaries come from the gripper when the dataset names a gripper column
   (each open or close is a boundary); otherwise the episode is cut into equal steps. Each
   step is shown to the model as a few frames, with the caption and the names of the earlier
   steps for context, and named with a short verb phrase. Neighbouring steps with the same
   name are merged.
3. **Success.** The first and last frames are shown with the task (or the caption when the
   dataset has no task) and the model answers yes or no.

Timing is dominated by the model. On 4 CPU cores in bfloat16, Qwen3-VL-4B (the default) takes
about 5 s per step and 15 s per caption, so a 10 s episode takes 40 to 60 s; Qwen3-VL-2B is
about three times faster and writes good captions, but its step names are less reliable.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.labels.backends import VLMBackend, yes_probability
from gripstream.labels.sidecar import EpisodeLabels, Labels, Segment
from gripstream.schema import StreamKind

F64 = npt.NDArray[np.float64]

CAPTION_PROMPT = (
    "These {n} images are frames from one robot episode, in time order. In one sentence, "
    "describe what the robot does, naming the objects it handles and where it puts them."
)
SEGMENT_PROMPT = (
    "Whole episode: {context}\nThe images are frames from step {i} of {n}, in time order. "
    "{prev}What does the robot do in this step? Answer with one short verb phrase of 2 to 6 "
    "words."
)
FIRST_STEP = "This is the first step. "
LATER_STEP = (
    "Earlier steps: {done}. The robot has already done those, so describe what comes next. "
)
SUCCESS_PROMPT = (
    "The first image is the start and the second image is the end of a robot episode. "
    "The task was: '{task}'. Look at the end image. Was the task completed successfully? "
    "Answer yes or no."
)
TASK_HINT = " The operator's instruction for this episode was: '{task}'."


@dataclass
class LabelConfig:
    camera: str | None = None  # default: the first camera stream
    caption_frames: int = 4
    segment_frames: int = 3  # frames shown per step, spread from its start to its end
    segment_s: float = 3.0  # step length when there is no gripper signal
    max_segments: int = 8
    min_segment_s: float = 0.6
    gripper: str | None = None  # "stream:dim"; default: a column whose name contains gripper
    task_hint: bool = True  # tell the model the dataset's task text when writing captions
    success: bool = True
    caption_tokens: int = 72
    segment_tokens: int = 16

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# -- segmentation ---------------------------------------------------------------------------


def find_gripper(manifest: dict[str, Any], spec: str | None = None) -> tuple[str, int] | None:
    """The gripper column: `spec` ("stream:dim"), else one named *gripper* (state first)."""
    streams = manifest["streams"]
    if spec:
        stream, _, dim = spec.rpartition(":")
        if stream not in streams or not dim.isdigit():
            raise ValueError(f"gripper {spec!r}: expected STREAM:DIM of a packed stream")
        return stream, int(dim)
    order = sorted(
        streams,
        key=lambda n: (
            {"state": 0, "action": 1}.get(streams[n]["kind"], 2),
            n != "observation.state",
        ),
    )
    for name in order:
        if streams[name]["kind"] == StreamKind.CAMERA.value:
            continue
        for i, col in enumerate(streams[name].get("names") or []):
            if "gripper" in str(col).lower():
                return name, i
    return None


def gripper_boundaries(t: F64, g: F64, min_gap_s: float = 0.6) -> list[float]:
    """Times where the gripper switches between its open and closed levels.

    The signal is scaled to its 2nd..98th percentile range and smoothed; a switch needs it to
    cross from below 0.35 to above 0.65 or back (hysteresis), and the boundary is the moment
    it passes 0.5. Signals that barely move give no boundaries.
    """
    if len(g) < 3:
        return []
    lo, hi = np.percentile(g, [2, 98])
    if not np.isfinite(hi - lo) or hi - lo < 1e-6 * max(1.0, abs(hi)):
        return []
    x = np.clip((g - lo) / (hi - lo), 0.0, 1.0)
    rate = (len(t) - 1) / max(t[-1] - t[0], 1e-9)
    k = max(1, int(round(0.15 * rate)))
    if k > 1:
        x = np.convolve(np.pad(x, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, "valid")
    state = x[0] > 0.5
    out: list[float] = []
    for i in range(1, len(x)):
        if (not state and x[i] > 0.65) or (state and x[i] < 0.35):
            j = i
            while j > 0 and (x[j - 1] > 0.5) != state:  # walk back to the 0.5 crossing
                j -= 1
            tb = float(t[j])
            if not out or tb - out[-1] >= min_gap_s:
                out.append(tb)
            state = not state
    return out


def make_segments(
    t0: float,
    t1: float,
    boundaries: Sequence[float],
    segment_s: float,
    max_segments: int,
    min_segment_s: float,
) -> list[tuple[float, float]]:
    """Cut [t0, t1] at the boundaries, or into equal steps when there are none."""
    inner = sorted(b for b in boundaries if t0 + min_segment_s <= b <= t1 - min_segment_s)
    edges: list[float]
    if not inner:
        n = int(np.clip(round((t1 - t0) / max(segment_s, 1e-6)), 1, max_segments))
        edges = [float(x) for x in np.linspace(t0, t1, n + 1)]
    else:
        edges = [t0]
        for b in inner:
            if b - edges[-1] >= min_segment_s:
                edges.append(b)
        if t1 - edges[-1] < min_segment_s and len(edges) > 1:
            edges.pop()
        edges.append(t1)
        while len(edges) - 1 > max_segments:  # merge the shortest step into its neighbour
            lens = np.diff(edges)
            i = int(np.argmin(lens))
            edges.pop(i + 1 if i + 1 < len(edges) - 1 else i)
    return [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:], strict=True)]


# -- answers --------------------------------------------------------------------------------


def clean_phrase(text: str, max_words: int = 10) -> str:
    """First line of an answer, without quotes, list markers or a trailing full stop."""
    line = text.strip().splitlines()[0] if text.strip() else ""
    line = re.sub(r"^\s*(?:[-*\d.)]+\s+|step\s*\d*\s*[:.-]\s*)", "", line, flags=re.I)
    line = line.strip().strip("\"'` ").rstrip(".").strip()
    line = re.sub(r"^(?:the\s+)?robot(?:\s+arm)?\s+", "", line, flags=re.I)
    words = line.split()
    if len(words) > max_words:
        line = " ".join(words[:max_words])
    if line[:1].isupper() and not line[1:2].isupper():
        line = line[:1].lower() + line[1:]
    return line


def clean_caption(text: str) -> str:
    s = " ".join(text.strip().split())
    return s.strip("\"'` ")


def parse_yes_no(text: str) -> bool | None:
    m = re.match(r"\W*(yes|no)\b", text.strip().lower())
    return None if m is None else m.group(1) == "yes"


def _norm(s: str) -> str:
    return " ".join(w for w in re.sub(r"[^a-z0-9 ]", "", s.lower()).split() if w != "the")


def _same(a: str, b: str) -> bool:
    return _norm(a) == _norm(b)


# -- labelling ------------------------------------------------------------------------------


def pick_camera(manifest: dict[str, Any], camera: str | None) -> str:
    cams = [n for n, s in manifest["streams"].items() if s["kind"] == StreamKind.CAMERA.value]
    if not cams:
        raise ValueError("dataset has no camera stream to label")
    if camera is None:
        return str(cams[0])
    if camera not in cams:
        raise ValueError(f"no camera {camera!r}; cameras: {', '.join(cams)}")
    return camera


def label_episode(
    ds: Any,
    pos: int,
    backend: VLMBackend,
    config: LabelConfig | None = None,
    steps: list[Segment] | None = None,
) -> EpisodeLabels:
    """Labels for one episode of a `GsxDataset`. With `steps`, which a person marked, the model
    is asked for the caption and the success guess only."""
    cfg = config or LabelConfig()
    start = time.perf_counter()
    manifest = ds.manifest
    info = manifest["episodes"][pos]
    cam = pick_camera(manifest, cfg.camera)
    ts = np.asarray(ds.timestamps(pos, cam), dtype=np.float64)
    n = len(ts)
    task = str(info.get("task") or "").strip()

    def frames(times: Sequence[float]) -> list[npt.NDArray[np.uint8]]:
        idx = np.clip(np.searchsorted(ts, np.asarray(times), side="left"), 0, n - 1)
        out: npt.NDArray[np.uint8] = ds.read_indices(pos, cam, idx.astype(np.int64))
        return list(out)

    # Caption.
    k = max(1, min(cfg.caption_frames, n))
    times = list(np.linspace(ts[0], ts[-1], k)) if k > 1 else [float(ts[0])]
    prompt = CAPTION_PROMPT.format(n=k)
    if cfg.task_hint and task:
        prompt += TASK_HINT.format(task=task)
    caption = clean_caption(backend.ask(frames(times), prompt, cfg.caption_tokens))

    # Segments from the gripper, else equal steps.
    segments: list[Segment] = list(steps or [])
    spans: list[tuple[float, float]] = []
    if steps is None:
        bounds: list[float] = []
        grip = find_gripper(manifest, cfg.gripper)
        if grip is not None:
            gt = np.asarray(ds.timestamps(pos, grip[0]), dtype=np.float64)
            g = np.asarray(ds.read(pos, grip[0]), dtype=np.float64).reshape(len(gt), -1)
            bounds = gripper_boundaries(gt, g[:, grip[1]])
        spans = make_segments(
            float(ts[0]), float(ts[-1]), bounds, cfg.segment_s, cfg.max_segments, cfg.min_segment_s
        )
    context = caption or task or "a robot manipulation task"
    said: list[str] = []
    for i, (a, b) in enumerate(spans, 1):
        prev = LATER_STEP.format(done="; ".join(said)) if said else FIRST_STEP
        sp = SEGMENT_PROMPT.format(context=context, i=i, n=len(spans), prev=prev)
        times_ab = list(np.linspace(a, b, max(2, cfg.segment_frames)))
        label = clean_phrase(backend.ask(frames(times_ab), sp, cfg.segment_tokens))
        said.append(label)
        if segments and _same(segments[-1].label, label):
            segments[-1].t_end = b
        else:
            segments.append(Segment(t_start=a, t_end=b, label=label))

    # Success guess.
    success: bool | None = None
    success_p: float | None = None
    answer = ""
    goal = task or caption
    if cfg.success and goal:
        ends = frames([float(ts[0]), float(ts[-1])])
        sp = SUCCESS_PROMPT.format(task=goal.rstrip("."))
        try:
            success_p = yes_probability(backend, ends, sp)
        except Exception:  # noqa: BLE001 - fall back to the text answer
            success_p = None
        if success_p is not None:
            success = success_p >= 0.5
            answer = "yes" if success else "no"
        else:
            answer = backend.ask(ends, sp, 4)
            success = parse_yes_no(answer)

    return EpisodeLabels(
        index=int(info["index"]),
        caption=caption,
        segments=segments,
        segments_by=None if steps is None else "human",
        success=success,
        success_p=None if success_p is None else round(success_p, 4),
        success_answer=answer.strip()[:40],
        camera=cam,
        model=backend.name,
        seconds=round(time.perf_counter() - start, 2),
    )


def label_dataset(
    root: Any,
    backend: VLMBackend,
    config: LabelConfig | None = None,
    episodes: Sequence[int] | None = None,
    overwrite: bool = False,
    progress: Callable[[int, EpisodeLabels | None], None] | None = None,
) -> Labels:
    """Label episodes of a packed dataset and save `labels.json` after each one.

    Episodes already labelled by the same model are skipped unless `overwrite`, so an
    interrupted run picks up where it stopped. Steps that a person marked or changed in the
    review dashboard are kept unless `overwrite`, also those from while this runs: such episodes
    get a caption and a success guess only.
    """
    from gripstream.format.reader import GsxDataset

    cfg = config or LabelConfig()
    ds = GsxDataset(root, cache_bytes=64 * 1024 * 1024)

    def load() -> Labels:
        labels = Labels.load(root)
        labels.name = labels.name or str(ds.manifest.get("name"))
        labels.model = backend.name
        labels.config = cfg.to_dict()
        return labels

    def persons_steps(labels: Labels, pos: int) -> list[Segment] | None:
        old = labels.get(pos)
        return None if overwrite or old is None or not old.steps_by_person else old.segments

    try:
        labels = load()
        todo = list(range(ds.num_episodes)) if episodes is None else list(episodes)
        for pos in todo:
            if not 0 <= pos < ds.num_episodes:
                raise ValueError(f"no episode {pos}; dataset has {ds.num_episodes}")
            old = labels.get(pos)
            if old is not None and not overwrite and old.model == backend.name:
                if progress:
                    progress(pos, None)
                continue
            ep = label_episode(ds, pos, backend, cfg, persons_steps(labels, pos))
            labels = load()  # what was saved in the dashboard since stays
            steps = persons_steps(labels, pos)
            if steps is not None:
                ep.segments, ep.segments_by = steps, "human"
            labels.set(pos, ep)
            if progress:
                progress(pos, ep)
        if not labels.path.exists():
            labels.save()
        return labels
    finally:
        ds.close()

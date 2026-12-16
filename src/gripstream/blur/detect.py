"""Small local detectors for faces and people, run on CPU through OpenCV's DNN module.

- Faces: YuNet (OpenCV Zoo, MIT licence, 230 KB ONNX). It finds faces down to about 10
  pixels across; frames are scaled up before detection so that small faces in low-resolution
  robot cameras (180x320 DROID exteriors) are still found.
- People: YOLOX-S (OpenCV Zoo, Apache-2.0, 36 MB ONNX), COCO class "person".

Weights are downloaded once from the OpenCV Zoo on the Hugging Face Hub at a pinned revision,
checked against a pinned SHA-256 and cached in `~/.cache/gripstream/models` (or
`$GRIPSTREAM_MODELS`). Pass a local path to skip the download (air-gapped machines).

Every detector takes RGB uint8 frames `(H, W, 3)` and returns boxes as float32 rows
`[x0, y0, x1, y1, score]` in pixels of the frame.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "MODELS",
    "FaceDetector",
    "ModelFile",
    "PersonDetector",
    "model_path",
]

Boxes = npt.NDArray[np.float32]


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str
    licence: str


MODELS: dict[str, ModelFile] = {
    "yunet": ModelFile(
        "face_detection_yunet_2023mar.onnx",
        "https://huggingface.co/opencv/face_detection_yunet/resolve/"
        "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "MIT",
    ),
    "yolox-s": ModelFile(
        "object_detection_yolox_2022nov.onnx",
        "https://huggingface.co/opencv/object_detection_yolox/resolve/"
        "78c368f74ce73ee28fc7a1be418a598c71b58b52/object_detection_yolox_2022nov.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        "Apache-2.0",
    ),
}


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            "blurring needs OpenCV: pip install 'gripstream[blur]' (opencv-python-headless)"
        ) from e
    return cv2


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_path(key: str, path: str | Path | None = None) -> Path:
    """Local path of model `key`: `path` if given, else the cache (downloading on first use)."""
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"model file {p} not found")
        return p
    m = MODELS[key]
    root = Path(os.environ.get("GRIPSTREAM_MODELS", Path.home() / ".cache/gripstream/models"))
    p = root / m.name
    if p.is_file() and _sha256(p) == m.sha256:
        return p
    root.mkdir(parents=True, exist_ok=True)
    # A temp file of its own: several processes may download the same model at once.
    fd, name = tempfile.mkstemp(prefix=f".{m.name}-", suffix=".part", dir=root)
    tmp = Path(name)
    try:
        with urllib.request.urlopen(m.url, timeout=60) as r, os.fdopen(fd, "wb") as f:  # noqa: S310
            while block := r.read(1 << 20):
                f.write(block)
        got = _sha256(tmp)
        if got != m.sha256:
            raise ValueError(f"{m.name}: checksum {got} does not match the pinned {m.sha256}")
        os.chmod(tmp, 0o644)
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)
    return p


def _empty() -> Boxes:
    return np.zeros((0, 5), np.float32)


class FaceDetector:
    """YuNet faces.

    min_side: frames whose shorter side is below this are scaled up to it before detection
              (YuNet's smallest anchor is 10 px at stride 8, so faces under about 10 px in the
              scaled frame are missed)
    tile:     also run on overlapping 2x2 tiles of the scaled frame, which finds smaller faces
              in large frames at about 4x the cost
    """

    name = "yunet-2023mar"

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        score: float = 0.4,
        nms: float = 0.3,
        min_side: int = 1080,
        tile: bool = False,
    ) -> None:
        cv2 = _cv2()
        self.score = float(score)
        self.min_side = int(min_side)
        self.tile = bool(tile)
        self._det = cv2.FaceDetectorYN.create(
            str(model_path("yunet", path)), "", (320, 320), self.score, float(nms), 5000
        )
        self._size: tuple[int, int] | None = None

    def _run(self, bgr: npt.NDArray[np.uint8]) -> Boxes:
        h, w = bgr.shape[:2]
        if self._size != (w, h):
            self._det.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self._det.detect(bgr)
        if faces is None or len(faces) == 0:
            return _empty()
        f = np.asarray(faces, np.float32)
        return np.stack(
            [f[:, 0], f[:, 1], f[:, 0] + f[:, 2], f[:, 1] + f[:, 3], f[:, 14]], axis=1
        ).astype(np.float32)

    def __call__(self, frame: npt.NDArray[np.uint8]) -> Boxes:
        cv2 = _cv2()
        h, w = frame.shape[:2]
        scale = max(1.0, self.min_side / min(h, w))
        bgr = np.ascontiguousarray(frame[..., ::-1])
        if scale > 1.0:
            bgr = cv2.resize(
                bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LINEAR
            )
        boxes = [self._run(bgr)]
        if self.tile:
            sh, sw = bgr.shape[:2]
            th, tw = int(sh * 0.6), int(sw * 0.6)
            for y in (0, sh - th):
                for x in (0, sw - tw):
                    tile = cv2.resize(
                        bgr[y : y + th, x : x + tw], (sw, sh), interpolation=cv2.INTER_LINEAR
                    )
                    b = self._run(tile)
                    if len(b):
                        b[:, [0, 2]] = b[:, [0, 2]] * (tw / sw) + x
                        b[:, [1, 3]] = b[:, [1, 3]] * (th / sh) + y
                        boxes.append(b)
        out = np.concatenate(boxes)
        out[:, :4] /= scale
        return _nms(out, 0.3)


class PersonDetector:
    """YOLOX-S people (COCO class 0), on a 640x640 letterboxed frame."""

    name = "yolox-s-2022nov"

    def __init__(
        self, path: str | Path | None = None, *, score: float = 0.35, nms: float = 0.5
    ) -> None:
        cv2 = _cv2()
        self.score = float(score)
        self.nms = float(nms)
        self._net = cv2.dnn.readNet(str(model_path("yolox-s", path)))
        grids, strides = [], []
        for s in (8, 16, 32):
            n = 640 // s
            xv, yv = np.meshgrid(np.arange(n), np.arange(n))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        self._grids = np.concatenate(grids).astype(np.float32)
        self._strides = np.concatenate(strides).astype(np.float32)

    def __call__(self, frame: npt.NDArray[np.uint8]) -> Boxes:
        cv2 = _cv2()
        h, w = frame.shape[:2]
        r = min(640 / h, 640 / w)
        img = np.full((640, 640, 3), 114.0, np.float32)
        small = cv2.resize(
            np.ascontiguousarray(frame[..., ::-1]),
            (int(w * r), int(h * r)),
            interpolation=cv2.INTER_LINEAR,
        )
        img[: small.shape[0], : small.shape[1]] = small
        self._net.setInput(img.transpose(2, 0, 1)[None])
        out = self._net.forward(self._net.getUnconnectedOutLayersNames())[0][0]
        xy = (out[:, :2] + self._grids) * self._strides
        wh = np.exp(out[:, 2:4]) * self._strides
        score = out[:, 4] * out[:, 5]  # objectness x person class
        keep = score >= self.score
        if not keep.any():
            return _empty()
        xy, wh, score = xy[keep], wh[keep], score[keep]
        boxes = np.concatenate([xy - wh / 2, xy + wh / 2], axis=1) / r
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        return _nms(np.concatenate([boxes, score[:, None]], axis=1).astype(np.float32), self.nms)


def _nms(boxes: Boxes, iou: float) -> Boxes:
    """Greedy non-maximum suppression over `[x0, y0, x1, y1, score]` rows."""
    if len(boxes) < 2:
        return boxes
    order = np.argsort(-boxes[:, 4])
    b = boxes[order]
    area = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
    keep: list[int] = []
    alive = np.ones(len(b), bool)
    for i in range(len(b)):
        if not alive[i]:
            continue
        keep.append(i)
        x0 = np.maximum(b[i, 0], b[:, 0])
        y0 = np.maximum(b[i, 1], b[:, 1])
        x1 = np.minimum(b[i, 2], b[:, 2])
        y1 = np.minimum(b[i, 3], b[:, 3])
        inter = (x1 - x0).clip(0) * (y1 - y0).clip(0)
        union = area[i] + area - inter
        alive &= ~(inter / np.maximum(union, 1e-9) > iou)
        alive[i] = False
    return b[keep]

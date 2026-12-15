"""Image and text embedding models for `gripstream embed` and the dashboard's visual search.

An embedder maps RGB frames and text queries into one vector space where the cosine of an
image vector and a text vector says how well the text describes the image. The built-in
`SiglipEmbedder` runs a SigLIP or SigLIP 2 model from Hugging Face in this process; it needs
the `embed` extra (`transformers`, `torch`, `pillow`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

DEFAULT_EMBED_MODEL = "google/siglip2-base-patch16-224"
Image = npt.NDArray[np.uint8]  # (H, W, 3) RGB
F32 = npt.NDArray[np.float32]


def normalize(x: npt.NDArray[Any]) -> F32:
    """Rows scaled to unit length (zero rows stay zero)."""
    a = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return np.asarray(a / np.maximum(n, 1e-12), dtype=np.float32)


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns frames and text into unit vectors of one shared space.

    `logit_scale` and `logit_bias`, when not None, turn a cosine into a match probability
    `sigmoid(scale * cos + bias)` (SigLIP models are trained for exactly that).
    """

    name: str
    logit_scale: float | None
    logit_bias: float | None

    def embed_images(self, images: Sequence[Image]) -> F32: ...

    def embed_texts(self, texts: Sequence[str]) -> F32: ...


def match_probability(cos: npt.NDArray[Any], scale: float | None, bias: float | None) -> Any:
    """SigLIP's sigmoid match probability for cosines, or None without a scale."""
    if scale is None or bias is None:
        return None
    z = np.asarray(cos, dtype=np.float64) * scale + bias
    return 1.0 / (1.0 + np.exp(-z))


class SiglipEmbedder:
    """A SigLIP or SigLIP 2 model run in this process (CPU or GPU)."""

    def __init__(
        self,
        model: str = DEFAULT_EMBED_MODEL,
        device: str = "cpu",
        dtype: str = "float32",
        batch_size: int = 32,
        threads: int | None = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("embeddings need: pip install 'gripstream[embed]'") from e
        if threads:
            torch.set_num_threads(threads)
        self.name = model
        self.device = device
        self.batch_size = max(1, batch_size)
        self._torch = torch
        self.processor: Any = AutoProcessor.from_pretrained(model)  # type: ignore[no-untyped-call,unused-ignore]
        net: Any = AutoModel.from_pretrained(model, dtype=getattr(torch, dtype))
        self.model: Any = net.to(device).eval()
        scale = getattr(net, "logit_scale", None)
        bias = getattr(net, "logit_bias", None)
        self.logit_scale: float | None = None if scale is None else float(scale.exp().item())
        self.logit_bias: float | None = None if bias is None else float(bias.item())

    @staticmethod
    def _pooled(out: Any) -> Any:
        # transformers 5 returns a model output; 4.x returned the pooled tensor itself.
        return out if hasattr(out, "shape") else out.pooler_output

    def embed_images(self, images: Sequence[Image]) -> F32:
        from PIL import Image as PILImage

        out = []
        for i in range(0, len(images), self.batch_size):
            pil = [
                PILImage.fromarray(np.ascontiguousarray(im[..., :3]))
                for im in images[i : i + self.batch_size]
            ]
            inputs = self.processor(images=pil, return_tensors="pt").to(self.device)
            with self._torch.inference_mode():
                feats = self._pooled(self.model.get_image_features(**inputs))
            out.append(feats.float().cpu().numpy())
        if not out:
            return np.zeros((0, 0), dtype=np.float32)
        return normalize(np.concatenate(out))

    def embed_texts(self, texts: Sequence[str]) -> F32:
        inputs = self.processor(
            text=list(texts),
            padding="max_length",  # SigLIP was trained on text padded to 64 tokens
            max_length=64,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        with self._torch.inference_mode():
            feats = self._pooled(self.model.get_text_features(**inputs))
        return normalize(feats.float().cpu().numpy())

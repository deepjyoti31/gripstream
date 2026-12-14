"""Vision-language model backends for `gripstream label`.

A backend answers one question about a few images. Two are built in:

- `TransformersBackend` runs a Hugging Face model in this process (CPU or GPU). It needs the
  `label` extra (`transformers`, `torch`, `pillow`).
- `OpenAIBackend` calls any OpenAI-compatible chat server, such as vLLM, Ollama, llama.cpp or
  LM Studio, with the images inlined as JPEG data URLs. Standard library only.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
FAST_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
Image = npt.NDArray[np.uint8]  # (H, W, 3) RGB


@runtime_checkable
class VLMBackend(Protocol):
    """Anything that can answer a question about a list of RGB frames."""

    name: str

    def ask(self, images: list[Image], prompt: str, max_new_tokens: int = 64) -> str: ...


def yes_probability(backend: VLMBackend, images: list[Image], prompt: str) -> float | None:
    """P(yes) from the backend's next-token distribution, or None if it does not expose one."""
    fn = getattr(backend, "yes_probability", None)
    return None if fn is None else float(fn(images, prompt))


def resize(img: Image, max_side: int) -> Any:
    """A PIL image no larger than `max_side` on its longer side."""
    from PIL import Image as PILImage

    im = PILImage.fromarray(np.ascontiguousarray(img[..., :3]))
    w, h = im.size
    scale = max_side / max(w, h)
    if scale < 1:
        im = im.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))), PILImage.Resampling.BICUBIC
        )
    return im


class TransformersBackend:
    """A local Hugging Face image-text-to-text model (Qwen3-VL, SmolVLM2, ...)."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        device: str = "cpu",
        dtype: str = "auto",
        max_side: int = 448,
        threads: int | None = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError(
                "the transformers backend needs: pip install 'gripstream[label]'"
            ) from e
        if threads:
            torch.set_num_threads(threads)
        if dtype == "auto":
            # bfloat16 halves memory and is fast on recent CPUs; float16 is for GPUs.
            dtype = "bfloat16" if device == "cpu" else "float16"
        self.name = model
        self.device = device
        self.max_side = max_side
        self._torch = torch
        self.processor: Any = AutoProcessor.from_pretrained(model)  # type: ignore[no-untyped-call,unused-ignore]
        net: Any = AutoModelForImageTextToText.from_pretrained(model, dtype=getattr(torch, dtype))
        self.model: Any = net.to(device).eval()
        self._smol = "smolvlm" in model.lower() or "idefics" in model.lower()
        tok = self.processor.tokenizer
        self._yes = self._token_ids(tok, ("yes", "Yes", " yes", " Yes", "YES"))
        self._no = self._token_ids(tok, ("no", "No", " no", " No", "NO"))

    @staticmethod
    def _token_ids(tok: Any, words: tuple[str, ...]) -> list[int]:
        ids = set()
        for w in words:
            enc = tok.encode(w, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(int(enc[0]))
        return sorted(ids)

    def _inputs(self, images: list[Image], prompt: str) -> Any:
        content: list[dict[str, Any]] = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": prompt})
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True
        )
        pil = [resize(im, self.max_side) for im in images]
        kw: dict[str, Any] = {"do_image_splitting": False} if self._smol else {}
        inputs = self.processor(text=text, images=pil or None, return_tensors="pt", **kw)
        return inputs.to(self.device)

    def ask(self, images: list[Image], prompt: str, max_new_tokens: int = 64) -> str:
        inputs = self._inputs(images, prompt)
        with self._torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1] :]
        return str(self.processor.batch_decode(new, skip_special_tokens=True)[0]).strip()

    def yes_probability(self, images: list[Image], prompt: str) -> float:
        if not self._yes or not self._no:
            raise RuntimeError("tokenizer has no single-token yes/no")
        inputs = self._inputs(images, prompt)
        with self._torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1].float()
        probs = self._torch.softmax(logits, dim=-1)
        y = float(probs[self._yes].sum())
        n = float(probs[self._no].sum())
        return y / (y + n) if y + n > 0 else 0.5


class OpenAIBackend:
    """Any OpenAI-compatible `/v1/chat/completions` server, for example vLLM or Ollama."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        max_side: int = 448,
        timeout: float = 300.0,
    ) -> None:
        base = base_url.rstrip("/")
        self.url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        self.name = model
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self.max_side = max_side
        self.timeout = timeout

    def _image_url(self, img: Image) -> str:
        buf = io.BytesIO()
        resize(img, self.max_side).save(buf, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def ask(self, images: list[Image], prompt: str, max_new_tokens: int = 64) -> str:
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": self._image_url(im)}} for im in images
        ]
        content.append({"type": "text", "text": prompt})
        body = {
            "model": self.name,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_new_tokens,
            "temperature": 0,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.url, data=json.dumps(body).encode(), headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
            data = json.loads(resp.read())
        msg = data["choices"][0]["message"]["content"]
        if isinstance(msg, list):  # some servers return content parts
            msg = "".join(p.get("text", "") for p in msg if isinstance(p, dict))
        return str(msg or "").strip()

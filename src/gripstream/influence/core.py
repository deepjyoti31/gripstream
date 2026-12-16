"""Gradient-similarity influence (TracIn-style) for any torch model and loss.

The influence of a training episode on a held-out loss is estimated, at each of a few
checkpoints `c` saved during training, as the dot product of the episode's loss gradient and
the held-out loss gradient, weighted by the learning rate around that checkpoint
(Pruthi et al. 2020, "TracIn"). A positive score means a gradient step on the episode also
lowers the held-out loss (it helps); a negative score means it raises it (it hurts). The
`cosine` method divides by both gradient norms, so an episode counts by its direction only.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

METHODS = ("tracin", "cosine")


@dataclass
class CheckpointScores:
    """Per-episode dot products and gradient norms at one checkpoint."""

    dots: dict[int, float] = field(default_factory=dict)
    norms: dict[int, float] = field(default_factory=dict)
    heldout_norm: float = 0.0
    heldout_loss: float = 0.0


def _grads(model: Any, params: list[Any]) -> Any:
    import torch

    return torch.cat(
        [
            (p.grad if p.grad is not None else torch.zeros_like(p)).detach().reshape(-1)
            for p in params
        ]
    )


def gradient_scores(
    model: Any,
    loss: Callable[[Any, Any], Any],
    episodes: Iterable[tuple[int, Any]],
    heldout: Iterable[Any],
    precondition: Any = None,
) -> CheckpointScores:
    """At the model's current weights: each episode's gradient dotted with the held-out one.

    loss: `loss(model, batch) -> scalar tensor` (the mean loss over the batch).
    episodes: (position, batch) pairs; a position may repeat (its batches are averaged).
    heldout: batches of held-out samples; their gradients are averaged.
    precondition: optional flat tensor (one value per parameter) that turns a gradient into
        the optimiser's update direction, e.g. `1 / (sqrt(v) + eps)` for Adam; the scores are
        then `(precondition * g_episode) . g_heldout`, the first-order change of the held-out
        loss from an optimiser step on the episode.
    The model is put in eval mode (no dropout) so gradients are deterministic.
    """
    import torch

    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    g_held = None
    n_held = 0
    total = 0.0
    for batch in heldout:
        model.zero_grad(set_to_none=True)
        val = loss(model, batch)
        val.backward()
        g = _grads(model, params)
        g_held = g if g_held is None else g_held + g
        total += float(val.detach())
        n_held += 1
    if g_held is None:
        raise ValueError("no held-out batches")
    g_held = g_held / n_held
    if precondition is not None:
        g_held_p = g_held * precondition.to(g_held)
    else:
        g_held_p = g_held
    out = CheckpointScores(heldout_norm=float(g_held.norm()), heldout_loss=total / n_held)
    acc: dict[int, Any] = {}
    counts: dict[int, int] = {}
    for pos, batch in episodes:
        model.zero_grad(set_to_none=True)
        loss(model, batch).backward()
        g = _grads(model, params)
        acc[pos] = g if pos not in acc else acc[pos] + g
        counts[pos] = counts.get(pos, 0) + 1
    with torch.no_grad():
        for pos, g in acc.items():
            g = g / counts[pos]
            out.dots[pos] = float(torch.dot(g, g_held_p))
            out.norms[pos] = float(g.norm())
    if precondition is not None:  # cosine in the preconditioned metric
        out.heldout_norm = float(torch.sqrt(torch.dot(g_held, g_held_p)))
        with torch.no_grad():
            pre = precondition.to(g_held)
            for pos, g in acc.items():
                g = g / counts[pos]
                out.norms[pos] = float(torch.sqrt(torch.dot(g, g * pre)))
    model.zero_grad(set_to_none=True)
    return out


def combine(
    per_checkpoint: Sequence[CheckpointScores],
    weights: Sequence[float] | None = None,
    method: str = "tracin",
) -> dict[int, float]:
    """One raw score per episode: the weighted sum over checkpoints of the dot products
    (`tracin`) or of the cosine similarities (`cosine`)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    w = list(weights) if weights is not None else [1.0] * len(per_checkpoint)
    out: dict[int, float] = {}
    for wc, cs in zip(w, per_checkpoint, strict=True):
        for pos, d in cs.dots.items():
            if method == "cosine":
                den = cs.norms.get(pos, 0.0) * cs.heldout_norm
                d = d / den if den > 0 else 0.0
            out[pos] = out.get(pos, 0.0) + wc * d
    return out


def standardize(raw: Mapping[int, float]) -> dict[int, float]:
    """Robust z-scores: (raw - median) / (1.4826 * median absolute deviation), so scores
    from models of different scale (folds, checkpoints) can be compared and thresholded."""
    if not raw:
        return {}
    v = np.array(list(raw.values()), dtype=np.float64)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826
    if mad <= 0:
        mad = float(np.std(v)) or 1.0
    return {p: (x - med) / mad for p, x in raw.items()}


def tracin(
    model: Any,
    checkpoints: Sequence[Any],
    loss: Callable[[Any, Any], Any],
    episodes: Callable[[], Iterable[tuple[int, Any]]],
    heldout: Callable[[], Iterable[Any]],
    *,
    weights: Sequence[float] | None = None,
    method: str = "tracin",
    load: Callable[[Any, Any], None] | None = None,
    preconditioners: Sequence[Any] | None = None,
) -> tuple[dict[int, float], list[CheckpointScores]]:
    """Influence of each training episode on the held-out loss, summed over `checkpoints`.

    checkpoints: state dicts (or anything `load(model, ckpt)` understands; the default calls
        `model.load_state_dict`).
    episodes, heldout: callables that return fresh iterables of batches for each checkpoint
        (use fixed seeds inside so every checkpoint sees the same samples and noise).
    weights: per-checkpoint weights, usually the learning rate around each checkpoint.
    preconditioners: per-checkpoint flat preconditioners (see `gradient_scores`), e.g. from
        `adam_preconditioner`; with Adam the update direction differs a lot from the gradient.
    Returns (raw score per episode position, the per-checkpoint details).
    """
    per: list[CheckpointScores] = []
    for i, ck in enumerate(checkpoints):
        if load is not None:
            load(model, ck)
        else:
            model.load_state_dict(ck)
        pre = preconditioners[i] if preconditioners is not None else None
        per.append(gradient_scores(model, loss, episodes(), heldout(), pre))
    return combine(per, weights, method), per


def adam_preconditioner(model: Any, optimizer: Any) -> Any:
    """`1 / (sqrt(v_hat) + eps)` for every trainable parameter of `model`, flattened in
    `model.parameters()` order, from an Adam or AdamW optimiser's state (ones where a
    parameter has no state yet)."""
    import torch

    group = optimizer.param_groups[0]
    beta2 = group["betas"][1]
    eps = group["eps"]
    parts = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        st = optimizer.state.get(p) or {}
        v = st.get("exp_avg_sq")
        if v is None:
            parts.append(torch.ones(p.numel()))
            continue
        step = float(st.get("step", 1))
        v_hat = v.detach() / (1 - beta2**step)
        parts.append((1.0 / (v_hat.sqrt() + eps)).reshape(-1).cpu())
    return torch.cat(parts)


def per_sample_grads(model: Any, loss: Callable[[Any, Any], Any], batch: Mapping[str, Any]) -> Any:
    """(B, P) per-sample loss gradients of a batch (a dict of tensors with a leading batch
    dimension), computed with `torch.func.vmap`; `loss(model, batch)` is called with batches
    of one sample."""
    import torch
    from torch.func import functional_call, grad, vmap

    class _Loss(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, b: Any) -> Any:
            return loss(self.m, b)

    wrapper = _Loss(model)
    names = [n for n, p in wrapper.named_parameters() if p.requires_grad]
    params = {n: p.detach() for n, p in wrapper.named_parameters() if p.requires_grad}
    buffers = {n: b.detach() for n, b in wrapper.named_buffers()}

    def one(prm: dict[str, Any], sample: Any) -> Any:
        b = {k: v.unsqueeze(0) for k, v in sample.items()}
        return functional_call(wrapper, (prm, buffers), (b,))

    g = vmap(grad(one), in_dims=(None, 0), randomness="same")(params, dict(batch))
    return torch.cat([g[n].reshape(g[n].shape[0], -1) for n in names], dim=1)


def self_influence(
    model: Any,
    loss: Callable[[Any, Any], Any],
    episodes: Iterable[tuple[int, Any]],
    precondition: Any = None,
) -> dict[int, float]:
    """Mean per-sample self-influence of each episode at the current weights: the squared
    (preconditioned) norm of each sample's loss gradient, i.e. how far one optimiser step on
    that sample alone moves the model. Samples the rest of the data disagrees with (wrong,
    late or noisy actions) need large steps; averaging gradients over an episode first would
    cancel zero-mean action noise, so this works per sample."""
    import torch

    model.eval()
    out: dict[int, list[float]] = {}
    for pos, batch in episodes:
        g = per_sample_grads(model, loss, batch)
        with torch.no_grad():
            if precondition is not None:
                sq = (g * g * precondition.to(g)).sum(1)
            else:
                sq = (g * g).sum(1)
        out.setdefault(pos, []).extend(float(x) for x in sq)
    return {p: float(np.mean(v)) for p, v in out.items()}


def loss_term(
    model: Any,
    checkpoints: Sequence[Any],
    weights: Sequence[float],
    loss: Callable[[Any, Any], Any],
    episodes: Callable[[], Iterable[tuple[int, Any]]],
    load: Callable[[Any, Any], None] | None = None,
) -> dict[int, float]:
    """Each episode's own loss, weighted and summed over checkpoints like the held-out term.

    This is the second-order part of the held-out loss change from training on an episode,
    under the simplest curvature model (every sample moves the held-out predictions by the
    same amount per unit of its own error): samples the policy cannot fit, because their
    actions are wrong, late or noisy, cost held-out loss in proportion to their own loss.
    Zero-mean action noise cancels out of an episode's mean gradient, so the gradient
    similarity term cannot see it; this term does.
    """
    import torch

    out: dict[int, float] = {}
    for ck, w in zip(checkpoints, weights, strict=True):
        if load is not None:
            load(model, ck)
        else:
            model.load_state_dict(ck)
        model.eval()
        acc: dict[int, list[float]] = {}
        with torch.no_grad():
            for pos, batch in episodes():
                acc.setdefault(pos, []).append(float(loss(model, batch)))
        for pos, v in acc.items():
            out[pos] = out.get(pos, 0.0) + w * float(np.mean(v))
    return out

"""Small policies for the training examples: a Diffusion Policy and an ACT-style policy.

Plain PyTorch plus torchvision's ResNet-18, sized to train on a CPU. Both read LeRobot-style
batches, which is what `GsxTorchDataset` yields:

    observation.image   (B, T_obs, C, H, W) float in [0, 1]   (ACT: (B, C, H, W))
    observation.state   (B, T_obs, D)                         (ACT: (B, D))
    action              (B, horizon, A)
    action_is_pad       (B, horizon) bool

States and actions are scaled to [-1, 1] with the dataset's min and max (`Normalizer`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
import torchvision
from torch import Tensor, nn

# -- shared pieces ------------------------------------------------------------------------


class Normalizer(nn.Module):
    """Min-max scaling to [-1, 1] per dimension, with the stats stored as buffers."""

    def __init__(self, lo: Any, hi: Any) -> None:
        super().__init__()
        lo_t = torch.as_tensor(lo, dtype=torch.float32)
        hi_t = torch.as_tensor(hi, dtype=torch.float32)
        self.register_buffer("lo", lo_t)
        self.register_buffer("span", torch.clamp(hi_t - lo_t, min=1e-6))

    def forward(self, x: Tensor) -> Tensor:
        return (x - self.lo) / self.span * 2 - 1

    def inverse(self, x: Tensor) -> Tensor:
        return (x + 1) / 2 * self.span + self.lo


def resnet18_trunk() -> nn.Module:
    """ResNet-18 without pooling and head, GroupNorm instead of BatchNorm (as Diffusion Policy)."""
    net = torchvision.models.resnet18(
        weights=None, norm_layer=lambda c: nn.GroupNorm(max(1, c // 16), c)
    )
    return nn.Sequential(*list(net.children())[:-2])


def crop(x: Tensor, size: int, train: bool) -> Tensor:
    """Random crop while training, centre crop otherwise. x: (N, C, H, W)."""
    h, w = x.shape[-2:]
    if size >= min(h, w):
        return x
    if train:
        i = int(torch.randint(0, h - size + 1, (1,)))
        j = int(torch.randint(0, w - size + 1, (1,)))
    else:
        i, j = (h - size) // 2, (w - size) // 2
    return x[..., i : i + size, j : j + size]


class SpatialSoftmax(nn.Module):
    """Expected 2D position of each of `k` learned keypoints: (N, C, H, W) -> (N, 2k)."""

    def __init__(self, channels: int, k: int = 32) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, k, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(x)
        n, k, h, w = x.shape
        ys = torch.linspace(-1, 1, h, device=x.device)
        xs = torch.linspace(-1, 1, w, device=x.device)
        attn = F.softmax(x.reshape(n, k, h * w), dim=-1).reshape(n, k, h, w)
        ey = (attn.sum(-1) * ys).sum(-1)
        ex = (attn.sum(-2) * xs).sum(-1)
        return torch.stack([ex, ey], dim=-1).reshape(n, 2 * k)


def sinusoidal(t: Tensor, dim: int) -> Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / max(half - 1, 1))
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


# -- Diffusion Policy ---------------------------------------------------------------------


@dataclass
class DiffusionConfig:
    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8
    crop: int = 84
    image_feature: int = 64
    down_dims: tuple[int, ...] = (64, 128, 256)
    kernel: int = 5
    groups: int = 8
    train_timesteps: int = 100
    inference_steps: int = 100


class _Conv1dBlock(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int, groups: int) -> None:
        super().__init__(
            nn.Conv1d(cin, cout, k, padding=k // 2), nn.GroupNorm(groups, cout), nn.Mish()
        )


class _ResBlock(nn.Module):
    """Two conv blocks with FiLM conditioning (scale and shift from the global condition)."""

    def __init__(self, cin: int, cout: int, cond: int, k: int, groups: int) -> None:
        super().__init__()
        self.b1 = _Conv1dBlock(cin, cout, k, groups)
        self.b2 = _Conv1dBlock(cout, cout, k, groups)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond, 2 * cout))
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        h = self.b1(x)
        scale, shift = self.film(c).unsqueeze(-1).chunk(2, dim=1)
        h = self.b2(h * (1 + scale) + shift)
        return h + self.skip(x)


class ConditionalUnet1D(nn.Module):
    """The temporal U-Net of Diffusion Policy (Chi et al. 2023), smaller by default."""

    def __init__(self, action_dim: int, cond_dim: int, cfg: DiffusionConfig) -> None:
        super().__init__()
        ed = 64
        self.step_emb = nn.Sequential(nn.Linear(ed, ed * 4), nn.Mish(), nn.Linear(ed * 4, ed))
        cond = ed + cond_dim
        dims = [action_dim, *cfg.down_dims]
        k, g = cfg.kernel, cfg.groups
        self.down = nn.ModuleList()
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            last = i == len(dims) - 2
            self.down.append(
                nn.ModuleList(
                    [
                        _ResBlock(a, b, cond, k, g),
                        _ResBlock(b, b, cond, k, g),
                        nn.Conv1d(b, b, 3, 2, 1) if not last else nn.Identity(),
                    ]
                )
            )
        mid = dims[-1]
        self.mid = nn.ModuleList([_ResBlock(mid, mid, cond, k, g), _ResBlock(mid, mid, cond, k, g)])
        self.up = nn.ModuleList()
        rev = list(reversed(cfg.down_dims))
        for a, b in zip(rev[:-1], rev[1:], strict=True):  # each undoes one downsampling
            self.up.append(
                nn.ModuleList(
                    [
                        _ResBlock(a * 2, b, cond, k, g),
                        _ResBlock(b, b, cond, k, g),
                        nn.ConvTranspose1d(b, b, 4, 2, 1),
                    ]
                )
            )
        self.out = nn.Sequential(
            _Conv1dBlock(cfg.down_dims[0], cfg.down_dims[0], k, g),
            nn.Conv1d(cfg.down_dims[0], action_dim, 1),
        )

    def forward(self, x: Tensor, t: Tensor, cond: Tensor) -> Tensor:
        """x: (B, horizon, A) noisy actions; t: (B,) step; cond: (B, cond_dim)."""
        c = torch.cat([self.step_emb(sinusoidal(t, 64)), cond], dim=-1)
        h = x.transpose(1, 2)
        skips = []
        for r1, r2, down in self.down:
            h = r2(r1(h, c), c)
            skips.append(h)
            h = down(h)
        for r in self.mid:
            h = r(h, c)
        for r1, r2, up in self.up:
            h = torch.cat([h, skips.pop()], dim=1)
            h = up(r2(r1(h, c), c))
        return self.out(h).transpose(1, 2)


class DiffusionPolicy(nn.Module):
    """Image + state conditioned DDPM over action chunks (epsilon prediction)."""

    def __init__(
        self,
        state_stats: Any,
        action_stats: Any,
        cfg: DiffusionConfig | None = None,
        image_channels: int = 3,
    ) -> None:
        super().__init__()
        self.cfg = cfg = cfg or DiffusionConfig()
        self.state_norm = Normalizer(*state_stats)
        self.action_norm = Normalizer(*action_stats)
        state_dim = self.state_norm.lo.numel()
        self.action_dim = self.action_norm.lo.numel()
        trunk = resnet18_trunk()
        if image_channels != 3:
            trunk[0] = nn.Conv2d(image_channels, 64, 7, 2, 3, bias=False)
        self.encoder = nn.Sequential(
            trunk, SpatialSoftmax(512), nn.Linear(64, cfg.image_feature), nn.ReLU()
        )
        cond_dim = cfg.n_obs_steps * (cfg.image_feature + state_dim)
        self.unet = ConditionalUnet1D(self.action_dim, cond_dim, cfg)
        # squaredcos_cap_v2 schedule (improved DDPM), as Diffusion Policy uses.
        n = cfg.train_timesteps
        f = lambda s: math.cos((s / n + 0.008) / 1.008 * math.pi / 2) ** 2  # noqa: E731
        betas = torch.tensor([min(1 - f(i + 1) / f(i), 0.999) for i in range(n)])
        alphas_cum = torch.cumprod(1 - betas, 0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cum", alphas_cum)

    def condition(self, image: Tensor, state: Tensor) -> Tensor:
        b, t = image.shape[:2]
        img = crop(image.flatten(0, 1), self.cfg.crop, self.training)
        feat = self.encoder(img).reshape(b, t, -1)
        return torch.cat([feat, self.state_norm(state)], dim=-1).flatten(1)

    def loss(self, batch: dict[str, Tensor]) -> Tensor:
        cond = self.condition(batch["observation.image"], batch["observation.state"])
        x0 = self.action_norm(batch["action"])
        noise = torch.randn_like(x0)
        t = torch.randint(0, self.cfg.train_timesteps, (x0.shape[0],), device=x0.device)
        a = self.alphas_cum[t].view(-1, 1, 1)
        xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
        err = F.mse_loss(self.unet(xt, t, cond), noise, reduction="none")
        keep = ~batch["action_is_pad"].bool() if "action_is_pad" in batch else None
        if keep is None:
            return err.mean()
        return (err * keep.unsqueeze(-1)).sum() / (keep.sum() * err.shape[-1]).clamp(min=1)

    @torch.no_grad()
    def sample(self, image: Tensor, state: Tensor) -> Tensor:
        """Denoise a full action chunk: (B, horizon, A) in dataset units."""
        cond = self.condition(image, state)
        x = torch.randn(image.shape[0], self.cfg.horizon, self.action_dim, device=image.device)
        n = self.cfg.train_timesteps
        for i in reversed(range(n)):
            t = torch.full((x.shape[0],), i, device=x.device, dtype=torch.long)
            eps = self.unet(x, t, cond)
            a, b = self.alphas_cum[i], self.betas[i]
            a_prev = self.alphas_cum[i - 1] if i > 0 else torch.tensor(1.0)
            x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
            mean = (a_prev.sqrt() * b / (1 - a)) * x0 + (
                (1 - b).sqrt() * (1 - a_prev) / (1 - a)
            ) * x
            if i > 0:
                var = b * (1 - a_prev) / (1 - a)
                x = mean + var.sqrt() * torch.randn_like(x)
            else:
                x = mean
        return self.action_norm.inverse(x)


# -- ACT-style policy ---------------------------------------------------------------------


@dataclass
class ACTConfig:
    chunk: int = 16
    d_model: int = 256
    heads: int = 8
    enc_layers: int = 2
    dec_layers: int = 1
    ff: int = 1024
    latent: int = 32
    kl_weight: float = 10.0
    dropout: float = 0.1
    crop: int = 84


def pos_2d(h: int, w: int, d: int) -> Tensor:
    """2D sine position embedding, (h*w, d)."""
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    q = d // 2
    return torch.cat([sinusoidal(yy.flatten(), q), sinusoidal(xx.flatten(), d - q)], dim=-1)


class ACTPolicy(nn.Module):
    """Action Chunking with Transformers (Zhao et al. 2023): a CVAE over action chunks.

    Training encodes the true chunk (with the state) to a latent z; the decoder predicts the
    chunk from image tokens, the state and z. At inference z is zero. Loss: L1 on actions plus
    `kl_weight` times the KL to a unit Gaussian.
    """

    def __init__(self, state_stats: Any, action_stats: Any, cfg: ACTConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or ACTConfig()
        self.state_norm = Normalizer(*state_stats)
        self.action_norm = Normalizer(*action_stats)
        sd, ad, d = self.state_norm.lo.numel(), self.action_norm.lo.numel(), cfg.d_model
        self.action_dim = ad

        def enc(n: int) -> nn.TransformerEncoder:
            layer = nn.TransformerEncoderLayer(
                d, cfg.heads, cfg.ff, cfg.dropout, batch_first=True, norm_first=True
            )
            return nn.TransformerEncoder(layer, n, enable_nested_tensor=False)

        # CVAE encoder over [cls, state, a_1..a_k].
        self.vae_cls = nn.Parameter(torch.zeros(1, 1, d))
        self.vae_state = nn.Linear(sd, d)
        self.vae_action = nn.Linear(ad, d)
        self.register_buffer("vae_pos", sinusoidal(torch.arange(cfg.chunk + 2), d)[None])
        self.vae = enc(cfg.enc_layers)
        self.to_latent = nn.Linear(d, 2 * cfg.latent)
        # Observation encoder: image feature tokens + state token + latent token.
        self.backbone = resnet18_trunk()
        self.img_proj = nn.Conv2d(512, d, 1)
        self.state_proj = nn.Linear(sd, d)
        self.latent_proj = nn.Linear(cfg.latent, d)
        self.extra_pos = nn.Parameter(torch.zeros(1, 2, d))
        self.encoder = enc(cfg.enc_layers)
        layer = nn.TransformerDecoderLayer(
            d, cfg.heads, cfg.ff, cfg.dropout, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(layer, cfg.dec_layers)
        self.queries = nn.Parameter(torch.randn(1, cfg.chunk, d) * 0.02)
        self.head = nn.Linear(d, ad)

    def _decode(self, image: Tensor, state: Tensor, z: Tensor) -> Tensor:
        img = crop(image, self.cfg.crop, self.training)
        f = self.img_proj(self.backbone(img))
        b, d, h, w = f.shape
        tokens = f.flatten(2).transpose(1, 2) + pos_2d(h, w, d).to(f)[None]
        extra = torch.stack([self.state_proj(state), self.latent_proj(z)], dim=1) + self.extra_pos
        memory = self.encoder(torch.cat([extra, tokens], dim=1))
        out = self.decoder(self.queries.expand(b, -1, -1), memory)
        return self.head(out)

    def loss(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        state = self.state_norm(batch["observation.state"])
        actions = self.action_norm(batch["action"])
        pad = batch.get("action_is_pad")
        keep = ~pad.bool() if pad is not None else torch.ones(actions.shape[:2], dtype=torch.bool)
        x = (
            torch.cat(
                [
                    self.vae_cls.expand(actions.shape[0], -1, -1),
                    self.vae_state(state)[:, None],
                    self.vae_action(actions),
                ],
                dim=1,
            )
            + self.vae_pos
        )
        mask = torch.cat([torch.zeros_like(keep[:, :2]), ~keep], dim=1)
        mu, logvar = self.to_latent(self.vae(x, src_key_padding_mask=mask)[:, 0]).chunk(2, dim=-1)
        z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        pred = self._decode(batch["observation.image"], state, z)
        l1 = ((pred - actions).abs() * keep.unsqueeze(-1)).sum() / (
            keep.sum() * actions.shape[-1]
        ).clamp(min=1)
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
        return l1 + self.cfg.kl_weight * kl, {"l1": float(l1.detach()), "kl": float(kl.detach())}

    @torch.no_grad()
    def predict(self, image: Tensor, state: Tensor) -> Tensor:
        """Action chunk (B, chunk, A) in dataset units, with the latent at its prior mean."""
        s = self.state_norm(state)
        z = torch.zeros(s.shape[0], self.cfg.latent, device=s.device)
        return self.action_norm.inverse(self._decode(image, s, z))

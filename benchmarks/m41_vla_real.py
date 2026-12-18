"""M41 check: action tokenizers on real data and a VLA-style policy on a two-robot mix.

    uv run python benchmarks/m41_vla_real.py --data /home/user/data [--reference FILE]

Expects packed datasets under `--data`:

    so101_gsx      lerobot/svla_so101_pickplace          SO-101, 6 joints, 30 Hz
    aloha_sim_gsx  lerobot/aloha_sim_transfer_cube_human bimanual ViperX, 14 joints, 50 Hz
    pusht_gsx      lerobot/pusht                         2-D pusher, 10 Hz
    buds_gsx       OXE austin_buds (RLDS, gs://)         Franka, 7-D delta pose, 20 Hz

1. Tokenizers per dataset, fitted on 80 percent of the episodes and checked on the rest:
   FAST (scale 10, vocabulary 1024, 1-second chunks as pi0-FAST uses) and 256-bin binning.
   Reports tokens per chunk, RMSE in normalised units and the worst binning error in bins
   (M41 target: within half a bin for values inside the bounds). With `--reference` (the
   published `processing_action_tokenizer.py` of physical-intelligence/fast), the reference
   `UniversalActionProcessor.fit` runs on the same normalised chunks for comparison (target:
   error within 5 percent at a similar token count).
2. A two-robot mix (SO-101 and ALOHA sim) in one M36 end-effector layout: a FAST tokenizer
   fitted on the layout and saved with both datasets, `VLAInputs` in the pi0-FAST format
   with a byte-level text tokenizer, and a small VLA-style transformer (image patches plus
   prefix-LM over the prompt, next-token loss on the action tokens) trained on CPU from those
   batches. Reports the loss curve and the decoded-action error of greedy generation on held
   out samples before and after training.

Results go to `benchmarks/results/m41_vla_real.json`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.format import GsxDataset
from gripstream.vla import (
    BinTokenizer,
    Bounds,
    ByteTokenizer,
    FastTokenizer,
    VLAInputs,
    action_chunks,
    chunks_from_dataset,
    evaluate,
    save_tokenizer,
)

HERE = Path(__file__).resolve().parent
DATASETS = {"so101_gsx": 30, "aloha_sim_gsx": 50, "pusht_gsx": 10, "buds_gsx": 20}


def split(ds: GsxDataset, seed: int = 0) -> tuple[list[int], list[int]]:
    n = ds.num_episodes
    test = set(np.random.default_rng(seed).choice(n, max(1, n // 5), replace=False).tolist())
    return [e for e in range(n) if e not in test], sorted(test)


def load_reference(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("fast_reference", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.UniversalActionProcessor


def tokenizer_check(root: Path, horizon: int, reference: Any) -> dict[str, Any]:
    ds = GsxDataset(root)
    train, test = split(ds)
    fit = action_chunks(ds, horizon, episodes=train, max_chunks=50_000)
    held = action_chunks(ds, horizon, episodes=test, max_chunks=5_000)
    out: dict[str, Any] = {"episodes_fit": len(train), "episodes_held_out": len(test)}
    t0 = time.perf_counter()
    fast = FastTokenizer.fit(fit, scale=10, vocab_size=1024)
    out["fast"] = {**evaluate(fast, held), "fit_seconds": round(time.perf_counter() - t0, 1)}
    binned = BinTokenizer.fit(fit, n_bins=256, horizon=horizon)
    out["bin"] = evaluate(binned, held)
    save_tokenizer(fast, root, "action_fast", {"stream": "action", "holdout": out["fast"]})
    save_tokenizer(binned, root, "action_bins", {"stream": "action", "holdout": out["bin"]})
    if reference is not None:
        z_fit, z_held = fast.bounds.normalize(fit), fast.bounds.normalize(held)
        t0 = time.perf_counter()
        ref = reference.fit(list(z_fit), scale=10, vocab_size=1024)
        ids = ref(z_held)
        back = ref.decode(ids, time_horizon=horizon, action_dim=z_held.shape[2])
        # the reference decodes a sequence whose byte-level text does not come back to
        # T x D characters as all zeros (it prints "Error decoding tokens"): count those and
        # also report its error over the chunks it decodes
        want = horizon * z_held.shape[2]
        ok = np.array([len(ref.bpe_tokenizer.decode(x)) == want for x in ids])
        sq = (back - z_held) ** 2
        out["reference"] = {
            "tokens_mean": float(np.mean([len(x) for x in ids])),
            "rmse_normalized": float(np.sqrt(sq.mean())),
            "decode_failures": int((~ok).sum()),
            "rmse_normalized_decoded_only": float(np.sqrt(sq[ok].mean())) if ok.any() else None,
            "fit_seconds": round(time.perf_counter() - t0, 1),
        }
        r, o = out["reference"], out["fast"]
        out["fast_vs_reference"] = {
            "rmse_ratio": o["rmse_normalized"] / r["rmse_normalized"],
            "rmse_ratio_decoded_only": (
                o["rmse_normalized"] / r["rmse_normalized_decoded_only"]
                if r["rmse_normalized_decoded_only"]
                else None
            ),
            "tokens_ratio": o["tokens_mean"] / r["tokens_mean"],
        }
    f, b = out["fast"], out["bin"]
    print(
        f"{root.name}: FAST {f['tokens_mean']:.1f} tokens/chunk (bins {b['tokens_mean']:.0f}), "
        f"RMSE {f['rmse_normalized']:.4f}; bins worst {b['max_error_in_bins_inside']:.3f} bin"
        + (
            f"; reference {out['reference']['tokens_mean']:.1f} tokens, "
            f"RMSE {out['reference']['rmse_normalized']:.4f}"
            if reference is not None
            else ""
        ),
        flush=True,
    )
    return out


# -- two-robot VLA-style training ----------------------------------------------------------


def two_robot_mix(data: Path, horizon: int, image: int) -> tuple[Any, Any, Any]:
    sys.path.insert(0, str(HERE))
    from m36_action_spaces import mappings  # type: ignore[import-not-found]

    from gripstream.loader import GsxFrameDataset, MixtureDataset
    from gripstream.spaces import SharedSpaceDataset

    maps = mappings()
    cams = {"so101": "observation.images.up", "aloha": "observation.images.top"}
    roots = {"so101": data / "so101_gsx", "aloha": data / "aloha_sim_gsx"}
    full, lowdim = [], []
    for name in ("so101", "aloha"):
        streams = ["observation.state", "action"]
        src = GsxFrameDataset(
            roots[name],
            chunk_len=horizon,
            streams=[*streams, cams[name]],
            image_size=(image, image),
            image_dtype="uint8",
        )
        rename = {cams[name]: "observation.image"}
        full.append(SharedSpaceDataset(src, maps[name], rename=rename))
        low = GsxFrameDataset(roots[name], chunk_len=horizon, streams=streams)
        lowdim.append(SharedSpaceDataset(low, maps[name]))
    mix = MixtureDataset(full, weights=[1.0, 1.0])
    low_mix = MixtureDataset(lowdim, weights=[1.0, 1.0])
    return mix, low_mix, roots


def build_model(vocab: int, d: int = 128, layers: int = 4, heads: int = 4, image: int = 64) -> Any:
    import torch
    from torch import nn

    class TinyVLA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision = nn.Sequential(
                nn.Conv2d(3, 32, 5, stride=2, padding=2),
                nn.GELU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(64, d, 3, stride=2, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(4),
            )
            self.tok = nn.Embedding(vocab, d)
            self.pos = nn.Embedding(1024, d)
            layer = nn.TransformerEncoderLayer(
                d, heads, 4 * d, 0.0, batch_first=True, norm_first=True
            )
            self.body = nn.TransformerEncoder(layer, layers)
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, vocab)
            self.heads = heads

        def forward(self, img: Any, ids: Any, attn: Any, ar: Any) -> Any:
            b, n = ids.shape
            v = self.vision(img).flatten(2).transpose(1, 2)  # (B, 16, d)
            x = torch.cat([v, self.tok(ids)], 1)
            p = v.shape[1]
            x = x + self.pos(torch.arange(p + n, device=x.device))[None]
            # prefix-LM: image and prefix tokens see each other; suffix tokens are causal
            causal = torch.cat([torch.zeros(b, p, dtype=torch.bool), ar], 1)
            valid = torch.cat([torch.ones(b, p, dtype=torch.bool), attn], 1)
            idx = torch.arange(p + n)
            # a token at j is visible from i if j is a valid prefix token or j <= i
            see = (~causal[:, None, :]) | (idx[None, None, :] <= idx[None, :, None])
            see = see & valid[:, None, :]
            see = see | torch.eye(p + n, dtype=torch.bool)[None]
            mask = (~see).repeat_interleave(self.heads, 0)
            h = self.body(x, mask=mask)
            return self.head(self.norm(h))[:, p:]

    return TinyVLA()


def batch(ds: VLAInputs, idx: list[int]) -> dict[str, Any]:
    import torch

    items = [ds[int(i)] for i in idx]
    img = np.stack([np.asarray(it["observation.image"]) for it in items]).astype(np.float32)
    if img.shape[-1] == 3:
        img = img.transpose(0, 3, 1, 2)
    if img.max() > 1.5:
        img = img / 255.0
    out = {k: torch.from_numpy(np.stack([it[k] for it in items])) for k in
           ("input_ids", "attention_mask", "ar_mask", "labels")}  # fmt: skip
    out["image"] = torch.from_numpy(img)
    out["action"] = np.stack([np.asarray(it["action"]) for it in items])
    out["mask"] = np.stack([np.asarray(it["action_mask"]) for it in items])
    return out


def loss_of(model: Any, b: dict[str, Any]) -> Any:
    import torch.nn.functional as F

    logits = model(b["image"], b["input_ids"], b["attention_mask"], b["ar_mask"])
    pred, target = logits[:, :-1], b["labels"][:, 1:]
    return F.cross_entropy(pred.reshape(-1, pred.shape[-1]), target.reshape(-1), ignore_index=-100)


def generate_error(model: Any, ds: VLAInputs, idx: list[int]) -> float:
    """Greedy decoding of the action tokens after the prompt; RMSE of the decoded chunk in
    the tokenizer's normalised units over each robot's own dimensions."""
    import torch

    errs = []
    model.eval()
    with torch.no_grad():
        for i in idx:
            item = ds.source[int(i)]
            ids, n_prefix, _ = ds.sequence(item)
            start = n_prefix + len(ds.text("Action: "))
            seq = list(ids[:start])
            img = np.asarray(item["observation.image"], dtype=np.float32)
            img = torch.from_numpy((img.transpose(2, 0, 1) if img.shape[-1] == 3 else img) / 255.0)[
                None
            ]
            stop = set(ds.text("|"))
            for _ in range(ds.tokenizer.max_tokens(ds.tokenizer.horizon) or 400):
                t = torch.tensor([seq])
                ar = torch.zeros_like(t, dtype=torch.bool)
                ar[0, n_prefix:] = True
                nxt = int(model(img, t, torch.ones_like(t, dtype=torch.bool), ar)[0, -1].argmax())
                if nxt in stop or nxt == ds.text.eos_id:
                    break
                seq.append(nxt)
            got = ds.decode_actions([seq[start:]])[0]
            want = np.asarray(item["action"], dtype=np.float64)
            m = np.asarray(item["action_mask"], dtype=bool)
            z = ds.tokenizer.bounds.normalize(got)[:, m] - ds.tokenizer.bounds.normalize(want)[:, m]
            errs.append(float(np.sqrt((z**2).mean())))
    model.train()
    return float(np.mean(errs))


def train_check(
    data: Path, steps: int, batch_size: int, horizon: int, seed: int = 0
) -> dict[str, Any]:
    import torch

    from gripstream.loader import MixtureSampler

    torch.manual_seed(seed)
    mix, low_mix, roots = two_robot_mix(data, horizon, 64)
    t0 = time.perf_counter()
    chunks = chunks_from_dataset(low_mix, max_chunks=20_000)
    tok = FastTokenizer.fit(chunks, scale=10, vocab_size=1024, bounds="minmax")
    for r in roots.values():
        save_tokenizer(tok, r, "ee_layout", {"layout": "ee arms=2 rot6d gripper joints=7"})
    pick = np.random.default_rng(0).choice(len(low_mix), min(4000, len(low_mix)), replace=False)
    states = np.stack([np.asarray(low_mix[int(i)]["observation.state"]) for i in pick])
    text = ByteTokenizer(extra=tok.vocab_size + 128)
    ds = VLAInputs(
        mix,
        tok,
        text,
        style="pi0fast",
        max_length=512,
        language_key="task",
        state_bounds=Bounds.fit(states, "minmax"),
    )
    lengths = ds.length_stats(128)
    print(f"tokenizer fitted in {time.perf_counter() - t0:.1f} s; lengths {lengths}", flush=True)
    sampler = MixtureSampler(mix, num_samples=steps * batch_size, seed=seed, within="global")
    order = list(iter(sampler))
    rng = np.random.default_rng(1)
    held = rng.choice(len(mix), 24, replace=False).tolist()
    model = build_model(len(text))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    before = generate_error(model, ds, held[:8])
    losses, robots = [], {"so101": 0, "aloha": 0}
    t0 = time.perf_counter()
    for step in range(steps):
        idx = order[step * batch_size : (step + 1) * batch_size]
        for i in idx:
            robots["so101" if i < mix.offsets[1] else "aloha"] += 1
        b = batch(ds, idx)
        loss = loss_of(model, b)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if step % 25 == 0 or step == steps - 1:
            print(
                f"step {step}: loss {loss.item():.3f} ({time.perf_counter() - t0:.0f} s)",
                flush=True,
            )
    after = generate_error(model, ds, held[:8])
    k = max(5, steps // 10)
    return {
        "robots": ["so101", "aloha_sim"],
        "layout_dim": int(chunks.shape[2]),
        "horizon": horizon,
        "tokenizer": evaluate(tok, chunks[:2000]),
        "sequence_lengths": lengths,
        "steps": steps,
        "batch_size": batch_size,
        "samples_per_robot": robots,
        "seconds": round(time.perf_counter() - t0, 1),
        "loss_first": float(np.mean(losses[:k])),
        "loss_last": float(np.mean(losses[-k:])),
        "loss_curve": [round(x, 4) for x in losses[:: max(1, steps // 50)]],
        "generated_rmse_before": before,
        "generated_rmse_after": after,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=Path("/home/user/data"))
    ap.add_argument("--reference", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--train-horizon", type=int, default=10)
    ap.add_argument("--skip", default="", help="comma list of: tokenizers,train")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "m41_vla_real.json")
    args = ap.parse_args()
    skip = set(filter(None, args.skip.split(",")))
    results: dict[str, Any] = json.loads(args.out.read_text()) if args.out.exists() else {}

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))

    if "tokenizers" not in skip:
        ref = load_reference(args.reference) if args.reference else None
        results["tokenizers"] = {}
        for name, hz in DATASETS.items():
            root = args.data / name
            if not root.exists():
                print(f"{name}: not found, skipped")
                continue
            results["tokenizers"][name] = tokenizer_check(root, hz, ref)  # 1-second chunks
            save()
    if "train" not in skip:
        results["two_robot_training"] = train_check(
            args.data, args.steps, args.batch_size, args.train_horizon
        )
        save()
    print(json.dumps({k: v for k, v in results.items() if k != "tokenizers"}, indent=1)[:3000])


if __name__ == "__main__":
    main()

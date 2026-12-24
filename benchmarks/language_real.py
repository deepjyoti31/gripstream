"""Real-data check of language conditioning: VLM labels on a packed dataset feed a VLA policy.

1. Coverage: how many episodes have a task, a caption and steps, and how often each
   instruction is drawn over every frame (the `gripstream instructions` numbers).
2. Step timing: with `language="step"`, every frame gets the label of the `labels.json` step
   that holds its timestamp; checked frame by frame against the segment times.
3. Mixing: with `["{task}", "{step}"]` and weights 0.5/0.5 the share of task instructions over
   every labelled frame is 0.5 (to sampling noise), and the draws repeat exactly.
4. SmolVLA (with --smolvla-steps N, in a venv with `lerobot[smolvla]`): the pretrained
   `lerobot/smolvla_base` trains for N steps on gripstream batches through `LeRobotAdapter`
   with `language=`; the tokens that reach the model decode back to the sampled instructions.

    python benchmarks/language_real.py data/so101_gsx --episodes 0-11
    /path/to/lerobot-venv/bin/python benchmarks/language_real.py data/so101_gsx \\
        --episodes 0-11 --smolvla-steps 20

Results on lerobot/svla_so101_pickplace with Qwen3-VL-4B labels: see README.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.format import GsxDataset
from gripstream.labels import Labels
from gripstream.loader import GsxFrameDataset
from gripstream.loader.language import LanguageConfig, LanguageTable


def parse_positions(spec: str | None, n: int) -> list[int]:
    if not spec:
        return list(range(n))
    out: list[int] = []
    for part in spec.split(","):
        a, sep, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if sep else [int(a)]
    return out


def coverage(root: Path, positions: list[int], cfg: LanguageConfig) -> dict[str, Any]:
    ds = GsxDataset(root, cache_bytes=0)
    table = LanguageTable.for_dataset(ds, cfg)
    rep = table.coverage(lambda p: ds.timestamps(p, "action"), positions)
    rep["instructions"] = dict(list(rep["instructions"].items())[:12])
    return rep


def step_timing(root: Path, positions: list[int]) -> dict[str, Any]:
    labels = Labels.load(root)
    ds = GsxFrameDataset(
        root, streams=["action"], language=LanguageConfig("step"), episodes=positions
    )
    from gripstream.loader.language import clean

    checked = wrong = boundaries = 0
    for i in range(len(ds)):
        ep, frame = ds.index.locate(i)
        lab = labels.get(ep)
        if lab is None or not lab.segments:
            continue
        t = float(ds.ds.timestamps(ep, "action")[frame])
        segs = sorted(lab.segments, key=lambda s: s.t_start)
        want = segs[0]
        for s in segs:
            if s.t_start <= t + 1e-9:
                want = s
        got = ds[i]["language"]
        checked += 1
        wrong += got != clean(want.label)
        if frame > 0:
            prev_t = float(ds.ds.timestamps(ep, "action")[frame - 1])
            boundaries += any(prev_t < s.t_start <= t for s in segs[1:])
    return {"frames_checked": checked, "wrong": wrong, "step_boundaries_crossed": boundaries}


def mixing(root: Path, positions: list[int]) -> dict[str, Any]:
    labels = Labels.load(root)
    labelled = [p for p in positions if labels.get(p) is not None and labels.get(p).segments]  # type: ignore[union-attr]
    cfg = LanguageConfig(["{task}", "{step}"], weights=[0.5, 0.5], imperative=True, seed=1)
    a = GsxFrameDataset(root, streams=["action"], language=cfg, episodes=labelled)
    b = GsxFrameDataset(root, streams=["action"], language=cfg, episodes=labelled)
    tasks = {e.get("task") for e in a.ds.episodes}
    got = [a[i]["language"] for i in range(len(a))]
    same = got == [b[i]["language"] for i in range(len(b))]
    share = sum(1 for g in got if g in tasks) / max(1, len(got))
    return {
        "frames": len(got),
        "task_share": round(share, 4),
        "repeatable": same,
        "examples": [g for g, _ in Counter(got).most_common(6)],
    }


def smolvla(root: Path, positions: list[int], steps: int, batch_size: int) -> dict[str, Any]:
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from gripstream.integrations.lerobot import LeRobotAdapter

    torch.manual_seed(0)
    t0 = time.perf_counter()
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
    cfg = policy.config
    cfg.device = "cpu"
    load_s = time.perf_counter() - t0
    cams = {
        "observation.images.up": "observation.images.camera1",
        "observation.images.side": "observation.images.camera2",
    }
    adapter = LeRobotAdapter(root, rename_map=cams)
    pre, _ = make_pre_post_processors(cfg, dataset_stats=adapter.stats())
    lang = LanguageConfig(["{task}", "{step}"], weights=[0.5, 0.5], imperative=True)
    loader = adapter.dataloader(
        cfg,
        batch_size=batch_size,
        shuffle="global",  # the adapter's default when the results were written
        num_workers=2,
        language=lang,
        dataset_kwargs={"episodes": positions},
    )
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4)
    policy.train()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.vlm_model_name)
    losses, times, decoded_ok, seen = [], [], 0, Counter()
    it = iter(loader)
    for step in range(steps):
        batch = next(it)
        seen.update(batch["task"])
        t1 = time.perf_counter()
        proc = pre(batch)
        tokens = proc["observation.language.tokens"]
        mask = proc["observation.language.attention_mask"].bool()
        for row, m, want in zip(tokens, mask, batch["task"], strict=True):
            text = tok.decode(row[m], skip_special_tokens=True).strip()
            decoded_ok += text == want.strip()
        loss, _ = policy.forward(proc)
        opt.zero_grad()
        loss.backward()
        opt.step()
        times.append(time.perf_counter() - t1)
        losses.append(float(loss))
        print(f"step {step + 1}/{steps}: loss {losses[-1]:.4f} ({times[-1]:.1f} s)", flush=True)
    return {
        "load_s": round(load_s, 1),
        "steps": steps,
        "batch_size": batch_size,
        "s_per_step": round(float(np.median(times)), 2),
        "loss_first5": round(float(np.mean(losses[:5])), 4),
        "loss_last5": round(float(np.mean(losses[-5:])), 4),
        "instructions_decoded_exactly": f"{decoded_ok} of {steps * batch_size}",
        "distinct_instructions_seen": len(seen),
        "most_common": [t for t, _ in seen.most_common(4)],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--episodes", default=None, help="positions with labels, e.g. 0-11")
    ap.add_argument("--smolvla-steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None, help="write the results as JSON")
    a = ap.parse_args()
    n = GsxDataset(a.data, cache_bytes=0).num_episodes
    positions = parse_positions(a.episodes, n)
    res: dict[str, Any] = {}
    res["coverage"] = coverage(a.data, positions, LanguageConfig(["step", "task"], imperative=True))
    print(json.dumps(res["coverage"], indent=1), flush=True)
    res["step_timing"] = step_timing(a.data, positions)
    print(json.dumps(res["step_timing"]), flush=True)
    res["mixing"] = mixing(a.data, positions)
    print(json.dumps(res["mixing"], indent=1), flush=True)
    if a.smolvla_steps:
        res["smolvla"] = smolvla(a.data, positions, a.smolvla_steps, a.batch_size)
        print(json.dumps(res["smolvla"], indent=1), flush=True)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

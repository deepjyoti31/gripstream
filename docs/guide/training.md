# Training examples

Runnable scripts in [`examples/`](https://github.com/deepjyoti31/gripstream/blob/main/examples/) train policies straight from a packed dataset:

```bash
uv sync --extra torch --extra video --extra compress && uv pip install torchvision
uv run python examples/train_diffusion.py --data gsx:data/pusht_gsx --steps 2000
uv run python examples/train_act.py --data gsx:data/so101_gsx --camera observation.images.side
```

Both scripts run on several GPUs under `torchrun` (`--batch-size` is per GPU) and take
`--decode device` to decode the cameras on the GPU; see
[Multi-GPU and GPU decoding](multi-gpu.md):

```bash
torchrun --nproc-per-node 4 examples/train_diffusion.py --data gsx:data/pusht_gsx --decode device
```

With `--save policy.pt --resume-every 500` both write a checkpoint every 500 steps. Run the same
command again after a crash and training carries on from it as if it had not stopped: same
batches, same noise, and on a CPU the same loss at every step.

- `train_diffusion.py`: a small Diffusion Policy (ResNet-18 with spatial softmax, a
  FiLM-conditioned 1D U-Net, 100-step DDPM, 2 observation frames, 16-step action horizon).
- `train_act.py`: an ACT-style policy (CVAE over action chunks, transformer encoder and
  decoder over ResNet-18 feature tokens, L1 plus KL loss).
- `models.py` holds both models in plain PyTorch; `data.py` reads `gsx:PATH` through
  `GsxTorchDataset` or, for comparisons, `lerobot:PATH` through LeRobot's own loader.

To train LeRobot's own policies (ACT, Diffusion, ...) on gripstream data, use the adapter. It
fills a LeRobot policy config's features from the manifest, gives LeRobot-layout normalisation
stats and builds a loader with the delta timestamps the policy asks for:

```python
from gripstream.integrations.lerobot import LeRobotAdapter
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

adapter = LeRobotAdapter("data/pusht_gsx")
cfg = adapter.configure(DiffusionConfig(device="cpu"))
policy = get_policy_class(cfg.type)(cfg)
pre, post = make_pre_post_processors(cfg, dataset_stats=adapter.stats())
for batch in adapter.dataloader(cfg, batch_size=64):
    loss, _ = policy.forward(pre(batch))
```

The adapter shuffles as `make_dataloader` does by default, so a batch spans many episodes and every
decoded frame is used. `adapter.dataloader(cfg, shuffle="global")` draws uniformly, as LeRobot's own
loader does, but is several times slower on large cameras. `device="cuda"` scales the images on the
GPU.

`examples/train_lerobot_policy.py --policy diffusion|act` is the full loop (tested with
lerobot 0.7.1). Install gripstream next to lerobot; lerobot's PyAV pin works with gripstream.

**Same loss as LeRobot's loader.** `benchmarks/m16_loss_parity.py` trains the diffusion
example on `lerobot/pusht` twice with the same seed, once from the packed dataset and once from
LeRobot's `LeRobotDataset`, side by side on 4 CPU cores (1500 steps, batch 32, 36 minutes
each). The 100-step mean loss of the two runs stays within 1.5% on average (5.7% at most)
after warm-up, well inside the 0.019 step-to-step noise of a single run, and ends at 0.071
(gripstream) vs 0.068 (LeRobot). Data wait was 1% of step time for both. Short CPU runs of the
other two scripts on packed pusht: the ACT-style example goes from loss 0.97 to 0.19 in 600
steps (8 minutes), and LeRobot's own Diffusion policy through the adapter from 0.17 to 0.14
in 200 steps.

![Diffusion policy loss on pusht, gripstream vs LeRobot loader](https://github.com/deepjyoti31/gripstream/blob/main/benchmarks/results/m16_loss_parity.svg)

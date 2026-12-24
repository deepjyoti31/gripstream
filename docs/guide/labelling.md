# Auto-labelling

```bash
uv sync --extra label                       # transformers, torch, torchvision, pillow
gripstream label data/so101_gsx             # Qwen3-VL-4B on this machine's CPU (or --device cuda)
gripstream label data/so101_gsx --model Qwen/Qwen3-VL-2B-Instruct     # about 3x faster
gripstream label data/so101_gsx --server http://localhost:11434/v1 --model qwen2.5vl:7b
gripstream labels data/so101_gsx            # table of captions, steps and success guesses
gripstream labels data/so101_gsx --select failure     # positions the model thinks failed
```

`gripstream label` looks at one camera of every episode with a local vision-language model
and writes, per episode, a one-sentence caption, named steps with start and end times, and a
success guess, to `labels.json` next to the manifest. The review dashboard shows them in a
side panel (click a step to jump there; copy the caption to notes or the steps to marks), as a
band on the timeline, in the episode search, and as an outcome filter. The file is saved after
every episode, so a stopped run resumes where it left off. Steps that a person marked or changed in
the dashboard stay: such an episode gets a caption and a success guess only, unless you pass
`--overwrite`.

How it works: step boundaries come from the gripper signal (each open or close, found by
column name or `--gripper STREAM:DIM`), or equal steps when there is no gripper; each step is
named from a few of its frames with the caption and the earlier steps as context. The success
guess reads the model's probability of answering yes. Models run in-process with
`transformers` (any image-text-to-text model; default `Qwen/Qwen3-VL-4B-Instruct`) or on any
OpenAI-compatible server (vLLM, Ollama, llama.cpp, LM Studio). Nothing leaves the machine
unless you point `--server` elsewhere.

On `lerobot/svla_so101_pickplace` (50 episodes, 4 CPU cores, no GPU), labelling took 29
minutes (35 s per episode) with the task hint turned off (`--no-task-hint`, so the model never
saw the dataset's task text). A spot check of 10 episodes (positions 0, 5, ..., 45) against
their frames: all 10 captions name the right object (orange or red brick) and action (picked
up and put in the transparent tray with an orange border); step order and times match the
reach, grasp and place phases in all 10, though 2 merge reaching into "pick up". The success
guess is a weak signal: all 10 episodes succeed, the model said yes for 8 (38 of 50 overall).
Output: [`benchmarks/results/m15_labels_svla_so101_pickplace.json`](https://github.com/deepjyoti31/gripstream/blob/main/benchmarks/results/m15_labels_svla_so101_pickplace.json). The `labels.json` layout is in the [shard format spec](../FORMAT.md).

## From labels to training instructions

The loaders read `labels.json` to give every sample a language instruction (the current
step, the caption or the task); see
[Loading data: language instructions](loading.md#language-instructions). Preview it with
`gripstream instructions <dataset>`.

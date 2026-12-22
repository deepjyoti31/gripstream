# VLA training inputs

Vision-language-action models (pi0-FAST, OpenVLA and their relatives) predict actions as
tokens. `gripstream.vla` fits action tokenizers on a packed dataset, saves them with it, and
turns samples into the token sequences these models train on. Install with
`pip install 'gripstream[vla]'` (the Rust `tokenizers` package, for FAST's byte-pair
encoding).

## Action tokenizers

```bash
gripstream tokenizer fit data/so101_gsx --kind fast --horizon 30      # 1 s at 30 Hz
gripstream tokenizer fit data/so101_gsx --kind bin --horizon 30 --name action_bins
gripstream tokenizer list data/so101_gsx
gripstream tokenizer eval data/so101_gsx --name action
```

Both kinds scale each action dimension to [-1, 1] with bounds fitted on the data (1st and
99th percentile by default, `--bounds minmax` for the full range):

- **bin** (RT-2, OpenVLA): 256 uniform bins per dimension, one token per value (T x D
  tokens per chunk). Values inside the bounds come back within half a bin; values outside
  are clipped.
- **fast** (FAST, as in pi0-FAST): a DCT along time per dimension, coefficients scaled by
  `--scale` (default 10) and rounded, flattened lowest frequency first, then byte-pair
  encoded with a vocabulary trained on the dataset (`--vocab-size`, default 1024). Smooth
  chunks take far fewer tokens than T x D; `scale` trades error for tokens.

`fit` keeps 10 percent of the episodes out and reports tokens per chunk and the error on
them. Tokenizers live in `action_tokenizers.json` next to the manifest, under a name, with
the dataset fingerprint they were fitted on.

```python
from gripstream.vla import FastTokenizer, action_chunks, load_tokenizer, save_tokenizer

chunks = action_chunks("data/so101_gsx", horizon=30)  # (N, 30, 6)
tok = FastTokenizer.fit(chunks, scale=10, vocab_size=1024)
ids = tok.encode(chunks[:8])  # 8 lists of ids
actions = tok.decode(ids)  # (8, 30, 6), dataset units
save_tokenizer(tok, "data/so101_gsx", "action")
tok = load_tokenizer("data/so101_gsx", "action")
```

`decode` never refuses a malformed sequence (as a model may generate one): it cuts or pads,
and `tok.last_valid` says which sequences were well formed.

**One tokenizer for several robots.** Fit on actions in an M36 shared layout: either
`action_chunks(SharedSpaceDataset(...), horizon)`, or `chunks_from_dataset(mixture)` for a
`MixtureDataset` of `SharedSpaceDataset`s built without cameras (samples come out as training
sees them, in the chosen action mode and normalisation). Save the result with each dataset
under the layout's name.

## Token sequences for training

`ActionTokenDataset` adds `action_tokens`, `action_tokens_mask` and `action_token_count` to
every sample. `VLAInputs` builds the whole sequence in one of two formats, with action tokens
mapped onto the last ids of the language model's vocabulary:

| style | sequence | action token t |
| --- | --- | --- |
| `pi0fast` | `bos` "Task: {instruction}, State: {256-bin state};\n" (prefix, bidirectional) then "Action: " {tokens} "\|" `eos` (causal, trained) | `vocab - 1 - 128 - t` |
| `openvla` | `bos` "In: What action should the robot take to {instruction}?\nOut:" then {tokens} `eos` (trained) | `vocab - 1 - t` |

```python
from transformers import AutoTokenizer
from gripstream.loader import GsxFrameDataset
from gripstream.vla import Bounds, VLAInputs, load_tokenizer

src = GsxFrameDataset("data/so101_gsx", chunk_len=30, image_size=(224, 224), language=True)
vla = VLAInputs(
    src,
    load_tokenizer("data/so101_gsx", "action"),
    AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224"),
    style="pi0fast",
    max_length=256,
    state_bounds=Bounds.from_stats(src.norm_stats["observation.state"]),
)
item = vla[0]  # input_ids, attention_mask, ar_mask, loss_mask, labels, images, ...
vla.length_stats()  # to choose max_length
```

Instructions come from the sample's `language` key (M21 `LanguageConfig`: tasks, captions,
steps, paraphrases) or else `task`. Every instruction the dataset can produce is tokenized
once when the wrapper is built. `decode_actions(generated_ids)` turns a model's output back
into action chunks. `ByteTokenizer` is a byte-level text tokenizer with room for action ids,
for small models trained from scratch.

With LeRobot, `LeRobotAdapter.vla_dataset(config, text_tokenizer, style="pi0fast")` gives
the policy's usual keys (renamed images, state, action, `task`) plus the sequence, with the
tokenizer saved under `action` and the state bounds from `norm_stats.json`.

## Open X-Embodiment mixes

```python
from gripstream.vla import recipe_mixture, RECIPES
from gripstream.loader import NumpyLoader

roots = {"austin_buds_dataset_converted_externally_to_rlds": "data/buds", "viola": "data/viola"}
mix = recipe_mixture("oxe_magic_soup", roots, chunk_len=10, language=True)
loader = NumpyLoader(mix, batch_size=32)  # samples each dataset by its weight
mix.recipe_weights, mix.recipe_missing
```

Recipes are lists of (dataset, weight); a dataset's share is its weight times its frames, as
in Octo and OpenVLA (`balance=False` uses the weights alone). `oxe_magic_soup` and
`oxe_magic_soup_plus_minus` carry OpenVLA's weights. `mappings=` (M36 `SpaceMapping`s by
name) puts every robot in one layout; `key_maps=` renames cameras to shared keys. Pack the
datasets straight from the bucket with `gripstream pack gs://gresearch/robotics/<name>
--distributed local`.

## Results

`benchmarks/m41_vla_real.py` (see [benchmarks](../benchmarks.md#vla-training-inputs-m41)).

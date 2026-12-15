# Packing

`pack` keeps memory to about one decoded episode plus 0.5 GB (frames are decoded straight
into one array per camera), checkpoints the manifest after every shard, and can add to an
existing dataset:

```bash
gripstream pack lerobot/aloha_static_coffee -o data/coffee --memory-budget 6GB   # --workers auto
gripstream pack lerobot/aloha_static_coffee -o data/coffee --resume     # after a crash or Ctrl-C
gripstream pack /data/day2 -o data/coffee --append                      # more episodes, same settings
```

`--workers auto` reads episodes ahead on threads while the encoders work, as many as fit in
`--memory-budget` (default 60% of RAM), judged from the size of the first decoded episode.
On `lerobot/aloha_static_coffee` (4 cameras, 3.8 GB per decoded episode) the 50 episodes pack
with a 4.2 GB peak under a 6 GB budget (8.9 GB per episode before this change). A pack killed
with SIGKILL after 27 episodes resumes from its last shard to the same 50 episodes, with the
same fingerprint, as an uninterrupted pack (`benchmarks/pack_large_real_data.py`). Read-ahead
pays off when reading is slower than encoding (network storage, many cores); on 4 cores with
AV1 sources both sides already use every core. A crash loses at most the open shard
(`--shard-mb`, default 256).

Depth images pack losslessly as 16-bit FFV1 (`--depth-codec`, `--depth-unit`,
`--depth-resolution`); see [Depth and point clouds](depth.md).

`--rendition 224x224` also stores every camera and depth stream at the training size; see
[Training-resolution renditions](renditions.md).

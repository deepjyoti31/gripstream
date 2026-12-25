# Changelog

All notable changes to gripstream. Versions follow semantic versioning; the shard format has
its own version (see `docs/FORMAT.md`).

## 0.6.0

Released 2026-12-25. Packing can keep the video of a source, which takes seconds instead of minutes,
and the loaders' defaults are now the fast settings: `LeRobotAdapter` loads 6x as fast without any
option. **Code that expects a `torch.utils.data.DataLoader` from `make_dataloader` may need a
change**, see below.

The shard format is still v7. 0.6.0 and 0.5.2 read each other's datasets the same, copied video
included, and a source packs to the same fingerprint as before.

Measured on `lerobot/svla_so101_pickplace` (two 480x640 cameras, batches of 16, 4 CPU cores, no
GPU), both versions in turn on the same machine:

| Loader | 0.5.2 | 0.6.0 |
| --- | --- | --- |
| `LeRobotAdapter(root).dataloader(cfg)` | 56 samples/s | 355 samples/s |
| `make_dataloader(ds, num_workers=4)`, float images | 240 samples/s | 365 samples/s |
| `NumpyLoader(ds, num_workers=4)`, float images | 70 samples/s | 180 samples/s |

### Upgrading from 0.5.2
- **`make_dataloader` returns a `DeviceLoader`** for float images without `device=`, where it returned
  a `torch.utils.data.DataLoader`. Iterating, `len`, `set_epoch` and `state_dict` work the same. Where
  another library asks for a `DataLoader`, pass `image_dtype="uint8", shm_ring=False` and scale the
  images in the model.
- **Runs that resume with `LeRobotAdapter`** from a state saved by 0.5.2 need `shuffle="global"`, which
  was its default. Loading the state without it is refused and says so. States of `make_dataloader`
  and `NumpyLoader` load as they are.
- Datasets need nothing.

### Added
- **`gripstream pack --copy-video`** stores the video of LeRobot datasets and video folders as it is,
  without decoding and encoding it. 50 episodes of SO-101 pack in 1.3 s instead of 92 s, and 10 of
  ALOHA with 4 cameras in 3 s instead of 249 s, on 4 cores. They load 1.6x to 2.1x as fast as with
  LeRobot 0.7.1's own loaders, though slower than encoded packs. Nothing is lost, but the dataset
  stays as large as its source. Cameras with B-frames, sparse keyframes or unusual colours are
  encoded as before, and `pack` says why. `PackOptions(copy_video=True)` does the same from Python;
  see [the packing guide](https://deepjyoti31.github.io/gripstream/guide/packing/#copying-the-video).

### Changed
- **Float images are scaled after the workers.** Without `device=`, workers turned every batch into
  float32 and sent four times the bytes. They send uint8 now, and a background thread scales the
  batches on the CPU; the values are the same.
- **`LeRobotAdapter.dataloader`** shuffles with "interleave" and starts 4 workers, as
  `make_dataloader` does. It used "global" and 2. A batch still mixes many episodes;
  `shuffle="global"` gives uniformly random samples.
- `gripstream bench` measures the default shuffle, "interleave". It measured "block", which training
  does not use unless asked to.

### Fixed
- **A script that ends inside an epoch**, for example after a fixed number of steps, no longer crashes
  as it exits (`Aborted`, exit code 134). It happened with `device=`, in 3 of 6 runs that ended while
  the next batches were being prepared.
- Trimming, blurring and adding renditions to a dataset merged from packs in different codecs uses a
  quality that suits each codec. H.264 chunks could be encoded again at the CRF meant for AV1, 48,
  which ruins them.
- A loader dropped inside an epoch, such as a validation loader made anew each time, no longer
  makes its workers print `terminate called without an active exception`.

## 0.5.2

Released 2026-12-24. Bug fixes, most of them from a review of the whole code base: data that loaded
wrong without an error, work that could get lost, and security problems in the recorder and the
on-prem server. **Upgrade soon if you run either of these two.**

The shard format is still v7. Datasets made by 0.5.1 read the same, and 0.5.1 reads what 0.5.2
writes, though it still takes the first camera's intrinsics for every episode. A source packs to the
same fingerprint as before, unless its episodes have audio at different sample rates.

### Upgrading from 0.5.1
- **Make datasets with several depth cameras again from their sources**, if 0.5.1 or older merged,
  appended to or packed them. They have the intrinsics of the first camera only, so point clouds of
  the other cameras' episodes stay wrong. `merge` encodes nothing again.
- **Compute influence scores again** if they come from `gripstream influence --heldout-data`.
- Datasets with force-torque streams that were packed with `--distributed` lack the norm stats of
  these streams. A copy made with `gripstream subset` has them.
- Datasets that mix depth units or audio sample rates load correctly as they are.

### Security
- **Recorder**: without a token, `POST /command` on the status port takes commands from scripts on
  the recorder's machine and from its own page only. Any web page open in a browser there could
  start, stop or discard a recording.
- **On-prem server**: lineage and evaluations in the catalog show only datasets the person has a
  role on. They listed the names, folders and success rates of all of them.
- **On-prem server**: a crafted sign-in link (`/auth/login?next=`) can no longer lead to another
  site or add headers to the response.

### Changed
- A pack that replaces the dataset in a folder moves that one's reviews, edits, labels, masks and
  other sidecars to `replaced-<UTC time>/` there, and says so. They stayed and applied to the new
  episodes: an old trim could cut a new episode short.
- `--overwrite` of `subset`, `split`, `merge` and `apply-edits` puts the new dataset in place once
  it is complete, so an error leaves the old one as it was. The disk needs room for both. An output
  folder with a source in it is refused; it used to be deleted together with the source.
- `merge` and `pack --append` refuse depth in another unit than the dataset's. In datasets that hold
  two units already, the loaders and the dashboard now read each episode in its own; one of them was
  off by the ratio of the units, 10 times for 1 mm and 0.1 mm. Exporting such a dataset is refused,
  since an export has one unit.
- `gripstream label` keeps steps that a person marked or changed in the dashboard, and adds only the
  caption and the success guess, unless `--overwrite` is given. `labels.json` says who made the
  steps (`"segments_by"`). Steps saved in the dashboard while it runs are kept too.
- An episode whose source gives no intrinsics has none in the dataset either. It took those of the
  first episode. The loader names such episodes when a point cloud needs their intrinsics: pass
  `PointCloudSpec(intrinsics=...)` or leave them out.

### Added
- `GsxDataset.intrinsics(ep, name)` and `GsxDataset.sample_rate(ep, name)` return the camera
  intrinsics and the audio sample rate of an episode.
- The documentation has a website, <https://deepjyoti31.github.io/gripstream/>. The README and the
  package link to it.

### Fixed
- **Point clouds from more than one camera**: every episode keeps its own camera intrinsics. A
  dataset had those of its first episode for all of them, so after `merge`, after `pack --append`
  and in a pack of recordings from several cameras, the loader built wrong clouds for the episodes
  of the other cameras: twice as wide, for example, for a camera with twice the focal length of the
  first. Episodes with other intrinsics now list them in the manifest, an optional field that needs
  no new format version (`docs/FORMAT.md`). The dataset tools carry it along, and point clouds, the
  HDF5, Zarr and RLDS exports and `gripstream play` use it. `gripstream record` notices when they
  change during a session.
- **Verifying**: `gripstream verify` accepts NaN in depth and point clouds, where it marks pixels
  and points without a measurement, as `gripstream check` does. It called intact datasets damaged
  and exited with an error.
- **Loading**: an episode whose anchor stream (`action`) has fewer samples than another stream at
  the same rate, as in ROS bags and live recordings, no longer ends in an `IndexError` or in samples
  that cannot be collated.
- **Loading**: a `MixtureDataset` gives images in [0, 1] when only some of its sources do
  (`image_dtype="float"`, a normalised camera). The frames of the others stayed in [0, 255]. Its
  `image_size` no longer resizes the `<camera>_is_pad` masks.
- **Loading**: `LeRobotAdapter` with a camera in `rename_map` gives images on a GPU. They came out
  as raw YUV bytes, since loaders for a GPU convert on the device, or with `video_decode="device"`
  as references to the stored video.
- **Loading**: unsigned 8-bit audio is centred on 0, in the dashboard and in ROS playback too.
  Silence was 1.0. Playback of 8-bit signed audio no longer wraps around at the loudest samples.
- **Audio at different sample rates** in one dataset, after a merge or an append, keeps its speed
  and pitch. Every episode was taken to have the first one's rate: in a dataset that began with 16
  kHz audio, a 440 Hz tone recorded at 48 kHz reached the model as 146 Hz, and the dashboard or ROS
  playback were three times too slow. The loader resamples such episodes to the first one's rate.
  Datasets made before load correctly too.
- **ROS playback** sends depth as ROS defines it, 16-bit millimetres or float metres. Depth in
  another unit went out unconverted: 0.1 mm integers looked 10 times too far away.
- **Packing**: HDF5 datasets with greyscale or RGBA cameras pack, as Zarr ones do.
- **Packing**: `--resume` works for a pack that stopped before it had stored an episode.
- **Packing**: `--distributed ... --resume` tries units again that had failed three times, for
  example while the disk was full. It asked for a resume each time and never packed them. Options
  need not be repeated.
- **Packing**: `--distributed` writes norm stats for force-torque streams and follows
  `--audio-codec`.
- **Packing**: `--encoder jetson` and `auto` without `--codec` store H.264 on a Jetson, as
  documented. `jetson` was refused, and `auto` encoded AV1 on the CPU.
- **Packing and trimming audio** with uneven timestamps takes time in proportion to its length. It
  grew with the square: an episode with 20 s of audio at 48 kHz took 48 s to pack and takes 0.4 s
  now.
- **Recording**: a rejected or failed episode no longer replaces an earlier one in
  `.recording/rejected/` or `.recording/failed/` after the recorder was started again.
- **Quality checks** hold 0.03 MB instead of 115 MB for 20 s of tactile images and audio (15 MB in
  the source), so a long recording session or `pack --check` does not run out of memory. An
  episode's length in the report no longer counts audio samples, as in the manifest.
- **Catalog**: a visual search with `success`, `edited` or another filter set to False applies it.
  It returned every episode, and mixture files left the filter out.
- **Dashboard**: masks that were painted are saved when another episode is opened, and the browser
  asks before the page is closed with masks that are not saved. A step's name that was typed just
  before going to another dataset is saved in the right one.
- **Team review**: many different tags from several reviewers on one episode no longer make
  `annotations.json` unreadable. The dashboard without a team can save such an episode again, too.
- **On-prem server**: people in many directory groups can sign in. The session cookie held all
  groups and grew past what browsers accept.
- **Influence**: with `--heldout-data`, the held-out states and actions are on the scale of the
  training data. Each dataset was standardised on its own, so a difference between them could not be
  seen.
- **Hub and object storage**: `push` and `pull` include object masks (`masks/`), and `pull` from the
  Hub brings `embeddings.npz` too.

## 0.5.1

Released 2026-12-23. Packaging for PyPI, so that `pip install gripstream` works. The code is that of
0.5.0.

- The README's links work outside GitHub too, and the package links to its source, documentation,
  changelog and issues.

## 0.5.0

Everything since 0.3.0, released 2026-12-23: the v0.4 and v0.5 roadmaps and the core work after them
(M31 to M61 in `docs/PLAN.md`, except M34). 0.4 was not released on its own. The shard format is
v7; 0.3 datasets (v3) read as before.

### Highlights
- **Open source**: gripstream is now licensed under the Apache License 2.0. Material from other
  projects is listed in `THIRD_PARTY_NOTICES.md`.
- **Smaller packs, faster loading**: cameras are stored as AV1, on ALOHA about 2x smaller than H.264
  at the same quality, and checked against a quality floor of 35 dB. The new default shuffle reads
  ALOHA 16x faster than a global shuffle and mixes nearly as many episodes per batch.
- **Safe reads**: checksums on everything a reader fetches; damaged files raise an error instead of
  returning wrong samples.
- **Scale**: a sample costs about the same with 100,000 episodes as with 200, a 10-minute episode
  with 4 cameras packs in 1.7 GB of memory, and packing spreads over many machines (Slurm, Ray).
- **Training resumes inside an epoch**, with the batches an unbroken run would have had.
- **More of the robot's data**: force-torque, tactile and audio streams, object masks, face
  blurring, shared action spaces and VLA inputs.
- **Around training**: a recording service and operator app, a dataset catalog, policy evaluation
  tracking, episode influence, and a server with single sign-on.

### Upgrading from 0.3
- 0.5 reads, checks, copies and appends to every dataset 0.3 wrote (tested with packs made by the
  0.3.0 code). Shards 0.5 writes are format v7, and 0.3 refuses them ("format version 7 is newer
  than this gripstream"). A 0.3 dataset that 0.5 has appended to still opens in 0.3, which fails at
  the first new episode. Upgrade every machine that reads a dataset before writing to it.
- `gripstream pack` stores cameras as AV1 with a 1 s GOP (0.3: H.264, 4 s). Use `--codec h264
  --profile compact` for the old kind of pack, for example where AV1 decodes slowly: a Jetson Xavier
  has no AV1 hardware decoder. Appending keeps the codec a dataset has.
- The same source packs to another fingerprint than with 0.3, with every codec: low-dim streams are
  stored smaller too. Existing datasets keep theirs.
- `make_dataloader` and `NumpyLoader` shuffle with "interleave" (0.3: "block"). Sample orders for a
  given seed differ from 0.3, and so does the noise of a training step, since the loaders no longer
  draw from torch's global generator: runs do not repeat 0.3's step by step.
- Items of `GsxFrameDataset` and `GsxTorchDataset` hold uint8 camera frames (0.3: float32 in
  [0, 1]). Batches from the loaders are float32 as before; pass `image_dtype="float"` to a dataset
  whose items you use yourself.
- New extras: `s3`, `gcs`, `azure`, `cloud`, `vla`, `masks` and `blur`.

### Not measured yet
- Decoding on an NVIDIA GPU (`video_decode="device"`) and the Jetson's hardware encoder
  (`--encoder jetson`) have no results from real hardware in `benchmarks/results/`. Run
  `benchmarks/gpu_check.py` or `benchmarks/jetson_video_check.py` on yours first.
- Whether the 35 dB quality floor helps training: on a CPU no quality level could be told apart from
  lossless video.

### Changed
- Long episodes pack in bounded memory (M61): camera and depth frames are read and encoded in
  windows of one video chunk instead of as whole episodes, for LeRobot, HDF5, ROS and video folder
  sources. Ten minutes of four 480x640 cameras, 66 GB of pixels, pack with a 1.7 GB peak on
  4 cores, and an ALOHA dataset with 2.4 GB instead of 6.7
  (`benchmarks/m61_long_episodes.py`). Packs are byte for byte the same as before. Packing
  takes about as long, plus a few seconds once per dataset where a quality floor is chosen, since
  parts of the first episode are decoded twice.
  Quality checks run on the windows as they pass; adding renditions, `gripstream verify` and
  blurring while recording no longer hold whole episodes either. Zarr and RLDS episodes are still
  read whole.
- Loaders made by `make_dataloader` no longer draw a number from torch's global generator every
  epoch (M60), so the noise of a training step no longer depends on where epochs end. A training
  run with a given seed draws other noise than before from its first step. The seeds of
  worker processes follow from the loader's `seed`.
- `make_dataloader` returns a `GsxDataLoader`, a subclass of torch's `DataLoader`, and
  `prefetch_to_device` an iterator object instead of a generator (M60).
- `examples/train_diffusion.py --resume-every` carries on where the data was instead of starting
  over, keeps the random state of every rank, and does not log steps twice (M60).
  `examples/train_act.py` has the option too.
- **AV1 packs have a quality floor by default** (M59): every video chunk is compared with its
  source while packing, and no checked frame is stored below 35 dB, except where 4:2:0 video
  cannot hold it at any setting (`docs/guide/packing.md`). Each camera starts at the
  highest CRF up to 48 that suits it, and chunks that fall short are encoded again at a lower
  one. CRF 48 alone left pusht's 96x96 frames at 30.7 dB at worst; they now
  hold 35.2, for a pack of 3.2 MB instead of 2.3 (H.264: 3.9). SO-101 and ALOHA packs change by
  about 0.1 percent at most, since they held 35 dB already. Packing takes 1.07 to 1.14x as long
  (`benchmarks/m59_quality_floor.py`). New packs of footage that needs the floor get other
  fingerprints than before; `--crf 48` packs as before. In 12 training runs on pusht no quality
  level could be told apart from lossless (`benchmarks/m59_quality_training.py`).
- History windows and trimmed episodes without decoding frames twice (M58): under the default
  `interleave` shuffle, samples that hold camera frames of neighbouring video chunks
  (`delta_timestamps`) are read in runs of several consecutive chunks, and segments of edited
  episodes start where stored chunks start. On SO-101 a 2-frame history decodes 1.14 frames
  per frame used instead of 1.83 and loads 1.32x faster on one core, and episodes trimmed
  mid-chunk decode 1.07 instead of 1.74 (`benchmarks/m58_history_windows.py`). `run_chunks=`
  of `make_dataloader`, `NumpyLoader` and the interleave samplers sets the run length; the
  default follows the window (`GsxFrameDataset.chunks_per_run`). The sample order for a given
  seed changes for these datasets only. pusht loss parity against LeRobot is as in M50: a mean
  gap of 4.9 percent (M50: 4.8), and 0.3 percent over steps 751 to 1500 (M50: 0.7).
- `GsxDataset.read_indices` writes camera frames straight into its result, two copies per frame
  fewer (M58).
- Interleaved mixtures (M57): `make_dataloader` and `NumpyLoader` read a `MixtureDataset` with
  the default `interleave` shuffle instead of falling back to `block`
  (`MixtureInterleaveSampler`). No two workers decode the same chunk, and sources share one
  decoder memory budget by weight. SO-101 split into two sources loads at 0.97x the speed of
  the same data as one dataset, 811 samples/s against 163 under `block`
  (`benchmarks/m57_mixture_interleave.py`). The sample order of a mixture for a given seed
  changes; `shuffle="block"` keeps the old sampler. Mixtures also hand cameras out as raw YUV
  (`set_image_format`) when every source stores them at one size, which
  `make_dataloader(device=...)` uses by default off the CPU, as for single datasets.
- Large episode counts (M56): the cost of a sample and of starting an epoch no longer grows
  with the dataset. Samples do not copy the manifest's episode list, samplers plan batches as
  they are read, and readers keep a shard's episode index packed. At 100,000 episodes and
  12.5 M frames, against the version before: a cached low-dim sample takes 13 us instead of
  1,160, an interleaved epoch starts in 0.07 s and 43 MB instead of 8.6 s and 770 MB, and a
  worker that has read 20,000 episodes holds 42 MB for them instead of 174
  (`benchmarks/m56_many_episodes.py`).
- **The sample order for a given seed changes once** (M56) for the `interleave`, `chunk` and
  `block` shuffles and for mixtures, and for `make_dataloader(shuffle="global")` in one process
  from the second epoch on. Every sample still appears once per epoch, in an order fixed by
  seed, epoch and rank. The other orders are unchanged.
- `gripstream.loader.interleave_batches` returns an iterator instead of a list (M56);
  `block_shuffle` takes `start` and `stop`.
- The loader counts frames of the anchor stream when another stream runs faster than it, so
  an episode no longer yields repeated last frames (or fails) when a faster stream sets the
  manifest's episode length.
- `normalize=True` now divides by `std + 1e-8` (LeRobot's formula) instead of
  `max(std, 1e-8)`; values differ only in the last bits.
- `gripstream pack` and `PackOptions()` default to AV1 with the `balanced` profile (was h264
  `compact`); existing packs read as before. AV1 frames tagged limited range convert to RGB
  through the fast path (same pixels, 2x faster). Interleave sizes AV1 open segments 4x
  smaller (many dav1d contexts side by side decode slower).
- The default `shuffle` is "interleave" (was "block").
- `GsxFrameDataset` and `GsxTorchDataset` items hold uint8 camera frames by default (was
  float32 in [0, 1]); `make_dataloader`, `NumpyLoader` and the LeRobot adapter still hand
  the model float32 in [0, 1]. Pass `image_dtype="float"` to the dataset for the old items,
  and `device=` to `make_dataloader` (or take `image_dtype="uint8"` batches) for the speedup.
  A `DeviceLoader` built by hand now returns uint8 unless given `scale_keys`.

### Fixed
- Packing the same frames twice gives the same bytes, and so the same fingerprint, with H.264 at
  every size and H.265 at widths up to 64 pixels too. The cause was memory that x264 (on CPUs with
  AVX-512, at widths that are not a multiple of 128 pixels) and x265 read without setting it. They
  now run with other settings (`cpu-independent` for x264, 16-pixel coding units for x265 at these
  widths), at the same speed and quality for H.264. **New H.264 and H.265 packs get other
  fingerprints than before.** AV1 and FFV1 packs are stored as before.
- H.265 encoding of frames up to 48 pixels wide no longer writes past a buffer inside x265, which
  could crash the process.
- Packing with `--codec h265` no longer hangs or crashes now and then. The cause is x265's thread
  pool when several encoders run in one process: on ARM, encoding 84x84 frames failed within 1,700
  chunks in every run, and it was seen on x86 as well. Chunks are now encoded without the pool, as
  fast as before; without a failure in 110,000 chunks on ARM.
- The operator app no longer notes a warning for an episode when the fault was over before it
  started: a frozen camera or a silent stream could be blamed on the next episode too, in
  `operators.json` and the operators' stats. Entries of `LiveMonitor.warnings()` say so with
  `in_episode`. Recorded data was not affected.
- `SharedSpaceDataset` works with the loaders' default shuffle; on its own it raised an
  `AttributeError` for `video_segment` (M57).

### Added
- `Reader.open_episode` (M61) gives an episode whose camera and depth streams are
  `gripstream.frames.Frames`: they have the shape and dtype of an array and read their frames when
  asked, by index, slice or window. Readers of your own keep working without it.
  `DatasetWriter.add` takes such episodes, `pack_reader` a `collector` for quality checks, and
  `GsxDataset.windows` reads a packed stream one stored chunk at a time.
- Resuming inside an epoch (M60): every loader has `state_dict()` and `load_state_dict()`. A run
  that stopped anywhere in an epoch gets the remaining batches byte for byte as an unbroken run
  does, for every shuffle, for mixtures and on several ranks. The batches before are not read,
  the state does not count batches that were only prefetched, and a loader that would give other
  batches (another dataset, seed, batch size, number of ranks or, where it matters, of workers)
  is refused with the reason (`benchmarks/m60_resume.py`). Samplers have `skip(n)` for loaders
  of your own.
- `gripstream pack --min-psnr` and `PackOptions.min_psnr` (M59) set the quality floor in dB, for
  AV1, H.264 and H.265; 0 turns it off. The manifest records the floor and, per camera, the CRF
  chosen and the worst frame checked, which `pack` and `info` print. `--append`, `--resume`,
  `--distributed`, renditions, blurring and the dataset tools keep a dataset's floor. Live
  recording has none, and the Jetson encoder does not support one.
- Checked reads (M55, shard format v7): shards store a CRC32 for every block a reader fetches
  and for their footer, and every read is checked. Damaged bytes raise
  `gripstream.format.CorruptShardError`, which names the shard, episode, stream and chunk,
  instead of returning wrong samples. In format v6, 1,040 of 2,000 single-bit flips on real
  and synthetic data returned wrong samples with no error; now all 2,000 raise. The checks
  take 0.2% of loading time and add 0.07% to an SO-101 pack (`benchmarks/m55_checked_reads.py`).
  Remote datasets first fetch the bytes again, in case the local cache is what is damaged.
  Fingerprints do not change. Readers still read v0 to v6 shards, without checks; copy a dataset
  with `gripstream subset` to add checksums. The dataset tools now refuse to copy an episode
  from an older shard whose bytes do not match its content hash. Older gripstream versions
  cannot read v7 shards.
- Shared-memory batch ring (M54): `make_dataloader` moves uint8 (and raw YUV) batches from
  workers through a ring of preallocated shared-memory slots (`BatchRing`, `RingLoader`,
  `shm_ring=`) instead of fresh shared memory per tensor; a slot is reused once every
  tensor viewing it is freed, and a worker that finds no free slot collates the ordinary way.
  The worker-to-trainer ceiling for 4x3x480x640 uint8 samples rises from 1,400 to 2,870
  samples/s (2.05x), and real ALOHA interleave loading from 349 to 451 samples/s (RGB) and
  688 to 809 (raw YUV, the GPU path) (`benchmarks/core_speed.py --check m54`).
- Delta-coded low-dim segments (M53, shard format v6): every zstd array segment (low-dim
  chunks, timestamps, points, depth value tables) is stored as the smallest of byte-shuffle,
  column delta + byte-shuffle and column delta + bit-shuffle (`GSD1` header, see
  `docs/FORMAT.md`), still bit-exact, and streams of one episode with identical timestamps
  share one timestamp segment. Low-dim plus timestamp bytes shrink 1.91x on pusht and 1.61x
  on ALOHA (state and action about 2x; `benchmarks/core_speed.py --check m53`); random
  low-dim reads run at the same speed with the default cache (about 81,000 samples/s on
  one core) and about 20 percent slower when every read must decode a chunk. Readers still
  read v0 to v5 shards.
- Raw YUV camera output (M52): `GsxFrameDataset(image_format="yuv420")` hands 4:2:0
  camera streams out as raw I420 planes (`GsxDataset.read(..., yuv=True)`), and
  `DeviceLoader` converts them to RGB on the device (`yuv_frames_to_rgb`, `convert_yuv`);
  `make_dataloader(device=...)` uses it by default for non-CPU devices
  (`image_format=` overrides). On 6 real ALOHA episodes (AV1 default pack, 4 cameras
  480x640): one core reads 420 against 231 samples/s, 4 interleaving workers deliver 706
  against 388, and batches carry 2.0x fewer bytes (`benchmarks/core_speed.py --check m52`).
- Object masks (M45): `gripstream masks track` finds objects by text (OWLv2), click or box
  and tracks them through each episode with SAM 2 (`masks` extra), storing COCO RLE masks
  (byte-identical to `pycocotools`) in a `masks/` sidecar with one file per episode.
  `gripstream masks list` summarises them. The review dashboard draws masks over the video
  and edits them with a brush (paint, erase, new objects). `GsxFrameDataset(masks=True)` and
  `GsxTorchDataset` return a `<camera>_mask` label image per frame (`mask_labels` names the
  classes), resized with nearest neighbour to `image_size`.
- VLA training inputs (M41): `gripstream.vla` with `BinTokenizer` (OpenVLA-style bins) and
  `FastTokenizer` (DCT plus byte-pair encoding, as in pi0-FAST), fitted per dataset or per M36
  layout and saved in `action_tokenizers.json` (`gripstream tokenizer fit|list|eval`);
  `ActionTokenDataset`; `VLAInputs` builds pi0-FAST and OpenVLA token sequences from samples
  with pre-tokenized M21 instructions; `LeRobotAdapter.vla_dataset`; Open X-Embodiment
  mixture recipes (`recipe_mixture`, OpenVLA's magic soup weights). New extra `vla`.
- On-prem server (M48): `gripstream serve --config FILE` serves the review dashboard, team
  review, labels, the catalog page and a recording status page behind OpenID Connect single
  sign-on (authorization code with PKCE; ID tokens checked against the provider's keys with
  the standard library). Each dataset gives each person a role (viewer, reviewer, editor,
  admin) from user names or identity provider groups; datasets without a role are hidden
  and answer 404. Every write, allowed or refused, and every sign-in goes to an append-only
  `audit.jsonl`, readable by admins on the Status page. `deploy/` has a Docker image, a
  compose file with a local Keycloak and three demo users, the example config and a systemd
  unit for installs without Docker.
- Teleop operator app (M43): `gripstream record --operator` serves a phone-friendly page with
  a task prompt queue (`--prompts`), live camera previews, start, stop, keep and discard,
  live warnings (frozen camera, dropped stream, idle gripper, episode too short or long),
  a reset countdown and per-operator stats (`operators.json` sidecar). `LiveMonitor`,
  `OperatorApp`, `PromptQueue`; `record_lerobot(wait_for_start=True)` and
  `examples/record_lerobot.py --operator-port`. Checked in headless Chromium against the
  PushT sim (`benchmarks/m43_operator_pusht.py`).
- Force-torque, tactile and audio streams (M46): stream kinds `wrench` (6-axis), `tactile`
  (FFV1 keyframes, lossless) and `audio` (FLAC for int16, bit-exact; `--audio-codec opus`
  for smaller lossy audio; zstd for other dtypes), shard format v5; older versions cannot
  read v5 datasets. Readers: ROS `WrenchStamped`/`Wrench`, `audio_common_msgs` audio and
  tactile-named image topics; RLDS, HDF5 and Zarr features named like force/wrench/ft,
  tactile/gelsight/digit and audio/mic, with per-step force batches unrolled and sliding
  microphone windows stitched into one track (`gripstream.sensors`). Audio timestamps are
  stored as runs. The loader returns an `audio_window` of samples ending at each frame with
  a pad mask; the dashboard plays tactile streams as videos and audio as a waveform with
  sound. Real-data check: `benchmarks/m46_sensors_real.py`.
- Face and person blurring (M44): `gripstream blur` finds faces (YuNet) and optionally whole
  people (YOLOX-S) in camera streams, blurs them (gaussian, pixelate or fill) and writes a
  copy that encodes again only the chunks with a detection; every other chunk and stream is
  copied byte for byte. Low-score faces count only when they sit on a person (robot arms
  fool the face model at low resolution), and the top of each confident person box with no
  face is blurred too (`--heads`, on by default), which catches faces in profile or looking
  down. `blur.json` lists every box, lineage gains a `blur` step and `record --blur faces`
  blurs at record time. Models (MIT and Apache-2.0) download once with checksums. Real check
  on DROID-100: 65 of 66 visible faces blurred on 200 hand-checked frames
  (`benchmarks/m44/`, `benchmarks/m44_bitexact.py`).
- Play to ROS 2 (M47): `gripstream play` publishes packed episodes to ROS 2 topics with
  their original message types (Image, CompressedImage as PNG, depth with CameraInfo,
  PointCloud2, JointState, WrenchStamped, audio, and any other message of numbers), with
  `/clock`, rate control, loop, episode selection and per-stream topic overrides; streams
  from other sources get topics by kind. `pack` now keeps each ROS stream's origin in the
  manifest (`"ros"`). A small ROS 2 node (any Python with rclpy, like `record --ros-python`)
  does the timing. `gripstream.play.Player` is the Python API for hardware-in-the-loop
  tests. Real check: `benchmarks/m47_play_record.py` (TUM RGB-D, recording a play gives the
  same fingerprint).
- Policy evaluation tracking (M39): `gripstream eval run` runs a checkpoint in any
  Gymnasium simulator through a policy factory and records every rollout as a packed
  dataset; `EvalSession` does the same on a real robot through the live recorder, and
  `gripstream eval tag` attaches results to episodes recorded some other way. Each rollout's
  manifest episode links to the checkpoint's SHA-256, the training dataset fingerprint (from
  `--train-data`, `--train-fingerprint` or the preprocessor file) and the preprocessor's
  SHA-256; `evals.json` holds the runs (env, seeds, settings), per-rollout success and
  metrics, and success rates with 95% Wilson intervals. `gripstream eval show` and
  `gripstream catalog evals` compare runs side by side; catalog search takes `--eval-run`,
  `--checkpoint` and `--eval-success/--eval-failure`; the catalog page lists every run and
  links it to its catalogued training dataset; the review dashboard shows a rollout card,
  success badges and a run filter. `subset`, `split` and `merge` carry `evals.json` and the
  links. `examples/eval_pusht.py --record DIR` and `make_policy` plug the PushT policies in.
- Episode influence (M40): `gripstream influence` scores how much each episode helps or hurts
  a held-out loss. A small probe policy trains on two cross-fitted folds; the score combines
  TracIn gradient similarity with the held-out set (summed over checkpoints) with the
  episode's own loss in and out of fold, as robust z-scores. `--confirm N` retrains without
  the lowest-scored and random groups; `--policy FILE.py:FACTORY --checkpoint ...` scores
  with your own policy. Scores go to `influence.json`; the dashboard shows an influence card,
  a badge on harmful episodes and influence sorting; `subset`/`split --min-influence` drop
  low scorers. On PushT with 19 planted bad episodes (shifted, offset or noisy actions), 16
  and 17 of 19 land in the lowest-scored 10% for two corruption seeds; retraining without
  the lowest 10% did not beat removing random episodes, because clean hard demonstrations
  score low too, so the scores are a review queue rather than an automatic filter.
- `examples/train_diffusion.py --resume-every N` writes a resume file next to `--save` and a
  restarted run continues from it.
- AV1 is the default camera codec (M51): `gripstream pack` with no `--codec` writes AV1
  (SVT-AV1 preset 8, CRF 48) with the `balanced` profile (1 s GOP); decode uses dav1d with
  `max_frame_delay=1`. On 6 real ALOHA episodes (4 cameras 480x640): 2.38x smaller than
  h264 `compact` at equal PSNR (38.91 vs 38.85 dB), 1.12x the pack time, 2.6x faster global
  shuffle (`benchmarks/core_speed.py --check m51`). Recording still writes h264; pass
  `--codec h264` where AV1 decode is slow or missing (a Jetson Xavier has no AV1 hardware
  decoder).
- Interleaved GOP shuffle (M50), the new default `shuffle` of `make_dataloader` and
  `NumpyLoader`: each worker reads `open_segments` video chunks side by side with
  forward-only decoders (`ChunkCursor`, `GsxDataset.set_video_access("cursor")`) and draws
  every sample from a random open chunk, so every decoded frame is used while a batch spans
  about as many episodes as a global shuffle. `InterleaveBatchSampler`,
  `InterleaveShuffleBatchSampler`, `interleave_batches`. On 20 real ALOHA episodes (compact
  profile, 4 cameras 480x640, 4 workers, batch 8): 359 samples/s against 22 for `global`
  (16x), with 6.3 episodes per batch against 7.0; a reader with 32 chunks of each camera open
  holds about 460 MB (`benchmarks/core_speed.py --check m50`). `open_segments=None` sizes K
  to about 512 MB of decoder state per worker (`auto_open_segments`). pusht loss parity
  against LeRobot (`benchmarks/results/m50_loss_parity.json`): the interleaved run trains
  slightly faster between steps 300 and 750 (up to 9 percent lower loss), so the mean gap is
  4.8 percent, above the 1.5 percent target; from step 750 on the two curves stay within
  2.6 percent and the final 100-step mean is 0.5 percent lower than LeRobot's.
- uint8 images by default (M49): workers keep camera frames uint8 and loaders scale whole
  batches to float32 in [0, 1], on the device with `make_dataloader(device=...)` (also in
  `DeviceLoader(scale_keys=...)` and `prefetch_to_device(..., image_keys=...)` for JAX).
  `make_dataloader` and `NumpyLoader` gain `image_dtype`; datasets gain `image_keys`;
  `gripstream.loader.scale_images`. On real ALOHA frames (4 cameras, 480x640) a worker
  builds samples 1.9x to 2.3x faster and sends 4x fewer bytes; 4 workers deliver 2.5x the
  samples per second under `shuffle="chunk"` (`benchmarks/core_speed.py --check m49`).
- Distributed packing (M42): `gripstream pack --distributed local|slurm|ray --procs N`
  splits a source into work units that workers claim from the shared output folder, pack
  and commit atomically; a merge step writes one dataset with the same fingerprint as a
  single-process pack (deterministic codecs). A killed worker loses only its open unit;
  `--resume` keeps committed units; `gripstream distributed status|merge|worker`. Slurm
  submits an array job plus a dependent merge job; Ray runs workers as retried tasks. RLDS
  sources can be read straight from object storage or HTTP(S) (`gs://gresearch/robotics/...`,
  anonymous for public buckets). `benchmarks/oxe_pack.py` packs Open X-Embodiment datasets
  from the public bucket.
- Hardware video on Jetson (M31): `--encoder auto|jetson|cpu` on `pack` and `record` uses
  NVENC through JetPack's GStreamer plugins (`gripstream.hwvideo`), falling back to the CPU
  per stream. `record` encodes cameras live, so spill files hold H.264 instead of raw
  frames and packing stores the chunks as they are. NVDEC decode helper. H.265 camera codec
  (`--codec h265`, libx265 on the CPU), shard format v4; 0.3.0 cannot read v4 datasets.
  `benchmarks/jetson_video_check.py` measures 3 cameras at 640x480 and 30 fps on the board.
- Dataset catalog (M38): `gripstream catalog add|update|remove|list|search|lineage` indexes
  many packed datasets (local, object storage, Hub) into one SQLite file with episodes,
  robots, tasks, cameras, stats, quality, ratings, scores, labels, embeddings and lineage.
  Re-indexing reads only datasets whose manifest or sidecars changed. Search by words (same
  matching as the dashboard), the `subset` filters, robot, camera and visual search; save a
  result as a mixture file (`load_mixture`) or a subset. `gripstream review --catalog` adds
  a catalog page with search, mixture download, subset build and the lineage graph.
- Push to object storage (M35): `gripstream push` and `pull` take `s3://` (AWS, MinIO and
  other S3-compatible servers via `--endpoint`), `gs://` and `az://` URLs (new extras `s3`,
  `gcs`, `azure`, `cloud`). Only files whose SHA-256 changed are uploaded (a
  `.gripstream-index.json` next to the dataset records hashes and ETags), the manifest goes
  last, `--delete` removes stale shards, and interrupted pushes resume per file and inside a
  file (S3 multipart parts, GCS resumable sessions, Azure staged blocks). Pulls are
  resumable and hash checked; `gripstream info` reads bucket URLs.
  Check: `benchmarks/m35_object_store.py` against a local MinIO server.
- Recording service on the robot (M32): `gripstream record --service` runs unattended
  (SIGTERM/SIGINT pack the open episode and exit cleanly) and `--systemd-unit` prints a unit
  that starts it at boot. Commands from the `~/command` topic, the status page (`--status-port`,
  `POST /command`, optional token), a GPIO or USB button (`--gpio-button`, `--usb-button`),
  or Python (`gripstream.record.run_command`); status as JSON on `~/status`, `GET /status` and
  `--status-file`. `--hold-takes` keeps stopped episodes as unsaved takes until `save`, with
  `--take-budget` dropping the oldest; `--min-free` guards the disk. `--upload` (folder, fsspec
  URL, object storage or `hf://`) copies packed episodes in the background, verifies SHA-256,
  writes the manifest last and resumes after drops. `--ros-python python3` runs the ROS node
  in JetPack 5's Python 3.8 and passes messages over a pipe.
  `benchmarks/record_service_soak.py` is the 8 hour soak with kills and link cuts.
- Deploy-time preprocessing (M33): `gripstream.deploy.Preprocessor` applies the training
  loader's transforms to live observations (resize, layout, dtype, normalisation,
  observation history with pad masks, language tokens), un-normalises action chunks and runs
  them through an `ActionQueue` (open-loop chunks or ACT temporal ensembling). NumPy only;
  saved as `preprocessor.json` (the training examples write it next to `--save`
  checkpoints); `input_spec()` for ONNX and TensorRT; `examples/eval_pusht.py`;
  `benchmarks/deploy_check.py` times it on the robot computer.
- Loaders take `normalize={stream: mode}` with LeRobot's modes (`mean_std`, `min_max`,
  `quantiles`, `identity`), camera normalisation, and `norm_stats=` to replace the dataset's
  stats (`gripstream.normalize`). Camera resizing takes `backend=` ("pyav", "opencv",
  "numpy"); without PyAV it falls back to a NumPy area filter.
- Common action spaces across robots (M36): `gripstream.spaces` with shared layouts
  (`Layout.ee()`: end-effector position, rotation in a chosen format, gripper, joints, base
  velocity; `Layout.joints()`), per-dataset `SpaceMapping`s (copies, rotation conversions,
  forward kinematics from URDF or MJCF with built-in SO-101 and ALOHA arms, homogeneous
  matrices; absolute or delta actions) and `SharedSpaceDataset` (masks, absolute, relative
  or delta actions, per-robot normalisation) for `MixtureDataset`.

## 0.3.0

Roadmap v0.3 (M19 to M28 in `docs/PLAN.md`) plus M30 (ARM64 and Jetson) and M37 (episode
editing) from v0.4, released 2026-12-15. The shard format is v3; 0.2 datasets (v1) read as
before.

### Upgrading from 0.2
- 0.3 reads every dataset 0.1 and 0.2 wrote (shard format v1) without changes. Datasets that
  0.3 writes are format v3, and 0.2 refuses them ("format version 3 is newer than this
  gripstream"), so upgrade every machine that reads a dataset before re-packing it.
- New extras: `hub` (Hugging Face Hub) and `embed` (SigLIP embeddings for search and
  dedupe). `uv sync --all-extras` pulls CUDA PyTorch; install the CPU build afterwards if you
  have no GPU.

### Added
- ARM64 and Jetson support (M30): a CI job runs the CPU test suite on an ARM64 runner and
  checks that its packs hash the same as the x86 job's; `gripstream system` (board, Jetson
  Linux and JetPack release, CUDA, power mode, memory, extras, codecs); a JetPack 5 install
  guide (uv-managed Python 3.10 next to the system Python 3.8); on Jetson boards the default
  `--memory-budget` is the smaller of half of RAM and 3/4 of free memory, since the GPU
  shares it; `benchmarks/jetson_check.py` compares a board's packs of `lerobot/pusht` and two
  ALOHA episodes with an x86 reference and measures pack and load throughput.
- Trim and split episodes in the dashboard (M37): `[` `]` trim, `x` cuts a section, `s`
  splits and `p` marks subtask steps (written to `labels.json`). Trims, cuts and splits are
  time ranges in `edits.json`; the loaders and `export` apply them without re-encoding
  (`edits=False` and `--no-edits` read the stored episodes), `subset`, `split` and `merge`
  carry them, `gripstream edits` lists or reverts them and `gripstream apply-edits` writes a
  clean copy that re-encodes only the video chunks a cut passes through.
- Depth images and point clouds (M19): `depth` and `points` stream kinds, read from ROS
  (16UC1, 32FC1, PointCloud2, CameraInfo intrinsics), RLDS, HDF5 and Zarr. Depth packs as
  lossless 16-bit FFV1 with value tables (bit-exact float depth from Kinect-style sensors),
  `--depth-codec`, `--depth-unit` and `--depth-resolution`. The loader returns depth in
  metres and builds fixed-size point clouds per sample (`PointCloudSpec`: farthest-point,
  random or uniform sampling, colour, transform, crop). The dashboard shows depth in false
  colour and `gripstream check` flags `depth_dropout`.
- Embedding search and near-duplicates (M25): `gripstream embed` (SigLIP 2 on CPU or GPU,
  incremental, `embeddings.npz`), `gripstream search` (text, `--like`, `--similar`) and
  `gripstream dedupe` (exact hashes, then a shift-tolerant trajectory distance gated by
  visual similarity, `duplicates.json`); `subset` and `split --drop-duplicates`. The
  dashboard gets visual search with thumbnails, similar episodes, "find moments like this
  frame" and duplicate badges.
- Learned quality score (M26): `gripstream score` trains a logistic model on the user's
  ratings over motion features, rule checks, the VLM success guess and embedding components,
  writes `scores.json` with each episode's reasons and picks the most uncertain episodes to
  rate next; `subset --min-score`; the dashboard sorts by score and retrains in one click.
- Team review (M27): `gripstream review --team` with accounts (`gripstream review-users`),
  signed session cookies, blind mode, one review per reviewer in `reviews.json` merged into
  `annotations.json`, review queues, an admin final rating and an agreement report
  (Krippendorff's alpha, Cohen's kappa per pair, disputed episodes).

- Training-resolution renditions (M20): `pack --rendition 224x224` and
  `gripstream rendition add|drop|list` store smaller copies of camera and depth streams;
  loaders take `image_size=` and `resize_mode=` (stretch, pad or crop) and read a matching
  copy or resize on the fly; `subset`, `split`, `merge`, `append` and `verify` handle them;
  `bench --image-size`; `LeRobotAdapter(image_size=...)`.

- Language conditioning: `language=` on every loader (and `LanguageConfig`) gives each sample
  a text instruction from the episode task or the `labels.json` caption and timed steps, with
  fallback order or weighted mixing, paraphrases, optional imperative rewriting, tokens and
  text embeddings, plus `subtask`, `subtask_index` and `subtask_progress`; mixtures pass text
  through and `LeRobotAdapter(...).dataloader(cfg, language=...)` feeds it to LeRobot policies
  as `task`; `gripstream instructions` previews it (M21).
- Hugging Face Hub (`gripstream[hub]`): `gripstream push` uploads a packed dataset as one
  commit (unchanged files skipped, stale shards deleted, generated dataset card, branches,
  folders and pull requests), `gripstream pull` downloads it with resume and a content hash
  check that re-fetches damaged shards, `gripstream info hf://...` shows one without
  downloading, and loaders stream `hf://datasets/...` URLs through the remote block cache,
  pinned to one commit per run (M22).
- Export to HDF5, Zarr and RLDS (M23): `gripstream export --to hdf5|zarr|rlds` (and
  `export_hdf5`, `export_zarr`, `export_rlds`, `export`) from a packed dataset or any source,
  depth and point clouds included. HDF5 in the robomimic layout (with `next_obs` as virtual
  datasets) or the ALOHA layout; Zarr as a Diffusion Policy replay buffer (Zarr format 2);
  RLDS as a TFDS folder written without TensorFlow. Exports embed a stream map that the
  HDF5, Zarr and RLDS readers use to restore the original streams.
- Live recording (M24): `gripstream record` writes ROS 2 topics straight into a packed dataset
  (topics, stream names, depth, point clouds and intrinsics as `pack` reads a bag; header
  stamps or node-clock times, `--use-sim-time` for bag replays), with episodes started and
  stopped by keys, `~/start`, `~/stop` and `~/discard` services, `--auto-start`,
  `--idle-stop` and `--max-duration`. The `Recorder` API does the same from Python, and
  `record_lerobot` runs LeRobot's teleop or policy loop into it
  (`examples/record_lerobot.py`). Samples spill to raw files while recording, each episode is
  packed, hashed and quality-checked in the background when it closes, and a crash loses at
  most the open episode (`--salvage` keeps that too).
- Multi-GPU training (M28): under `torchrun` every loader splits its samples across ranks by
  itself (`num_replicas` and `rank` now default to `torch.distributed` or torchrun's
  environment). All ranks yield the same number of batches, so DDP cannot hang on a rank
  that ran out; no sample goes to two ranks; with `drop_last=False` every sample is used
  exactly once per epoch. `shuffle="chunk"` splits episodes balanced by frame count.
  Helpers in `gripstream.loader.distributed`: `init_distributed`, `destroy_distributed`,
  `dist_info`, `set_epoch`. New `SequentialSampler`, `DistributedRandomSampler` and
  `DistributedSequentialSampler`; `shuffle="global"` and `shuffle=None` now split across
  ranks too.
- GPU decoding (M28): `video_decode="device"` makes loader workers return camera frame
  references, and `DeviceLoader` (`make_dataloader(..., device="cuda")`) decodes them on the
  GPU with NVDEC through PyAV's CUDA decoder (PyAV >= 19.1, no new dependency), converts to
  RGB on the GPU and prefetches batches there, with a software fallback for streams the GPU
  cannot decode. `GsxDataset.camera_chunks()` and `read_chunk()` expose encoded chunks.
- The diffusion and ACT examples run under `torchrun` and take `--decode device`;
  `benchmarks/gpu_check.py` checks NVDEC decoding, throughput and a DDP run on a GPU machine.

### Changed
- Source video is converted to RGB with swscale's bit-exact mode (`gripstream.video.to_rgb`),
  and encoder input with it too. The default SIMD paths rounded differently on ARM and x86,
  so the same video packed to different bytes on a Jetson. Chroma is upsampled a little
  differently than before: PSNR against the original frames moves by about 0.1 to 0.2 dB.
- Shard format v2: depth fields in the footer and manifest; zstd chunks stop at 1 MiB of raw
  data. Shard format v3: renditions in footers and the manifest, `rendition_hashes`.
- `ChunkShuffleBatchSampler` with several ranks now gives each rank the same batch count
  (it could differ before, which hangs DDP).
- `ZarrReader` and `RLDSReader` take `fps=None` (the default rate is still 10 Hz unless the
  data carries a stream map). `GsxDataset.episode()` returns `intrinsics` and `depth_units`
  in the episode metadata. The `rlds` extra adds `google-crc32c`.

### Fixed
- Resized camera frames (renditions and `image_size`) keep full colour resolution: swscale
  averaged RGB colour over pixel pairs of even-width frames before scaling, which blurred
  colour edges (up to 50 levels off on fine colour detail). Renditions packed before this
  read as before; repack or `rendition drop` then `add` to refresh them.
- LeRobot v3 datasets whose episode metadata has no task list (LIBERO) take each episode's
  task from the frames' `task_index`.
- The dashboard no longer saves a rating or note typed while the next episode loads to the
  wrong episode.

## 0.2.0

Roadmap M9 to M18 (`docs/PLAN.md`). The shard format is still v1: everything new in the
manifest is optional, and 0.1 datasets read as before (`gripstream hash` adds content hashes
to them).

### Added
- Dataset tools: `gripstream subset`, `split` and `merge` (and `gripstream.tools`) copy
  compressed segments without re-encoding; filters by episode, task, review rating or tag,
  quality status and length; annotations and quality reports follow their episodes (M9).
- Versioning: sha256 content hashes per stream and episode, a dataset fingerprint and lineage
  in the manifest; `gripstream diff`, `log` and `hash`; `verify` checks hashes first and has
  `--hash-only` (M10).
- Large datasets: `pack --append`, `pack --resume` after a crash or Ctrl-C (the manifest is
  checkpointed after every shard), `--workers auto --memory-budget`, `--shard-mb` (M11).
- NumPy loader (`GsxFrameDataset`, `NumpyLoader`) and a JAX helper; the PyTorch loader now
  wraps the NumPy sample path (M12).
- Multi-dataset mixing: `MixtureDataset`, `MixtureSampler` with weights, key mapping,
  padding with masks and per-dataset normalisation (M13).
- Remote streaming: open packed datasets from `s3://`, `gs://` and `https://` through fsspec
  with a sparse on-disk block cache and read-ahead (`remote` extra) (M14).
- VLM auto-labelling: `gripstream label` writes captions, timed steps and a success guess per
  episode to a `labels.json` sidecar with a local Hugging Face model (default Qwen3-VL-4B, runs
  on CPU) or any OpenAI-compatible server; the review dashboard shows them; `gripstream labels`
  lists or selects them; new `label` extra (M15).
- Training examples: a small Diffusion Policy and an ACT-style policy in plain PyTorch
  (`examples/`), and `gripstream.integrations.lerobot.LeRobotAdapter`, which trains LeRobot's
  own policies on packed data; on pusht the diffusion example's loss matches the same run fed
  by LeRobot's loader (`benchmarks/m16_loss_parity.py`) (M16).
- Release tooling: version read from `gripstream/__init__.py`, CI builds the wheel and sdist
  and runs `scripts/smoke_test.py` against the wheel in a clean venv, and a tag-triggered
  workflow attaches them to a GitHub release (PyPI publishing is opt-in) (M17).
- Documentation site (MkDocs): guides, a CLI reference generated from the commands and a
  Python API reference from docstrings, built with `--strict` in CI (M18).

### Changed
- Video decode writes frames into one preallocated array per camera, halving peak memory
  while packing (an ALOHA episode with four 480x640 cameras: 8.9 GB to 4.2 GB).

## 0.1.0

First release (M0 to M8): readers for LeRobot v2/v3, HDF5 (ALOHA, robomimic, mappings),
Zarr, ROS1/ROS2 bags and MCAP, RLDS and video folders; `.gsx` shard format v1 with H.264,
AV1 or FFV1 cameras and zstd low-dim streams; PyTorch loader with `delta_timestamps`, action
chunks and block or chunk shuffle; CLI (`inspect`, `pack`, `info`, `stats`, `verify`,
`bench`, `export`); benchmarks against LeRobot; local review dashboard; rule-based quality
checks.

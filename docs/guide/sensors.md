# Force, touch and sound

Besides cameras, depth and joint data, gripstream has three sensor stream kinds (shard format
v5):

| Kind | Shape | Stored as | Exact? |
|---|---|---|---|
| `wrench` | `(T, 6)`: fx, fy, fz, tx, ty, tz | byte-shuffle + zstd, like state | bit-exact |
| `tactile` | `(T, H, W)` or `(T, H, W, C)` | FFV1 keyframes for uint8 (1 or 3 channels) and uint16 (1 channel), zstd otherwise | bit-exact |
| `audio` | `(T, channels)`, one timestamp per sample | FLAC for int16 (default), Opus when asked, zstd for other dtypes | FLAC and zstd bit-exact |

Each sensor keeps its own timestamps, so a 500 Hz force-torque sensor, a 30 Hz GelSight and a
16 kHz microphone sit next to 10 Hz actions without resampling. Streams are named
`observation.wrench.<name>`, `observation.tactile.<name>` and `observation.audio.<name>`.

## Reading sensors from sources

| Source | Wrench | Tactile | Audio |
|---|---|---|---|
| ROS1 bag, ROS2 MCAP or db3 | `geometry_msgs/WrenchStamped` and `Wrench` | `Image` or `CompressedImage` topics named like tactile, gelsight, digit, taxel or touch | `audio_common_msgs/AudioData` and `AudioDataStamped` (raw PCM); format from the first `AudioInfo` |
| RLDS | 6-vectors (or K 6-vectors per step) named like wrench, force, torque or ft | images or arrays named like tactile, gelsight, digit, taxel or touch | windows of at least 256 samples per step named like audio or mic |
| HDF5 (robomimic, mapping) | as RLDS | as RLDS | as RLDS; a mapping can set `"kind": "audio"` with `"sample_rate"` for a flat track |
| Zarr replay buffer | as RLDS | as RLDS | as RLDS |

Per-step sources need two conversions, which `gripstream.sensors.per_step_sensor` does:

- **K readings per step.** Stanford Kuka multimodal stores 50 force-torque readings per 20 Hz
  step (`ee_forces_continuous`, `(50, 6)`). They are unrolled into one 1 kHz wrench stream,
  reading k of step i at `t_i + k / (K * fps)`.
- **Audio windows.** FuSe stores a 1 s microphone buffer at every 5 Hz step, so each window
  repeats most of the one before. `stitch_windows` finds the hop where consecutive windows
  match sample for sample and stitches them into one track (back to back if they do not
  overlap). The sample rate is the window length when that is a standard rate (1 s windows),
  else hop / step period; pass `RLDSReader(audio_rate=...)` when neither is right. The last
  sample of the first window is at the first step's time.

## Packing

```bash
gripstream pack fuse/ fuse.gsx/ --format rlds --fps 5
gripstream pack bags/ run.gsx/ --audio-codec opus   # smaller audio, lossy
```

Audio chunks hold about one second, so reading a short window decodes little. FLAC is
checked to decode bit-exact chunk by chunk (falling back to zstd otherwise); it only stores
int16 losslessly, so float audio (FuSe's microphone) is stored with zstd. Opus (8, 12, 16, 24
or 48 kHz) is stored at 96 kb/s per channel: 8 times smaller than 48 kHz 16-bit PCM, 2.3
times smaller than raw 16 kHz speech (FLAC: 1.7 times). It is lossy, and perceptual: on LibriSpeech
speech the waveform comes back at about 27 dB signal to noise (median), so it suits
listening and spectrogram features, not bit-exact replay.

Audio timestamps that run at a steady rate are stored as runs (start sample and time), so a
16 kHz track costs a few bytes of timestamps instead of 128 KB per second; uneven stamps are
stored as they are.

The manifest's episode `length` does not count audio samples.

## Loading

Every sensor is sampled at the anchor stream's timestamps like any other stream: the loader
takes the sample nearest to each requested time, so each sensor is within one of its own
sample periods of the anchor frame.

Audio comes as a window instead of one sample: `audio_window` seconds (default one anchor period)
ending at the sample nearest the frame time, as float32 `(samples, channels)` in [-1, 1] (integers
are divided by their full range; unsigned ones have their silence at the middle of it), with
`<name>_is_pad` marking samples before the start of the episode.

Episodes can have different sample rates, for example after a merge of two robots' data. What is
stored stays as recorded, and `GsxDataset.sample_rate(episode, stream)` gives the rate of each. All
windows have the first episode's rate, so they are equally long: audio at another rate (more than 1%
apart) is resampled to it as it is loaded, with a low-pass filter, in 1 to 2 ms for half a second of
stereo.

```python
from gripstream.loader import GsxTorchDataset, make_dataloader

ds = GsxTorchDataset("fuse.gsx", audio_window=1.0)
dl = make_dataloader(ds, batch_size=32)
batch = next(iter(dl))
batch["observation.audio.mic"].shape  # (32, 44100, 1)
batch["observation.wrench.ft"].shape  # (32, 6)
batch["observation.tactile.digit_left"].shape  # (32, 3, 240, 320), like a camera
```

Tactile streams load like cameras (channel axis first by default, uint8 or float in [0, 1]
for uint8 data; other dtypes as float32).

## Reviewing

The dashboard plots wrench streams with the other low-dim streams, shows tactile streams as
videos next to the cameras (uint16 and float frames scaled to their 1st to 99th percentile),
and draws each audio stream as a waveform with a "sound" switch that plays it in step with the
episode clock.

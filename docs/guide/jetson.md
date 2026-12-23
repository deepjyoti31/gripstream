# ARM64 and NVIDIA Jetson

gripstream runs on aarch64 Linux: NVIDIA Jetson boards on the robot, ARM servers and
Graviton-style cloud machines. CI runs the whole CPU test suite on an ARM64 runner, and a pack
made on ARM hashes the same as a pack of the same input made on x86 (see
[same bytes on every machine](#same-bytes-on-every-machine)).

## JetPack 5 (Xavier NX, AGX Xavier, Orin on JetPack 5)

JetPack 5 is Ubuntu 20.04 with Python 3.8. gripstream needs Python 3.10 or newer, so it runs on
a Python that [uv](https://docs.astral.sh/uv/) installs in your home folder. The system Python,
the CUDA libraries in `/usr/local/cuda` and NVIDIA's GStreamer plugins stay as they are.

```bash
sudo apt install -y git curl build-essential   # a C compiler: see the zarr note below
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env                        # or open a new shell

git clone https://github.com/deepjyoti31/gripstream.git && cd gripstream
uv python install 3.10
uv sync --python 3.10 --extra video --extra compress --extra lerobot --extra hdf5 \
    --extra ros --extra hub --extra remote
uv pip install torch --index-url https://download.pytorch.org/whl/cpu   # if you load with PyTorch
uv run --no-sync gripstream system
```

`gripstream system` prints the board, the Jetson Linux (L4T) and JetPack releases, CUDA, the
power mode, memory, the default pack memory budget, which extras import and the video codecs.

Notes:

- Python 3.10 is what the cross-machine check was made with (the same PyAV, FFmpeg and
  zstandard builds as the x86 reference). Newer Pythons work too.
- Do not use `--all-extras` or `--extra torch` on the board: the lock file's aarch64 PyTorch
  is the CUDA 13 server build, which does not run on Jetson GPUs. The CPU wheel above is
  enough for loading and for running the examples on the robot. NVIDIA's GPU wheels for
  JetPack 5 are built for Python 3.8 only; train on the lab machine.
- `--extra zarr` builds numcodecs from source on Python 3.10 (it has no aarch64 wheel for
  that Python); `build-essential` covers it and the build takes a few minutes.
- Everything else installs from aarch64 wheels that run on Ubuntu 20.04's glibc 2.31.

## JetPack 6 (Orin)

JetPack 6 is Ubuntu 22.04 with Python 3.10. The same steps work; `uv sync --python 3.10` uses
the system Python if you prefer it to uv's.

## Memory on 8 GB boards

The CPU and the GPU share the board's memory, and the desktop, the GPU driver and any CUDA
process take a good part of it. On Jetson boards `gripstream pack` therefore plans its
read-ahead (`--workers auto`) within the smaller of half the physical memory and three
quarters of what is free when it starts: about 3.5 GB on an 8 GB Xavier NX. That packs one
large camera episode at a time (an ALOHA episode, four 480x640 cameras and 1100 frames,
decodes to 3.8 GB and peaks at about 4.1 GB while it packs) and reads small episodes ahead
on the other cores. Ordinary machines keep the 60% of RAM default. `--memory-budget` sets
it by hand.

To leave more memory for packing on an 8 GB board:

- run without the desktop: `sudo systemctl isolate multi-user.target` now, or
  `sudo systemctl set-default multi-user.target` for every boot (about 1 GB back);
- keep JetPack's zram swap on (`nvzramconfig`), or add a swap file on NVMe;
- use the full power mode while packing: `sudo nvpmodel -m 8` (20 W, 6 cores on the Xavier
  NX) and `sudo jetson_clocks`.

Datasets, spill files of live recording and the block cache of remote datasets belong on an
NVMe drive rather than the SD card.

## Hardware video (NVENC and NVDEC)

Jetson boards have their own video engines. `gripstream pack` and `gripstream record` use the
encoder through NVIDIA's GStreamer plugins from JetPack (`nvv4l2h264enc`, `nvv4l2h265enc`),
run as a `gst-launch-1.0` child process, so the uv-managed Python needs no GStreamer bindings:

```bash
gripstream system                                   # lists the encoders it found
gripstream pack data/raw -o data/gsx --encoder auto # NVENC on a Jetson, x264 elsewhere
gripstream record data/kitchen_gsx --encoder jetson --camera-fps 30
```

- `--encoder auto` (the default) uses the hardware encoder when the codec is H.264 or H.265
  and the plugins are there, else the CPU; `jetson` insists (and says why it cannot);
  `cpu` never uses it. A stream the hardware encoder fails on is encoded on the CPU instead.
- Shards stay standard H.264 (or H.265 with `--codec h265`): one keyframe with SPS and PPS
  every GOP, no B-frames, the same packet chunks as the CPU encoders write, so any machine
  decodes them. Quality is set with a constant QP equal to `--crf`.
- RGB to YUV conversion stays on the CPU with the same bit-exact swscale path as the CPU
  encoders, so colours match; frames go to the encoder as I420 (1.5 bytes per pixel).
- While recording, cameras are encoded as they arrive: the spill files hold the encoded
  stream instead of raw frames (3 cameras at 640x480 and 30 fps are about 80 MB/s raw, more
  than many SD cards sustain), and packing stores those chunks as they are. If the encoder
  dies mid-episode, the frames it had not returned and the rest of the episode are spilled
  raw and encoded on the CPU when the episode packs; no frame is lost.
- `gripstream.hwvideo.decode_chunk` decodes chunks with NVDEC (`nvv4l2decoder`); it returns
  the same YUV planes as FFmpeg's decoder. Loading still decodes on the CPU (FFmpeg), which
  is fast enough for small frames and needs no child process per chunk.

`benchmarks/jetson_video_check.py` checks all of this on the board: it records 3 synthetic
640x480 cameras at 30 fps for a minute through NVENC and again through x264, and reports
whole-board CPU use, late frames, packing lag, PSNR against the frames that went in, and
whether NVDEC decodes the chunks exactly as FFmpeg does:

```bash
uv run --no-sync python benchmarks/jetson_video_check.py --keep data/video_check_gsx
# on an x86 machine, after copying the folder over:
uv run python benchmarks/jetson_video_check.py --verify data/video_check_gsx
```

The pass conditions are those of M31 in the roadmap: real time with at most 30% CPU, PSNR
of at least 30 dB, and at least 2x less CPU time than x264 for the same recording.

## Same bytes on every machine

A pack's fingerprint (`gripstream info`, `gripstream verify`) hashes the stored bytes, so
packs of the same input on two machines can be compared by fingerprint. For that to hold
across CPUs:

- Source video is converted from YUV to RGB with swscale's bit-exact mode
  (`gripstream.video.to_rgb`). swscale's default SIMD paths round differently on x86 and ARM
  (some pixels come out differently), which used to make the same LeRobot video pack
  differently on a Jetson. The bit-exact path costs about 0.15 ms more per 640x480 frame on
  x86, and its PSNR against the original frames is within 0.2 dB of the default path's.
- Lossless cameras (`--codec ffv1`), low-dim streams (zstd) and depth (FFV1) are then the
  same bytes. H.264 and AV1 packs are not compared by hash: x264's output can differ slightly
  even between two runs on one machine
  ([which sizes](packing.md#same-bytes-every-time)). Compare those by PSNR.
- The libraries that write the bytes must be the same versions (PyAV with its FFmpeg,
  zstandard, numpy); `uv sync` from the lock file gives the same versions on both machines.

## Recording on the robot

`gripstream record` needs `rclpy`, which JetPack 5's ROS 2 builds for the system Python 3.8.
Add `--ros-python python3` and the ROS node runs in that Python while gripstream records in its
own; `--service` with `--systemd-unit` sets it up to start at boot. See
[Running on the robot](recording.md#running-on-the-robot-record-service).

## Checking a board

`benchmarks/jetson_check.py` checks a board against a reference made on x86:

```bash
uv run --no-sync python benchmarks/jetson_check.py
```

It reports the environment, packs synthetic episodes, downloads `lerobot/pusht` and the first
two episodes of `lerobot/aloha_static_coffee` at pinned revisions (about 1.6 GB) into
`data/jetson_check/`, packs each with FFV1 and with the default H.264 settings, and measures
pack time, frames per second, peak memory and loader throughput. The FFV1 fingerprints must
equal those in `benchmarks/results/jetson_reference.json`. It prints PASS or FAIL and writes
`jetson_check.json`; `--synthetic-only` skips the downloads.

When the shard format or the libraries in the lock file change, make a new reference on x86
with `--write-reference` (Python 3.10).

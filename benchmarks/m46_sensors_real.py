"""M46 check: force-torque, tactile and audio streams on real data.

    uv run python benchmarks/m46_sensors_real.py --data-dir ../data/m46

Downloads (cached in `--data-dir`, about 370 MB):

- Stanford Kuka multimodal (Open X-Embodiment RLDS, GCS shard 5): `ee_forces_continuous`,
  50 force-torque readings per 20 Hz step, unrolled to a 1 kHz `wrench` stream
- FuSe (`oier-mees/FuSe` on the Hugging Face Hub, shard 0): two DIGIT tactile sensors and
  their backgrounds (240x320 RGB images, `tactile`) and a 1 s float32 microphone window at
  44.1 kHz per 5 Hz step, stitched into one `audio` track. The shard has no `features.json`
  on the Hub; `benchmarks/fuse_features.json` is used.
- `hf-internal-testing/librispeech_asr_dummy`: 16 kHz speech in FLAC files, decoded to int16,
  for FLAC (bit-exact) and Opus (lossy) audio

For each source the sensor streams (plus state and action) are packed and read back:

- wrench and tactile streams and FLAC/zstd audio must equal the reader's arrays bit for bit,
  timestamps included
- the loader is sampled at random frames: each sensor sample must be the one nearest the
  frame time and within one of its own sample periods of it; audio windows must end there

Results go to `benchmarks/results/m46_sensors_real.json`.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.format import GsxDataset, PackOptions
from gripstream.format.writer import pack
from gripstream.ingest.rlds import RLDSReader
from gripstream.loader import GsxFrameDataset
from gripstream.schema import SENSOR_KINDS, Episode, Stream, StreamKind
from gripstream.sensors import even_times

HERE = Path(__file__).resolve().parent
KUKA = "stanford_kuka_multimodal_dataset_converted_externally_to_rlds"
KUKA_URL = f"https://storage.googleapis.com/gresearch/robotics/{KUKA}/0.1.0/"
KUKA_SHARD = f"{KUKA}-train.tfrecord-00005-of-00256"
FUSE_URL = "https://huggingface.co/datasets/oier-mees/FuSe/resolve/main/"
FUSE_SHARD = "digit_dataset-train.tfrecord-00000-of-01024"
SPEECH_URL = (
    "https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/main/"
    "clean/validation-00000-of-00001.parquet"
)


def fetch(url: str, out: Path) -> Path:
    if out.exists() and out.stat().st_size > 0:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(out)
    return out


def get_kuka(data: Path) -> Path:
    root = data / "kuka" / "0.1.0"
    for name in ("dataset_info.json", "features.json", KUKA_SHARD):
        fetch(KUKA_URL + name, root / name)
    return root


def get_fuse(data: Path) -> Path:
    root = data / "fuse" / "1.0.0"
    fetch(FUSE_URL + "dataset_info.json", root / "dataset_info.json")
    fetch(FUSE_URL + FUSE_SHARD, root / FUSE_SHARD)
    feats = root / "features.json"
    if not feats.exists():
        shutil.copy(HERE / "fuse_features.json", feats)
    return root


def keep(ep: Episode, kinds: tuple[StreamKind, ...]) -> Episode:
    streams = {n: s for n, s in ep.streams.items() if s.kind in kinds}
    return Episode(ep.index, streams, ep.task, ep.metadata)


def check_round_trip(eps: list[Episode], out: Path) -> dict[str, Any]:
    """Every stream of every episode bit-exact (data, dtype and timestamps)."""
    ds = GsxDataset(out)
    bad: list[str] = []
    for pos, ep in enumerate(eps):
        for name, s in ep.streams.items():
            got = ds.read(pos, name)
            if got.dtype != s.data.dtype or not np.array_equal(got, s.data):
                bad.append(f"{pos}:{name} data")
            if not np.array_equal(ds.timestamps(pos, name), s.timestamps):
                bad.append(f"{pos}:{name} timestamps")
    sizes: dict[str, int] = {}
    raw: dict[str, int] = {}
    for pos, ep in enumerate(eps):
        footer = ds._episode_footer(pos)["streams"]
        for name, s in ep.streams.items():
            raw[name] = raw.get(name, 0) + s.data.nbytes
            sizes[name] = sizes.get(name, 0) + sum(int(c[1]) for c in footer[name]["chunks"])
    codecs = {n: m.get("codec") for n, m in ds._episode_footer(0)["streams"].items()}
    return {
        "bit_exact": not bad,
        "mismatches": bad,
        "streams": {
            n: {
                "kind": ds.manifest["streams"][n]["kind"],
                "codec": codecs.get(n),
                "raw_bytes": raw[n],
                "stored_bytes": sizes[n],
                "ratio": round(raw[n] / max(sizes[n], 1), 2),
            }
            for n in raw
        },
    }


def check_alignment(out: Path, samples: int, audio_window: float) -> dict[str, Any]:
    """Loader samples against the nearest stored sample, per sensor stream."""
    fd = GsxFrameDataset(
        out, anchor="action", image_dtype="uint8", image_layout="hwc", audio_window=audio_window
    )
    ds = fd.ds
    meta = ds.manifest["streams"]
    sensors = [n for n in fd.streams if StreamKind(meta[n]["kind"]) in SENSOR_KINDS]
    rng = np.random.default_rng(0)
    picks = rng.choice(len(fd), size=min(samples, len(fd)), replace=False)
    worst: dict[str, float] = {n: 0.0 for n in sensors}
    period: dict[str, float] = {}
    wrong: list[str] = []
    for i in picks:
        item = fd[int(i)]
        ep = int(fd.index.episodes[fd.index.locate_piece(int(i))[0]])
        t = float(item["timestamp"])
        for n in sensors:
            ts = ds.timestamps(ep, n)
            period.setdefault(n, float(np.median(np.diff(ts))))
            j = int(np.argmin(np.abs(ts - t)))
            err = abs(float(ts[j]) - t)
            worst[n] = max(worst[n], err)
            if StreamKind(meta[n]["kind"]) is StreamKind.AUDIO:
                w = item[n].shape[0]
                want = ds.read(ep, n, max(0, j + 1 - w), j + 1)
                got = item[n][w - want.shape[0] :]
                scale = 1.0
                if np.issubdtype(want.dtype, np.integer):
                    scale = float(np.iinfo(want.dtype).max)
                ok = np.allclose(got * scale, want, atol=1e-3 * max(scale, 1.0))
            else:
                want = ds.read(ep, n, j, j + 1)[0]
                ok = np.array_equal(np.asarray(item[n]).reshape(want.shape), want)
            if not ok:
                wrong.append(f"item {int(i)} {n}")
    return {
        "samples": int(len(picks)),
        "wrong_sample": wrong[:10],
        "streams": {
            n: {
                "sample_period_s": period.get(n),
                "worst_error_s": worst[n],
                "within_one_period": worst[n] <= period.get(n, 0.0) + 1e-9,
            }
            for n in sensors
        },
    }


def run_rlds(
    name: str, root: Path, fps: float, episodes: list[int], work: Path, window: float
) -> dict[str, Any]:
    r = RLDSReader(root, fps=fps)
    t = time.perf_counter()
    kinds = (StreamKind.STATE, StreamKind.ACTION, *SENSOR_KINDS)
    eps = [keep(r.read_episode(i), kinds) for i in episodes if i < r.num_episodes]
    read_s = time.perf_counter() - t
    out = work / f"{name}.gsx"
    shutil.rmtree(out, ignore_errors=True)
    t = time.perf_counter()
    pack(eps, out)
    pack_s = time.perf_counter() - t
    res = check_round_trip(eps, out)
    res.update(
        {
            "episodes": [e.index for e in eps],
            "read_s": round(read_s, 2),
            "pack_s": round(pack_s, 2),
            "shapes": {n: list(s.data.shape) for n, s in eps[0].streams.items()},
            "sample_rates": eps[0].metadata.get("sample_rates", {}),
            "alignment": check_alignment(out, 200, window),
        }
    )
    return res


def decode_flac(data: bytes) -> tuple[np.ndarray, int]:
    import av

    with av.open(io.BytesIO(data)) as c:
        s = c.streams.audio[0]
        rate = int(s.rate)
        frames = [f.to_ndarray() for f in c.decode(s)]
    arr = np.concatenate(frames, axis=1).T  # (samples, channels), s16 or s16p
    return np.ascontiguousarray(arr.astype(np.int16)), rate


def run_speech(data: Path, work: Path, count: int) -> dict[str, Any]:
    import pyarrow.parquet as pq

    path = fetch(SPEECH_URL, data / "speech" / "librispeech_dummy.parquet")
    table = pq.read_table(path).to_pylist()[:count]
    eps: list[Episode] = []
    for i, row in enumerate(table):
        pcm, rate = decode_flac(row["audio"]["bytes"])
        ts = even_times(pcm.shape[0], rate)
        s = Stream("observation.audio.mic", StreamKind.AUDIO, pcm, ts)
        eps.append(Episode(i, {s.name: s}, task=str(row.get("text", ""))[:60]))
    res: dict[str, Any] = {"utterances": len(eps), "seconds": 0.0}
    n_samples = sum(e.streams["observation.audio.mic"].data.shape[0] for e in eps)
    res["seconds"] = round(n_samples / 16000, 1)
    for codec in ("flac", "opus"):
        out = work / f"speech_{codec}.gsx"
        shutil.rmtree(out, ignore_errors=True)
        pack(eps, out, PackOptions(audio_codec=codec))
        if codec == "flac":
            res["flac"] = check_round_trip(eps, out)
            continue
        ds = GsxDataset(out)
        snrs = []
        stored = 0
        for pos, ep in enumerate(eps):
            src = ep.streams["observation.audio.mic"].data.astype(np.float64)
            got = ds.read(pos, "observation.audio.mic").astype(np.float64)
            err = got - src
            snrs.append(10 * np.log10(np.mean(src**2) / max(np.mean(err**2), 1e-12)))
            stored += sum(
                int(c[1]) for c in ds._episode_footer(pos)["streams"][ep_name(ep)]["chunks"]
            )
        raw = sum(e.streams["observation.audio.mic"].data.nbytes for e in eps)
        res["opus"] = {
            "snr_db_median": round(float(np.median(snrs)), 1),
            "snr_db_min": round(float(np.min(snrs)), 1),
            "raw_bytes": raw,
            "stored_bytes": stored,
            "ratio": round(raw / stored, 2),
        }
    return res


def ep_name(ep: Episode) -> str:
    return next(iter(ep.streams))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=Path("../data/m46"))
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/m46_work"))
    ap.add_argument("--out", type=Path, default=HERE / "results" / "m46_sensors_real.json")
    args = ap.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    results["kuka_wrench"] = run_rlds(
        "kuka", get_kuka(args.data_dir), 20.0, list(range(5)), args.work_dir, 0.05
    )
    print("kuka done", results["kuka_wrench"]["bit_exact"])
    results["fuse_tactile_audio"] = run_rlds(
        "fuse", get_fuse(args.data_dir), 5.0, [0, 1, 2, 13, 15, 16], args.work_dir, 1.0
    )
    print("fuse done", results["fuse_tactile_audio"]["bit_exact"])
    results["speech_audio"] = run_speech(args.data_dir, args.work_dir, 20)
    print("speech done", results["speech_audio"]["flac"]["bit_exact"])
    ok = (
        results["kuka_wrench"]["bit_exact"]
        and results["fuse_tactile_audio"]["bit_exact"]
        and results["speech_audio"]["flac"]["bit_exact"]
        and all(
            s["within_one_period"]
            for k in ("kuka_wrench", "fuse_tactile_audio")
            for s in results[k]["alignment"]["streams"].values()
        )
        and not any(
            results[k]["alignment"]["wrong_sample"] for k in ("kuka_wrench", "fuse_tactile_audio")
        )
    )
    results["passed"] = bool(ok)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1, default=float))
    print(json.dumps(results, indent=1, default=float)[:4000])
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

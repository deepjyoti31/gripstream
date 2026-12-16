"""M42 check: distributed packing of Open X-Embodiment datasets straight from the public bucket.

    uv run python benchmarks/oxe_pack.py --work /tmp/oxe --procs 4

Every dataset is read from `gs://gresearch/robotics/<name>` (anonymous, through gcsfs) by
the workers themselves; nothing is downloaded up front. The script runs four checks:

1. pack: each dataset in `--datasets` (first `--max-episodes` episodes, or all of a small
   dataset) is packed with `--distributed local --procs N` (H.264 cameras) and reported with
   episodes, frames, source bytes, packed bytes, wall time and throughput;
2. speedup: one dataset packed by 1 worker and by N workers, each worker with one encoder
   thread, so the ratio measures how packing scales with workers (target: 4 workers at
   least 3x faster than 1), plus the plain single-process pack (all threads) for reference;
3. fingerprint: the same episodes packed losslessly (FFV1) by one process and by N workers;
   the fingerprints must match;
4. kill: the N-worker FFV1 pack again, with one worker killed (SIGKILL) while it packs a
   unit; exactly one unit may be redone and the fingerprint must still match.

Results go to `benchmarks/results/oxe_pack.json`. The full OXE run (about 60 datasets and
several TB) is meant for a bigger machine or a cluster: pass `--datasets` and
`--max-episodes 0` (all) there, with `--distributed slurm` or `ray` on the CLI.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import threading
import time
from pathlib import Path
from typing import Any

from gripstream.format import PackOptions
from gripstream.format import distributed as dist
from gripstream.format.writer import human_bytes, pack_reader
from gripstream.ingest import open_dataset

HERE = Path(__file__).resolve().parent
BUCKET = "gs://gresearch/robotics"
DATASETS = [
    "austin_buds_dataset_converted_externally_to_rlds",
    "austin_sailor_dataset_converted_externally_to_rlds",
    "berkeley_cable_routing",
    "columbia_cairlab_pusht_real",
    "dlr_edan_shared_control_converted_externally_to_rlds",
    "viola",
    "stanford_hydra_dataset_converted_externally_to_rlds",
    "jaco_play",
    "ucsd_kitchen_dataset_converted_externally_to_rlds",
    "berkeley_fanuc_manipulation",
    "toto",
    "asu_table_top_converted_externally_to_rlds",
    "tokyo_u_lsmo_converted_externally_to_rlds",
    "ucsd_pick_and_place_dataset_converted_externally_to_rlds",
]


def source_bytes(reader: Any, n: int) -> int:
    """Bytes of the TFRecord records of the first `n` episodes (what the workers read)."""
    total = 0
    for i in range(n):
        f, k = reader._locate(i)
        total += reader._index_remote(f)[k][1]
    return total


def pack_one(
    name: str, work: Path, procs: int, max_episodes: int, opts: PackOptions, **kw: Any
) -> dict[str, Any]:
    url = f"{BUCKET}/{name}"
    reader = open_dataset(url, "rlds")
    n = reader.num_episodes if max_episodes <= 0 else min(max_episodes, reader.num_episodes)
    out = work / name
    t0 = time.perf_counter()
    m = dist.pack_distributed(
        dist.SourceSpec(url, "rlds"),
        out,
        opts,
        workers=procs,
        positions=range(n),
        reader=reader,
        **kw,
    )
    secs = time.perf_counter() - t0
    src = source_bytes(reader, n)
    step = m["lineage"][-1]["distributed"]
    res = {
        "dataset": name,
        "episodes": m["num_episodes"],
        "of_episodes": reader.num_episodes,
        "frames": m["num_frames"],
        "streams": {k: [v["kind"], v["shape"]] for k, v in m["streams"].items()},
        "source_bytes": src,
        "packed_bytes": m["total_bytes"],
        "ratio": round(src / max(1, m["total_bytes"]), 2),
        "seconds": round(secs, 1),
        "episodes_per_s": round(m["num_episodes"] / secs, 3),
        "frames_per_s": round(m["num_frames"] / secs, 1),
        "source_mb_per_s": round(src / 1e6 / secs, 1),
        "units": step["units"],
        "lost_units": step["lost_units"],
        "fingerprint": m["fingerprint"],
    }
    print(
        f"{name}: {res['episodes']}/{res['of_episodes']} eps, {res['frames']} frames, "
        f"{human_bytes(src)} -> {human_bytes(m['total_bytes'])} in {secs:.1f} s "
        f"({res['frames_per_s']} frames/s)",
        flush=True,
    )
    return res


def _cpu_seconds() -> float:
    import resource

    ch = resource.getrusage(resource.RUSAGE_CHILDREN)
    me = resource.getrusage(resource.RUSAGE_SELF)
    return ch.ru_utime + ch.ru_stime + me.ru_utime + me.ru_stime


def speedup(name: str, work: Path, procs: int, episodes: int) -> dict[str, Any]:
    """1 worker against `procs` workers, each on one encoder thread. With read-ahead 0 a
    worker is one core (read, then encode); with read-ahead 1 it overlaps reading and
    encoding and uses more than one core, so on a machine with `procs` cores the ratio is
    capped below `procs`."""
    url = f"{BUCKET}/{name}"
    reader = open_dataset(url, "rlds")
    opts = PackOptions()
    runs: dict[str, Any] = {}
    for ahead in (0, 1):
        for w in (1, procs):
            out = work / f"speed_{w}"
            t0, c0 = time.perf_counter(), _cpu_seconds()
            dist.pack_distributed(
                dist.SourceSpec(url, "rlds"),
                out,
                opts,
                workers=w,
                positions=range(episodes),
                unit_episodes=max(1, episodes // (6 * procs)),
                threads_per_worker=1,
                read_ahead=ahead,
                reader=reader,
            )
            secs, cpu = time.perf_counter() - t0, _cpu_seconds() - c0
            shutil.rmtree(out)
            runs[f"read_ahead_{ahead}_workers_{w}"] = {
                "seconds": round(secs, 1),
                "cores_busy": round(cpu / secs, 2),
            }
            print(
                f"speedup: {w} worker(s), 1 thread, read-ahead {ahead}: {secs:.1f} s, "
                f"{cpu / secs:.2f} cores busy",
                flush=True,
            )
    t0 = time.perf_counter()
    pack_reader(reader, work / "speed_single", opts, positions=range(episodes), source=url)
    single = time.perf_counter() - t0
    shutil.rmtree(work / "speed_single")
    print(f"speedup: single-process pack (all threads): {single:.1f} s", flush=True)
    best = runs[f"read_ahead_1_workers_{procs}"]["seconds"]
    return {
        "dataset": name,
        "episodes": episodes,
        "runs": runs,
        "speedup_one_core_workers": round(
            runs["read_ahead_0_workers_1"]["seconds"]
            / runs[f"read_ahead_0_workers_{procs}"]["seconds"],
            2,
        ),
        "speedup_with_read_ahead": round(runs["read_ahead_1_workers_1"]["seconds"] / best, 2),
        "seconds_single_process_all_threads": round(single, 1),
        "speedup_vs_single_process": round(single / best, 2),
    }


def fingerprint_and_kill(name: str, work: Path, procs: int, episodes: int) -> dict[str, Any]:
    url = f"{BUCKET}/{name}"
    reader = open_dataset(url, "rlds")
    opts = PackOptions(codec="ffv1", profile="random_access")
    t0 = time.perf_counter()
    single = pack_reader(reader, work / "fp_single", opts, positions=range(episodes), source=url)
    t_single = time.perf_counter() - t0
    spec = dist.SourceSpec(url, "rlds")
    unit = max(1, episodes // (2 * procs))
    t0 = time.perf_counter()
    m = dist.pack_distributed(
        spec, work / "fp_dist", opts, workers=procs, positions=range(episodes),
        unit_episodes=unit, reader=reader,
    )  # fmt: skip
    t_dist = time.perf_counter() - t0
    print(
        f"fingerprint: single {single['fingerprint'][:12]} ({t_single:.1f} s), "
        f"{procs} workers {m['fingerprint'][:12]} ({t_dist:.1f} s)",
        flush=True,
    )
    # kill one worker in the middle of a unit
    out = work / "kill"
    dist.create_plan(
        spec, out, opts, workers=procs, positions=range(episodes), unit_episodes=unit,
        threads_per_worker=max(1, (os.cpu_count() or 1) // procs), reader=reader,
    )  # fmt: skip
    result: dict[str, Any] = {}
    th = threading.Thread(target=lambda: result.update(dist.run_local(out, procs)))
    th.start()
    killed = None
    deadline = time.time() + 600
    while killed is None and time.time() < deadline and th.is_alive():
        claims = sorted((dist.plan_dir(out) / "claims").glob("u*.json"))
        # wait until a unit has run a while (a few seconds), then kill its worker
        for c in claims:
            try:
                info = json.loads(c.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            if time.time() - info["time"] > 3:
                os.kill(int(info["pid"]), signal.SIGKILL)
                killed = {"unit": int(c.stem[1:]), "pid": int(info["pid"])}
                break
        time.sleep(0.2)
    th.join()
    km = dist.merge(out)
    step = km["lineage"][-1]["distributed"]
    print(
        f"kill: killed worker {killed}, {step['attempts']} attempts for {step['units']} "
        f"units, fingerprint {km['fingerprint'][:12]}",
        flush=True,
    )
    return {
        "dataset": name,
        "episodes": episodes,
        "codec": "ffv1",
        "single_fingerprint": single["fingerprint"],
        "distributed_fingerprint": m["fingerprint"],
        "fingerprints_match": single["fingerprint"] == m["fingerprint"],
        "seconds_single": round(t_single, 1),
        "seconds_distributed": round(t_dist, 1),
        "killed": killed,
        "units": step["units"],
        "attempts": step["attempts"],
        "lost_units": step["lost_units"],
        "worker_deaths": result.get("worker_deaths"),
        "kill_fingerprint_matches": km["fingerprint"] == single["fingerprint"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", type=Path, default=Path("/tmp/oxe_pack"))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--max-episodes", type=int, default=24, help="0: whole datasets")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--speed-dataset", default="austin_buds_dataset_converted_externally_to_rlds")
    ap.add_argument("--speed-episodes", type=int, default=50)
    ap.add_argument("--fp-dataset", default="ucsd_kitchen_dataset_converted_externally_to_rlds")
    ap.add_argument("--fp-episodes", type=int, default=24)
    ap.add_argument("--skip", default="", help="comma list of: pack,speedup,fingerprint")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "oxe_pack.json")
    args = ap.parse_args()
    skip = set(filter(None, args.skip.split(",")))
    args.work.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"procs": args.procs, "cpus": os.cpu_count()}
    if args.out.exists():
        results.update(json.loads(args.out.read_text()))

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))

    if "speedup" not in skip:
        results["speedup"] = speedup(args.speed_dataset, args.work, args.procs, args.speed_episodes)
        save()
    if "fingerprint" not in skip:
        results["fingerprint"] = fingerprint_and_kill(
            args.fp_dataset, args.work / "fp", args.procs, args.fp_episodes
        )
        shutil.rmtree(args.work / "fp", ignore_errors=True)
        save()
    if "pack" not in skip:
        packs = {r["dataset"]: r for r in results.get("datasets", [])}
        for name in filter(None, args.datasets.split(",")):
            if name in packs and "error" not in packs[name]:
                continue
            try:
                packs[name] = pack_one(
                    name, args.work, args.procs, args.max_episodes, PackOptions()
                )
            except Exception as e:  # report and go on with the others
                print(f"{name}: FAILED {type(e).__name__}: {e}", flush=True)
                packs[name] = {"dataset": name, "error": f"{type(e).__name__}: {e}"}
            shutil.rmtree(args.work / name, ignore_errors=True)
            results["datasets"] = list(packs.values())
            save()
        ok = [r for r in packs.values() if "error" not in r]
        results["summary"] = {
            "datasets_packed": len(ok),
            "episodes": sum(r["episodes"] for r in ok),
            "frames": sum(r["frames"] for r in ok),
            "source_bytes": sum(r["source_bytes"] for r in ok),
            "packed_bytes": sum(r["packed_bytes"] for r in ok),
            "seconds": round(sum(r["seconds"] for r in ok), 1),
        }
        save()
    print(json.dumps({k: v for k, v in results.items() if k != "datasets"}, indent=1))


if __name__ == "__main__":
    main()

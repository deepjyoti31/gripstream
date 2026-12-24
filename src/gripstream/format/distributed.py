"""Distributed packing: split a source into work units, pack them on many workers, merge.

    gripstream pack gs://gresearch/robotics/bridge/0.1.0 -o data/bridge --distributed local
    gripstream pack /data/aloha -o /shared/aloha_gsx --distributed slurm --procs 64
    gripstream pack s3://lab/rlds/so101/1.0.0 -o /shared/so101 --distributed ray --procs 32

How it works. The coordinator writes a plan into `<out>/.gripstream-pack/plan.json`: the
source (path or URL, format and reader settings), the pack options, the episode positions cut
into contiguous work units (whole TFRecord files for RLDS), and the settings that the first
episode decides for the whole dataset (stream table, depth units and steps; see
`DatasetWriter.prepare`). Workers are plain processes that share the output folder (one
machine, or a shared file system such as NFS or Lustre on a cluster). Each one loops:

1. claim the next unit by creating `claims/uNNNNN.json` exclusively (a claim left by a dead
   process on the same host, or one whose heartbeat stopped `stale_s` ago, is taken over);
2. pack the unit's episodes, reading straight from the source (local disk, or object storage
   and HTTP(S) through fsspec), into an attempt folder `units/uNNNNN.<token>/`;
3. commit by renaming the attempt folder to `units/uNNNNN/` (atomic; if another worker got
   there first the attempt is dropped), log the result in `events.jsonl` and drop the claim.

Killing a worker therefore loses only its open unit: the attempt folder is discarded and the
unit is claimed again. A unit that fails `max_attempts` times is left for the user (the merge
reports it), and gets as many attempts again when the pack is resumed. When every unit is
committed, `merge` moves the unit shards into `<out>/shards/` in unit order, writes one manifest
with episodes in source order, recomputes norm stats over all episodes and removes the plan
folder. Episodes are encoded exactly as a single-process pack encodes them, so the dataset
fingerprint is the same (with H.265 only if all workers run on one type of CPU: its chunks name
the CPU features used). Shard boundaries differ: each unit's last shard ends where the unit ends.

Backends: "local" starts worker subprocesses on this machine and restarts any that die;
"slurm" writes and submits an sbatch array job (one task per worker) and a merge job that runs
after it; "ray" runs the workers as Ray tasks (with retries) on a Ray cluster and merges on the
driver. Any other scheduler can run `python -m gripstream.format.distributed worker <out>` on
as many machines as it likes and `... merge <out>` at the end.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gripstream.format.writer import (
    DatasetWriter,
    PackOptions,
    clear_dataset,
    pack_episodes,
)
from gripstream.frames import FrameCountError

PLAN_DIR = ".gripstream-pack"
PLAN_KIND = "gripstream-distributed-pack"
PLAN_VERSION = 1
BACKENDS = ("local", "slurm", "ray")
MAX_ATTEMPTS = 3
HEARTBEAT_S = 10.0
STALE_S = 120.0
FAULT_ENV = "GRIPSTREAM_PACK_FAULT"  # tests: "unit=3,after=1" kills the first attempt of unit 3


@dataclass
class SourceSpec:
    """How every worker opens the source: what `gripstream pack` takes on its command line."""

    source: str
    fmt: str = "auto"
    layout: str = "auto"
    mapping: str | None = None
    fps: float | None = None

    def open(self) -> Any:
        from gripstream.ingest import open_source

        return open_source(self.source, self.fmt, self.layout, self.mapping, self.fps)

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> SourceSpec:
        return cls(**d)


def options_to_json(opts: PackOptions) -> dict[str, Any]:
    d = dataclasses.asdict(opts)
    d["renditions"] = list(opts.renditions)
    del d["copy_video"]  # never set here, and plans of older versions do not have it
    return d


def options_from_json(d: dict[str, Any]) -> PackOptions:
    d = dict(d)
    d["renditions"] = tuple(d.get("renditions", ()))
    return PackOptions(**d)


# -- layout of the plan folder ---------------------------------------------------------------


def plan_dir(out: str | Path) -> Path:
    return Path(out) / PLAN_DIR


def _unit_name(u: int) -> str:
    return f"u{u:05d}"


def _unit_dir(out: str | Path, u: int) -> Path:
    return plan_dir(out) / "units" / _unit_name(u)


def _claim_path(out: str | Path, u: int) -> Path:
    return plan_dir(out) / "claims" / f"{_unit_name(u)}.json"


def load_plan(out: str | Path) -> dict[str, Any]:
    path = plan_dir(out) / "plan.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: no distributed pack is set up in {out}")
    plan: dict[str, Any] = json.loads(path.read_text())
    if plan.get("kind") != PLAN_KIND:
        raise ValueError(f"{path}: not a distributed pack plan")
    if int(plan.get("version", 0)) > PLAN_VERSION:
        raise ValueError(f"{path}: plan version {plan['version']} is newer than this gripstream")
    return plan


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def unit_positions(plan: dict[str, Any], u: int) -> list[int]:
    a, b = plan["units"][u]
    return [int(p) for p in plan["positions"][a:b]]


def is_done(out: str | Path, u: int) -> bool:
    return (_unit_dir(out, u) / "manifest.json").exists()


def _log(out: str | Path, event: str, **fields: Any) -> None:
    line = json.dumps({"event": event, "time": time.time(), **fields}) + "\n"
    fd = os.open(plan_dir(out) / "events.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line.encode())  # one write per line: O_APPEND keeps lines whole
    finally:
        os.close(fd)


def read_events(out: str | Path) -> list[dict[str, Any]]:
    path = plan_dir(out) / "events.jsonl"
    if not path.exists():
        return []
    events = []
    for line in path.read_text().splitlines():
        with contextlib.suppress(json.JSONDecodeError):  # a line cut by a crash
            events.append(json.loads(line))
    return events


# -- planning --------------------------------------------------------------------------------


def default_unit_episodes(num_episodes: int, workers: int) -> int:
    """About four units per worker, so a slow or lost unit costs little."""
    return max(1, math.ceil(num_episodes / max(1, 4 * workers)))


def plan_units(
    positions: Sequence[int], unit_episodes: int, boundaries: Sequence[int] | None = None
) -> list[tuple[int, int]]:
    """Cut `positions` into contiguous units of about `unit_episodes` episodes, as index
    ranges into `positions`. With `boundaries` (positions where a source file starts), a unit
    that has at least half its size ends early at a file boundary, so most units read whole
    files; a big file is still split, since every episode is its own ranged read."""
    n = len(positions)
    if n == 0:
        return []
    per = max(1, int(unit_episodes))
    starts = {int(b) for b in boundaries or ()}
    units: list[tuple[int, int]] = []
    a = 0
    for i in range(1, n + 1):
        size = i - a
        at_file = i < n and int(positions[i]) in starts
        if i == n or size >= per or (at_file and 2 * size >= per):
            units.append((a, i))
            a = i
    return units


def create_plan(
    spec: SourceSpec,
    out: str | Path,
    options: PackOptions | None = None,
    *,
    workers: int = 4,
    backend: str = "local",
    positions: Sequence[int] | None = None,
    unit_episodes: int | None = None,
    read_ahead: int = 1,
    threads_per_worker: int | None = None,
    reader: Any = None,
    on_replace: Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    """Set up a fresh distributed pack in `out` (an old dataset there is replaced, and
    `on_replace` called, as in `pack_reader`)."""
    out = Path(out)
    opts = options or PackOptions()
    if opts.copy_video:
        raise ValueError("copying video takes no workers: pack without distributing it")
    reader = reader if reader is not None else spec.open()
    todo = list(range(reader.num_episodes)) if positions is None else [int(p) for p in positions]
    if not todo:
        raise ValueError(f"{spec.source}: no episodes to pack")
    # a fresh pack replaces whatever was in the folder
    shutil.rmtree(plan_dir(out), ignore_errors=True)
    clear_dataset(out, on_replace)
    pdir = plan_dir(out)
    for sub in ("units", "claims"):
        (pdir / sub).mkdir(parents=True, exist_ok=True)
    probe = DatasetWriter(pdir / "probe", opts, reader.name)
    probe.source_format = getattr(reader, "format_name", None)
    try:
        prepared = probe.prepare(reader.open_episode(todo[0]))
    except FrameCountError:  # a damaged video: see `pack_episodes`
        prepared = probe.prepare(reader.read_episode(todo[0]))
    shutil.rmtree(pdir / "probe", ignore_errors=True)
    hint = getattr(reader, "unit_boundaries", None)
    boundaries = hint() if callable(hint) else None
    per = unit_episodes or default_unit_episodes(len(todo), workers)
    units = plan_units(todo, per, boundaries)
    plan = {
        "kind": PLAN_KIND,
        "version": PLAN_VERSION,
        "created": time.time(),
        "source": spec.to_json(),
        "name": reader.name,
        "source_format": getattr(reader, "format_name", None),
        "options": options_to_json(opts),
        "prepared": prepared,
        "positions": todo,
        "units": [list(u) for u in units],
        "backend": backend,
        "workers": int(workers),
        "read_ahead": int(read_ahead),
        "threads_per_worker": threads_per_worker,
        "max_attempts": MAX_ATTEMPTS,
    }
    _write_json(pdir / "plan.json", plan)
    return plan


# -- claims ----------------------------------------------------------------------------------


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _claim_stale(path: Path, stale_s: float) -> bool:
    try:
        info = json.loads(path.read_text())
        age = time.time() - path.stat().st_mtime
    except (FileNotFoundError, json.JSONDecodeError):
        return False  # gone, or being written right now
    if info.get("host") == socket.gethostname() and not _pid_alive(int(info.get("pid", 0))):
        return True
    return age > stale_s


def _release(path: Path) -> bool:
    """Take a claim file away atomically (only one caller wins)."""
    try:
        os.replace(path, path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.released"))
    except FileNotFoundError:
        return False
    return True


def release_claims(out: str | Path, pid: int, host: str | None = None) -> list[int]:
    """Drop the claims held by process `pid` (on `host`, default this one); returns units."""
    host = host or socket.gethostname()
    freed = []
    for path in sorted((plan_dir(out) / "claims").glob("u*.json")):
        try:
            info = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        if info.get("host") == host and int(info.get("pid", -1)) == pid and _release(path):
            freed.append(int(path.stem[1:]))
    return freed


def _attempts(out: str | Path) -> dict[int, int]:
    """How often each unit was started since the pack was last resumed. Resuming gives units that
    were given up on their attempts back: what stopped them (a full disk, a source that was
    offline, workers that were stopped) may have been put right."""
    counts: dict[int, int] = {}
    for e in read_events(out):
        if e.get("event") == "resume":
            counts.clear()
        elif e.get("event") == "start":
            counts[int(e["unit"])] = counts.get(int(e["unit"]), 0) + 1
    return counts


def _starts(out: str | Path) -> list[dict[str, Any]]:
    """Every start of a unit, those from before a resume included."""
    return [e for e in read_events(out) if e.get("event") == "start"]


def claim_next(
    out: str | Path, plan: dict[str, Any], token: str, worker: str, stale_s: float = STALE_S
) -> int | None:
    """Claim the first unit that is neither done, claimed by a live worker, nor given up on."""
    attempts = _attempts(out)
    limit = int(plan.get("max_attempts", MAX_ATTEMPTS))
    record = {"host": socket.gethostname(), "pid": os.getpid(), "worker": worker, "token": token}
    for u in range(len(plan["units"])):
        if is_done(out, u) or attempts.get(u, 0) >= limit:
            continue
        path = _claim_path(out, u)
        for _ in range(2):
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                if _claim_stale(path, stale_s) and _release(path):
                    continue  # the holder is gone: try once more
                break
            with os.fdopen(fd, "w") as f:
                json.dump({**record, "time": time.time()}, f)
            if is_done(out, u):  # finished between the check and the claim
                _release(path)
                break
            return u
    return None


@contextlib.contextmanager
def _heartbeat(path: Path, every: float) -> Iterator[None]:
    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(every):
            with contextlib.suppress(FileNotFoundError):
                os.utime(path)

    t = threading.Thread(target=beat, name="gs-heartbeat", daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join()


# -- workers ---------------------------------------------------------------------------------


def _fault(u: int, done: int, out: str | Path) -> None:
    """Test hook: `GRIPSTREAM_PACK_FAULT="unit=3,after=1"` kills this process during the first
    attempt at unit 3 once it has added one episode, as a crashed or preempted worker would."""
    spec = os.environ.get(FAULT_ENV)
    if not spec:
        return
    kv = dict(part.split("=", 1) for part in spec.split(",") if "=" in part)
    if int(kv.get("unit", -1)) == u and int(kv.get("after", 0)) == done:
        if sum(int(e["unit"]) == u for e in _starts(out)) <= 1:
            os.kill(os.getpid(), signal.SIGKILL)


def _threads() -> int:
    try:
        return len(os.sched_getaffinity(0))  # what Slurm or a container actually gives us
    except AttributeError:  # pragma: no cover - macOS
        return os.cpu_count() or 1


def pack_unit(
    out: str | Path,
    plan: dict[str, Any],
    u: int,
    reader: Any,
    token: str,
    worker: str,
) -> int:
    """Pack one unit into an attempt folder and commit it. Returns episodes packed (0 if
    another worker committed the unit first)."""
    opts = options_from_json(plan["options"])
    opts.workers = plan.get("threads_per_worker") or _threads()
    attempt = plan_dir(out) / "units" / f"{_unit_name(u)}.{token}"
    shutil.rmtree(attempt, ignore_errors=True)
    w = DatasetWriter(attempt, opts, plan["name"])
    w.source_format = plan.get("source_format")
    w.source = plan["source"]["source"]
    w.preset(plan["prepared"])
    todo = unit_positions(plan, u)
    ahead = max(0, int(plan.get("read_ahead", 1)))
    try:
        pack_episodes(w, reader, todo, ahead, after=lambda i, _: _fault(u, i + 1, out))
        w.close()
    except BaseException:
        w.abort()
        shutil.rmtree(attempt, ignore_errors=True)
        raise
    try:
        os.rename(attempt, _unit_dir(out, u))
    except OSError:  # another worker committed this unit first (it was thought lost)
        shutil.rmtree(attempt, ignore_errors=True)
        return 0
    return len(todo)


def run_worker(
    out: str | Path,
    *,
    worker_id: str | None = None,
    heartbeat_s: float = HEARTBEAT_S,
    stale_s: float = STALE_S,
    max_units: int | None = None,
    on_unit: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Claim and pack units until none are left. Returns counts of units packed and failed.

    A unit that raises is logged with its error and released so that another attempt can
    run (up to the plan's `max_attempts`); the worker goes on with the next unit.
    """
    plan = load_plan(out)
    worker = worker_id or f"{socket.gethostname()}:{os.getpid()}"
    reader = None
    packed = failed = 0
    while max_units is None or packed + failed < max_units:
        token = uuid.uuid4().hex[:12]
        u = claim_next(out, plan, token, worker, stale_s)
        if u is None:
            break
        claim = _claim_path(out, u)
        base = {"unit": u, "worker": worker, "host": socket.gethostname(), "pid": os.getpid()}
        _log(out, "start", **base)
        t0 = time.perf_counter()
        try:
            if reader is None:
                reader = SourceSpec.from_json(plan["source"]).open()
            with _heartbeat(claim, heartbeat_s):
                n = pack_unit(out, plan, u, reader, token, worker)
        except Exception as e:
            failed += 1
            _log(out, "error", **base, error=f"{type(e).__name__}: {e}")
            _release(claim)
            continue
        secs = time.perf_counter() - t0
        _log(out, "done" if n else "duplicate", **base, episodes=n, seconds=secs)
        _release(claim)
        packed += 1
        if on_unit is not None:
            on_unit(u, n)
    return {"worker": worker, "units": packed, "failed": failed}


# -- status and merge ------------------------------------------------------------------------


def status(out: str | Path) -> dict[str, Any]:
    """Progress of a distributed pack: units done, claimed and given up on."""
    plan = load_plan(out)
    n = len(plan["units"])
    done = [u for u in range(n) if is_done(out, u)]
    claims = {}
    for path in (plan_dir(out) / "claims").glob("u*.json"):
        with contextlib.suppress(FileNotFoundError, json.JSONDecodeError):
            claims[int(path.stem[1:])] = json.loads(path.read_text())
    attempts = _attempts(out)
    limit = int(plan.get("max_attempts", MAX_ATTEMPTS))
    failed = [u for u in range(n) if u not in done and attempts.get(u, 0) >= limit]
    done_eps = sum(len(unit_positions(plan, u)) for u in done)
    errors = [e for e in read_events(out) if e.get("event") == "error"]
    return {
        "units": n,
        "done": len(done),
        "episodes": len(plan["positions"]),
        "episodes_done": done_eps,
        "running": sorted(claims),
        "failed": failed,
        "attempts": len(_starts(out)),
        "last_errors": errors[-5:],
    }


def merge(out: str | Path, *, keep_plan: bool = False) -> dict[str, Any]:
    """Combine the committed units into one dataset in `out`. Safe to run again if stopped."""
    out = Path(out)
    plan = load_plan(out)
    n = len(plan["units"])
    missing = [u for u in range(n) if not is_done(out, u)]
    if missing:
        st = status(out)
        hint = f"; {len(st['failed'])} gave up after errors" if st["failed"] else ""
        raise RuntimeError(
            f"{len(missing)} of {n} work units are not packed yet (first: {missing[:5]}{hint}); "
            "run the workers again (gripstream pack ... --resume) before merging"
        )
    opts = options_from_json(plan["options"])
    (out / "shards").mkdir(parents=True, exist_ok=True)
    shards: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    streams: dict[str, Any] | None = None
    for u in range(n):
        udir = _unit_dir(out, u)
        m = json.loads((udir / "manifest.json").read_text())
        if streams is None:
            streams = m["streams"]
        for name, sp in m["streams"].items():  # the worst frame of any unit
            if "worst_psnr" in sp:
                have = streams[name].get("worst_psnr", sp["worst_psnr"])
                streams[name]["worst_psnr"] = min(have, sp["worst_psnr"])
        base = len(shards)
        for sh in m["shards"]:
            dst = out / "shards" / f"shard-{len(shards):05d}.gsx"
            src = udir / sh["file"]
            if src.exists():
                os.replace(src, dst)
            elif not dst.exists():
                raise FileNotFoundError(f"{src}: shard of unit {u} is missing")
            shards.append({**sh, "file": f"shards/{dst.name}"})
        episodes.extend({**e, "shard": base + int(e["shard"])} for e in m["episodes"])
    starts = _starts(out)
    workers = {str(e.get("worker")) for e in starts}
    w = DatasetWriter(out, opts, plan["name"])
    w.source_format = plan.get("source_format")
    w._streams = streams
    w._shards = shards
    w._episodes = episodes
    w._op = {
        "op": "pack",
        "source": plan["source"]["source"],
        "source_format": plan.get("source_format"),
        "first": int(plan["positions"][0]),
        "episodes": len(episodes),
        "distributed": {
            "backend": plan.get("backend"),
            "workers": len(workers),
            "units": n,
            "attempts": len(starts),
            "lost_units": max(0, len(starts) - n),
        },
    }
    w._closed = True
    w._write(in_progress=True)  # readable now, so stats can be read back
    w._stats_from_disk()
    manifest = w._write(in_progress=False)
    if not keep_plan:
        shutil.rmtree(plan_dir(out), ignore_errors=True)
    return manifest


# -- backends --------------------------------------------------------------------------------


def worker_command(out: str | Path, python: str | None = None) -> list[str]:
    return [python or sys.executable, "-m", "gripstream.format.distributed", "worker", str(out)]


def run_local(
    out: str | Path,
    workers: int,
    *,
    progress: Callable[[dict[str, Any]], None] | None = None,
    max_restarts: int | None = None,
    poll_s: float = 0.5,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run `workers` worker processes on this machine until every unit is packed.

    A worker that dies (killed, out of memory) has its claim released at once and a new
    worker takes its place, up to `max_restarts` times (default: 2 per worker)."""
    restarts_left = 2 * workers if max_restarts is None else max_restarts
    child_env = {**os.environ, **(env or {})}
    src = str(Path(__file__).resolve().parents[2])  # so `python -m` finds this package
    child_env["PYTHONPATH"] = os.pathsep.join(
        p for p in (src, child_env.get("PYTHONPATH", "")) if p
    )
    procs: dict[int, subprocess.Popen[bytes]] = {}
    next_id = 0

    def spawn() -> None:
        nonlocal next_id
        cmd = [*worker_command(out), "--worker-id", f"local-{next_id}"]
        procs[next_id] = subprocess.Popen(cmd, env=child_env, stdout=subprocess.DEVNULL)
        next_id += 1

    for _ in range(workers):
        spawn()
    died = 0
    try:
        while procs:
            for i, p in list(procs.items()):
                code = p.poll()
                if code is None:
                    continue
                del procs[i]
                if code != 0:
                    died += 1
                    release_claims(out, p.pid)
                    st = status(out)
                    left = st["units"] - st["done"] - len(st["failed"]) - len(st["running"])
                    if left > 0 and restarts_left > 0:
                        restarts_left -= 1
                        spawn()
            if progress is not None:
                progress(status(out))
            time.sleep(poll_s)
    except BaseException:
        for p in procs.values():
            p.terminate()
        for p in procs.values():
            p.wait()
        raise
    st = status(out)
    st["worker_deaths"] = died
    return st


def slurm_scripts(
    out: str | Path,
    workers: int,
    *,
    cpus_per_task: int | None = None,
    sbatch_args: Sequence[str] = (),
    python: str | None = None,
) -> tuple[Path, Path]:
    """Write the worker array job and the merge job scripts into the plan folder."""
    pdir = plan_dir(out).resolve()
    outp = Path(out).resolve()
    py = python or sys.executable
    extra = "".join(f"#SBATCH {a}\n" for a in sbatch_args)
    cpus = f"#SBATCH --cpus-per-task={cpus_per_task}\n" if cpus_per_task else ""
    array = pdir / "slurm_workers.sh"
    array.write_text(
        "#!/bin/bash\n"
        "#SBATCH --job-name=gripstream-pack\n"
        f"#SBATCH --array=0-{workers - 1}\n"
        f"{cpus}"
        f"#SBATCH --output={pdir}/slurm-%A_%a.out\n"
        f"{extra}"
        f'exec {py} -m gripstream.format.distributed worker "{outp}" '
        '--worker-id "slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"\n'
    )
    merge_sh = pdir / "slurm_merge.sh"
    merge_sh.write_text(
        "#!/bin/bash\n"
        "#SBATCH --job-name=gripstream-merge\n"
        f"#SBATCH --output={pdir.parent}/gripstream-merge-%j.out\n"
        f"{extra}"
        f'exec {py} -m gripstream.format.distributed merge "{outp}"\n'
    )
    return array, merge_sh


def submit_slurm(
    out: str | Path,
    workers: int,
    *,
    cpus_per_task: int | None = None,
    sbatch_args: Sequence[str] = (),
    sbatch: str = "sbatch",
) -> dict[str, Any]:
    """Submit the worker array and a merge job that runs once the array has finished."""
    array, merge_sh = slurm_scripts(
        out, workers, cpus_per_task=cpus_per_task, sbatch_args=sbatch_args
    )

    def run(*args: str) -> str:
        res = subprocess.run([sbatch, "--parsable", *args], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"sbatch failed: {res.stderr.strip() or res.stdout.strip()}")
        return res.stdout.strip().split(";")[0]

    job = run(str(array))
    merge_job = run(f"--dependency=afterany:{job}", str(merge_sh))
    return {"array_job": job, "merge_job": merge_job, "scripts": [str(array), str(merge_sh)]}


def _ray_worker(out: str, worker_id: str) -> dict[str, Any]:
    return run_worker(out, worker_id=worker_id)


def run_ray(
    out: str | Path,
    workers: int,
    *,
    address: str | None = None,
    cpus_per_worker: float = 1.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Run the workers as Ray tasks (retried if their process dies) and wait for them."""
    try:
        import ray  # type: ignore[import-not-found,unused-ignore]
    except ImportError as e:
        raise ImportError("--distributed ray needs Ray: pip install 'ray[default]'") from e
    if not ray.is_initialized():
        ray.init(address=address, ignore_reinit_error=True, log_to_driver=False)
    task = ray.remote(num_cpus=cpus_per_worker, max_retries=max_retries)(_ray_worker)
    refs = [task.remote(str(Path(out).resolve()), f"ray-{i}") for i in range(workers)]
    results = ray.get(refs)
    st = status(out)
    st["workers_report"] = results
    return st


def pack_distributed(
    spec: SourceSpec,
    out: str | Path,
    options: PackOptions | None = None,
    *,
    backend: str = "local",
    workers: int = 4,
    positions: Sequence[int] | None = None,
    unit_episodes: int | None = None,
    resume: bool = False,
    read_ahead: int = 1,
    threads_per_worker: int | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
    slurm_args: Sequence[str] = (),
    submit: bool = True,
    ray_address: str | None = None,
    reader: Any = None,
    on_replace: Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    """Pack `spec` into `out` on `workers` processes. Returns the manifest ("local", "ray")
    or the submitted job ids ("slurm": the merge job writes the manifest).

    resume: carry on with an existing plan in `out` (units already packed are kept, and units
    that were given up on get all their attempts again); without it any earlier pack in `out` is
    replaced, and `on_replace` called as in `pack_reader`. threads_per_worker: encoder threads
    per worker (local default: CPUs divided by workers; elsewhere the CPUs each worker is given).
    """
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected one of {', '.join(BACKENDS)}")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    out = Path(out)
    has_plan = (plan_dir(out) / "plan.json").exists()
    if resume and not has_plan and (out / "manifest.json").exists():
        m = json.loads((out / "manifest.json").read_text())
        if not m.get("in_progress"):
            return dict(m)  # finished earlier
    if resume and has_plan:
        plan = load_plan(out)
        if plan["source"]["source"] != spec.source:
            raise ValueError(
                f"{out} is being packed from {plan['source']['source']!r}, not {spec.source!r}"
            )
        if options is not None and options_to_json(options) != plan["options"]:
            raise ValueError(f"{out}: pack options differ from the plan's; drop them to resume")
        if threads_per_worker is not None or backend == "local":
            plan["threads_per_worker"] = threads_per_worker or max(1, _threads() // workers)
            plan["backend"], plan["workers"] = backend, workers
            _write_json(plan_dir(out) / "plan.json", plan)
        _log(out, "resume", backend=backend, workers=workers)
    else:
        if backend == "local" and threads_per_worker is None:
            threads_per_worker = max(1, _threads() // workers)
        create_plan(
            spec,
            out,
            options,
            workers=workers,
            backend=backend,
            positions=positions,
            unit_episodes=unit_episodes,
            read_ahead=read_ahead,
            threads_per_worker=threads_per_worker,
            reader=reader,
            on_replace=on_replace,
        )
    if backend == "slurm":
        if not submit:
            array, merge_sh = slurm_scripts(out, workers, sbatch_args=slurm_args)
            return {"scripts": [str(array), str(merge_sh)]}
        return submit_slurm(out, workers, sbatch_args=slurm_args)
    if backend == "ray":
        run_ray(out, workers, address=ray_address)
    else:
        run_local(out, workers, progress=progress)
    return merge(out)


# -- command line for workers (`python -m gripstream.format.distributed`) ---------------------


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m gripstream.format.distributed")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker", help="claim and pack work units until none are left")
    w.add_argument("out")
    w.add_argument("--worker-id", default=None)
    w.add_argument("--max-units", type=int, default=None)
    m = sub.add_parser("merge", help="merge packed units into one dataset")
    m.add_argument("out")
    m.add_argument("--keep-plan", action="store_true")
    s = sub.add_parser("status", help="print progress as JSON")
    s.add_argument("out")
    args = ap.parse_args(argv)
    if args.cmd == "worker":
        res = run_worker(args.out, worker_id=args.worker_id, max_units=args.max_units)
        print(json.dumps(res))
        return 1 if res["failed"] else 0
    if args.cmd == "merge":
        manifest = merge(args.out, keep_plan=args.keep_plan)
        print(
            json.dumps(
                {"episodes": manifest["num_episodes"], "fingerprint": manifest["fingerprint"]}
            )
        )
        return 0
    print(json.dumps(status(args.out), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

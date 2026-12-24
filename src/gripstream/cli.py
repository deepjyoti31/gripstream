"""gripstream command line interface."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TimeElapsedColumn
from rich.table import Table

from gripstream import __version__

app = typer.Typer(
    name="gripstream",
    help="On-prem data toolkit for robot learning: inspect, pack into shards, stream to training.",
    no_args_is_help=True,
)
console = Console()


def _open(source: str, fmt: str, layout: str, mapping: Path | None, fps: float | None) -> Any:
    from gripstream.ingest import open_source

    try:
        return open_source(source, fmt, layout, mapping, fps)
    except ValueError as e:
        if "mapping file is not used" in str(e):
            raise typer.BadParameter(f"--mapping is not used for {fmt} sources") from e
        raise


def _progress() -> Progress:
    return Progress(
        "[progress.description]{task.description}",
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )


@app.command()
def version() -> None:
    """Print the installed version."""
    console.print(__version__)


@app.command()
def system(
    as_json: bool = typer.Option(False, "--json", help="Print the report as JSON."),
) -> None:
    """Show the machine: CPU, memory, Jetson board and JetPack, extras and video codecs."""
    from gripstream.format.writer import human_bytes
    from gripstream.jetson import board_info, default_memory_budget, extras_status, video_codecs

    info = board_info()
    report = {
        "gripstream": __version__,
        **info,
        "default_memory_budget_bytes": default_memory_budget(),
        "extras": extras_status(),
        "video_codecs": video_codecs(),
        "hardware_video": _hardware_video(),
    }
    if as_json:
        print(json.dumps(report, indent=1))
        return
    mem = info["memory_bytes"]
    console.print(f"gripstream {__version__}, Python {info['python']} on {info['machine']}")
    console.print(
        f"{info['cpus']} CPUs, {human_bytes(mem) if mem else '?'} memory, default pack "
        f"budget {human_bytes(report['default_memory_budget_bytes'])}"
    )
    if info["jetson"]:
        console.print(
            f"{info['model'] or 'Jetson'}: L4T {info['l4t'] or '?'}, JetPack "
            f"{info['jetpack'] or '?'}, CUDA {info['cuda'] or '?'}, power mode "
            f"{info['power_mode'] or '?'}"
        )
    table = Table(title="extras")
    table.add_column("extra")
    table.add_column("status")
    for name, e in report["extras"].items():
        table.add_row(name, f"ok {e.get('version', '')}" if e["ok"] else f"missing: {e['error']}")
    console.print(table)
    codecs = report["video_codecs"]
    have = [n for n, ok in codecs.items() if ok]
    console.print(f"video codecs: {', '.join(have) if have else 'none (install the video extra)'}")
    for codec, why in report["hardware_video"].items():
        console.print(f"Jetson hardware encoder for {codec}: {why or 'ok'}")


def _hardware_video() -> dict[str, str | None]:
    """Per codec: None if NVENC can encode it here, else the reason it cannot."""
    from gripstream.hwvideo import HW_CODECS, hw_support

    return {c: hw_support(c) for c in HW_CODECS}


SourceArg = typer.Argument(
    ...,
    help="HDF5, LeRobot (folder or Hugging Face repo id), Zarr replay buffer, ROS bag/MCAP, "
    "RLDS (TFDS folder) or a folder of videos.",
)
FormatOpt = typer.Option(
    "auto", "--format", "-f", help="auto, lerobot, hdf5, zarr, ros, rlds or video."
)
LayoutOpt = typer.Option("auto", help="HDF5 layout: auto, aloha, robomimic or mapping.")
MappingOpt = typer.Option(
    None, help="JSON mapping: HDF5 layouts, Zarr streams or ROS topics (see docs/FORMATS.md)."
)
FpsOpt = typer.Option(None, help="Override the sample rate when the source has no timestamps.")


@app.command()
def inspect(
    source: str = SourceArg,
    fmt: str = FormatOpt,
    layout: str = LayoutOpt,
    mapping: Path | None = MappingOpt,
    fps: float | None = FpsOpt,
) -> None:
    """Show what a source dataset contains (reads the first episode)."""
    reader = _open(source, fmt, layout, mapping, fps)
    spec = reader.spec()
    ep = reader.open_episode(0)
    table = Table(title=f"{spec.name}: {spec.num_episodes} episodes ({reader.format_name})")
    for col in ("stream", "kind", "shape", "dtype", "rate Hz"):
        table.add_column(col)
    for name, s in spec.streams.items():
        table.add_row(name, s.kind.value, str(s.shape), s.dtype, f"{s.rate_hz:.1f}")
    console.print(table)
    console.print(f"episode 0: {ep.duration_s:.2f} s, task: {ep.task!r}")


EncoderOpt = typer.Option(
    "auto",
    help="Where H.264/H.265 cameras are encoded: auto (the Jetson's NVENC when this is a "
    "Jetson with it, else the CPU), jetson or cpu.",
)


def _check_encoder(encoder: str, codec: str | None) -> None:
    """Fail early on --encoder jetson where it cannot work; say which encoder runs."""
    from gripstream.hwvideo import ENCODERS, HwVideoError, resolve_encoder

    if encoder not in ENCODERS:
        raise typer.BadParameter(f"--encoder takes one of {', '.join(ENCODERS)}")
    if encoder == "cpu" or (codec or "h264") not in ("h264", "h265"):
        if encoder == "jetson":
            raise typer.BadParameter("--encoder jetson needs --codec h264 or h265")
        return
    try:
        used = resolve_encoder(encoder, codec or "h264")
    except HwVideoError as e:
        console.print(f"[red]error[/red]: {escape(str(e))}")
        raise typer.Exit(code=2) from e
    if used == "jetson":
        console.print("encoding cameras with the Jetson's hardware encoder (NVENC)")


@app.command()
def pack(
    source: str = SourceArg,
    out: Path = typer.Option(..., "--out", "-o", help="Output folder for the packed dataset."),
    fmt: str = FormatOpt,
    layout: str = LayoutOpt,
    mapping: Path | None = MappingOpt,
    fps: float | None = FpsOpt,
    profile: str | None = typer.Option(
        None,
        help="balanced (1 s GOP, default for av1), random_access (0.5 s) or compact (4 s, "
        "default for other codecs).",
    ),
    codec: str | None = typer.Option(
        None, help="Camera codec: av1 (default), h264, h265 or ffv1 (lossless)."
    ),
    crf: int | None = typer.Option(
        None,
        help="Video quality, lower is better (default: av1 48 or lower to hold --min-psnr, "
        "h264 23, h265 28).",
    ),
    min_psnr: float | None = typer.Option(
        None,
        help="Quality floor for camera frames in dB: every chunk is checked and encoded again "
        "at a lower CRF if a frame is below it (default: 35 for av1 unless --crf is given; 0: "
        "no floor).",
    ),
    copy_video: bool = typer.Option(
        False,
        "--copy-video",
        help="Store cameras that the source has as video as they are: takes seconds and loses "
        "nothing, but saves no space. Video that cannot be copied (B-frames, sparse keyframes) is "
        "encoded.",
    ),
    max_episodes: int | None = typer.Option(None, help="Only pack the first N episodes."),
    check: bool = typer.Option(
        False, "--check", help="Also run quality checks and write quality.json."
    ),
    check_profile: str = typer.Option("standard", help="Quality profile used with --check."),
    append: bool = typer.Option(
        False, "--append", help="Add the episodes after those already in --out."
    ),
    resume: bool = typer.Option(
        False, "--resume", help="Continue an interrupted pack of the same source into --out."
    ),
    workers: str = typer.Option(
        "auto", help="Episodes read ahead in parallel, or auto (fits --memory-budget)."
    ),
    memory_budget: str | None = typer.Option(
        None,
        help="Memory to stay under with --workers auto, e.g. 6GB (default: 60% of RAM; on "
        "Jetson boards, whose GPU shares it, half of RAM or 3/4 of what is free).",
    ),
    shard_mb: int = typer.Option(
        256, "--shard-mb", help="Close a shard (and checkpoint) once it passes this size."
    ),
    depth_resolution: float | None = typer.Option(
        None,
        help="Float depth: metres per stored step (default: lossless when the values allow, "
        "else 0.001).",
    ),
    depth_unit: float | None = typer.Option(
        None,
        help="Metres per depth value when the source does not say (default: 0.001 for "
        "integers, guessed for floats).",
    ),
    depth_codec: str | None = typer.Option(
        None, help="Depth codec: ffv1 (default, 16-bit lossless) or zstd (any dtype, larger)."
    ),
    audio_codec: str | None = typer.Option(
        None,
        help="Audio codec: flac (default, lossless for int16 audio) or opus (lossy, smaller; "
        "8, 12, 16, 24 or 48 kHz). Other audio dtypes are stored with zstd.",
    ),
    rendition: list[str] | None = typer.Option(
        None,
        "--rendition",
        help="Also store cameras and depth at this size, height x width (224x224) for "
        "loaders that train at it; repeat for more sizes. Existing datasets: "
        "gripstream rendition add.",
    ),
    rendition_mode: str | None = typer.Option(
        None, help="How frames fit a rendition size: stretch (default), pad or crop."
    ),
    encoder: str = EncoderOpt,
    distributed: str | None = typer.Option(
        None,
        help="Pack on many worker processes: local (this machine), slurm (sbatch array job "
        "plus a merge job) or ray (Ray cluster). Workers share --out; see "
        "gripstream.format.distributed.",
    ),
    procs: int = typer.Option(4, help="Worker processes with --distributed."),
    unit_episodes: int | None = typer.Option(
        None, help="Episodes per work unit with --distributed (default: about 4 per worker)."
    ),
    slurm_arg: list[str] | None = typer.Option(
        None, "--slurm-arg", help="Extra #SBATCH line, e.g. --partition=cpu; repeatable."
    ),
    no_submit: bool = typer.Option(
        False, "--no-submit", help="With --distributed slurm: write the job scripts only."
    ),
    ray_address: str | None = typer.Option(
        None, help="With --distributed ray: cluster address (default: start Ray locally)."
    ),
) -> None:
    """Read a source dataset and write .gsx shards, manifest and norm stats.

    Packing is checkpointed after every shard: if it stops, run the same command with
    --resume to carry on from the last finished shard. RLDS sources can be read straight
    from a bucket or URL (gs://gresearch/robotics/<dataset>/0.1.0).
    """
    from gripstream.format import PackOptions
    from gripstream.format.writer import human_bytes, pack_reader, parse_bytes

    if append and resume:
        raise typer.BadParameter("use --append or --resume, not both")
    given = any(
        v is not None
        for v in (
            profile,
            codec,
            crf,
            min_psnr,
            depth_resolution,
            depth_unit,
            depth_codec,
            rendition_mode,
            audio_codec,
        )
    ) or bool(rendition or copy_video)
    asked = PackOptions(
        profile=profile or "",
        codec=codec or "",
        crf=-1 if crf is None else crf,
        min_psnr=min_psnr,
        shard_bytes=shard_mb * 1024 * 1024,
        depth_codec=depth_codec or "ffv1",
        depth_resolution=depth_resolution,
        depth_unit=depth_unit,
        renditions=tuple(rendition or ()),
        rendition_mode=rendition_mode or "stretch",
        audio_codec=audio_codec or "flac",
        encoder=encoder,
        copy_video=copy_video,
    )
    if distributed is not None:
        if distributed not in ("local", "slurm", "ray"):
            raise typer.BadParameter("--distributed takes local, slurm or ray")
        if append or check:
            raise typer.BadParameter("--distributed does not combine with --append or --check")
        if copy_video:
            raise typer.BadParameter("--copy-video needs no workers: leave out --distributed")
        _pack_distributed(
            source,
            out,
            fmt,
            layout,
            mapping,
            fps,
            distributed,
            procs,
            unit_episodes,
            max_episodes,
            resume,
            slurm_arg or [],
            no_submit,
            ray_address,
            asked,
            given,
        )
        return
    if workers != "auto" and not workers.isdigit():
        raise typer.BadParameter("--workers takes a number or auto")
    _check_encoder(encoder, codec)
    budget = parse_bytes(memory_budget) if memory_budget else _default_budget()
    reader = _open(source, fmt, layout, mapping, fps)
    n = reader.num_episodes if max_episodes is None else min(max_episodes, reader.num_episodes)
    source_bytes = 0
    t0 = time.perf_counter()
    # without options of its own, an append or resume keeps the existing dataset's settings
    opts = None if (append or resume) and not given else asked
    collector = None
    if check and not (append or resume):
        from gripstream.quality import QualityCollector, QualityConfig

        collector = QualityCollector(QualityConfig.for_profile(check_profile))

    def seen(ep: Any) -> None:
        nonlocal source_bytes
        source_bytes += sum(s.data.nbytes for s in ep.streams.values())

    with _progress() as prog:
        task = prog.add_task("packing", total=None)

        def tick(done: int, total: int) -> None:
            prog.update(task, completed=done, total=total)

        def plan(ahead: int, ep_bytes: int) -> None:
            how = f"budget {human_bytes(budget)}" if workers == "auto" else "--workers"
            prog.console.print(
                f"reading {ahead} episode(s) ahead ({human_bytes(ep_bytes)} per decoded "
                f"episode, {how})"
            )

        try:
            manifest = pack_reader(
                reader,
                out,
                opts,
                positions=range(n),
                read_workers="auto" if workers == "auto" else int(workers),
                memory_budget=budget,
                append=append,
                resume=resume,
                source=source,
                progress=tick,
                on_episode=seen,
                shard_bytes=shard_mb * 1024 * 1024,
                on_plan=plan,
                encoder=encoder,
                collector=collector,
                on_replace=_note_replaced,
            )
        except (ValueError, FileNotFoundError) as e:
            console.print(f"[red]error[/red]: {escape(str(e))}")
            raise typer.Exit(code=2) from e
        except KeyboardInterrupt:
            console.print(
                f"[yellow]stopped[/yellow]: finished shards are kept; run again with --resume "
                f"to continue packing into {out}"
            )
            raise typer.Exit(code=130) from None
    packed = manifest["total_bytes"]
    ratio = source_bytes / packed if packed and source_bytes else 0.0
    added = f"{manifest['num_episodes']} episodes"
    if source_bytes == 0:
        console.print(f"[green]nothing to do[/green]: {out} already holds {added}")
    else:
        console.print(
            f"[green]packed[/green] {added}, {manifest['num_frames']} frames in "
            f"{time.perf_counter() - t0:.1f} s: {human_bytes(source_bytes)} "
            f"{'of frames' if manifest['pack'].get('copy_video') else 'decoded this run'}, "
            f"{human_bytes(packed)} on disk ({ratio:.1f}x smaller), "
            f"{len(manifest['shards'])} shard(s)"
        )
        _print_copied(manifest)
        _print_floor(manifest)
    if check:
        from gripstream.quality import QualityConfig, build_report, check_dataset, write_report

        if collector is not None:
            report = collector.report(reader.name, source)
        else:  # appended or resumed: check the whole packed dataset
            cfg = QualityConfig.for_profile(check_profile)
            report = build_report(check_dataset(out, cfg), cfg, manifest["name"], source)
        write_report(report, out)
        _print_quality(report, out / "quality.json", top=5)
    elif (append or resume) and (out / "quality.json").exists():
        console.print(
            "[yellow]note[/yellow]: quality.json does not cover the new episodes; run "
            f"`gripstream check {out}`"
        )


def _note_replaced(sidecars: Path) -> None:
    """Say that a pack replaced a dataset, and where that one's sidecars are now."""
    from gripstream.sidecars import moved_note

    console.print(f"[yellow]note[/yellow]: {escape(moved_note(sidecars))}")


def _print_copied(manifest: dict[str, Any]) -> None:
    """Which cameras a pack with --copy-video took over as they are, and why not the others."""
    video = (manifest.get("lineage") or [{}])[-1].get("video") or {}
    whole = [name for name, counts in video.items() if set(counts) == {"copied"}]
    if whole:
        console.print(f"video copied as it is: {escape(', '.join(whole))}")
    codec = manifest["pack"]["codec"]
    for name, counts in video.items():
        why = {what: n for what, n in counts.items() if what != "copied"}
        if why:
            console.print(
                f"[yellow]note[/yellow]: {escape(name)} was encoded as {codec} in "
                f"{sum(why.values())} of {sum(counts.values())} episodes: {escape(', '.join(why))}"
            )


def _print_floor(manifest: dict[str, Any]) -> None:
    """The quality floor of a pack, and what each camera was stored at."""
    floor = manifest["pack"].get("min_psnr")
    if not floor:
        return
    cams = [
        f"{escape(n)} crf {s['crf']}"
        + (f" (worst frame {s['worst_psnr']:.1f} dB)" if "worst_psnr" in s else "")
        for n, s in manifest["streams"].items()
        if "crf" in s
    ]
    if cams:
        console.print(f"quality floor {floor:g} dB: " + ", ".join(cams))


def _pack_distributed(
    source: str,
    out: Path,
    fmt: str,
    layout: str,
    mapping: Path | None,
    fps: float | None,
    backend: str,
    procs: int,
    unit_episodes: int | None,
    max_episodes: int | None,
    resume: bool,
    slurm_args: list[str],
    no_submit: bool,
    ray_address: str | None,
    opts: Any,
    given: bool,
) -> None:
    from gripstream.format import distributed as dist
    from gripstream.format.writer import human_bytes

    spec = dist.SourceSpec(source, fmt, layout, str(mapping) if mapping else None, fps)
    t0 = time.perf_counter()
    reader = None
    positions = None
    if resume and (dist.plan_dir(out) / "plan.json").exists():
        opts = opts if given else None  # keep the plan's options
    else:
        reader = _open(source, fmt, layout, mapping, fps)
        n = reader.num_episodes
        positions = range(n if max_episodes is None else min(max_episodes, n))
    with _progress() as prog:
        task = prog.add_task(f"packing on {procs} {backend} workers", total=None)

        def tick(st: dict[str, Any]) -> None:
            prog.update(task, completed=st["episodes_done"], total=st["episodes"])

        try:
            res = dist.pack_distributed(
                spec,
                out,
                opts,
                backend=backend,
                workers=procs,
                positions=positions,
                unit_episodes=unit_episodes,
                resume=resume,
                progress=tick,
                slurm_args=slurm_args,
                submit=not no_submit,
                ray_address=ray_address,
                reader=reader,
                on_replace=_note_replaced,
            )
        except (ValueError, FileNotFoundError, RuntimeError, ImportError) as e:
            console.print(f"[red]error[/red]: {escape(str(e))}")
            raise typer.Exit(code=2) from e
        except KeyboardInterrupt:
            console.print(
                f"[yellow]stopped[/yellow]: packed work units are kept; run again with "
                f"--resume to continue packing into {out}"
            )
            raise typer.Exit(code=130) from None
    if backend == "slurm":
        if "array_job" in res:
            console.print(
                f"submitted worker array job {res['array_job']} and merge job "
                f"{res['merge_job']}; follow with `gripstream distributed status {out}`"
            )
        else:
            console.print(
                "wrote " + ", ".join(res["scripts"]) + " (submit the merge job after "
                "the array job finishes)"
            )
        return
    step = res["lineage"][-1].get("distributed", {})
    console.print(
        f"[green]packed[/green] {res['num_episodes']} episodes, {res['num_frames']} frames in "
        f"{time.perf_counter() - t0:.1f} s on {step.get('workers', procs)} worker(s), "
        f"{step.get('units', '?')} work units ({step.get('lost_units', 0)} redone): "
        f"{human_bytes(res['total_bytes'])} on disk, {len(res['shards'])} shard(s)"
    )


distributed_app = typer.Typer(
    help="Run, follow and finish distributed packs (gripstream pack --distributed).",
    no_args_is_help=True,
)
app.add_typer(distributed_app, name="distributed")


@distributed_app.command("worker")
def distributed_worker(
    out: Path = typer.Argument(..., help="Output folder of a distributed pack."),
    worker_id: str | None = typer.Option(None, help="Name shown in the event log."),
) -> None:
    """Claim and pack work units until none are left (run on as many machines as you like)."""
    from gripstream.format import distributed as dist

    res = dist.run_worker(out, worker_id=worker_id)
    console.print(f"packed {res['units']} unit(s), {res['failed']} failed")
    if res["failed"]:
        raise typer.Exit(code=1)


@distributed_app.command("status")
def distributed_status(
    out: Path = typer.Argument(..., help="Output folder of a distributed pack."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """Show units done, running and given up on."""
    from gripstream.format import distributed as dist

    try:
        st = dist.status(out)
    except FileNotFoundError as e:
        console.print(f"[red]error[/red]: {escape(str(e))}")
        raise typer.Exit(code=2) from e
    if as_json:
        print(json.dumps(st, indent=1))
        return
    console.print(
        f"{st['done']}/{st['units']} units done ({st['episodes_done']}/{st['episodes']} "
        f"episodes), {len(st['running'])} running, {len(st['failed'])} given up, "
        f"{st['attempts']} attempts"
    )
    for ev in st["last_errors"]:
        console.print(f"[red]unit {ev['unit']}[/red] ({ev['worker']}): {escape(ev['error'])}")


@distributed_app.command("merge")
def distributed_merge(
    out: Path = typer.Argument(..., help="Output folder of a distributed pack."),
) -> None:
    """Merge the packed units into one dataset (Slurm's merge job runs this)."""
    from gripstream.format import distributed as dist

    try:
        m = dist.merge(out)
    except (FileNotFoundError, RuntimeError) as e:
        console.print(f"[red]error[/red]: {escape(str(e))}")
        raise typer.Exit(code=2) from e
    console.print(
        f"[green]merged[/green] {m['num_episodes']} episodes into {len(m['shards'])} shard(s), "
        f"fingerprint {m['fingerprint'][:12]}"
    )


tokenizer_app = typer.Typer(
    help="Fit, check and list action tokenizers for VLA training (binning and FAST).",
    no_args_is_help=True,
)
app.add_typer(tokenizer_app, name="tokenizer")


@tokenizer_app.command("fit")
def tokenizer_fit(
    dataset: Path = typer.Argument(..., help="Packed dataset folder."),
    kind: str = typer.Option("fast", help="fast (DCT + byte-pair) or bin (uniform bins)."),
    horizon: int = typer.Option(50, help="Steps per action chunk."),
    stream: str = typer.Option("action", help="Action stream."),
    name: str | None = typer.Option(None, help="Name to save under (default: the stream)."),
    scale: float = typer.Option(10.0, help="FAST: DCT coefficient scale (higher: finer)."),
    vocab_size: int = typer.Option(1024, help="FAST: byte-pair vocabulary size."),
    bins: int = typer.Option(256, help="bin: bins per dimension."),
    bounds: str = typer.Option("quantile", help="quantile (1st and 99th percentile) or minmax."),
    max_chunks: int = typer.Option(100_000, help="Fit on at most this many chunks."),
    holdout: float = typer.Option(
        0.1, help="Share of episodes kept out of the fit for the report."
    ),
) -> None:
    """Fit an action tokenizer on a dataset's action chunks and save it with the dataset."""
    import numpy as np

    from gripstream.format import GsxDataset
    from gripstream.vla import BinTokenizer, FastTokenizer, action_chunks, evaluate, save_tokenizer

    ds = GsxDataset(dataset)
    n = ds.num_episodes
    n_test = int(round(n * holdout)) if n > 1 else 0
    eps = list(range(n))
    rng = np.random.default_rng(0)
    test = sorted(rng.choice(n, n_test, replace=False).tolist()) if n_test else []
    train = [e for e in eps if e not in set(test)]
    fit_chunks = action_chunks(ds, horizon, stream, episodes=train, max_chunks=max_chunks)
    tok: Any
    if kind == "fast":
        tok = FastTokenizer.fit(fit_chunks, scale=scale, vocab_size=vocab_size, bounds=bounds)
    elif kind == "bin":
        tok = BinTokenizer.fit(fit_chunks, n_bins=bins, bounds=bounds, horizon=horizon)
    else:
        raise typer.BadParameter("--kind takes fast or bin")
    check = action_chunks(ds, horizon, stream, episodes=test or train, max_chunks=5000)
    report = evaluate(tok, check)
    info = {"stream": stream, "chunks": int(len(fit_chunks)), "episodes": len(train)}
    path = save_tokenizer(tok, dataset, name or stream, {**info, "holdout": report})
    console.print(
        f"[green]saved[/green] {kind} tokenizer {name or stream!r} to {path}: "
        f"{report['tokens_mean']:.1f} tokens per {horizon}-step chunk "
        f"({report['values_per_token']:.1f} values per token), RMSE "
        f"{report['rmse_normalized']:.4f} of the [-1, 1] range on "
        f"{'held-out' if test else 'training'} episodes"
    )


@tokenizer_app.command("list")
def tokenizer_list(dataset: Path = typer.Argument(..., help="Packed dataset folder.")) -> None:
    """Show the action tokenizers saved with a dataset."""
    from gripstream.vla import list_tokenizers

    found = list_tokenizers(dataset)
    if not found:
        console.print("no action tokenizers saved (gripstream tokenizer fit)")
        return
    table = Table()
    for col in ("name", "kind", "horizon", "dim", "tokens/chunk", "RMSE (norm.)"):
        table.add_column(col)
    for n, d in found.items():
        rep = d.get("fitted_on", {}).get("holdout", {})
        table.add_row(
            n,
            d["kind"],
            str(d.get("horizon")),
            str(d["dim"]),
            f"{rep['tokens_mean']:.1f}" if rep else "?",
            f"{rep['rmse_normalized']:.4f}" if rep else "?",
        )
    console.print(table)


@tokenizer_app.command("eval")
def tokenizer_eval(
    dataset: Path = typer.Argument(..., help="Packed dataset folder."),
    name: str = typer.Option("action", help="Saved tokenizer name."),
    other: Path | None = typer.Option(
        None, "--on", help="Evaluate on this dataset instead (same action layout)."
    ),
    stream: str = typer.Option("action", help="Action stream."),
    max_chunks: int = typer.Option(5000, help="Chunks to evaluate."),
) -> None:
    """Round-trip error and token count of a saved tokenizer."""
    from gripstream.vla import action_chunks, evaluate, load_tokenizer

    tok = load_tokenizer(dataset, name)
    horizon = tok.horizon or 1
    rep = evaluate(tok, action_chunks(other or dataset, horizon, stream, max_chunks=max_chunks))
    print(json.dumps(rep, indent=1))


def _default_budget() -> int:
    """See `gripstream.jetson.default_memory_budget` (60% of RAM, less on Jetson boards)."""
    from gripstream.jetson import default_memory_budget

    return default_memory_budget()


def _print_quality(report: dict[str, Any], path: Path | None, top: int) -> None:
    s = report["summary"]
    console.print(
        f"quality ({report['profile']}): {s['episodes']} episodes, "
        f"[green]{s['pass']} pass[/green], [yellow]{s['warn']} warn[/yellow], "
        f"[red]{s['fail']} fail[/red]" + (f"; written to {path}" if path else "")
    )
    if s["flag_counts"]:
        table = Table(title="flags by check")
        for col in ("check", "severity", "episodes", "flags"):
            table.add_column(col)
        for check, count in sorted(s["flag_counts"].items(), key=lambda kv: -kv[1]):
            eps = sum(
                any(f["check"] == check for f in e["flags"]) for e in report["episodes"].values()
            )
            table.add_row(check, report["checks"][check]["severity"], str(eps), str(count))
        console.print(table)
    worst = sorted(report["episodes"].items(), key=lambda kv: kv[1]["score"])
    worst = [(k, e) for k, e in worst if e["flags"]][:top]
    if worst:
        table = Table(title=f"lowest scoring episodes (top {len(worst)})")
        for col in ("pos", "episode", "status", "score", "first flags"):
            table.add_column(col)
        for k, e in worst:
            msgs = escape("; ".join(f"{f['check']}: {f['message']}" for f in e["flags"][:2]))
            colour = {"fail": "red", "warn": "yellow"}.get(e["status"], "green")
            table.add_row(
                k, str(e["index"]), f"[{colour}]{e['status']}[/{colour}]", f"{e['score']:.2f}", msgs
            )
        console.print(table)


@app.command()
def check(
    source: str = typer.Argument(
        ..., help="Packed dataset folder, or any source that `pack` accepts."
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        "-o",
        help="Report path. Default: quality.json inside a packed dataset; none for sources.",
    ),
    profile: str = typer.Option("standard", help="conservative, standard or strict."),
    config: Path | None = typer.Option(
        None, help="JSON file with threshold overrides, gripper dims and joint limits."
    ),
    gripper: list[str] = typer.Option(
        [], help="Gripper column as STREAM:DIM (repeatable). Default: columns named *gripper*."
    ),
    video: bool = typer.Option(True, help="Decode cameras for frame checks (--no-video skips)."),
    max_episodes: int | None = typer.Option(None, help="Only check the first N episodes."),
    top: int = typer.Option(10, help="How many of the lowest scoring episodes to list."),
    fail_on: str = typer.Option(
        "never", help="Exit with code 1 if any episode is at this status: fail, warn or never."
    ),
    fmt: str = FormatOpt,
    layout: str = LayoutOpt,
    mapping: Path | None = MappingOpt,
    fps: float | None = FpsOpt,
) -> None:
    """Run rule-based quality checks on every episode and write flags to quality.json."""
    from gripstream.quality import (
        QualityConfig,
        build_report,
        check_dataset,
        is_packed,
        write_report,
    )

    cfg = (
        QualityConfig.from_json(config, profile if profile != "standard" else None)
        if config
        else QualityConfig.for_profile(profile)
    )
    if gripper:
        cfg.gripper = list(gripper)
    packed = is_packed(source)
    if packed:
        from gripstream.format import GsxDataset

        ds: Any = GsxDataset(source, cache_bytes=0)
        name = str(ds.manifest.get("name", Path(source).name))
        if out is None:
            out = Path(source) / "quality.json"
    else:
        ds = _open(source, fmt, layout, mapping, fps)
        name = ds.name
    n = ds.num_episodes if max_episodes is None else min(max_episodes, ds.num_episodes)
    t0 = time.perf_counter()
    with _progress() as prog:
        task = prog.add_task("checking", total=n)
        results = check_dataset(
            ds,
            cfg,
            video=video,
            max_episodes=n,
            progress=lambda done: prog.update(task, completed=done),
        )
    report = build_report(results, cfg, name, str(source), video=video)
    path = write_report(report, out) if out is not None else None
    _print_quality(report, path, top)
    console.print(f"checked {n} episodes in {time.perf_counter() - t0:.1f} s")
    if fail_on not in ("never", "warn", "fail"):
        raise typer.BadParameter("--fail-on must be fail, warn or never")
    s = report["summary"]
    if (fail_on == "fail" and s["fail"]) or (fail_on == "warn" and (s["fail"] or s["warn"])):
        raise typer.Exit(code=1)


from gripstream.labels.cli import instructions as _instructions_cmd  # noqa: E402
from gripstream.labels.cli import label as _label_cmd  # noqa: E402
from gripstream.labels.cli import labels_show as _labels_cmd  # noqa: E402

app.command("label")(_label_cmd)
app.command("labels")(_labels_cmd)
app.command("instructions")(_instructions_cmd)

from gripstream.embed.cli import dedupe as _dedupe_cmd  # noqa: E402
from gripstream.embed.cli import embed as _embed_cmd  # noqa: E402
from gripstream.embed.cli import search as _search_cmd  # noqa: E402

app.command("embed")(_embed_cmd)
app.command("search")(_search_cmd)
app.command("dedupe")(_dedupe_cmd)

from gripstream.scoring.cli import score as _score_cmd  # noqa: E402

app.command("score")(_score_cmd)


@app.command()
def export(
    source: str = SourceArg,
    out: Path = typer.Option(
        ..., "--out", "-o", help="Output folder (or .hdf5 file for robomimic)."
    ),
    to: str = typer.Option(
        "lerobot",
        help="Target format: lerobot (LeRobot v3.0), hdf5 (robomimic or ALOHA), zarr "
        "(Diffusion Policy replay buffer) or rlds (TFDS folder).",
    ),
    fmt: str = FormatOpt,
    layout: str = LayoutOpt,
    mapping: Path | None = MappingOpt,
    fps: float | None = typer.Option(None, help="Source sample rate override (as for pack)."),
    out_fps: float | None = typer.Option(None, help="Frame rate of the export (default: source)."),
    codec: str = typer.Option("h264", help="LeRobot: video codec for cameras, h264 or av1."),
    robot_type: str | None = typer.Option(None, help="LeRobot: robot_type written to info.json."),
    hdf5_layout: str = typer.Option("robomimic", help="HDF5: robomimic (one file) or aloha."),
    compression: str = typer.Option("gzip", help="HDF5: gzip, lzf or none."),
    image_format: str = typer.Option("jpeg", help="RLDS: camera images as jpeg or png."),
    name: str | None = typer.Option(None, help="RLDS: dataset name (default: from --out)."),
    max_episodes: int | None = typer.Option(None, help="Only export the first N episodes."),
    use_edits: bool = typer.Option(
        True, "--edits/--no-edits", help="Apply the dataset's edits.json (trims, cuts, splits)."
    ),
) -> None:
    """Export a packed .gsx dataset or any readable source to another format."""
    from itertools import islice

    from gripstream.export import EXPORT_TARGETS
    from gripstream.export import export as run_export

    if to not in EXPORT_TARGETS:
        raise typer.BadParameter(f"unknown target {to!r}; expected one of {EXPORT_TARGETS}")
    src_path = Path(source)
    if (src_path / "manifest.json").exists():
        from gripstream.edits import EditedView
        from gripstream.format import GsxDataset

        ds = GsxDataset(src_path, cache_bytes=0)
        view: Any = EditedView(ds) if use_edits else ds
        if use_edits and view.plan.edited:
            console.print(
                f"applying edits.json: {view.num_episodes} episodes "
                "(pass --no-edits to export the stored episodes)"
            )
        n = view.num_episodes
        episodes: Any = (view.episode(i) for i in range(n))
    else:
        reader = _open(source, fmt, layout, mapping, fps)
        n = reader.num_episodes
        episodes = iter(reader)
    if max_episodes is not None:
        n = min(n, max_episodes)
        episodes = islice(episodes, n)
    options: dict[str, Any] = {"fps": out_fps}
    skipped: list[str] = []
    if to == "lerobot":
        options.update(codec=codec, robot_type=robot_type, skipped=skipped)
    elif to == "hdf5":
        options.update(layout=hdf5_layout, compression=compression)
    elif to == "rlds":
        options.update(image_format=image_format, name=name)
    t0 = time.perf_counter()
    with _progress() as prog:
        task = prog.add_task("exporting", total=n)

        def tracked() -> Any:
            for ep in episodes:
                yield ep
                prog.advance(task)

        try:
            result = run_export(tracked(), out, to, **options)
        except (ValueError, FileExistsError) as e:
            raise typer.BadParameter(str(e)) from e
    took = time.perf_counter() - t0
    if to == "lerobot":
        if skipped:
            console.print(
                f"[yellow]note[/yellow]: left out {', '.join(skipped)} (LeRobot has no depth, "
                "point cloud or audio features)"
            )
        console.print(
            f"[green]exported[/green] {result['total_episodes']} episodes, "
            f"{result['total_frames']} frames at {result['fps']} fps to {out} (LeRobot v3.0) in "
            f"{took:.1f} s"
        )
        return
    label = {"hdf5": f"HDF5, {hdf5_layout} layout", "zarr": "Zarr replay buffer", "rlds": "RLDS"}
    console.print(
        f"[green]exported[/green] {result['episodes']} episodes, {result['steps']} steps at "
        f"{result['fps']:g} fps to {result['path']} ({label[to]}) in {took:.1f} s"
    )


@app.command()
def info(
    path: str = typer.Argument(
        ...,
        help="Packed dataset folder, a Hub dataset as hf://datasets/namespace/name, or an "
        "object storage URL (s3://, gs://, az://).",
    ),
    token: str | None = typer.Option(
        None, "--token", envvar="HF_TOKEN", show_envvar=False, help="Hub token for hf:// URLs."
    ),
    endpoint: str | None = typer.Option(
        None, "--endpoint", help="Hub URL for hf:// URLs; S3-compatible server (MinIO) for s3://."
    ),
    storage_option: list[str] | None = typer.Option(
        None, "--storage-option", "-S", help="Object storage option KEY=VALUE (repeatable)."
    ),
) -> None:
    """Show episodes, streams, rates and sizes of a packed dataset (local, Hub or bucket)."""
    from gripstream.format.writer import human_bytes
    from gripstream.objstore import is_object_url

    if path.startswith("hf://"):
        from gripstream.hub.cli import hub_info

        hub_info(path, token=token, endpoint=endpoint)
        return
    if is_object_url(path):
        from gripstream.hub.cli import object_info

        object_info(path, storage_option, endpoint)
        return
    m = json.loads((Path(path) / "manifest.json").read_text())
    table = Table(title=f"{m['name']}: {m['num_episodes']} episodes, {m['num_frames']} frames")
    for col in ("stream", "kind", "shape", "dtype", "rate Hz"):
        table.add_column(col)
    for name, s in m["streams"].items():
        table.add_row(name, s["kind"], str(tuple(s["shape"])), s["dtype"], f"{s['rate_hz']:.1f}")
    console.print(table)
    sizes = sorted(
        {
            f"{k} ({r['mode']})"
            for s in m["streams"].values()
            for k, r in s.get("renditions", {}).items()
        }
    )
    if sizes:
        console.print("renditions: " + ", ".join(sizes))
    p = m["pack"]
    video = f"codec {p['codec']}, crf {p['crf']}"
    if p.get("copy_video"):
        video = f"video as in the source where possible, else {video}"
    console.print(
        f"size {human_bytes(m['total_bytes'])} in {len(m['shards'])} shard(s); "
        f"profile {p['profile']}, {video}; source {m['source_format']}"
    )
    _print_floor(m)
    if m.get("fingerprint"):
        console.print(f"fingerprint {m['fingerprint'][:12]}")
    if m.get("tasks"):
        console.print(f"tasks ({len(m['tasks'])}): " + "; ".join(m["tasks"][:5]))


@app.command()
def stats(path: Path = typer.Argument(..., help="Packed dataset folder.")) -> None:
    """Print normalisation stats (mean, std, p01, p99 per column)."""
    data = json.loads((path / "norm_stats.json").read_text())
    for name, s in data.items():
        table = Table(title=f"{name} ({s['count']} samples)")
        for col in ("dim", "mean", "std", "min", "p01", "p99", "max"):
            table.add_column(col, justify="right")
        for d in range(len(s["mean"])):
            table.add_row(
                str(d), *(f"{s[k][d]:.4g}" for k in ("mean", "std", "min", "p01", "p99", "max"))
            )
        console.print(table)


@app.command()
def verify(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    hash_only: bool = typer.Option(
        False, "--hash-only", help="Only check content hashes (fast: no decoding)."
    ),
) -> None:
    """Check content hashes, then decode every stream and check lengths and timestamps."""
    import numpy as np

    from gripstream.format import GsxDataset
    from gripstream.schema import FINITE_KINDS
    from gripstream.versioning import verify_hashes

    ds = GsxDataset(path, cache_bytes=0)
    problems: list[str] = []
    with _progress() as prog:
        task = prog.add_task("hashing", total=ds.num_episodes)
        hash_problems, checked = verify_hashes(
            path, progress=lambda i: prog.update(task, completed=i)
        )
        problems.extend(hash_problems)
        if not hash_only:
            task = prog.add_task("decoding", total=ds.num_episodes)
            for e in range(ds.num_episodes):
                try:
                    for name in ds._episode_footer(e)["streams"]:
                        read, finite = 0, True
                        must_be_finite = ds._stream(e, name).kind in FINITE_KINDS
                        for data in ds.windows(e, name):
                            read += int(data.shape[0])
                            if must_be_finite and finite and data.dtype.kind == "f":
                                finite = bool(np.isfinite(data).all())
                        if read != ds.timestamps(e, name).shape[0]:
                            problems.append(f"episode {e} {name}: length mismatch")
                        if not finite:
                            problems.append(f"episode {e} {name}: NaN or inf values")
                except Exception as exc:  # noqa: BLE001
                    problems.append(f"episode {e}: {exc}")
                prog.advance(task)
    if checked < ds.num_episodes:
        console.print(
            f"[yellow]note[/yellow]: {ds.num_episodes - checked} episode(s) have no content "
            f"hash; run `gripstream hash {path}` to add them"
        )
    from gripstream.versioning import blur_summary

    for op in ds.manifest.get("lineage") or []:  # steps that changed pixels on purpose
        if op.get("op") == "blur":
            console.print(f"[cyan]blur[/cyan] {op.get('time', '')}: {escape(blur_summary(op))}")
    if problems:
        for p in problems[:50]:
            console.print(f"[red]x[/red] {escape(p)}")
        console.print(f"[red]{len(problems)} problem(s)[/red]")
        raise typer.Exit(code=1)
    what = "hashes match" if hash_only else "hashes match and episodes decode cleanly"
    console.print(f"[green]ok[/green]: {ds.num_episodes} episodes, {what}")


@app.command("hash")
def hash_cmd(path: Path = typer.Argument(..., help="Packed dataset folder.")) -> None:
    """Add content hashes and a fingerprint to a dataset packed before they existed."""
    from gripstream.versioning import hash_dataset, short

    n = json.loads((path / "manifest.json").read_text())["num_episodes"]
    with _progress() as prog:
        t = prog.add_task("hashing", total=n)
        m = hash_dataset(path, progress=lambda i: prog.update(t, completed=i))
    console.print(f"[green]ok[/green]: {n} episodes hashed, fingerprint {short(m['fingerprint'])}")


@app.command("diff")
def diff_cmd(
    a: Path = typer.Argument(..., help="First packed dataset."),
    b: Path = typer.Argument(..., help="Second packed dataset."),
    as_json: bool = typer.Option(False, "--json", help="Print the full diff as JSON."),
) -> None:
    """Compare two datasets by episode content: added, removed and shared episodes."""
    from gripstream.versioning import diff, short

    try:
        d = diff(a, b)
    except ValueError as e:
        console.print(f"[red]error[/red]: {escape(str(e))}")
        raise typer.Exit(code=2) from e
    if as_json:
        typer.echo(json.dumps(d, indent=1))
        return
    fa, fb = d["fingerprints"]
    if d["same"]:
        console.print(f"[green]identical[/green]: fingerprint {short(fa)}")
        return
    console.print(f"a {a} {short(fa)}\nb {b} {short(fb)}")
    st = d["streams"]
    for k, label in (("only_a", "streams only in a"), ("only_b", "streams only in b")):
        if st[k]:
            console.print(f"{label}: {', '.join(st[k])}")
    if st["changed"]:
        console.print(f"streams with a different shape or dtype: {', '.join(st['changed'])}")

    def fmt(xs: list[int]) -> str:
        return ",".join(map(str, xs[:40])) + (" ..." if len(xs) > 40 else "")

    console.print(
        f"{len(d['common'])} episodes in both" + (" (order differs)" if d["reordered"] else "")
    )
    console.print(f"{len(d['only_a'])} only in a: {fmt(d['only_a'])}")
    console.print(f"{len(d['only_b'])} only in b: {fmt(d['only_b'])}")


@app.command("log")
def log_cmd(path: Path = typer.Argument(..., help="Packed dataset folder.")) -> None:
    """Show how a dataset was made: pack, subset, split and merge steps, oldest first."""
    from gripstream.versioning import format_lineage, short

    m = json.loads((path / "manifest.json").read_text())
    console.print(
        f"{m['name']}: {m['num_episodes']} episodes, fingerprint {short(m.get('fingerprint'))}"
    )
    lines = format_lineage(m.get("lineage") or [])
    if not lines:
        console.print("no lineage recorded (packed before gripstream 0.2)")
    for line in lines:
        console.print(escape(line), highlight=False)


@app.command()
def bench(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    batch_size: int = typer.Option(64),
    num_workers: int = typer.Option(4),
    batches: int = typer.Option(100, help="Batches to time after warm-up."),
    chunk_len: int | None = typer.Option(16, help="Action chunk length (0 to disable)."),
    shuffle: str = typer.Option("interleave", help="interleave, block, chunk, global or none."),
    image_size: str | None = typer.Option(
        None, help="Resize cameras and depth to height x width (uses a stored rendition)."
    ),
    resize_mode: str = typer.Option("stretch", help="stretch, pad or crop."),
    no_renditions: bool = typer.Option(
        False, "--no-renditions", help="Decode full frames and resize even if a rendition fits."
    ),
) -> None:
    """Measure loader throughput (samples/s) and batch wait times on this machine."""
    import numpy as np

    from gripstream.loader import GsxTorchDataset, make_dataloader

    ds = GsxTorchDataset(
        path,
        chunk_len=chunk_len or None,
        image_dtype="uint8",
        image_size=image_size,
        resize_mode=resize_mode,
        use_renditions=not no_renditions,
    )
    dl = make_dataloader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=None if shuffle == "none" else shuffle,
    )
    if len(dl) == 0:
        raise typer.BadParameter(
            f"{len(ds)} samples make no full batch of {batch_size}: lower --batch-size"
        )
    it = iter(dl)

    def step() -> None:
        nonlocal it
        try:
            next(it)
        except StopIteration:  # an epoch ended: start the next one
            it = iter(dl)
            next(it)

    warm = min(5, max(1, batches // 10))
    for _ in range(warm):
        step()
    waits = []
    t0 = time.perf_counter()
    done = 0
    for _ in range(batches):
        t = time.perf_counter()
        step()
        waits.append(time.perf_counter() - t)
        done += 1
    total = time.perf_counter() - t0
    w = np.asarray(waits) * 1000
    console.print(
        f"{done * batch_size / total:.0f} samples/s over {done} batches of {batch_size} "
        f"({num_workers} workers, {shuffle} shuffle); "
        f"batch wait p50 {np.percentile(w, 50):.1f} ms, p95 {np.percentile(w, 95):.1f} ms"
    )


@app.command()
def review(
    paths: list[Path] = typer.Argument(
        None,
        help="Packed dataset folders, or folders that contain them (searched 2 levels deep). "
        "With --catalog and no paths: the catalog's local datasets.",
    ),
    host: str = typer.Option(
        "127.0.0.1", help="Address to bind. Keep the default so only this machine can connect."
    ),
    port: int = typer.Option(8765, help="Port (0 picks a free one)."),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open a browser tab."),
    cache_dir: Path | None = typer.Option(
        None, help="Keep browser-ready MP4s here between runs (default: a temp folder)."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Log every request."),
    team: Path | None = typer.Option(
        None,
        help="Team mode: logins, one review per reviewer, queues and agreement. The folder "
        "holds accounts (add them with `gripstream review-users`).",
    ),
    blind: bool = typer.Option(
        True,
        "--blind/--no-blind",
        help="Team mode: hide other reviewers' ratings of an episode until you rate it.",
    ),
    min_votes: int = typer.Option(
        1, min=1, help="Team mode: ratings an episode needs before the majority counts."
    ),
    secure_cookie: bool = typer.Option(
        False, help="Team mode: mark the login cookie Secure (when served over HTTPS)."
    ),
    catalog: Path | None = typer.Option(
        None, help="Catalog file (gripstream catalog): adds the catalog page at /catalog."
    ),
) -> None:
    """Open the review dashboard: play cameras, plot streams, rate and tag episodes.

    Annotations are saved to annotations.json inside each dataset folder. With --team, every
    reviewer logs in and keeps their own reviews (reviews.json); annotations.json gets the
    consensus.
    """
    from gripstream.review import serve
    from gripstream.review.server import TeamConfig

    paths = list(paths or [])
    if not paths and catalog is None:
        console.print("[red]error[/red]: give dataset folders, or --catalog FILE")
        raise typer.Exit(code=1)
    if catalog is not None and not catalog.exists():
        console.print(
            f"[red]error[/red]: {catalog} not found (make it with gripstream catalog add)"
        )
        raise typer.Exit(code=1)

    if host not in ("127.0.0.1", "localhost", "::1") and team is None:
        console.print(
            f"[yellow]warning[/yellow]: binding to {host} lets other machines on the network "
            "open the dashboard and edit annotations; there is no login (see --team)."
        )
    if team is not None and host not in ("127.0.0.1", "localhost", "::1") and not secure_cookie:
        console.print(
            "[yellow]note[/yellow]: passwords travel in plain HTTP; put the server behind an "
            "HTTPS proxy and pass --secure-cookie when other machines connect."
        )
    team_cfg = (
        None if team is None else TeamConfig(team, blind, min_votes, secure_cookie=secure_cookie)
    )

    def ready(url: str, app_: Any) -> None:
        for d in app_.datasets.values():
            console.print(f"  {d.id}: {d.root} ({d.manifest['num_episodes']} episodes)")
        if team_cfg is not None:
            console.print(f"  team mode: {len(app_.users.users)} accounts in {team}")
        if app_.catalog is not None:
            console.print(f"  catalog: {app_.catalog.path} at {url}catalog")
        console.print(f"[green]gripstream review[/green] running at {url}  (Ctrl+C to stop)")

    try:
        serve(
            paths,
            host,
            port,
            open_browser,
            cache_dir,
            quiet=not verbose,
            on_ready=ready,
            team=team_cfg,
            catalog=catalog,
        )
    except (FileNotFoundError, ValueError) as e:
        console.print(f"[red]error[/red]: {e}")
        raise typer.Exit(code=1) from e


@app.command("review-users")
def review_users(
    action: str = typer.Argument(..., help="list, add, passwd, role, disable, enable or remove."),
    state: Path = typer.Argument(..., help="The team folder passed to `review --team`."),
    name: str | None = typer.Argument(None, help="User name (not for list)."),
    admin: bool = typer.Option(False, "--admin", help="add/role: make the user an admin."),
    display: str = typer.Option("", help="add: name shown in the dashboard."),
    password_stdin: bool = typer.Option(
        False, help="add/passwd: read the password from stdin instead of prompting."
    ),
) -> None:
    """Manage team-mode accounts: list, add, passwd, role, disable, enable, remove.

    Passwords are stored as scrypt hashes in STATE/users.json (mode 0600). Changing a password
    or disabling a user ends their open sessions.
    """
    from gripstream.review.team import UserStore

    users = UserStore(state)
    if action == "list":
        table = Table("name", "display", "role", "status", "created")
        for u in sorted(users.users.values(), key=lambda u: u.name):
            status = "disabled" if u.disabled else "active"
            table.add_row(u.name, u.display or u.name, u.role, status, u.created)
        console.print(table)
        return
    if action not in ("add", "passwd", "role", "disable", "enable", "remove"):
        console.print(f"[red]error[/red]: unknown action {action!r}")
        raise typer.Exit(code=2)
    if not name:
        console.print(f"[red]error[/red]: {action} needs a user name")
        raise typer.Exit(code=2)

    def ask_password() -> str:
        if password_stdin:
            return sys.stdin.readline().rstrip("\n")
        return str(typer.prompt("password", hide_input=True, confirmation_prompt=True))

    try:
        if action == "add":
            u = users.add(name, ask_password(), "admin" if admin else "reviewer", display)
            console.print(f"added {u.role} {u.name}")
        elif action == "passwd":
            users.update(name, password=ask_password())
            console.print(f"changed the password of {name}")
        elif action == "role":
            u = users.update(name, role="admin" if admin else "reviewer")
            console.print(f"{u.name} is now {u.role}")
        elif action in ("disable", "enable"):
            users.update(name, disabled=action == "disable")
            console.print(f"{action}d {name}")
        else:
            users.remove(name)
            console.print(f"removed {name} (their reviews stay in reviews.json)")
    except (KeyError, ValueError) as e:
        console.print(f"[red]error[/red]: {str(e).strip(chr(39))}")
        raise typer.Exit(code=1) from e


@app.command("annotations")
def annotations_cmd(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    select: str | None = typer.Option(
        None,
        help="Print matching episode positions, comma separated: good, bad, unreviewed, "
        "not-bad, or tag:<name>.",
    ),
) -> None:
    """Summarise review annotations, or list episodes for a training split."""
    from gripstream.annotations import Annotations

    m = json.loads((path / "manifest.json").read_text())
    n = int(m["num_episodes"])
    ann = Annotations.load(path)
    if select is not None:
        if select in ("good", "bad"):
            picked = ann.select(select)
        elif select == "not-bad":
            picked = ann.select(exclude_bad=True, num_episodes=n)
        elif select == "unreviewed":
            picked = [p for p in range(n) if ann.get(p).rating is None]
        elif select.startswith("tag:"):
            picked = ann.select(tags=[select[4:]])
        else:
            console.print(f"[red]error[/red]: unknown selection {select!r}")
            raise typer.Exit(code=2)
        typer.echo(",".join(str(p) for p in picked))
        return
    rated = [ann.get(p).rating for p in range(n)]
    console.print(
        f"{n} episodes: {rated.count('good')} good, {rated.count('bad')} bad, "
        f"{rated.count(None)} not reviewed; {sum(len(a.marks) for a in ann.episodes.values())} "
        f"marks"
    )
    tags: dict[str, int] = {}
    for a in ann.episodes.values():
        for t in a.tags:
            tags[t] = tags.get(t, 0) + 1
    if tags:
        table = Table(title="tags")
        table.add_column("tag")
        table.add_column("episodes", justify="right")
        for t, c in sorted(tags.items(), key=lambda kv: (-kv[1], kv[0])):
            table.add_row(t, str(c))
        console.print(table)


# -- dataset tools: subset, split, merge -----------------------------------------------------

EpisodesOpt = typer.Option(None, "--episodes", help="Episode positions, e.g. 0,3,5-9.")
TaskOpt = typer.Option(None, "--task", help="Keep episodes whose task matches this regex.")
SelectOpt = typer.Option(
    None,
    "--select",
    help="Review selection: good, bad, unreviewed, not-bad or tag:<name>; join with + for AND.",
)
QualityOpt = typer.Option(
    None, "--quality", help="Worst quality.json status to keep: pass, or warn (drops failures)."
)
MinLenOpt = typer.Option(None, "--min-length", help="Drop episodes shorter than N samples.")
MinScoreOpt = typer.Option(
    None,
    "--min-score",
    help="Keep episodes whose learned P(good) in scores.json is at least this (gripstream score).",
)
MinInfluenceOpt = typer.Option(
    None,
    "--min-influence",
    help="Keep episodes whose standardised influence in influence.json is at least this; "
    "negative scores hurt the held-out loss (gripstream influence).",
)
DedupeOpt = typer.Option(
    False,
    "--drop-duplicates",
    help="Keep only the first episode of each duplicates.json group (gripstream dedupe).",
)
StreamsOpt = typer.Option(None, "--streams", help="Keep only these streams (comma separated).")
OverwriteOpt = typer.Option(False, "--overwrite", help="Replace a non-empty output folder.")


def _filters(
    episodes: str | None,
    task: str | None,
    select: str | None,
    quality: str | None,
    min_length: int | None,
    drop_duplicates: bool = False,
    min_score: float | None = None,
    min_influence: float | None = None,
) -> dict[str, Any]:
    from gripstream.tools import parse_episode_list

    f: dict[str, Any] = {}
    if episodes is not None:
        f["episodes"] = parse_episode_list(episodes)
    if task is not None:
        f["task"] = task
    if select is not None:
        f["annotations"] = select
    if quality is not None:
        f["quality"] = quality
    if min_length is not None:
        f["min_length"] = min_length
    if drop_duplicates:
        f["drop_duplicates"] = True
    if min_score is not None:
        f["min_score"] = min_score
    if min_influence is not None:
        f["min_influence"] = min_influence
    return f


def _split_list(s: str | None) -> list[str] | None:
    return None if s is None else [x.strip() for x in s.split(",") if x.strip()]


def _tool_error(e: Exception) -> typer.Exit:
    console.print(f"[red]error[/red]: {escape(str(e))}")
    return typer.Exit(code=2)


rendition_app = typer.Typer(
    help="Add, drop or list stored training-resolution copies of cameras and depth.",
    no_args_is_help=True,
)
app.add_typer(rendition_app, name="rendition")


@rendition_app.command("add")
def rendition_add(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    size: str = typer.Argument(..., help="Height x width, for example 224x224."),
    mode: str = typer.Option("stretch", help="stretch, pad or crop."),
    streams: str | None = typer.Option(
        None, help="Comma-separated camera or depth streams (default: all of them)."
    ),
    workers: int | None = typer.Option(None, help="Encoder threads (default: CPU count)."),
) -> None:
    """Encode a SIZE copy of every camera and depth stream; full-resolution data is copied
    unchanged and hashes stay the same."""
    from gripstream.format.writer import human_bytes
    from gripstream.renditions import add_rendition

    before = json.loads((path / "manifest.json").read_text())
    try:
        with _progress() as prog:
            t = prog.add_task("encoding", total=int(before["num_episodes"]))
            m = add_rendition(
                path,
                size,
                mode,
                streams=_split_list(streams),
                workers=workers,
                progress=lambda i: prog.update(t, completed=i),
            )
    except (ValueError, KeyError) as e:
        raise _tool_error(e) from e
    extra = int(m["total_bytes"]) - int(before["total_bytes"])
    console.print(
        f"[green]added[/green] {size} ({mode}): {human_bytes(m['total_bytes'])} in all, "
        f"{extra / max(1, int(before['total_bytes'])):+.0%}"
    )


@rendition_app.command("drop")
def rendition_drop(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    size: str = typer.Argument(..., help="Height x width, for example 224x224."),
    streams: str | None = typer.Option(None, help="Comma-separated streams (default: all)."),
) -> None:
    """Remove a stored rendition."""
    from gripstream.format.writer import human_bytes
    from gripstream.renditions import drop_rendition

    try:
        m = drop_rendition(path, size, streams=_split_list(streams))
    except (ValueError, KeyError) as e:
        raise _tool_error(e) from e
    console.print(f"[green]dropped[/green] {size}: {human_bytes(m['total_bytes'])} in all")


@rendition_app.command("list")
def rendition_list(path: Path = typer.Argument(..., help="Packed dataset folder.")) -> None:
    """Show the stored renditions of each stream."""
    from gripstream.renditions import list_renditions

    found = list_renditions(path)
    if not found:
        console.print("no renditions")
    for name, rs in found.items():
        console.print(f"{name}: " + ", ".join(f"{k} ({r['mode']})" for k, r in rs.items()))


@app.command()
def subset(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    out: Path = typer.Option(..., "--out", "-o", help="Output folder."),
    episodes: str | None = EpisodesOpt,
    task: str | None = TaskOpt,
    select: str | None = SelectOpt,
    quality: str | None = QualityOpt,
    min_length: int | None = MinLenOpt,
    drop_duplicates: bool = DedupeOpt,
    min_score: float | None = MinScoreOpt,
    min_influence: float | None = MinInfluenceOpt,
    streams: str | None = StreamsOpt,
    overwrite: bool = OverwriteOpt,
) -> None:
    """Copy the selected episodes into a new dataset (no re-encode)."""
    from gripstream.format.writer import human_bytes
    from gripstream.tools import select_episodes
    from gripstream.tools import subset as do_subset

    try:
        positions = select_episodes(
            path,
            **_filters(
                episodes,
                task,
                select,
                quality,
                min_length,
                drop_duplicates,
                min_score,
                min_influence,
            ),
        )
        if not positions:
            raise ValueError("no episode matches the filters")
        with _progress() as prog:
            t = prog.add_task("copying", total=len(positions))
            m = do_subset(
                path,
                out,
                positions,
                streams=_split_list(streams),
                overwrite=overwrite,
                progress=lambda i: prog.update(t, completed=i),
            )
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        raise _tool_error(e) from e
    console.print(
        f"[green]wrote[/green] {m['num_episodes']} episodes, {m['num_frames']} frames, "
        f"{human_bytes(m['total_bytes'])} to {out}"
    )


@app.command()
def split(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    out: Path = typer.Option(..., "--out", "-o", help="Folder that gets one dataset per split."),
    ratios: str = typer.Option("train=0.9,val=0.1", help="Split names and fractions."),
    seed: int = typer.Option(0, help="Shuffle seed."),
    stratify_task: bool = typer.Option(
        False, "--stratify-task", help="Split each task on its own."
    ),
    episodes: str | None = EpisodesOpt,
    task: str | None = TaskOpt,
    select: str | None = SelectOpt,
    quality: str | None = QualityOpt,
    min_length: int | None = MinLenOpt,
    drop_duplicates: bool = DedupeOpt,
    min_score: float | None = MinScoreOpt,
    min_influence: float | None = MinInfluenceOpt,
    streams: str | None = StreamsOpt,
    overwrite: bool = OverwriteOpt,
) -> None:
    """Split a dataset into train/val/test datasets by episode (no re-encode)."""
    from gripstream.tools import parse_ratios, select_episodes
    from gripstream.tools import split as do_split

    try:
        r = parse_ratios(ratios)
        filters = _filters(
            episodes, task, select, quality, min_length, drop_duplicates, min_score, min_influence
        )
        total = len(select_episodes(path, **filters))
        with _progress() as prog:
            t = prog.add_task("splitting", total=total)
            result = do_split(
                path,
                out,
                r,
                seed=seed,
                stratify_task=stratify_task,
                streams=_split_list(streams),
                overwrite=overwrite,
                progress=lambda i: prog.update(t, completed=i),
                **filters,
            )
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        raise _tool_error(e) from e
    for k, m in result.items():
        console.print(f"{k}: {m['num_episodes']} episodes, {m['num_frames']} frames -> {out / k}")


@app.command()
def merge(
    paths: list[Path] = typer.Argument(..., help="Two or more packed dataset folders."),
    out: Path = typer.Option(..., "--out", "-o", help="Output folder."),
    rename: list[str] = typer.Option(
        [], "--rename", help="Rename a stream in every source: old=new (repeatable)."
    ),
    common: bool = typer.Option(
        False, "--common-streams", help="Keep only the streams that every source has."
    ),
    streams: str | None = StreamsOpt,
    renumber: bool = typer.Option(
        False, "--renumber", help="Number episodes 0..N-1 (automatic when indices collide)."
    ),
    overwrite: bool = OverwriteOpt,
) -> None:
    """Concatenate datasets with matching streams (no re-encode)."""
    from gripstream.format.writer import human_bytes
    from gripstream.tools import merge as do_merge

    rn = {}
    for r in rename:
        old, _, new = r.partition("=")
        if not new:
            raise _tool_error(ValueError(f"bad --rename {r!r}: use old=new"))
        rn[old] = new
    try:
        total = sum(json.loads((p / "manifest.json").read_text())["num_episodes"] for p in paths)
        with _progress() as prog:
            t = prog.add_task("merging", total=total)
            m = do_merge(
                paths,
                out,
                rename=rn or None,
                streams=_split_list(streams),
                common_streams=common,
                renumber=True if renumber else None,
                overwrite=overwrite,
                progress=lambda i: prog.update(t, completed=i),
            )
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        raise _tool_error(e) from e
    console.print(
        f"[green]merged[/green] {len(paths)} datasets: {m['num_episodes']} episodes, "
        f"{m['num_frames']} frames, {human_bytes(m['total_bytes'])} to {out}"
    )


@app.command("edits")
def edits_cmd(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    clear: str | None = typer.Option(
        None, help="Revert the edits of these positions (for example 0,3,5-7) or 'all'."
    ),
) -> None:
    """Show the episode edits (trims, cut sections, splits) made in the review dashboard."""
    from gripstream.edits import EditPlan, Edits, EpisodeEdits
    from gripstream.format import GsxDataset
    from gripstream.tools import parse_episode_list

    ed = Edits.load(path)
    if clear:
        todo = list(ed.episodes) if clear == "all" else parse_episode_list(clear)
        for pos in todo:
            ed.set(pos, EpisodeEdits(), save=False)
        ed.save()
        console.print(f"reverted {len(todo)} episodes")
    plan = EditPlan(GsxDataset(path, cache_bytes=0), ed)
    summ = plan.summary()

    def t(v: float | None) -> str:
        return "-" if v is None else f"{v:.3f}"

    for pos, e in sorted(ed.episodes.items()):
        bits = [f"keep {t(e.start)} to {t(e.end)} s"] if e.start or e.end else []
        bits += [f"cut {a:.3f}-{b:.3f}" for a, b in e.cuts]
        bits += [f"split at {s:.3f}" for s in e.splits]
        n = sum(1 for p in plan.pieces if p.pos == pos)
        console.print(f"position {pos}: {', '.join(bits)} -> {n} episodes")
    for d in summ["dropped"]:
        console.print(
            f"[yellow]dropped[/yellow] position {d['pos']} {t(d['t_start'])} to "
            f"{t(d['t_end'])} s: no samples of {', '.join(d['missing'])}"
        )
    console.print(
        f"{summ['edited_episodes']} edited of {summ['episodes']} episodes; edited view: "
        f"{summ['pieces']} episodes, {summ['frames']} frames, fingerprint "
        f"{(summ['fingerprint'] or '-')[:12]}"
    )


@app.command("apply-edits")
def apply_edits_cmd(
    path: Path = typer.Argument(..., help="Packed dataset folder with an edits.json."),
    out: Path = typer.Argument(..., help="Output folder for the clean copy."),
    name: str | None = typer.Option(None, help="Dataset name (default: the folder name)."),
    overwrite: bool = OverwriteOpt,
) -> None:
    """Write a clean copy with the edits applied: each kept piece becomes an episode. Only
    the video chunks a cut passes through are encoded again."""
    from gripstream.edits import EditPlan
    from gripstream.format import GsxDataset
    from gripstream.format.writer import human_bytes
    from gripstream.tools import apply_edits

    try:
        total = len(EditPlan(GsxDataset(path, cache_bytes=0)).pieces)
        with _progress() as prog:
            t = prog.add_task("writing", total=total)
            m = apply_edits(
                path,
                out,
                name=name,
                overwrite=overwrite,
                progress=lambda i: prog.update(t, completed=i),
            )
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        raise _tool_error(e) from e
    console.print(
        f"[green]wrote[/green] {m['num_episodes']} episodes, {m['num_frames']} frames, "
        f"{human_bytes(m['total_bytes'])} to {out} (fingerprint {m['fingerprint'][:12]})"
    )


from gripstream.catalog.cli import catalog_app  # noqa: E402

app.add_typer(catalog_app, name="catalog")

from gripstream.hub.cli import pull_cmd, push_cmd  # noqa: E402

app.command("push")(push_cmd)
app.command("pull")(pull_cmd)

from gripstream.record.cli import record_cmd  # noqa: E402

app.command("record")(record_cmd)

from gripstream.masks.cli import masks_app  # noqa: E402

app.add_typer(masks_app, name="masks")

from gripstream.blur.cli import blur_cmd  # noqa: E402

app.command("blur")(blur_cmd)

from gripstream.server.cli import serve_cmd  # noqa: E402

app.command("serve")(serve_cmd)

from gripstream.play.cli import play_cmd  # noqa: E402

app.command("play")(play_cmd)
from gripstream.evals.cli import eval_app  # noqa: E402

app.add_typer(eval_app, name="eval")

from gripstream.influence.cli import influence as _influence_cmd  # noqa: E402

app.command("influence")(_influence_cmd)


if __name__ == "__main__":
    app()

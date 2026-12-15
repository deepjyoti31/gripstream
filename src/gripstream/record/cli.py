"""`gripstream record`: ROS 2 topics into a packed dataset (registered in gripstream.cli)."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape

console = Console()


def record_cmd(
    out: Path = typer.Argument(..., help="Dataset folder (new, or one to add episodes to)."),
    topic: list[str] = typer.Option(
        [],
        "--topic",
        "-t",
        help="Topic to record (repeat). Default: every published topic with a supported type.",
    ),
    mapping: Path | None = typer.Option(
        None, "--mapping", help="Topic mapping JSON, the same file `gripstream pack` takes."
    ),
    task: str | None = typer.Option(None, help="Task text for the episodes."),
    name: str | None = typer.Option(None, help="Dataset name (default: the folder name)."),
    auto_start: bool = typer.Option(
        False, "--auto-start", help="Start an episode when messages start to arrive."
    ),
    idle_stop: float | None = typer.Option(
        None, "--idle-stop", help="Stop the episode after this many seconds without messages."
    ),
    max_duration: float | None = typer.Option(
        None, "--max-duration", help="Stop each episode after this many seconds."
    ),
    episodes: int | None = typer.Option(None, help="End the session after N kept episodes."),
    keys: bool | None = typer.Option(
        None,
        "--keys/--no-keys",
        help="Space or enter starts and stops, d discards, q quits (default: on in a terminal).",
    ),
    use_sim_time: bool = typer.Option(
        False, "--use-sim-time", help="Stamp header-less messages with /clock (bag replays)."
    ),
    receive_time: bool = typer.Option(
        False, "--receive-time", help="Stamp every message on arrival, ignoring header.stamp."
    ),
    discover: float = typer.Option(2.0, help="Seconds to wait for publishers before subscribing."),
    profile: str | None = typer.Option(
        None, help="compact (default, smallest) or random_access (faster seeks)."
    ),
    codec: str | None = typer.Option(
        None, help="Camera codec: h264 (default), h265, av1 or ffv1 (lossless)."
    ),
    crf: int | None = typer.Option(None, help="Video quality, lower is better (default 23)."),
    encoder: str = typer.Option(
        "auto",
        help="auto (the Jetson's NVENC when there is one, encoding cameras while they "
        "record), jetson or cpu (raw spill, encoded after each episode).",
    ),
    camera_fps: float = typer.Option(
        30.0, help="Nominal camera rate for live hardware encoding (sets the GOP in frames)."
    ),
    quality: str = typer.Option(
        "standard", help="Quality profile for the per-episode checks, or none."
    ),
    episodes_per_shard: int = typer.Option(
        1, help="Episodes per shard; each closed shard is a checkpoint."
    ),
    salvage: bool = typer.Option(
        False, help="After a crash, also pack what the interrupted episode had recorded."
    ),
    status_every: float = typer.Option(
        5.0, help="Seconds between status lines while recording (0: none)."
    ),
) -> None:
    """Record ROS 2 topics into episodes, encoded and checked while you record.

    Topics become streams as `gripstream pack` does for a ROS bag (same names, same mapping
    file). Episodes start and stop on keys, on the node's ~/start, ~/stop and ~/discard
    services (std_srvs/Trigger), or by --auto-start with --idle-stop or --max-duration. Each
    closed episode is packed in the background and checkpointed; after a crash, run the same
    command again and closed episodes are packed first. Needs rclpy from a ROS 2 install.
    """
    from gripstream.cli import _check_encoder
    from gripstream.format import PackOptions
    from gripstream.record import Recorder
    from gripstream.record.control import EpisodeControl, KeyControl
    from gripstream.record.recorder import EpisodeInfo
    from gripstream.record.ros2 import run_ros2

    _check_encoder(encoder, codec)
    given = profile is not None or codec is not None or crf is not None
    opts = (
        PackOptions(
            profile=profile or "compact", codec=codec or "h264", crf=23 if crf is None else crf
        )
        if given or not (out / "manifest.json").exists()
        else None
    )
    topics_map = json.loads(mapping.read_text())["topics"] if mapping else None
    if topics_map is not None and task is None:
        task = json.loads(mapping.read_text()).get("task")  # type: ignore[union-attr]

    def event(e: EpisodeInfo) -> None:
        if e.status == "recording":
            console.print(f"[cyan]episode {e.index}[/cyan] recording")
        elif e.status == "closed":
            console.print(f"episode {e.index} stopped: {e.duration_s:.1f} s, packing")
        elif e.status == "packed":
            q = f", quality {e.quality}" if e.quality else ""
            flags = f" ({', '.join(e.flags)})" if e.flags else ""
            console.print(
                f"[green]episode {e.index} packed[/green] in {e.pack_seconds:.1f} s{q}{flags}"
            )
        else:
            why = f": {escape(e.error)}" if e.error else ""
            console.print(f"[yellow]episode {e.index} {e.status}[/yellow]{why}")

    try:
        rec = Recorder(
            out,
            name=name,
            options=opts,
            task=task,
            quality=None if quality.lower() == "none" else quality,
            episodes_per_shard=episodes_per_shard,
            salvage=salvage,
            source="ros2",
            on_event=event,
            encoder=encoder,
            camera_fps=camera_fps,
        )
    except (ValueError, OSError) as e:
        console.print(f"[red]error[/red]: {escape(str(e))}")
        raise typer.Exit(code=1) from e
    if rec.pending:
        console.print(f"packing {rec.pending} episode(s) left by an earlier run")
    if rec.live_encoder:
        console.print(f"cameras are encoded live ({rec.live_encoder}, Jetson NVENC)")
    control = EpisodeControl(
        rec,
        auto_start=auto_start,
        idle_stop_s=idle_stop,
        max_duration_s=max_duration,
        max_episodes=episodes,
        task=task,
    )
    key_ctl = None
    if keys or (keys is None and KeyControl.available()):
        key_ctl = KeyControl(control).start()
        console.print("keys: space/enter start or stop, d discard, q quit")
    try:
        run_ros2(
            rec,
            control,
            topics=topic or None,
            mapping=topics_map,
            discover_seconds=discover,
            use_sim_time=use_sim_time,
            use_header_stamp=not receive_time,
            log=lambda m: console.print(escape(m)),
            status_every=status_every,
        )
    except ImportError as e:
        rec.close(discard_open=True)
        console.print(f"[red]error[/red]: {escape(str(e))}")
        raise typer.Exit(code=1) from e
    finally:
        if key_ctl is not None:
            key_ctl.stop()
    console.print("finishing: packing the last episodes")
    m = rec.close()
    console.print(
        f"[green]done[/green]: {out} has {m['num_episodes']} episodes, {m['num_frames']} frames"
    )

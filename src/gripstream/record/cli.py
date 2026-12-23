"""`gripstream record`: ROS 2 topics into a packed dataset (registered in gripstream.cli)."""

from __future__ import annotations

import json
from functools import partial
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
        None, help="compact (default for h264, smallest) or random_access (faster seeks)."
    ),
    codec: str | None = typer.Option(
        None, help="Camera codec: h264 (default when recording), h265, av1 or ffv1 (lossless)."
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
    service: bool = typer.Option(
        False,
        "--service",
        help="Run unattended (robot boot): no keys, SIGTERM or SIGINT finish cleanly, "
        "uploads, buttons and the status page below.",
    ),
    ros_python: str | None = typer.Option(
        None,
        "--ros-python",
        help="Run the ROS 2 node in this Python (JetPack 5: python3, whose rclpy is for "
        "Python 3.8) and pass messages over a pipe.",
    ),
    upload: list[str] = typer.Option(
        [],
        "--upload",
        help="Copy packed episodes here in the background, resuming after network drops "
        "(folder, sftp://, s3://, gs://, hf://datasets/<repo>, ...; repeat).",
    ),
    blur: str | None = typer.Option(
        None,
        "--blur",
        help="Blur before packing: faces, or faces+people (see `gripstream blur`).",
    ),
    hold_takes: bool = typer.Option(
        False,
        "--hold-takes",
        help="Keep stopped episodes as unsaved takes; save (or a long button press) keeps one.",
    ),
    take_budget: str | None = typer.Option(
        None, help="Disk for unsaved takes before the oldest go, e.g. 20GB (with --hold-takes)."
    ),
    min_free: str | None = typer.Option(
        "2GB", help="Refuse new episodes below this much free disk; stop below half (none: off)."
    ),
    status_port: int | None = typer.Option(
        None, help="Serve a status page, GET /status and POST /command on this port."
    ),
    status_host: str = typer.Option(
        "127.0.0.1", help="Address for the status page (0.0.0.0: the whole network)."
    ),
    status_token: str | None = typer.Option(
        None,
        envvar="GRIPSTREAM_STATUS_TOKEN",
        help="Token that commands from other machines must send.",
    ),
    status_file: Path | None = typer.Option(
        None, help="Write the status as JSON to this file once a second."
    ),
    gpio_button: Path | None = typer.Option(
        None,
        help="Start/stop button on a GPIO value file (/sys/class/gpio/gpioN/value, pressed "
        "reads 0). Hold 2 s: save the newest take, or discard while recording.",
    ),
    usb_button: Path | None = typer.Option(
        None, help="Start/stop button, pedal or keyboard: a /dev/input/event* device."
    ),
    button_key: int | None = typer.Option(
        None, help="Key code for --usb-button (default: any key; 57 space, 28 enter)."
    ),
    operator: bool = typer.Option(
        False,
        "--operator",
        help="Serve the teleop operator app on the status page (port 8765 unless "
        "--status-port): prompts, previews, keep or discard, live warnings, operator stats.",
    ),
    prompts: Path | None = typer.Option(
        None,
        help="Task prompts for the operator app: a text file (one per line) or JSON.",
    ),
    prompt_repeats: int = typer.Option(1, help="Kept episodes to record for each prompt."),
    reset_time: float = typer.Option(
        0.0, help="Operator app: reset countdown after each episode, in seconds."
    ),
    auto_next: bool = typer.Option(
        False, "--auto-next", help="Operator app: start the next episode when the reset ends."
    ),
    min_length: float | None = typer.Option(
        None, help="Live warning for episodes shorter than this many seconds."
    ),
    max_length: float | None = typer.Option(
        None, help="Live warning while an episode runs longer than this many seconds."
    ),
    freeze_after: float = typer.Option(
        1.0, help="Live warning when a camera repeats one frame this long (0: off)."
    ),
    gripper_idle: float = typer.Option(
        15.0, help="Live warning when no gripper column moves this long in an episode (0: off)."
    ),
    systemd_unit: bool = typer.Option(
        False,
        "--systemd-unit",
        help="Print a systemd unit that runs this command with --service at boot, and exit.",
    ),
    unit_user: str | None = typer.Option(None, help="User for --systemd-unit."),
    ros_setup: str | None = typer.Option(
        None, help="ROS 2 setup script the unit sources (e.g. /opt/ros/humble/setup.bash)."
    ),
) -> None:
    """Record ROS 2 topics into episodes, encoded and checked while you record.

    Topics become streams as `gripstream pack` does for a ROS bag (same names, same mapping
    file). Episodes start and stop on keys, on the node's ~/start, ~/stop and ~/discard
    services (std_srvs/Trigger), or by --auto-start with --idle-stop or --max-duration. Each
    closed episode is packed in the background and checkpointed; after a crash, run the same
    command again and closed episodes are packed first. Needs rclpy from a ROS 2 install
    (here, or in the Python that --ros-python names).

    On a robot, --service runs it unattended; --systemd-unit prints the unit that starts it
    at boot. Commands also arrive as text on the node's ~/command topic, and with
    --status-port the node publishes its status as JSON on ~/status.
    """
    import sys

    if systemd_unit:
        from gripstream.record.service import systemd_unit as unit_text

        argv = [a for a in sys.argv[2:] if a not in ("--systemd-unit", "--service")]
        argv = _drop_unit_options(argv)
        print(unit_text(argv, user=unit_user, ros_setup=ros_setup, working_dir=str(Path.cwd())))
        return

    from gripstream.cli import _check_encoder
    from gripstream.format import PackOptions
    from gripstream.record import Recorder
    from gripstream.record.control import EpisodeControl, KeyControl
    from gripstream.record.recorder import EpisodeInfo
    from gripstream.record.ros2 import run_ros2, run_ros_bridge

    _check_encoder(encoder, codec)
    given = profile is not None or codec is not None or crf is not None
    opts = (
        PackOptions(  # live recording stays on H.264: fast enough to keep up, and Jetson NVENC
            profile=profile or "",
            codec=codec or "h264",
            crf=-1 if crf is None else crf,
            min_psnr=0.0,  # checking every frame would take time from the recording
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
            console.print(
                f"episode {e.index} stopped: {e.duration_s:.1f} s"
                + ("" if rec.hold_takes else ", packing")
            )
        elif e.status == "packed":
            q = f", quality {e.quality}" if e.quality else ""
            flags = f" ({', '.join(e.flags)})" if e.flags else ""
            console.print(
                f"[green]episode {e.index} packed[/green] in {e.pack_seconds:.1f} s{q}{flags}"
            )
        else:
            why = f": {escape(e.error)}" if e.error else ""
            console.print(f"[yellow]episode {e.index} {e.status}[/yellow]{why}")

    blur_opts = None
    if blur is not None:
        from gripstream.blur import BlurOptions

        parts = {p.strip() for p in blur.split("+")}
        if not parts <= {"faces", "people"}:
            console.print("[red]error[/red]: --blur takes faces, people or faces+people")
            raise typer.Exit(code=2)
        blur_opts = BlurOptions(faces="faces" in parts, people="people" in parts)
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
            hold_takes=hold_takes,
            take_budget_bytes=_size(take_budget),
            blur=blur_opts,
        )
    except (ValueError, OSError, ImportError) as e:
        console.print(f"[red]error[/red]: {escape(str(e))}")
        raise typer.Exit(code=1) from e
    if rec.pending:
        console.print(f"packing {rec.pending} episode(s) left by an earlier run")
    if rec.live_encoder:
        console.print(f"cameras are encoded live ({rec.live_encoder}, Jetson NVENC)")
    from gripstream.record import service as svc

    control = EpisodeControl(
        rec,
        auto_start=auto_start,
        idle_stop_s=idle_stop,
        max_duration_s=max_duration,
        max_episodes=episodes,
        task=task,
    )

    def log(m: str) -> None:
        console.print(escape(m))

    buttons: list[svc.Button] = []
    if gpio_button is not None:
        buttons.append(svc.ButtonPoller(control, gpio_button))
    if usb_button is not None:
        buttons.append(svc.InputButton(control, usb_button, key=button_key))
    app = None
    if operator or prompts is not None:
        from gripstream.record.live import LiveChecks, LiveMonitor
        from gripstream.record.operator import OperatorApp, PromptQueue, load_prompts

        if status_port is None:
            status_port = 8765
        queue = PromptQueue(
            [(t, n * prompt_repeats) for t, n in load_prompts(prompts)] if prompts else None,
            state_path=out / ".recording" / "prompts.json",
        )
        checks = LiveChecks(
            freeze_s=freeze_after or None,
            gripper_idle_s=gripper_idle or None,
            min_episode_s=min_length,
            max_episode_s=max_length,
        )
        app = OperatorApp(
            rec,
            control,
            monitor=LiveMonitor(checks, names=rec.names),
            prompts=queue,
            reset_s=reset_time,
            auto_next=auto_next,
        )
    min_free_bytes = _size(min_free) if (service or upload or status_port) else None
    runner = svc.RecordService(
        rec,
        control,
        uploads=[svc.Uploader(out, u, log=log) for u in upload],
        buttons=buttons,
        min_free_bytes=min_free_bytes,
        status_host=status_host,
        status_port=status_port,
        status_token=status_token,
        status_file=status_file,
        operator=app,
    )
    if runner.disk is not None:
        control.start_guard = runner.allow_start
    runner.start()
    if runner.server is not None:
        page = "operator app" if app is not None else "status page"
        console.print(f"{page}: http://{status_host}:{runner.server.port}/")
    for u in upload:
        console.print(f"uploading packed episodes to {escape(u)}")
    key_ctl = None
    if not service and (keys or (keys is None and KeyControl.available())):
        key_ctl = KeyControl(control).start()
        console.print("keys: space/enter start or stop, d discard, q quit")
    restore = svc.finish_on_signals(control) if service else None
    try:
        run = run_ros2 if ros_python is None else partial(run_ros_bridge, python=ros_python)
        run(
            rec,
            control,
            topics=topic or None,
            mapping=topics_map,
            discover_seconds=discover,
            use_sim_time=use_sim_time,
            use_header_stamp=not receive_time,
            log=log,
            status_every=status_every,
            status_json=runner.status,
            on_tick=runner.tick,
        )
    except (ImportError, OSError, TimeoutError) as e:
        if app is not None:
            app.close()
        runner.close(upload_timeout=0)
        rec.close(discard_open=True)
        console.print(f"[red]error[/red]: {escape(str(e))}")
        raise typer.Exit(code=1) from e
    finally:
        if key_ctl is not None:
            key_ctl.stop()
        if restore is not None:
            restore()
    if app is not None:
        app.close()  # a take still waiting for keep or discard is kept
    console.print("finishing: packing the last episodes")
    m = rec.close()
    if upload:
        console.print("finishing: last upload (up to 60 s)")
    runner.close(upload_timeout=60.0 if upload else 0)
    console.print(
        f"[green]done[/green]: {out} has {m['num_episodes']} episodes, {m['num_frames']} frames"
    )


def _size(text: str | None) -> int | None:
    from gripstream.format.writer import parse_bytes

    if text is None or text.strip().lower() in ("", "none", "0"):
        return None
    return parse_bytes(text)


_UNIT_VALUE_OPTIONS = ("--unit-user", "--ros-setup")


def _drop_unit_options(argv: list[str]) -> list[str]:
    """`record` arguments without the ones that only shape the printed unit."""
    out: list[str] = []
    skip = False
    for a in argv:
        if skip:
            skip = False
            continue
        if a in _UNIT_VALUE_OPTIONS:
            skip = True
            continue
        if a.startswith(tuple(o + "=" for o in _UNIT_VALUE_OPTIONS)):
            continue
        out.append(a)
    return out

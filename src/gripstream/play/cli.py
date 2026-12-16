"""`gripstream play`: publish a packed dataset's episodes to ROS 2 topics."""

from __future__ import annotations

import json
import signal
from pathlib import Path
from typing import Any

import typer


def play_cmd(
    dataset: str = typer.Argument(..., help="Packed dataset folder or URL."),
    episodes: str | None = typer.Option(
        None, "--episodes", "-e", help="Positions to play, e.g. 0-9,12 (default: all)."
    ),
    rate: float = typer.Option(1.0, help="Play speed: 2 is twice as fast, 0.5 half."),
    loop: bool = typer.Option(False, "--loop", help="Repeat the episodes until stopped."),
    clock: bool = typer.Option(True, "--clock/--no-clock", help="Publish /clock."),
    clock_hz: float = typer.Option(100.0, help="/clock messages per second."),
    stream: list[str] = typer.Option(
        [], "--stream", "-s", help="Only this stream (repeat for more)."
    ),
    topics: Path | None = typer.Option(
        None,
        help='JSON file of per-stream overrides: {"<stream>": {"topic": ..., "type": ..., '
        '"frame_id": ...} or null to leave it out}.',
    ),
    gap: float = typer.Option(1.0, help="Seconds of play clock between episodes."),
    delay: float = typer.Option(
        1.0, help="Seconds between advertising the topics and the first message."
    ),
    ros_python: str | None = typer.Option(
        None,
        help="Python with rclpy that runs the ROS 2 node (default: this one if it has rclpy, "
        "else python3). On JetPack 5: python3 (3.8).",
    ),
    queue_depth: int = typer.Option(
        50, help="QoS history depth of the publishers (fast streams keep 2 s of messages)."
    ),
    list_topics: bool = typer.Option(
        False, "--list", help="Print the topics and message types, publish nothing."
    ),
    stats: Path | None = typer.Option(None, help="Write timing stats as JSON here."),
) -> None:
    """Publish episodes to ROS 2 with their original topics and message types.

    Streams read from a ROS recording go back to their topic and type (Image,
    CompressedImage as PNG, depth, PointCloud2, JointState, WrenchStamped, any other message
    of numbers); other streams get a topic by kind (see the guide). Header stamps run on the
    play clock, which /clock publishes. Run with ROS 2 sourced.
    """
    from gripstream.labels.cli import parse_episodes
    from gripstream.play.player import Player

    overrides: dict[str, Any] | None = None
    if topics is not None:
        overrides = json.loads(topics.read_text())
    player = Player(
        dataset,
        streams=stream or None,
        overrides=overrides,
        rate=rate,
        clock=clock,
        clock_hz=clock_hz,
        gap=gap,
        delay=delay,
        ros_python=ros_python,
        queue_depth=queue_depth,
    )
    if list_topics:
        for topic, msgtype, name in player.topics():
            typer.echo(f"{topic}\t{msgtype}\t{name or '(info)'}")
        return
    eps = parse_episodes(episodes, player.ds.num_episodes)
    previous = signal.getsignal(signal.SIGINT)

    def interrupt(*_: Any) -> None:
        typer.echo("stopping after the queued messages...", err=True)
        player.stop()
        signal.signal(signal.SIGINT, previous)

    signal.signal(signal.SIGINT, interrupt)
    try:
        n = len(eps) if eps is not None else player.ds.num_episodes
        typer.echo(
            f"playing {n} episode(s) on {len(player.topics())} topics at {rate}x"
            + (" (loop)" if loop else ""),
            err=True,
        )
        result = player.play(
            eps,
            loop=loop,
            on_episode=lambda pos: typer.echo(f"episode {pos} sent", err=True),
        )
    finally:
        player.close()
        signal.signal(signal.SIGINT, previous)
    assert result is not None
    summary = result.summary()
    typer.echo(
        f"published {summary['published']} messages in {summary['seconds']} s; late p50 "
        f"{summary['late_ms_p50']} ms, p99 {summary['late_ms_p99']} ms"
    )
    if stats is not None:
        stats.write_text(json.dumps(summary, indent=1))

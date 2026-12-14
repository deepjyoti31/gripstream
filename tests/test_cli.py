from typer.testing import CliRunner

from gripstream import __version__
from gripstream.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ["ingest", "pack", "info", "stats", "verify", "bench"]:
        assert cmd in result.stdout

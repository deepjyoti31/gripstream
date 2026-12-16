"""`gripstream eval ...` (registered in gripstream.cli)."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

console = Console()

eval_app = typer.Typer(
    help="Record policy rollouts with the checkpoint, training data and settings behind them.",
    no_args_is_help=True,
)


def _fail(e: Exception) -> typer.Exit:
    console.print(f"[red]error[/red]: {escape(str(e))}")
    return typer.Exit(code=2)


def load_factory(spec: str) -> Any:
    """`path/to/file.py:name` or `package.module:name`."""
    target, _, attr = spec.rpartition(":")
    if not target or not attr:
        raise ValueError(f"--policy {spec!r}: use FILE.py:FACTORY or MODULE:FACTORY")
    if target.endswith(".py"):
        path = Path(target).resolve()
        sys.path.insert(0, str(path.parent))  # so the file can import its neighbours
        mod_spec = importlib.util.spec_from_file_location(f"_gsx_policy_{path.stem}", path)
        if mod_spec is None or mod_spec.loader is None:
            raise ValueError(f"cannot import {path}")
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    return getattr(mod, attr)


def _kv(items: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for it in items:
        k, sep, v = it.partition("=")
        if not sep:
            raise typer.BadParameter(f"{it!r}: use KEY=VALUE")
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def _pct(x: Any) -> str:
    return "-" if x is None else f"{100 * float(x):.0f}%"


def print_runs(rows: list[dict[str, Any]], title: str) -> None:
    metric_names = sorted({m for r in rows for m in r["metrics"]})
    shown = [m for m in ("return", "max_reward", "max_coverage", "steps") if m in metric_names]
    table = Table(title=title)
    for col in ("run", "checkpoint", "train data", "episodes", "success", "95% CI", *shown):
        table.add_column(col, justify="right" if col not in ("run", "train data") else "left")
    for r in rows:
        ci = r.get("ci95")
        train = (r.get("train_fingerprint") or "-")[:12]
        if r.get("train_name"):
            train += f" ({r['train_name']})"
        table.add_row(
            escape(f"{r['run']} {r.get('name') or ''}".strip()),
            (r.get("checkpoint") or "-")[:12],
            escape(train),
            str(r["episodes"]),
            f"{_pct(r['success_rate'])} ({r['successes']})",
            "-" if not ci else f"{_pct(ci[0])} to {_pct(ci[1])}",
            *(f"{r['metrics'][m]:.3g}" if m in r["metrics"] else "-" for m in shown),
        )
    console.print(table)


@eval_app.command("run")
def run_cmd(
    out: Path = typer.Option(..., "--out", "-o", help="Rollout dataset (appended if it exists)."),
    checkpoint: Path = typer.Option(..., "--checkpoint", help="Policy file (hashed)."),
    policy: str = typer.Option(
        ...,
        "--policy",
        help="FILE.py:FACTORY or MODULE:FACTORY. FACTORY(checkpoint, preprocessor, **args) "
        "returns policy(observation) -> action, with an optional reset().",
    ),
    env: str = typer.Option(
        ..., "--env", help="Gymnasium environment id, e.g. gym_pusht/PushT-v0."
    ),
    env_kwargs: str = typer.Option("{}", help="JSON keyword arguments for gymnasium.make."),
    env_import: list[str] = typer.Option(
        [], "--env-import", help="Module to import first so it registers the env (gym_pusht)."
    ),
    preprocessor: Path | None = typer.Option(
        None, help="Preprocessor file (default: <checkpoint>.preprocessor.json if present)."
    ),
    train_data: Path | None = typer.Option(None, help="Training dataset folder (fingerprinted)."),
    train_fingerprint: str | None = typer.Option(None, help="Training dataset fingerprint."),
    episodes: int = typer.Option(50, help="Rollouts to run."),
    seed: int = typer.Option(1000, help="Episode k resets the env with seed + k."),
    max_steps: int | None = typer.Option(None, help="Step limit (default: the env's)."),
    info_metric: list[str] = typer.Option(
        [], "--info-metric", help="Also keep the maximum of this env info value (repeatable)."
    ),
    success_key: str = typer.Option("is_success", help="Env info key that marks success."),
    policy_arg: list[str] = typer.Option(
        [], "--policy-arg", help="KEY=VALUE passed to the factory (repeatable)."
    ),
    name: str = typer.Option("", help="A name for the run."),
    task: str | None = typer.Option(None, help="Task text stored on each rollout."),
) -> None:
    """Run a checkpoint in a gym-style simulator and record every rollout with its outcome.

    The rollouts are a packed dataset like any other (open them in `gripstream review`); each
    one links to the checkpoint hash, the training dataset fingerprint and the preprocessor,
    and `evals.json` holds the run's success rate and per-episode metrics.
    """
    from gripstream.evals import run_env_eval

    try:
        for mod in env_import:
            importlib.import_module(mod)
        import gymnasium as gym

        if preprocessor is None:
            cand = checkpoint.with_suffix(".preprocessor.json")
            preprocessor = cand if cand.exists() else None
        kwargs = json.loads(env_kwargs)
        make = load_factory(policy)
        pol = make(checkpoint, preprocessor, **_kv(policy_arg))
        environment = gym.make(env, **kwargs)
    except Exception as e:  # noqa: BLE001
        raise _fail(e) from e

    def progress(k: int, r: Any) -> None:
        extra = ", ".join(f"{m} {v:.3g}" for m, v in r.metrics.items() if m != "success_step")
        console.print(f"episode {k}: {'success' if r.success else 'fail'} ({escape(extra)})")

    try:
        run = run_env_eval(
            out,
            environment,
            pol,
            checkpoint=checkpoint,
            episodes=episodes,
            seed=seed,
            max_steps=max_steps,
            success_key=success_key,
            info_metrics=info_metric,
            train_data=train_data,
            train_fingerprint=train_fingerprint,
            preprocessor=preprocessor,
            env_id=env,
            env_kwargs=kwargs,
            policy_name=policy,
            name=name,
            settings={"policy_args": _kv(policy_arg)},
            task=task,
            progress=progress,
        )
    except ValueError as e:
        raise _fail(e) from e
    finally:
        environment.close()
    s = run.summary
    console.print(
        f"run {run.id}: success {_pct(s.get('success_rate'))} "
        f"({s.get('successes')}/{s.get('judged')}); env reported "
        f"{(run.env_reported or {}).get('successes')}/{(run.env_reported or {}).get('episodes')}"
    )
    console.print(f"rollouts in {out}, results in {out / 'evals.json'}")


@eval_app.command("tag")
def tag_cmd(
    path: Path = typer.Argument(..., help="Packed dataset holding the rollouts."),
    checkpoint: Path = typer.Option(..., "--checkpoint", help="Policy file (hashed)."),
    episodes: str | None = typer.Option(None, help="Positions, e.g. 0-9 (default: all)."),
    success: str | None = typer.Option(
        None, help="Outcomes in episode order: 1,0,1,... (y/n and true/false work too)."
    ),
    success_from: str | None = typer.Option(
        None, help="ratings: success is a good rating in annotations.json, failure a bad one."
    ),
    train_data: Path | None = typer.Option(None, help="Training dataset folder (fingerprinted)."),
    train_fingerprint: str | None = typer.Option(None, help="Training dataset fingerprint."),
    preprocessor: Path | None = typer.Option(None, help="Preprocessor file the policy used."),
    env: str = typer.Option("real", help="Where the rollouts ran, e.g. 'so101 bench 2'."),
    name: str = typer.Option("", help="A name for the run."),
) -> None:
    """Attach evaluation results to recorded episodes (e.g. real-robot rollouts).

    Use this when rollouts were recorded with `gripstream record` rather than through
    `EvalSession`: it writes each episode's link to the checkpoint and training data into the
    manifest and the outcomes into `evals.json`.
    """
    from gripstream.evals import tag_episodes
    from gripstream.labels.cli import parse_episodes

    m = json.loads((path / "manifest.json").read_text())
    n = len(m["episodes"])
    positions = parse_episodes(episodes, n) or list(range(n))
    outcomes: list[bool | None] | None = None
    if success is not None and success_from is not None:
        raise _fail(ValueError("use --success or --success-from, not both"))
    if success is not None:
        words: dict[str, bool | None] = {
            "1": True,
            "y": True,
            "yes": True,
            "true": True,
            "0": False,
            "n": False,
        }
        words.update({"no": False, "false": False, "?": None, "-": None})
        try:
            outcomes = [words[w.strip().lower()] for w in success.split(",")]
        except KeyError as e:
            raise _fail(ValueError(f"--success: cannot read {e.args[0]!r}")) from e
    elif success_from == "ratings":
        from gripstream.annotations import Annotations

        ann = Annotations.load(path)
        rating = {p: a.rating for p, a in ann.episodes.items()}
        outcomes = [None if rating.get(p) is None else rating.get(p) == "good" for p in positions]
    elif success_from is not None:
        raise _fail(ValueError(f"--success-from {success_from!r}: only 'ratings' is known"))
    try:
        run = tag_episodes(
            path,
            positions,
            checkpoint=checkpoint,
            successes=outcomes,
            train_data=train_data,
            train_fingerprint=train_fingerprint,
            preprocessor=preprocessor,
            env={"id": env},
            name=name,
        )
    except (ValueError, OSError) as e:
        raise _fail(e) from e
    s = run.summary
    console.print(
        f"run {run.id}: {len(positions)} episodes, success {_pct(s.get('success_rate'))} "
        f"({s.get('successes')}/{s.get('judged')} judged)"
    )


@eval_app.command("show")
def show_cmd(
    paths: list[Path] = typer.Argument(..., help="Rollout datasets."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON rows."),
    episodes: bool = typer.Option(False, "--episodes", help="Also list every rollout."),
) -> None:
    """Compare evaluation runs side by side: checkpoint, training data, success rate, metrics."""
    from gripstream.evals import Evals, compare

    pairs = []
    loaded = []
    for p in paths:
        try:
            ev = Evals.load(p)
        except ValueError as e:
            raise _fail(e) from e
        ev.refresh_summaries()
        loaded.append((p, ev))
        pairs += [(str(p), r) for r in ev.runs.values()]
    rows = compare(pairs)
    if as_json:
        print(json.dumps(rows, indent=1))
        return
    if not rows:
        console.print("no evaluation runs (evals.json) in " + ", ".join(map(str, paths)))
        return
    print_runs(rows, "evaluation runs")
    if episodes:
        for p, ev in loaded:
            table = Table(title=f"rollouts in {escape(str(p))}")
            for col in ("pos", "run", "seed", "success", "metrics"):
                table.add_column(col)
            for pos, r in sorted(ev.episodes.items()):
                ok = "-" if r.success is None else ("yes" if r.success else "no")
                mets = ", ".join(f"{k} {v:.3g}" for k, v in r.metrics.items())
                table.add_row(str(pos), r.run, str(r.seed), ok, escape(mets))
            console.print(table)

"""Policy evaluation tracking (gripstream.evals)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.evals import (
    EpisodeResult,
    Evals,
    compare,
    file_sha256,
    run_env_eval,
    summarize,
    tag_episodes,
    wilson_interval,
)

pytest.importorskip("av")
pytest.importorskip("zstandard")


class ToyEnv:
    """A gym-style env: a point moves toward a goal; success once it is close enough.

    Seeds decide the start; even seeds start close enough for the policy to succeed."""

    metadata = {"render_fps": 10}

    def __init__(self, max_steps: int = 20) -> None:
        self.max_steps = max_steps
        self.successes: list[bool] = []  # what the env itself saw, per episode

    def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        self.pos = np.array([0.0, 0.0]) if (seed or 0) % 2 == 0 else np.array([50.0, 50.0])
        self.t = 0
        self.successes.append(False)
        return self._obs(), {}

    def _obs(self) -> dict[str, Any]:
        img = np.zeros((16, 16, 3), np.uint8)
        img[..., 0] = int(min(255, self.pos[0] * 10))
        return {"pixels": img, "agent_pos": self.pos.copy()}

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.pos = self.pos + np.clip(np.asarray(action, float), -1, 1)
        self.t += 1
        dist = float(np.linalg.norm(self.pos - np.array([5.0, 5.0])))
        ok = dist < 1.0
        self.successes[-1] = self.successes[-1] or ok
        reward = 1.0 / (1.0 + dist)
        return self._obs(), reward, ok, self.t >= self.max_steps, {"is_success": ok, "dist": -dist}


class ToyPolicy:
    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def __call__(self, obs: dict[str, Any]) -> np.ndarray:
        return np.clip(np.array([5.0, 5.0]) - obs["agent_pos"], -1, 1)


@pytest.fixture
def packed_dataset(tmp_path: Path) -> Path:
    from gripstream.format import PackOptions, pack
    from gripstream.testing import make_episode

    out = tmp_path / "packed"
    eps = [make_episode(i, num_frames=12, image_size=(16, 16)) for i in range(4)]
    pack(eps, out, PackOptions(lowdim_chunk=8), name="packed")
    return out


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    p = tmp_path / "policy.pt"
    p.write_bytes(b"weights v1")
    return p


@pytest.fixture
def preprocessor(tmp_path: Path) -> Path:
    p = tmp_path / "policy.preprocessor.json"
    p.write_text(
        json.dumps(
            {
                "format": "gripstream.preprocessor",
                "dataset": {"fingerprint": "ab" * 32, "name": "train"},
            }
        )
    )
    return p


def test_wilson_and_summary() -> None:
    lo, hi = wilson_interval(5, 10)
    assert 0.2 < lo < 0.5 < hi < 0.8
    assert wilson_interval(0, 0) == (0.0, 1.0)
    s = summarize(
        [
            EpisodeResult("r", success=True, metrics={"return": 2.0}),
            EpisodeResult("r", success=False, metrics={"return": 1.0}),
            EpisodeResult("r", success=None),
        ]
    )
    assert s["episodes"] == 3 and s["judged"] == 2 and s["success_rate"] == 0.5
    assert s["metrics"]["return"] == 1.5


def test_run_env_eval_records_rollouts(
    tmp_path: Path, checkpoint: Path, preprocessor: Path
) -> None:
    env, policy = ToyEnv(), ToyPolicy()
    out = tmp_path / "rollouts"
    run = run_env_eval(
        out,
        env,
        policy,
        checkpoint=checkpoint,
        preprocessor=preprocessor,
        episodes=6,
        seed=10,
        info_metrics=("dist",),
        env_id="toy",
    )
    assert policy.resets == 6
    # the env's own verdicts equal what evals.json says, episode by episode
    ev = Evals.load(out)
    assert [ev.episodes[p].success for p in range(6)] == env.successes
    assert run.summary["success_rate"] == pytest.approx(np.mean(env.successes))
    assert run.env_reported == {"episodes": 6, "successes": sum(env.successes)}
    assert run.checkpoint["sha256"] == file_sha256(checkpoint)
    assert run.train_fingerprint == "ab" * 32  # from the preprocessor
    assert run.preprocessor is not None and run.preprocessor["sha256"] == file_sha256(preprocessor)
    m = json.loads((out / "manifest.json").read_text())
    assert m["num_episodes"] == 6
    for pos, e in enumerate(m["episodes"]):
        assert e["eval"]["run"] == run.id
        assert e["eval"]["checkpoint"] == run.checkpoint_sha
        assert e["eval"]["train_fingerprint"] == "ab" * 32
        assert e["eval"]["seed"] == 10 + pos == ev.episodes[pos].seed
    assert {"observation.image", "observation.state", "action", "reward"} <= set(m["streams"])
    assert m["streams"]["observation.image"]["kind"] == "camera"
    r0 = ev.episodes[0]
    assert r0.success and "success_step" in r0.metrics and "max_dist" in r0.metrics
    assert not ev.episodes[1].success and ev.episodes[1].metrics["steps"] == 20

    # the rollouts read back like any dataset: actions match what the policy produced
    from gripstream.format.reader import GsxDataset

    ds = GsxDataset(out)
    act = ds.read(0, "action")
    state = ds.read(0, "observation.state")
    assert act.shape[0] == state.shape[0] == int(r0.metrics["steps"])
    np.testing.assert_allclose(act[0], np.clip(np.array([5.0, 5.0]) - state[0], -1, 1), atol=1e-6)

    # a second checkpoint appends to the same dataset as its own run
    ck2 = tmp_path / "policy2.pt"
    ck2.write_bytes(b"weights v2")
    run2 = run_env_eval(
        out, ToyEnv(), ToyPolicy(), checkpoint=ck2, train_fingerprint="cd" * 32, episodes=1, seed=0
    )
    ev = Evals.load(out)
    assert set(ev.runs) == {run.id, run2.id}
    assert sorted(ev.results(run2.id)) == [6]
    rows = compare([(str(out), r) for r in ev.runs.values()])
    assert rows[0]["run"] == run2.id  # 1/1 beats 3/6
    assert rows[0]["train_fingerprint"] == "cd" * 32


def test_training_fingerprint_checks(tmp_path: Path, checkpoint: Path, preprocessor: Path) -> None:
    with pytest.raises(ValueError, match="preprocessor was built"):
        run_env_eval(
            tmp_path / "r",
            ToyEnv(),
            ToyPolicy(),
            checkpoint=checkpoint,
            preprocessor=preprocessor,
            train_fingerprint="ff" * 32,
            episodes=1,
        )


def test_tag_and_subset_carry(tmp_path: Path, checkpoint: Path, packed_dataset: Path) -> None:
    from gripstream.tools import subset

    m0 = json.loads((packed_dataset / "manifest.json").read_text())
    n = m0["num_episodes"]
    assert n >= 3
    run = tag_episodes(
        packed_dataset,
        [0, 1, 2],
        checkpoint=checkpoint,
        successes=[True, False, None],
        train_data=packed_dataset,
        env={"id": "bench"},
    )
    assert run.summary["success_rate"] == 0.5 and run.summary["judged"] == 2
    assert run.train_fingerprint == m0["fingerprint"]
    m = json.loads((packed_dataset / "manifest.json").read_text())
    assert m["fingerprint"] == m0["fingerprint"]  # links do not change the samples
    assert m["episodes"][1]["eval"]["run"] == run.id
    assert "eval" not in m["episodes"][n - 1] or n - 1 <= 2

    out = tmp_path / "sub"
    subset(packed_dataset, out, positions=[2, 1])
    ms = json.loads((out / "manifest.json").read_text())
    assert ms["episodes"][0]["eval"]["run"] == run.id
    ev = Evals.load(out)
    assert ev.episodes[0].success is None and ev.episodes[1].success is False
    assert ev.runs[run.id].summary["episodes"] == 2


def test_cli_tag_and_show(tmp_path: Path, checkpoint: Path, packed_dataset: Path) -> None:
    from typer.testing import CliRunner

    from gripstream.cli import app

    r = CliRunner().invoke(
        app,
        [
            "eval",
            "tag",
            str(packed_dataset),
            "--checkpoint",
            str(checkpoint),
            "--episodes",
            "0-1",
            "--success",
            "y,n",
            "--train-fingerprint",
            "ab" * 32,
        ],
    )
    assert r.exit_code == 0, r.output
    assert "50%" in r.output
    r = CliRunner().invoke(app, ["eval", "show", str(packed_dataset), "--json"])
    assert r.exit_code == 0, r.output
    rows = json.loads(r.output)
    assert rows[0]["successes"] == 1 and rows[0]["train_fingerprint"] == "ab" * 32


def test_catalog_and_dashboard(tmp_path: Path, checkpoint: Path, packed_dataset: Path) -> None:
    from gripstream.catalog import Catalog, Query
    from gripstream.review.server import ReviewApp

    out = tmp_path / "rollouts"
    run = run_env_eval(
        out, ToyEnv(), ToyPolicy(), checkpoint=checkpoint, train_data=packed_dataset, episodes=4
    )
    with Catalog(tmp_path / "cat.sqlite") as cat:
        cat.add(packed_dataset)
        cat.add(out)
        runs = cat.eval_runs()
        assert len(runs) == 1
        r = runs[0]
        assert r["run"] == run.id and r["successes"] == 2 and r["episodes"] == 4
        assert r["success_rate"] == 0.5 and r["ci95"] is not None
        # the rollouts trace back to the catalogued training dataset by fingerprint
        assert r["train_dataset"]["location"] == str(packed_dataset.resolve())
        hits = cat.search(Query(eval_run=run.id[:6], eval_success=True))
        assert [h.pos for h in hits] == [0, 2]
        assert len(cat.search(Query(checkpoint=run.checkpoint_sha))) == 4
        assert cat.search(Query(eval_run="nope")) == []
        # a new run re-indexes the dataset (evals.json is part of the signature)
        run_env_eval(out, ToyEnv(), ToyPolicy(), checkpoint=checkpoint, episodes=1, seed=1)
        assert cat.update()[1].status == "reindexed"
        assert len(cat.eval_runs()) == 2

    app = ReviewApp([out], cache_dir=tmp_path / "cache")
    try:
        ds = next(iter(app.datasets.values()))
        summary = ds.summary()
        assert {x["run"] for x in summary["eval_runs"]} >= {run.id}
        eps = ds.episodes()
        assert eps[0]["eval"]["success"] is True and eps[1]["eval"]["success"] is False
        assert ds.episode(0)["eval"]["run"] == run.id
    finally:
        app.close()

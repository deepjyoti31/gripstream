"""Record policy rollouts as a packed dataset with their evaluation results.

`EvalSession` wraps the live recorder (`gripstream.record.Recorder`, the M24 path): every
episode it records gets the run's `"eval"` link in the manifest and an outcome in
`evals.json`. On a real robot the caller feeds the recorder from its sensors and calls
`stop_episode(success=...)` with the operator's verdict; `run_env_eval` does the same for a
gym-style simulator, taking the outcome from the environment's own `info`.
"""

from __future__ import annotations

import inspect
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.evals.sidecar import EpisodeResult, EvalRun, Evals, file_sha256


def _scalar(v: Any) -> float | None:
    try:
        arr = np.asarray(v)
    except (TypeError, ValueError):
        return None
    if arr.size != 1 or arr.dtype.kind not in "biuf":
        return None
    f = float(arr.reshape(()))
    return f if math.isfinite(f) else None


def load_manifest(path: str | Path) -> dict[str, Any]:
    return dict(json.loads((Path(path) / "manifest.json").read_text()))


def describe_training(
    train_data: str | Path | None = None,
    train_fingerprint: str | None = None,
    preprocessor: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The `train_dataset` entry of a run.

    The fingerprint comes from (in order) the training dataset's manifest, an explicit
    `train_fingerprint`, or the dataset fingerprint saved in the preprocessor file. A dataset
    without a fingerprint (packed before 0.2) is an error: run `gripstream hash` on it first.
    """
    out: dict[str, Any] = {"fingerprint": None, "name": None, "path": None}
    if train_data is not None:
        m = load_manifest(train_data)
        if not m.get("fingerprint"):
            raise ValueError(f"{train_data}: no fingerprint; run `gripstream hash` on it first")
        if train_fingerprint and train_fingerprint != m["fingerprint"]:
            raise ValueError(
                f"{train_data}: fingerprint {m['fingerprint'][:12]} does not match "
                f"--train-fingerprint {train_fingerprint[:12]}"
            )
        out.update(fingerprint=m["fingerprint"], name=m.get("name"), path=str(train_data))
    elif train_fingerprint:
        out["fingerprint"] = str(train_fingerprint)
    if preprocessor:
        pf = preprocessor.get("dataset_fingerprint")
        if out["fingerprint"] is None:
            out["fingerprint"] = pf
            out["name"] = preprocessor.get("dataset_name")
        elif pf and pf != out["fingerprint"]:
            raise ValueError(
                f"the preprocessor was built from dataset {str(pf)[:12]}, "
                f"not the training dataset {str(out['fingerprint'])[:12]}"
            )
    return out


def describe_preprocessor(path: str | Path | None) -> dict[str, Any] | None:
    """{"path", "sha256", "dataset_fingerprint", "dataset_name"} of a preprocessor file
    (`gripstream.deploy.Preprocessor.save`), read as plain JSON."""
    if path is None:
        return None
    p = Path(path)
    d = json.loads(p.read_text())
    ds = d.get("dataset") if isinstance(d, dict) else None
    ds = ds if isinstance(ds, dict) else {}
    return {
        "path": str(p),
        "sha256": file_sha256(p),
        "dataset_fingerprint": ds.get("fingerprint"),
        "dataset_name": ds.get("name"),
    }


def describe_checkpoint(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    return {"path": str(p), "sha256": file_sha256(p), "bytes": p.stat().st_size}


class EvalSession:
    """Record evaluation rollouts of one checkpoint into a dataset (new or existing).

    out: dataset folder; rollouts are appended when it already holds a dataset.
    checkpoint: the policy file (hashed, so a rollout names the exact weights).
    train_data / train_fingerprint: the training dataset (path or fingerprint); see
        `describe_training`.
    preprocessor: the `gripstream.deploy` preprocessor file the inputs went through.
    env: {"kind": "sim" | "real", "id": ..., "kwargs": {...}}.
    settings: anything else that defines the run (episodes, seeds, max steps, device).
    recorder_options: passed to `Recorder` (quality profile, kinds, names, options, ...).

    Use as a context manager; `close()` packs the last rollouts and writes `evals.json`.
    """

    def __init__(
        self,
        out: str | Path,
        *,
        checkpoint: str | Path,
        train_data: str | Path | None = None,
        train_fingerprint: str | None = None,
        preprocessor: str | Path | None = None,
        env: Mapping[str, Any] | None = None,
        policy: str | None = None,
        name: str = "",
        settings: Mapping[str, Any] | None = None,
        task: str | None = None,
        recorder_options: Mapping[str, Any] | None = None,
    ) -> None:
        from gripstream.record import Recorder

        self.out = Path(out)
        pre = describe_preprocessor(preprocessor)
        self._evals_meta = {
            "checkpoint": describe_checkpoint(checkpoint),
            "train_dataset": describe_training(train_data, train_fingerprint, pre),
            "preprocessor": pre,
            "env": dict(env or {}),
            "policy": policy,
            "name": name,
            "settings": dict(settings or {}),
        }
        opts = {"quality": None, "episodes_per_shard": 10, **dict(recorder_options or {})}
        opts.setdefault("source", f"eval {Path(checkpoint).name}")
        self.recorder = Recorder(self.out, task=task, **opts)
        self.run: EvalRun = Evals.load(self.out).new_run(**self._evals_meta)
        self._pending: dict[int, EpisodeResult] = {}  # recorder episode index -> result
        self._current: int | None = None
        self._current_seed: int | None = None
        self.env_successes = 0
        self.env_judged = 0

    def start_episode(
        self, seed: int | None = None, task: str | None = None, **metadata: Any
    ) -> int:
        """Start a rollout; returns its episode index."""
        link = {**self.run.link(), "seed": seed}
        self._current = self.recorder.start_episode(task=task, metadata={"eval": link, **metadata})
        self._current_seed = seed
        return self._current

    def stop_episode(
        self,
        success: bool | None = None,
        metrics: Mapping[str, float] | None = None,
        env_success: bool | None = None,
    ) -> int | None:
        """Close the rollout with its outcome. `env_success` is the environment's own verdict
        when it differs from how `success` was decided (it only feeds `env_reported`)."""
        if self._current is None:
            return None
        idx = self._current
        info = self.recorder.stop_episode()
        self._current = None
        if info is None or info.status == "discarded":
            return None
        self._pending[idx] = EpisodeResult(
            run=self.run.id,
            index=idx,
            seed=self._current_seed,
            success=None if success is None else bool(success),
            metrics={k: float(v) for k, v in (metrics or {}).items() if _scalar(v) is not None},
        )
        verdict = success if env_success is None else env_success
        if verdict is not None:
            self.env_judged += 1
            self.env_successes += int(bool(verdict))
        return idx

    def discard_episode(self) -> None:
        self.recorder.discard_episode()
        self._current = None

    def close(self) -> EvalRun:
        manifest = self.recorder.close(discard_open=self._current is not None)
        positions = {int(e["index"]): p for p, e in enumerate(manifest.get("episodes") or [])}
        evals = Evals.load(self.out)  # re-read: another writer may have changed it
        if evals.name is None:
            evals.name = str(manifest.get("name"))
        run = self.run
        run.env_reported = {"episodes": self.env_judged, "successes": self.env_successes}
        evals.runs[run.id] = run
        for idx, res in self._pending.items():
            pos = positions.get(idx)
            if pos is not None:  # rejected or failed rollouts are not in the dataset
                evals.episodes[pos] = res
        evals.save()
        self.run = evals.runs[run.id]
        return self.run

    def __enter__(self) -> EvalSession:
        return self

    def __exit__(self, exc_type: object, *exc: object) -> None:
        if exc_type is not None and self._current is not None:
            self.discard_episode()
        self.close()


# -- gym-style environments ---------------------------------------------------------------------


def default_observation_map(obs: Any) -> dict[str, str]:
    """`{observation key: stream name}`: `pixels`/`image` keys become `observation.image`,
    other keys `observation.<key>`, and `agent_pos` becomes `observation.state` (the LeRobot
    names, so a policy trained on LeRobot data reads the rollouts like its training set)."""
    if not isinstance(obs, Mapping):
        return {"": "observation.state"}
    out = {}
    for k in obs:
        if k in ("pixels", "image"):
            out[k] = "observation.image"
        elif k in ("agent_pos", "state"):
            out[k] = "observation.state"
        elif isinstance(obs[k], Mapping):  # {"pixels": {"top": img}}
            for sub in obs[k]:
                out[f"{k}/{sub}"] = f"observation.images.{sub}"
        else:
            out[k] = k if str(k).startswith("observation") else f"observation.{k}"
    return out


def _get(obs: Any, key: str) -> Any:
    if key == "":
        return obs
    if "/" in key and key not in obs:
        a, b = key.split("/", 1)
        return obs[a][b]
    return obs[key]


def _call_reset(policy: Any, seed: int) -> None:
    reset = getattr(policy, "reset", None)
    if reset is None:
        return
    try:
        params = inspect.signature(reset).parameters
    except (TypeError, ValueError):
        params = {}  # type: ignore[assignment]
    if "seed" in params:
        reset(seed=seed)
    else:
        reset()


def run_env_eval(
    out: str | Path,
    env: Any,
    policy: Callable[[Any], Any],
    *,
    checkpoint: str | Path,
    episodes: int = 50,
    seed: int = 1000,
    max_steps: int | None = None,
    fps: float | None = None,
    observation_map: Mapping[str, str] | None = None,
    success_key: str = "is_success",
    info_metrics: Sequence[str] = (),
    train_data: str | Path | None = None,
    train_fingerprint: str | None = None,
    preprocessor: str | Path | None = None,
    env_id: str | None = None,
    env_kwargs: Mapping[str, Any] | None = None,
    policy_name: str | None = None,
    name: str = "",
    settings: Mapping[str, Any] | None = None,
    task: str | None = None,
    recorder_options: Mapping[str, Any] | None = None,
    progress: Callable[[int, EpisodeResult], None] | None = None,
) -> EvalRun:
    """Run `policy` for `episodes` episodes in a gym-style `env` and record every rollout.

    policy: `policy(observation) -> action`, with an optional `reset()` (or `reset(seed=)`)
        called before each episode. Episode `k` resets the env with `seed + k`.
    Each step stores the observation the policy saw, the action it took and the reward that
    followed, at `t = step / fps` (fps from `env.metadata["render_fps"]` when not given).
    An episode succeeds when `info[success_key]` was true at any step, which is how
    LeRobot's and most gym evaluations count it. Per-episode metrics: `return`, `max_reward`,
    `final_reward`, `steps`, `success_step` (first successful step) and the maximum of each
    `info_metrics` key (e.g. PushT's `coverage`).
    """
    if fps is None:
        meta = getattr(env, "metadata", None) or {}
        fps = float(meta.get("render_fps") or 10.0)
    if max_steps is None:
        spec = getattr(env, "spec", None)
        max_steps = int(getattr(spec, "max_episode_steps", None) or 1000)
    run_settings = {
        "episodes": int(episodes),
        "seed": int(seed),
        "max_steps": int(max_steps),
        "fps": float(fps),
        "success_key": success_key,
        **dict(settings or {}),
    }
    rec_opts = dict(recorder_options or {})
    session: EvalSession | None = None
    try:
        for k in range(episodes):
            ep_seed = seed + k
            if "torch" in sys.modules:
                sys.modules["torch"].manual_seed(ep_seed)
            _call_reset(policy, ep_seed)
            obs, _ = env.reset(seed=ep_seed)
            omap = dict(observation_map or default_observation_map(obs))
            if session is None:
                kinds = {s: "state" for s in omap.values() if s.endswith("state")}
                kinds.update({"action": "action", "reward": "other"})
                for key, s in omap.items():
                    v = np.asarray(_get(obs, key))
                    if v.ndim == 3 and v.dtype == np.uint8:
                        kinds[s] = "camera"
                rec_opts["kinds"] = {**kinds, **dict(rec_opts.get("kinds") or {})}
                session = EvalSession(
                    out,
                    checkpoint=checkpoint,
                    train_data=train_data,
                    train_fingerprint=train_fingerprint,
                    preprocessor=preprocessor,
                    env={"kind": "sim", "id": env_id, "kwargs": dict(env_kwargs or {})},
                    policy=policy_name,
                    name=name,
                    settings=run_settings,
                    task=task,
                    recorder_options=rec_opts,
                )
            session.start_episode(seed=ep_seed)
            rec = session.recorder
            total, best, last = 0.0, -math.inf, 0.0
            success_step: int | None = None
            extra: dict[str, float] = {}
            steps = 0
            for step in range(max_steps):
                t = step / fps
                for key, s in omap.items():
                    rec.add(s, np.asarray(_get(obs, key)), t=t)
                action = np.asarray(policy(obs))
                obs, reward, terminated, truncated, info = env.step(action)
                r = _scalar(reward) or 0.0
                rec.add("action", action.astype(np.float32).reshape(-1), t=t)
                rec.add("reward", np.asarray([r], dtype=np.float32), t=t)
                total += r
                best = max(best, r)
                last = r
                steps = step + 1
                if success_step is None and bool((info or {}).get(success_key)):
                    success_step = step
                for m in info_metrics:
                    mv = _scalar((info or {}).get(m))
                    if mv is not None:
                        extra[m] = max(extra.get(m, -math.inf), mv)
                if terminated or truncated:
                    break
            metrics = {
                "return": total,
                "max_reward": best if steps else 0.0,
                "final_reward": last,
                "steps": float(steps),
                **({"success_step": float(success_step)} if success_step is not None else {}),
                **{f"max_{m}": v for m, v in extra.items()},
            }
            ok = success_step is not None
            session.stop_episode(success=ok, metrics=metrics)
            if progress is not None:
                progress(k, EpisodeResult(session.run.id, None, ep_seed, ok, metrics))
    except BaseException:
        if session is not None:
            session.discard_episode()
            session.close()
        raise
    if session is None:
        raise ValueError("episodes must be at least 1")
    return session.close()

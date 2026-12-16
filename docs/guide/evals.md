# Evaluating policies

```bash
# train on a dataset version; --save also writes pusht.preprocessor.json
python examples/train_diffusion.py --data gsx:data/pusht_gsx --steps 20000 --save pusht.pt

# 50 rollouts in the PushT simulator, recorded as a packed dataset
gripstream eval run --env gym_pusht/PushT-v0 --env-import gym_pusht \
    --env-kwargs '{"obs_type": "pixels_agent_pos"}' --info-metric coverage \
    --policy examples/eval_pusht.py:make_policy --checkpoint pusht.pt \
    --episodes 50 -o data/pusht_evals

gripstream eval show data/pusht_evals              # runs side by side
gripstream review data/pusht_evals                 # watch any rollout
gripstream catalog add data/pusht_gsx data/pusht_evals && gripstream catalog evals
```

Policy rollouts are data too. `gripstream eval` records them as an ordinary packed dataset,
so every tool works on them: the dashboard plays them, `subset` copies the failures out, the
catalog searches them. What makes them evaluation data is what they link to.

## What a rollout links to

Each rollout's manifest episode gets an `"eval"` entry, and `evals.json` next to the
manifest holds the runs (see [the format](../FORMAT.md#evalsjson-version-1)):

- **Checkpoint**: the SHA-256 of the policy file, so two runs of "pusht.pt" that were
  retrained in between never get mixed up.
- **Training dataset fingerprint**: the manifest fingerprint of the exact samples the
  checkpoint was trained on. It comes from `--train-data` (a dataset folder), from
  `--train-fingerprint`, or from the preprocessor file, which records the dataset it was
  built from. If two of them disagree the run stops: a preprocessor built from one dataset
  version cannot vouch for a checkpoint trained on another.
- **Preprocessor**: the SHA-256 of the `gripstream.deploy` preprocessor file the inputs
  went through (`<checkpoint>.preprocessor.json` by default).
- **Eval settings**: environment id and keyword arguments, seeds (episode `k` uses
  `seed + k`), step limit, frame rate, policy factory and its arguments.

Per rollout, `evals.json` stores success (true when the environment's `is_success` was true
at any step, as LeRobot's evaluation counts it), the return, maximum and final reward, the
step count, the first successful step and the maximum of each `--info-metric` (PushT's
`coverage`). Each run gets a success rate with a 95% Wilson interval, which matters at 50
episodes: 40% over 50 rollouts is anywhere from about 28% to 54%.

## Simulators

`gripstream eval run` takes any Gymnasium environment id and a policy factory:

```python
# my_policy.py
def make_policy(checkpoint, preprocessor, device="cpu"):
    policy = load_my_policy(checkpoint, preprocessor, device)
    return policy  # policy(observation) -> action, with an optional reset()
```

`--policy my_policy.py:make_policy --policy-arg device=cuda` loads it. The rollout stores
the observations the policy saw (images as camera streams, `agent_pos` as
`observation.state`, other keys as `observation.<key>`), the action it took and the reward,
so a rollout dataset reads like a LeRobot training set. In Python:

```python
from gripstream.evals import run_env_eval

run = run_env_eval(
    "data/pusht_evals",
    env,
    policy,
    checkpoint="pusht.pt",
    preprocessor="pusht.preprocessor.json",
    episodes=50,
    info_metrics=("coverage",),
)
print(run.summary["success_rate"], run.summary["ci95"])
```

Evaluating a second checkpoint into the same folder appends its rollouts as a second run, so
one dataset can hold a whole comparison; separate folders work just as well once they are in
the catalog.

## Real robots

`EvalSession` records through the live recorder (`gripstream.record.Recorder`), so rollouts
on hardware are packed exactly like teleoperated episodes:

```python
from gripstream.evals import EvalSession

with EvalSession(
    "data/so101_evals",
    checkpoint="act.pt",
    preprocessor="act.preprocessor.json",
    env={"kind": "real", "id": "so101 bench 2"},
) as s:
    for k in range(20):
        s.start_episode(seed=k, task="put the cube in the bowl")
        run_policy_on_robot(s.recorder)  # recorder.add(...) as in live recording
        s.stop_episode(success=operator_says_success())
```

For rollouts that were recorded some other way, `gripstream eval tag` attaches the links and
outcomes afterwards, either typed in (`--success 1,0,1,...`) or taken from review ratings
(`--success-from ratings`: rate each rollout good or bad in the dashboard first):

```bash
gripstream eval tag data/so101_rollouts --checkpoint act.pt --train-data data/so101_gsx \
    --episodes 0-19 --success-from ratings --env "so101 bench 2"
```

## Comparing

- `gripstream eval show A B ...` prints one row per run: checkpoint, training data, success
  rate and interval, mean metrics. `--episodes` lists every rollout.
- The review dashboard shows a "Policy rollout" card with the episode's run, checkpoint,
  training fingerprint, seed and metrics, a table of every run in the dataset, success and
  failure badges in the episode list and a filter by run or outcome.
- The catalog (`gripstream catalog evals`, and the "Policy evaluations" table on the
  catalog page) lists every run across datasets. "Trained on" links to the training
  dataset when a catalogued dataset has that fingerprint. Catalog search takes
  `--eval-run`, `--checkpoint` and `--eval-success/--eval-failure`, so "every failed rollout
  of this checkpoint" is one query, and the result can become a mixture or a subset.

# Quality checks

`gripstream check` scores every episode with rule-based checks and writes the flags to
`quality.json` next to the manifest, where the review dashboard picks them up. It also runs on
a source dataset (`--out` sets the report path), and `pack --check` runs it while packing.
Flags are for review; nothing is deleted.

| Check | Severity | Catches |
| --- | --- | --- |
| `non_finite` | fail | NaN or inf in any numeric stream, tactile and audio included (not in point clouds) |
| `too_short` | fail / warn | under `min_frames` or `min_seconds`; warn if under 25% of the median episode (aborted take) |
| `truncated_stream` | warn | a stream starts late, ends early or is empty |
| `timestamp_gap`, `dropped_frames` | warn | gaps in low-dim or camera timestamps |
| `irregular_timestamps` | warn | repeated timestamps or jittery spacing |
| `frozen_frames` | warn | camera image stops changing while the robot moves |
| `blank_frames` | warn | black, white or empty frames |
| `depth_dropout` | warn | a depth stream has fewer than 20% valid pixels for `blank_min_frames` frames or more (`depth_min_valid`) |
| `camera_desync` | warn | image motion lags or leads joint motion (cross-correlation, vs the dataset's usual lag) |
| `static_episode` | fail | the robot barely moves at all |
| `idle_period` | warn / info | long pause mid-episode (info at the start or end) |
| `velocity_spike`, `action_spike` | warn | a measured or commanded joint jumps in one step, out of line with its neighbours |
| `joint_limit` | fail | outside limits given in a config file |
| `dead_channel` | warn | a joint sensor never changes in the episode |
| `frozen_state` | warn | state readings repeat while actions keep moving |
| `gripper_never_actuates` | warn | the gripper barely opens or closes (gripper columns found by name, or `--gripper action:6`) |

Thresholds are relative to the dataset (each joint's 1st to 99th percentile range, its
typical step, the median episode), so one setting works across robots and units. Profiles:
`--profile conservative|standard|strict`; `--config my.json` overrides any threshold and adds
joint limits, for example `{"limits": {"observation.state": {"min": [...], "max": [...]}}}`.

On real data (standard profile) the clean datasets raise almost nothing: 0 flags on
`lerobot/pusht` (206 episodes), `svla_so101_pickplace` (50) and `aloha_static_coffee` (50), and
one (a first-sample jump) on `aloha_sim_transfer_cube_human` (50). Injecting known faults into
real episodes (`benchmarks/quality_fault_injection.py`, 5 episodes per fault):

| Fault injected | so101 pick-place | ALOHA coffee | ALOHA sim | pusht |
| --- | --- | --- | --- | --- |
| NaNs, too short, dropped / truncated / blank camera frames, timestamp gap, static, pause, dead joint, stalled state | 5/5 each | 5/5 each | 5/5 each | 5/5 each |
| camera frozen for 1 s | 5/5 | 5/5 | 5/5 | 5/5 |
| camera 0.4 s late | 5/5 | 5/5 | 4/5 | 0/5 |
| joint jump of 30% of its range (state / action) | 5/5, 5/5 | 4/5, 4/5 | 4/5, 3/5 | 3/5, 0/5 |
| gripper never moves | 5/5 | 5/5 | 5/5 | n/a |

Misses are by design rather than by accident: pusht is a 10 fps, 96x96 render whose mouse
teleop routinely jumps that far, so neither the delay nor the jump stands out from normal data.

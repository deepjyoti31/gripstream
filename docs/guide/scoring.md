# Learned quality score

```bash
gripstream review data/can_gsx                  # rate some episodes good and some bad
gripstream score data/can_gsx                   # learn from them, score every episode
gripstream score data/can_gsx --select uncertain:20   # the 20 most useful to rate next
gripstream score data/can_gsx --select below:0.3      # positions the model expects to be bad
gripstream subset data/can_gsx -o data/can_best --min-score 0.5
gripstream score data/other_gsx --model data/can_gsx/scores.json   # reuse a trained model
```

The rule-based checks (`gripstream check`) catch broken data: frozen cameras, timestamp gaps,
sensor spikes. They cannot tell a clean but clumsy demonstration from a good one, because
"good" depends on the task and on whoever trains the policy. The learned score asks you
instead: rate a few episodes good or bad in the review dashboard, and `gripstream score`
learns what your ratings have in common and ranks every other episode the same way.

## What it learns from

Every episode becomes a row of features, all computed locally from the packed data and the
sidecars that exist:

- **Motion** (always): episode length against the dataset median, mean and peak speed, path
  length, share of time nearly still, pauses, roughness (jerkiness), direction reversals per
  second, how far the first and last states are from the usual ones, gripper open and close
  count, action roughness and how far the next state lands from the commanded action. The
  robot stream is picked like `gripstream dedupe` picks it (`observation.state`, else joint or
  end-effector positions) and scaled by the dataset's standard deviation.
- **Rule checks** (`quality.json`): the check score, fail and warn counts, idle share,
  largest one-step jump, camera lag, and one 0/1 column per check that fired anywhere.
- **Labelling model** (`labels.json`): the VLM's success probability and number of steps.
- **Look** (`embeddings.npz`): the first 8 principal components of each episode's mean frame
  embedding, which separate scenes, objects and camera setups.

The model is a logistic regression on robustly standardised features (median and
interquartile range, clipped at 6), with balanced class weights and an L2 penalty chosen by
stratified cross-validation, all in NumPy. It is small on purpose: it trains in well under a
second, needs no GPU, and its output explains itself. Each episode's score is its
probability of being rated good (`p_good`), and the dashboard lists the three features that
moved it most ("idle_frac high (+2.1 sd) lowers the score").

It needs at least 4 good and 4 bad ratings (`--min-ratings`). With more, the cross-validated
AUC printed after training tells you how far to trust the ranking.

## Rate where it helps most

Rating episodes the model is unsure about teaches it more than rating at random. In the
dashboard pick **Order: Most uncertain first**, rate the top of the list, press **Train from
ratings**, and repeat; `--select uncertain:N` prints the same list. On robomimic (below) 40
ratings picked this way beat 40 random ones on all three tasks.

## Results on real data

robomimic's multi-human datasets label each of 300 demonstrations per task by operator skill:
100 "better", 100 "okay", 100 "worse". Treating better as good and worse as bad, the learned
score was trained on a few of them and ranked the held-out better and worse demonstrations
(ROC AUC: 1.0 is perfect, 0.5 is chance; mean of 10 draws; `benchmarks/score_real_data.py`):

| task | 10 ratings | 20 | 40 | 80 | 40, uncertain first | rule-based score | best single feature |
|---|---|---|---|---|---|---|---|
| can | 0.909 | 0.952 | 0.956 | 0.972 | 0.977 | 0.455 | 0.957 (duration) |
| square | 0.899 | 0.929 | 0.935 | 0.947 | 0.965 | 0.500 | 0.936 (duration) |
| lift | 0.986 | 0.996 | 0.998 | 1.000 | 1.000 | 0.516 | 0.956 (path length) |

The rule-based score is at chance here, as it should be: these demonstrations are all clean
recordings, and what separates the operators is how they move. The learned score matches the
best single feature picked in hindsight with all 200 labels after 10 to 20 ratings, and beats
it with 40. The "okay" demonstrations, never rated, land in between (mean `p_good` after 40
ratings: better 0.80, okay 0.57, worse 0.21 on can; 0.81, 0.39, 0.16 on square; 0.94, 0.28,
0.02 on lift).

## In the dashboard

With `scores.json` present, `gripstream review` shows a score badge (0 to 100) on every
episode, an **Order** menu (worst first, most uncertain first, best first) and a **Learned
score** card with the reasons for the open episode. **Train from ratings** retrains on the
current ratings in a second or two and refreshes the list. In team mode the ratings are the
team's consensus, and only admins retrain.

## Using it in training

```python
from gripstream.scoring import load_scores
from gripstream.tools import select_episodes

keep = select_episodes("data/can_gsx", min_score=0.5)  # p_good >= 0.5
```

`subset` and `split` take `--min-score` too. A model trained on one dataset scores another
with the same streams (`--model other/scores.json`); features it cannot compute there are
left at the training median, and the report lists them.

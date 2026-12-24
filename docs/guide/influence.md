# Which episodes help or hurt

```bash
gripstream influence data/pusht_gsx                     # probe policy, 2 folds, influence.json
gripstream influence data/pusht_gsx --confirm 20        # also retrain without the 20 lowest
gripstream review data/pusht_gsx                        # sort by "Influence, most harmful first"
gripstream subset data/pusht_gsx -o data/pusht_clean --min-influence -2
```

Quality checks catch broken recordings and the learned score learns what your ratings have
in common. Neither says what an episode does to a policy. `gripstream influence` estimates
that directly: how a training step on each episode changes the policy's loss on episodes it
did not train on. An episode with a negative score pulls the policy away from the rest of
the data; one with a positive score pulls it towards it.

## How it works

1. **A policy and a held-out set.** By default `gripstream influence` trains a small probe
   policy (a CNN on one camera at 32x32 plus the robot state, predicting the next 8 actions)
   on half of the episodes and holds out the other half, then swaps the halves (`--folds`),
   so every episode is scored by a model that never trained on its held-out set. Give a
   clean validation set with `--heldout-data` or `--heldout 0-19` instead when you have one.
   Another dataset needs the same state, action and camera streams; its values are standardised
   with the mean and spread of the training data, as the probe learned them.
2. **Held-out influence (gradient similarity).** At 3 checkpoints during training it
   computes the held-out loss gradient and each episode's loss gradient; their dot product,
   weighted by the learning rate and summed over checkpoints, is the first-order change of
   the held-out loss from a gradient step on the episode (TracIn, Pruthi et al. 2020).
3. **The episode's own loss.** It also sums the policy's loss on the episode at the same
   checkpoints. In a second-order expansion of the held-out loss, this is the curvature term
   under the simplest curvature model: every sample moves the held-out predictions in
   proportion to its own error. It is there because zero-mean action noise cancels out of
   an episode's mean gradient, so gradient similarity alone cannot see it: on PushT with 19
   planted bad episodes, gradient similarity put 5 of them in the lowest 10%, and none of
   the 6 noisy ones. (Per-sample gradient norms, the usual
   "self-influence", did no better on noise: they vary more with the input than with the
   error.)
4. **The out-of-fold loss.** With folds, every episode is also held out by one fold, so the
   loss of the model that never trained on it is measured too. Memorised mistakes (actions
   that lag the images, for example) show up there more clearly than in the training loss.
   It joins the loss term.
5. **The score** (`--method combined`, the default) is half the held-out term minus the
   loss term, as robust z-scores (median and median absolute deviation, per fold),
   standardised again. Below -2 is unusual. `--method tracin`, `cosine` and `loss` keep
   one term only.
6. **Checking on real retraining** (`--confirm N`): the probe is trained again from scratch
   without the N lowest-scored episodes, and without random groups of N, and the held-out
   losses are reported. If dropping the lowest-scored group does not beat dropping random
   ones, do not trust the scores for that dataset.

The probe is small so that all of this runs on a CPU in a few minutes (PushT, 206 episodes:
about 2 minutes per fold on 4 cores). It is a stand-in for your policy: episodes with
wrong, late or noisy actions disagree with the rest of the data for any policy that learns
from actions.

## What the scores are good for

On PushT with planted bad actions, 84% to 89% of them land in the lowest-scored 10%. But the
lowest scores also catch some clean, hard demonstrations (a high loss means unusual, not
wrong), and removing those costs as much as removing the bad ones gains: retraining without
the whole lowest 10% did not beat removing random episodes (see
[the benchmark](../benchmarks.md#episode-influence-m40)). Sort the dashboard by influence and
review the lowest episodes before cutting them, and check a cut with `--confirm`.

## With your own policy

```bash
gripstream influence data/so101_gsx --policy my_influence.py:make_target \
    --checkpoint ckpt_5k.pt --checkpoint ckpt_10k.pt --checkpoint ckpt_20k.pt \
    --heldout 0-19
```

The factory gets the dataset path, the checkpoints and the held-out positions and returns
an `InfluenceTarget` (see `gripstream.influence.target`): the model, a `load(checkpoint)`
method, `loss(model, batch)`, and the episode and held-out batches. Fix any sampling noise in
the loss (diffusion timesteps and noise) with a seeded generator so that every checkpoint
sees the same samples. Each checkpoint costs one gradient per episode batch plus the held-out
gradient, so a few checkpoints and a few samples per episode go a long way.

## influence.json

One entry per scored episode: `score` (the standardised score), `heldout_term` and
`loss_term` (each standardised; `oof_loss_term` is the out-of-fold part of the loss term),
`rank` (0 is the most harmful), `final_loss` (the policy's
loss on the episode at the last checkpoint) and `fold`. The file also records the method, the probe settings, each
fold's held-out loss at each checkpoint and the confirmation runs (see
[the format](../FORMAT.md#influencejson-version-1)). `subset` and `split` carry the scores
over for copies of one dataset; merges drop them, since scores from different models do not
compare.

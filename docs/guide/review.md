# Review dashboard

```bash
gripstream review data/                     # every packed dataset under data/ (2 levels deep)
gripstream annotations data/pusht_gsx       # summary of ratings and tags
gripstream annotations data/pusht_gsx --select not-bad   # positions for a training split
```

`review` starts a local web app (http://127.0.0.1:8765, opens a browser tab) to browse
datasets and episodes, play every camera in sync, scrub plots of state and action, and rate
(good or bad), tag, note and mark moments in episodes. Ratings and notes are saved as you go to
`annotations.json` in the dataset folder. Flags from the automatic quality checks
(`quality.json`) show in the episode list, on the timeline and in a side panel. Everything is
served from the package and bound to localhost: no CDN, account or upload. H.264 and AV1 camera
streams are remuxed for the browser without re-encoding; FFV1 is transcoded once and cached.
Depth streams play next to the cameras in false colour (Turbo, near blue and far red, invalid
black), with their range in metres.

Keys: Space play, Left and Right step a frame, j and k next and previous episode, g good,
b bad, m mark, t tag, n notes, / search, ? all shortcuts.

The "Edit episode" panel trims (`[` and `]`), cuts sections out of (`x`) and splits (`s`)
episodes, and marks subtask steps (`p`); see
[Trimming and splitting episodes](editing.md).

```python
from gripstream.annotations import Annotations

keep = Annotations.load("data/pusht_gsx").select(exclude_bad=True, num_episodes=206)
ds = GsxTorchDataset("data/pusht_gsx", episodes=keep, chunk_len=16)
```

The dashboard also shows what other commands wrote next to the manifest: model labels
(`gripstream label`, [Auto-labelling](labelling.md)), visual search, similar episodes and
duplicate badges (`gripstream embed` and `dedupe`, [Visual search](search.md)), and the
learned score with its reasons ([Learned quality score](scoring.md)). For several reviewers
with logins, queues and agreement statistics, run it in [team mode](team-review.md).

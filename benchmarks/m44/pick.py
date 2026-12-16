# M44 hand-check helper. Paths are the ones of the M44 run (see README.md); edit them for your copy.
"""Pick up to 200 frames with people in view (YOLOX person boxes, independent of the face
detector) from the DROID-100 exterior cameras, spread over episodes and time."""

import json
import random
import sys

import numpy as np

from gripstream.format import GsxDataset

ds = GsxDataset("/home/user/data/droid_gsx")
lens = [e["length"] for e in ds.manifest["episodes"]]
starts = np.cumsum([0] + lens)
cands = []
for cam, f in (
    ("observation.images.exterior_image_1_left", "ext1"),
    ("observation.images.exterior_image_2_left", "ext2"),
):
    res = json.load(open(f"/home/user/scratch/m44/{f}.json"))
    for k, v in res.items():
        g = int(k)
        ps = [p for p in v["person"] if p[4] >= 0.4 and (p[3] - p[1]) >= 20]
        if not ps:
            continue
        ep = int(np.searchsorted(starts, g, side="right") - 1)
        cands.append((cam, ep, g - int(starts[ep]), ps))
print("candidate frames", len(cands))
by = {}
for c in cands:
    by.setdefault((c[0], c[1]), []).append(c)
print("episode-cameras with people", len(by))
random.seed(0)
# round-robin over (camera, episode) groups, taking frames spread in time
groups = {k: sorted(v, key=lambda c: c[2]) for k, v in by.items()}
order = sorted(groups)
random.shuffle(order)
picked, rnd = [], 0
while len(picked) < 200 and any(groups.values()):
    for k in order:
        g = groups[k]
        if not g:
            continue
        i = random.randrange(len(g))
        c = g.pop(i)
        groups[k] = [x for x in g if abs(x[2] - c[2]) >= 15]  # 2 s apart
        picked.append(c)
        if len(picked) >= 200:
            break
json.dump(
    [{"camera": c[0], "episode": c[1], "frame": c[2], "people": c[3]} for c in picked],
    open(sys.argv[1], "w"),
    indent=0,
)
print("picked", len(picked), "from", len({(c[0], c[1]) for c in picked}), "episode-cameras")

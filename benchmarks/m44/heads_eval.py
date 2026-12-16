# M44 hand-check helper. Paths are the ones of the M44 run (see README.md); edit them for your copy.
"""Blur each of the 200 picked frames with and without --heads; write sheets of the
frames where heads adds pixels, and time both."""

import json
import time

import cv2
import numpy as np

from gripstream.blur.core import BlurOptions, Blurrer, blur_boxes
from gripstream.format import GsxDataset

picked = json.load(open("/home/user/scratch/m44/picked.json"))
src = GsxDataset("/home/user/data/droid_people")
pos_of = {e["origin"]["position"]: i for i, e in enumerate(src.episodes)}
base, heads = Blurrer(BlurOptions()), Blurrer(BlurOptions(heads=True))
res, tb, th = [], 0.0, 0.0
cache = {}
for k, p in enumerate(picked):
    key = (pos_of[p["episode"]], p["camera"])
    if key not in cache:
        cache.clear()
        cache[key] = src.read(*key)
    f = cache[key][p["frame"]]
    t = time.perf_counter()
    b0 = base.detect(f)
    tb += time.perf_counter() - t
    t = time.perf_counter()
    b1 = heads.detect(f)
    th += time.perf_counter() - t
    res.append({"k": k, "base": b0.round(1).tolist(), "heads": b1.round(1).tolist()})
    extra = len(b1) - len(b0)
    if extra:
        a = blur_boxes(f, b0)
        b = blur_boxes(f, b1)
        tile = np.concatenate([a, b], 1)[..., ::-1].copy()
        cv2.putText(tile, str(k), (3, 14), 0, 0.45, (0, 255, 255), 1)
        cv2.imwrite(f"/tmp/hc/heads_{k:03d}.jpg", cv2.resize(tile, None, fx=2, fy=2))
print("base s/frame", tb / 200, "heads s/frame", th / 200)
print("frames with head boxes", [r["k"] for r in res if len(r["heads"]) > len(r["base"])])
json.dump(
    {"base_s": tb / 200, "heads_s": th / 200, "frames": res},
    open("/home/user/scratch/m44/heads_eval.json", "w"),
)

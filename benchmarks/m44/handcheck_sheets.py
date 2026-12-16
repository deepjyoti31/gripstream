# M44 hand-check helper. Paths are the ones of the M44 run (see README.md); edit them for your copy.
"""Contact sheets for the M44 hand check: each tile is the person region of one picked frame
from the ORIGINAL video, with regions the blur changed outlined in green (and the blurred
pixels shown on the right half of the tile)."""

import json

import cv2
import numpy as np

from gripstream.format import GsxDataset

picked = json.load(open("/home/user/scratch/m44/picked.json"))
src = GsxDataset("/home/user/data/droid_people")
outs = {
    "observation.images.exterior_image_1_left": GsxDataset("/home/user/data/droid_people_blur1"),
    "observation.images.exterior_image_2_left": GsxDataset("/home/user/data/droid_people_blur2"),
}
pos_of = {e["origin"]["position"]: i for i, e in enumerate(src.episodes)}
T = 200
tiles, meta = [], []
cache = {}
for k, p in enumerate(picked):
    pos = pos_of[p["episode"]]
    cam = p["camera"]
    key = (pos, cam)
    if key not in cache:
        cache.clear()
        cache[key] = (src.read(pos, cam), outs[cam].read(pos, cam))
    a, b = cache[key]
    fa, fb = a[p["frame"]], b[p["frame"]]
    diff = (np.abs(fa.astype(int) - fb.astype(int)).sum(-1) > 20).astype(np.uint8)
    boxes = np.array([q[:4] for q in p["people"]])
    x0, y0 = max(0, int(boxes[:, 0].min()) - 12), max(0, int(boxes[:, 1].min()) - 12)
    x1, y1 = (
        min(fa.shape[1], int(boxes[:, 2].max()) + 12),
        min(fa.shape[0], int(boxes[:, 3].max()) + 12),
    )

    def prep(img, outline, diff=diff, x0=x0, y0=y0, x1=x1, y1=y1):
        img = img[y0:y1, x0:x1, ::-1].copy()
        if outline:
            cs, _ = cv2.findContours(diff[y0:y1, x0:x1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, (0, 255, 0), 1)
        s = T / max(img.shape[:2])
        img = cv2.resize(
            img,
            (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
            interpolation=cv2.INTER_CUBIC,
        )
        t = np.zeros((T, T, 3), np.uint8)
        t[: img.shape[0], : img.shape[1]] = img
        return t

    tile = np.concatenate([prep(fa, True), prep(fb, False)], 1)
    cv2.putText(tile, str(k), (3, 14), 0, 0.45, (0, 255, 255), 1)
    tiles.append(tile)
per = 15
for s in range(0, len(tiles), per):
    group = tiles[s : s + per]
    while len(group) % 3:
        group.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(group[i : i + 3], 1) for i in range(0, len(group), 3)]
    cv2.imwrite(
        f"/tmp/hc/sheet_{s // per:02d}.jpg", np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88]
    )
print("ok", len(tiles))

"""Temporary: encode with x265 on 4 threads until it hangs, for one set of parameters."""

import collections
import contextlib
import faulthandler
import hashlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import av
import numpy as np

name, h, w, params, minutes = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], 6
rng = np.random.default_rng(h * 1000 + w)
big = rng.integers(0, 256, ((h + 80) // 4 + 1, (w + 80) // 4 + 1, 3), dtype=np.uint8)
big = big.repeat(4, 0).repeat(4, 1)
frames = np.stack([big[40 + i : 40 + i + h, 40 + 3 * i : 40 + 3 * i + w] for i in range(12)])


LOCK = threading.Lock()


def encode(k: int) -> str:
    if name == "one-at-a-time":
        with LOCK:
            return work(contextlib.nullcontext())
    return work(LOCK if name == "open-in-turn" else contextlib.nullcontext())


def work(turn: contextlib.AbstractContextManager[object]) -> str:
    ctx = av.CodecContext.create("libx265", "w")
    ctx.width, ctx.height, ctx.pix_fmt = w, h, "yuv420p"
    ctx.time_base, ctx.framerate = Fraction(1, 30), Fraction(30)
    base = "keyint=12:min-keyint=12:scenecut=0:bframes=0:log-level=error"
    ctx.options = {"g": "12", "threads": "1", "crf": "23", "preset": "veryfast"}
    ctx.options = {**ctx.options, "x265-params": f"{base}:{params}"}
    out = []
    with turn:
        ctx.open()
    for i, f in enumerate(frames):
        vf = av.VideoFrame.from_ndarray(f, format="rgb24").reformat(format="yuv420p")
        vf.pts = i
        out += [bytes(p) for p in ctx.encode(vf)]
    out += [bytes(p) for p in ctx.encode(None)]
    with turn:
        del ctx
    return hashlib.md5(b"".join(out)).hexdigest()[:8]


t0, n, seen = time.time(), 0, collections.Counter()
while time.time() - t0 < 60 * minutes:
    print(f"RESULT {name} {h}x{w} [{params}]: {n} encodes so far", flush=True)
    faulthandler.dump_traceback_later(60, exit=True)
    with ThreadPoolExecutor(4) as pool:
        seen.update(pool.map(encode, range(64)))
    faulthandler.cancel_dump_traceback_later()
    n += 64
print(
    f"RESULT {name} {h}x{w} [{params}]: NO HANG in {n}, {dict(seen)}, {n / (time.time() - t0):.1f}/s"
)

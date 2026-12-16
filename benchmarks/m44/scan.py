# M44 hand-check helper. Paths are the ones of the M44 run (see README.md); edit them for your copy.
import json
import sys
import time

import av

from gripstream.blur.detect import FaceDetector, PersonDetector

M = "/home/user/models/"
face = FaceDetector(M + "face_detection_yunet_2023mar.onnx", score=0.5)
person = PersonDetector(M + "object_detection_yolox_2022nov.onnx")
path, out, step = sys.argv[1], sys.argv[2], int(sys.argv[3])
res = {}
t0 = time.time()
with av.open(path) as c:
    s = c.streams.video[0]
    s.thread_type = "AUTO"
    for i, f in enumerate(c.decode(s)):
        if i % step:
            continue
        img = f.to_ndarray(format="rgb24")
        fb = face(img)
        pb = person(img)
        res[i] = {"face": fb.round(1).tolist(), "person": pb.round(2).tolist()}
        if i % (step * 500) == 0:
            print(i, time.time() - t0, flush=True)
json.dump(res, open(out, "w"))

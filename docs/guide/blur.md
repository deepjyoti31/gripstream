# Blurring faces and people

Robot footage often shows people walking past or sitting at desks. `gripstream blur` finds
faces (and, if you ask, whole people) in the camera streams and writes a copy with them
blurred, so the data can be shared without identifying anyone.

```bash
uv sync --extra blur                     # OpenCV; the two small models download on first use
gripstream blur pick.gsx pick-blurred.gsx
gripstream blur pick.gsx out.gsx --people             # whole people, not only faces
gripstream blur pick.gsx out.gsx -s observation.images.front --method pixelate
gripstream verify out.gsx && gripstream log out.gsx   # lineage ends with a blur step
```

Only the chunks of a camera stream that contain a detection are decoded, blurred and
encoded again. Every other chunk, every low-dim stream and every stream with no detection is
copied byte for byte, so the copy costs little extra disk and its hashes stay comparable.

## What gets blurred

| Detector | Model | Finds |
|---|---|---|
| faces (default) | YuNet (OpenCV Zoo, MIT) | frontal and three-quarter faces, down to about 6 pixels in a 180x320 frame |
| heads (default) | YOLOX-S people (Apache-2.0) | the top of every confident person box with no face found in it: faces in profile, looking down, or too small |
| people (`--people`) | YOLOX-S | whole bodies |

Low-resolution frames make the face model fire on robot parts (white links and grippers),
so a face scored under `--face-sure` (0.85) is kept only when it sits on a detected person.
Each box is grown by `--margin` (0.25 of its size on every side) and held for `--hold`
seconds (0.25) before and after the frame it was found in, which covers frames where the
detector blinks. `--no-heads` turns the head fallback off (about 1.3x faster, misses more
profile faces); `--tile` adds a pass on 2x2 tiles for very small faces.

## blur.json and lineage

The copy gets a `blur.json` sidecar with the options, the model checksums, and for every
blurred episode and stream the boxes of every frame and the chunks that were encoded again
(see [Sidecar files](../FORMAT.md#sidecar-files)). The lineage gains a `blur` step with the
counts, so `gripstream log` shows that a dataset was blurred and with which settings.

## Blurring at record time

`gripstream record --blur faces` (or `faces+people`) blurs each episode as it is read back, before it
is packed, so raw faces never reach the disk.

## Measured on DROID

On the 56 DROID-100 episodes with people in the exterior cameras (180x320, 15 fps; some
faces were already blurred by the DROID release and are left out), a hand check of 200
frames found 66 visible faces: 65 were blurred (recall 0.985), 62 without the head
fallback. The miss was a face in profile behind a raised hand on a person the person
detector scored low. The blur errs towards too much: many boxes land on robot arms and
empty space, which costs some pixels of the scene but no privacy. Blurring one camera of the
56 episodes took about 87 minutes on 4 CPU cores; 3027 of 3027 untouched chunks and 702 of
702 untouched streams stayed bit-exact. The scripts and the per-frame tally are in
`benchmarks/m44/` and `benchmarks/results/m44_blur_droid.json`.

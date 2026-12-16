# M44 face blur check on DROID-100

How `benchmarks/results/m44_blur_droid.json` was made (4 CPU cores, no GPU).

1. Pack `lerobot/droid_100` (`gripstream pack ... --profile random_access`), then
   `scan.py` runs YuNet and YOLOX-S on sampled frames of the two exterior cameras (`ext1.mp4`,
   `ext2.mp4`, the cameras of all 100 episodes joined) and
   `gripstream subset` keeps the 56 episodes with people in view.
2. Blur one camera per copy:
   `gripstream blur droid_people droid_people_blur1 -s observation.images.exterior_image_1_left`
   (and `_2_left` into `droid_people_blur2`). The full copies were made with the head fallback
   off (it was added after the hand check below).
3. `python benchmarks/m44_bitexact.py droid_people droid_people_blur1` (and `_blur2`): every
   untouched stream hash and every chunk not listed in `blur.json` must match the source.
   `gripstream verify` on both copies.
4. `pick.py` picks 200 frames with a YOLOX person box (round robin over episode and camera,
   2 s apart); `handcheck_sheets.py` draws contact sheets of the person regions, original on
   the left with changed pixels outlined, blurred copy on the right. Each tile was checked by
   eye: a face counts when its features can be made out; faces the DROID release had already
   blurred are left out.
5. `heads_eval.py` runs the detector with and without the head fallback on the same 200
   frames and draws the frames where it adds a box; the four faces missed by default were
   checked again on those.

The sheets show people's faces, so they are not committed.

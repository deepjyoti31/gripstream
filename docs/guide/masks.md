# Object masks

```bash
uv sync --extra masks                                   # transformers, torch, pillow
gripstream masks track data/pusht_gsx -c observation.image \
    --text "block=a gray T-shaped block" --text "agent=a blue circle"
gripstream masks list data/pusht_gsx
gripstream review data/pusht_gsx                         # see and edit them (Masks card)
```

`gripstream masks track` finds objects in one camera of each episode and follows them through
the whole episode with SAM 2. The masks go to a `masks/` sidecar next to `manifest.json` (one
small file per episode, COCO run-length encoded; spec in `FORMAT.md`), the review dashboard
draws them over the video and lets you fix them with a brush, and the loaders return them per
frame. Shards are never touched.

## Prompts

Each prompt names one object (its label) and says how to find it:

- `--text "label=words"`: an open-vocabulary detector (OWLv2 by default) looks for the words
  on the first few frames of each episode; the best box above `--threshold` seeds SAM 2. Use
  this for a whole dataset. Without `label=` the words are the label.
- `--click "label@frame:x,y;x,y"`: points on one frame, in pixels of the stored frame; prefix a
  point with `-` to mark background. For one episode (`--episodes`).
- `--box "label@frame:x0,y0,x1,y1"`: a box on one frame. For one episode.

SAM 2 (`facebook/sam2.1-hiera-tiny` by default; `--sam` takes any SAM 2 checkpoint on the
Hugging Face Hub) tracks forward and backward from the prompt frame in windows of `--window`
frames, each seeded with the last mask of the window before, so memory stays bounded on long
episodes. Running again replaces the objects with the same labels in the episodes it ran on.
`--device cuda` uses a GPU; on a CPU the tiny model runs at a few frames per second.

## Editing in the dashboard

The **Masks** card lists the objects of the selected camera. **Edit masks** pauses the video; pick
an object and paint on the frame (Brush sets the size, Erase removes), or type a new label to add an
object. **Save masks** writes only the edited frames; an emptied frame loses its mask. Opening
another episode saves them too, and the browser asks before the page is closed with masks that are
not saved. Edited frames are marked `"edited": true` and the object's source becomes `model+human`
(or `human` for objects drawn by hand). In team mode, and on the on-prem server, editing masks needs
the same right as editing episodes.

## Loading

```python
from gripstream.loader import GsxFrameDataset

ds = GsxFrameDataset("data/pusht_gsx", masks=True, image_size=(96, 96))
item = ds[0]
item["observation.image_mask"]  # uint8 (96, 96): 0 background, k = ds.mask_labels[k - 1]
ds.mask_labels  # ["block", "agent"]
```

`masks=True` adds `<camera>_mask` for every loaded camera that has masks (or pass a list of
cameras). Pixels hold the 1-based place of the object's label in `mask_labels`, so a class
keeps its number across episodes; later objects are drawn over earlier ones. With
`image_size` the label image is resized with nearest neighbour; with the camera in
`delta_timestamps` it gets the same time axis. Frames and episodes without masks are all 0.
`gripstream.masks.rle.bbox` turns a mask into a box. `GsxTorchDataset` takes the same
`masks=` and returns the label images as `(H, W)` uint8 tensors.

## How it was checked

- `benchmarks/m45_sim_masks.py`: PushT simulator episodes rendered with exact segmentation
  (`benchmarks/m45_pusht_render.py`), packed, then tracked from text prompts; mean IoU per
  object over whole episodes against the simulator's masks (the T block's labels include the
  1 pixel outline the simulator draws around it). Result on 8 episodes of 100 frames
  (256x256, SAM 2.1 tiny on 4 CPU cores, about 6 s per frame and object): mean IoU 0.96
  for the T block and 0.90 for the agent, every episode at least 0.95 and 0.88. OWLv2 also
  scores the green goal T for "a gray T-shaped block", so text prompts are checked on 10
  frames spread over the episode and the best detection wins (`det_frames`).
- `benchmarks/m45_masks_browser.py`: masks painted and erased with the mouse in headless
  Chromium, saved, then read back from the sidecar and from `GsxFrameDataset(masks=True)`:
  every edited mask and every label image must equal the pixels the browser held.
- The RLE strings are byte-identical to `pycocotools.mask.encode` (checked on 500 random
  masks), so other COCO tools read them.

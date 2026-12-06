# Running a new method on the benchmark

Every method ends the same way: one 1920×1080 PNG per target at `<renders>/<scene>/<DIR>/<frame_id:06d>.png` (and,
optionally, one z-depth `.npy` per target), scored by `python -m mv2bench.evaluate`. What differs is how you get there.

Before training anything, run the pose checks in [POSES.md](POSES.md#verifying-your-pipeline) with *your* camera
conversion. Most failures on this dataset are pose-handling bugs, not model problems.

## 1. Per-scene optimisation (NeRF, 3DGS, and variants)

One model per (scene, source). Each model renders the targets of three directions (C → C2C, C2L, C2S; D → D2D, D2C, D2S).

**Option A: use an exporter** if your code reads COLMAP or nerfstudio data:

```bash
python -m mv2bench.export colmap     --data DATA --images MV2 --scene seq1 --direction C2C --out work/seq1_C
python -m mv2bench.export nerfstudio --data DATA --images MV2 --scene seq1 --direction C2C --out work/seq1_C_ns
```

Both contain only the training views (images, metric poses, masks, SfM points) plus `targets.json` with the target
cameras of that direction. The training views of C2C, C2L and C2S are identical, so export once per source and read the
other directions' targets with `Scene.task(DIR).targets`.

**Option B: load directly** with `mv2bench.Scene` (see the README quick start) and write your own data loader.

Then render every target from its pose. See `adapters/template/render_targets.py` for the loop and
`adapters/3dgs/` for a complete example.

Checklist:

* **Masks.** Exclude `cam.train_mask()` pixels (dynamic objects) from the photometric loss, e.g. alpha = 0 in an RGBA
  image for 3DGS, or `mask_path` in nerfstudio.
* **Units.** The scene is metric; the drone sees the scene from ~50–150 m, the ground cameras see from ~2 m. Check your
  near plane / culling distance and your scene-contraction or bounding box against
  `python -m mv2bench.check near`.
* **Normalisation.** If your code recentres / rescales, fit it on the training cameras only and apply the same
  transform to the targets. nerfstudio: `--auto-orient-method none --center-method none --auto-scale-poses False`
  keeps the release frame, or keep the defaults and pass the dataparser transform to your target cameras.
* **Pose refinement.** Disable camera optimisation, or map the targets through the same correction (see POSES.md).
* **Appearance embeddings.** Per-image appearance codes cannot be fitted for targets (no target pixels). Use a fixed
  code (e.g. the mean or the nearest training frame's code) and state which.
* **Dynamic scenes.** Time is available: `cam.time_s` for train and targets (all streams are synchronised).
  Methods with time-dependent geometry should render each target at its own `time_s`.

## 2. Feed-forward and generative models (conditioning on a few views)

For each target, choose context views from the source-training frames and generate the target view at its pose:

```python
task = sc.task("C2S")
for tgt in task.targets:
    ctx = task.context(tgt, k=4, by="distance")      # or by="time", or your own rule on source-train data
    images = [c.load_image() for c in ctx]
    poses  = [c.c2w for c in ctx]                     # metric, OpenCV c2w; convert as your model expects
    out = model(images, poses, [c.K for c in ctx], tgt.c2w, tgt.K)   # -> 1080 x 1920 x 3
```

* Many models expect normalised poses (e.g. the first context camera at identity, unit baseline). Normalise relative
  to the *context* cameras and apply the same similarity to the target pose; never use target pixels.
* If the model generates at a lower resolution, upsample to 1920×1080 before saving and state it. Scores are computed at
  1920×1080.
* Report k, the context rule, and the resolution. For stochastic models, fix the seed (or report the mean over seeds).
* Cross-platform directions (C2S, D2C, D2S) are extrapolation: the target can be far from every context view. That is
  the point of the benchmark; do not drop hard targets.

## 3. Depth models

**Monocular / multi-view depth on target frames.** A depth model may read target images (it predicts depth for the
image it is given) but not the depth GT. Predict z-depth in metres for each held-out frame and save
`<depths>/<scene>/<stream>/<frame_id:06d>.npy` (any resolution with 16:9 aspect):

```bash
python -m mv2bench.evaluate depth --data DATA --pred depths/mymodel --out results/mymodel_depth --depth-per-stream
python -m mv2bench.evaluate depth ... --median-scale    # for relative-depth models
```

**Depth rendered by an NVS model.** Render z-depth (not ray distance) at the target poses next to the RGB and save
`<depths>/<scene>/<DIR>/<frame_id:06d>.npy`; evaluate without `--depth-per-stream`. This measures the geometry the NVS
model learnt for the novel viewpoint.

Using the release poses as input (e.g. for multi-view depth) is allowed; state which source frames you used.

## 4. Before submitting numbers

* Every target rendered (the summary reports `n_missing`; missing targets are failures).
* Renders are 1920×1080 RGB PNG; no post-processing that uses the target image.
* Hyperparameters chosen without target scores.
* State any deviation (resolution, masks, number of views, pose refinement) next to the numbers.

# Benchmark protocol

## Scenes and streams

50 sequences (`seq1` … `seq50`). Each has 100 synchronised frames per stream at 2 fps (`frame_id` 0–99,
`time_s = frame_id / 2`), 1920×1080 RGB, from four platforms:

| code | stream | camera |
|---|---|---|
| `C` | `car_front` | car, front camera |
| `L` | `car_front_left_forward` | car, front-left camera (forward facing) |
| `S` | `scooty_front` | scooter, front camera |
| `D` | `drone` | drone camera |

All streams of a scene share one metric world frame (see [POSES.md](POSES.md)).

## Tasks

A task is a (scene, direction) pair. A method is trained on the **source** stream and renders the **target** stream:

| direction | source → target | what it tests |
|---|---|---|
| `C2C` | car → car | standard interpolation along the driving trajectory |
| `C2L` | car → car-left | small lateral / rotational shift |
| `C2S` | car → scooter | ground-level cross-vehicle view (different lane, height, heading) |
| `D2D` | drone → drone | aerial interpolation |
| `D2C` | drone → car | aerial-to-ground |
| `D2S` | drone → scooter | aerial-to-ground, second vehicle |

300 tasks in total (50 scenes × 6 directions).

## Splits

* **Held-out frames:** `frame_id ∈ {0, 5, 10, …, 95}` (20 frames).
* **Training views:** the source stream's other 80 frames (`splits/<DIR>.json → train_frames`). The three directions of
  one source share the same training views, so one model per (scene, source) serves three tasks.
* **Targets:** the target stream at the held-out frames. Each target has a `status`:
  * `accepted`: pose verified against the nearest training view (≥ 200 confident dense matches, median symmetric
    epipolar distance ≤ 3 px). **Scored.**
  * `rejected:epipolar` / `rejected:few_matches`: pose could not be verified. Not scored (still rendered if you like).
* `train_flagged` lists training frames whose consecutive-pair check failed. They are still part of the training set.

Targets are fixed per release; do not re-filter them with your own method.

## What may be used

| allowed for training / initialisation | never (evaluation only) |
|---|---|
| source-train images, their poses and intrinsics | target images |
| `masks/train` (dynamic objects in the training images) | `masks/eval` (dynamic objects in the targets) |
| `sfm/<source>` (SfM built from the source-train images only) | `depth_gt` (sparse depth of held-out frames) |
| target **poses and intrinsics** (needed to render) | any statistic computed from target pixels |
| pretrained networks, monocular depth/normal priors run on source-train images | tuning hyperparameters on target scores |

Choose hyperparameters on held-out *training* frames (e.g. hold out some of the 80) or on other data, never on target
scores. Time / frame index of a target may be used (the targets are time-synchronised with the source).

## Rendering

Render each target at exactly 1920×1080 with the release `K` and `c2w`, and save an 8-bit RGB PNG at
`<renders>/<scene>/<DIR>/<frame_id:06d>.png`. No resizing, cropping or colour-correction using the target image.
A target that a method cannot render counts as a failure (it is reported, not dropped).

## Metrics

### Novel view synthesis (headline)

Per target image, with dynamic objects in the *target* excluded (`masks/eval`, 255 = dynamic; detector boxes for
vehicles, riders and pedestrians → SAM masks → 5 px dilation):

* **PSNR_s**: from the mean squared error over static pixels.
* **SSIM_s**: SSIM map (skimage, Gaussian window σ = 1.5, data range 1) averaged over static pixels.
* **LPIPS_s**: spatial LPIPS (AlexNet, lpips 0.1.4) averaged over static pixels.

Full-image PSNR / SSIM / LPIPS are reported alongside. A direction's score is the mean over all its accepted targets
of all scenes (image-weighted). Report per direction; do not average across directions.

### Depth

For depth models, or NVS models that render depth: z-depth (along the optical axis, metres) predicted at the target
frames is compared with the release's sparse metric depth GT (points of the joint bundle adjustment seen in that frame,
track length ≥ 3, reprojection error ≤ 2 px), on static pixels, 1–80 m. Report AbsRel, RMSE and δ<1.25. Methods without
metric scale are evaluated with per-image median scaling (`--median-scale`) and must say so.

### Generative / feed-forward models

Same images, same metrics. State how many context views are used and how they are chosen (`Task.context(target, k)`
gives the k nearest training views by camera distance or by time; any rule that uses only source-train data and poses
is allowed). Distribution metrics (FID/KID over all targets of a direction) may be added but do not replace the
per-image metrics.

## Evaluation command

```bash
python -m mv2bench.evaluate nvs --data DATA --images MV2 --pred renders/<method> --out results/<method>
python -m mv2bench.evaluate depth --data DATA --pred depths/<method> --out results/<method>_depth [--median-scale]
```

`summary.csv` holds the per-direction means and the number of missing targets; `per_image.csv` every target.

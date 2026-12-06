# Baseline: Inria 3D Gaussian Splatting

How the 3DGS baseline was run on the benchmark. It is also the reference example of an adapter.

## Code

* `graphdeco-inria/gaussian-splatting` at commit `54c035f` (with its submodules `diff-gaussian-rasterization`,
  `simple-knn`, `fused-ssim`), unmodified.
* `adapters/3dgs/run.sh`: export → train → render, for one (scene, source).
* `adapters/3dgs/render_targets.py`: renders the targets of the source's three directions from poses only.

```bash
export GS=/path/to/gaussian-splatting DATA=/path/to/release MV2=/path/to/mv2-dataset
bash adapters/3dgs/run.sh seq1 C        # trains on car-front, renders C2C, C2L, C2S targets
bash adapters/3dgs/run.sh seq1 D        # trains on drone, renders D2D, D2C, D2S targets
python -m mv2bench.evaluate nvs --data $DATA --images $MV2 --pred renders/3dgs --out results/3dgs
```

## Recipe

| | |
|---|---|
| training views | the 80 source-training frames of the scene (`export colmap --direction C2C` or `D2D`) |
| poses | release metric poses (OpenCV w2c in `sparse/0/images.txt`), fixed |
| intrinsics | release K, PINHOLE, 1920×1080 |
| initialisation | source-only SfM points (`sfm/<source>`, metres) |
| masks | dynamic objects: alpha = 0 in RGBA training images; the pinned `train.py` multiplies the render by alpha before the loss, so masked pixels get no gradient |
| resolution | full, `-r 1` (images ≥ 1600 px wide would otherwise be downscaled) |
| schedule | defaults: 30 000 iterations, densification until 15 000, SH degree 3 |
| other | `--data_device cpu` (memory only), no `--eval` (all exported images train), white background off |
| rendering | target K/c2w from the release; symmetric FoV from fx, fy (exact: cx = W/2, cy = H/2); black placeholder image only sets the size; 8-bit PNG |

One model per (scene, source); 100 models for the 50 scenes.

## Why metric poses matter for 3DGS

The rasteriser culls every Gaussian whose view-space depth is ≤ 0.2 world units (`auxiliary.h`, `in_frustum`). With the
dataset's original non-metric poses (≈ 100–140 m per unit) that is 20–27 m, so the near road, kerbs and median cannot be
represented. Training still converges (the model builds a distant shell that reproduces the training views), but every
other viewpoint is wrong. With the metric release poses the cull distance is 0.2 m and the scene is represented
correctly. No change to the 3DGS code is needed.

## Adapting other 3DGS variants

* Variants that read COLMAP data (Mip-Splatting, 2DGS, Scaffold-GS, …): use `export colmap`, keep metric units, check the
  variant's own near plane / scene-extent heuristics (`spatial_lr_scale` is derived from the camera extent, which is now
  in metres: tens to hundreds of metres for car sequences).
* Driving-scene variants with LiDAR losses (PVG, StreetGaussians, DeSiRe-GS, …): the release has no LiDAR. Use the SfM
  points (`sfm/<source>`) as sparse depth, or a monocular depth prior run on the source-training images and aligned to the
  SfM points. Feed metric poses: these codebases are tuned on metric Waymo/KITTI data and their normalisation assumes it.

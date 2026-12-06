# Camera poses

## Convention (everything in the release)

| | |
|---|---|
| pose | **camera-to-world** 4×4 (`c2w`) |
| camera axes | **OpenCV**: +x right, +y down, +z forward (viewing direction) |
| world units | **metres** |
| world up | approximately +z |
| intrinsics | 3×3 pinhole `K` for the **1920×1080** images, principal point at the image centre, no distortion; one focal length pair per stream |

The four streams of a scene are in **one world frame**, so a car pose and a scooter pose can be compared directly.

### Conversions

```python
from mv2bench.conventions import opencv_w2c, opengl_c2w, fov

w2c    = opencv_w2c(c2w)   # COLMAP images.txt, Inria 3DGS (R = w2c[:3,:3].T, T = w2c[:3,3]), cv2.projectPoints
c2w_gl = opengl_c2w(c2w)   # NeRF / nerfstudio / instant-ngp / Blender transforms.json (= c2w @ diag(1,-1,-1,1))
fovx, fovy = fov(K)        # symmetric field of view (valid: cx = W/2, cy = H/2)
```

Each `Camera` from `mv2bench.Scene` exposes `.c2w`, `.w2c` and `.c2w_opengl`. PyTorch3D uses different axes; build its
cameras with `pytorch3d.utils.cameras_from_opencv_projection(R=w2c[:3,:3], tvec=w2c[:3,3], camera_matrix=K, image_size)`.

If you resize images, rescale `K` with `mv2bench.conventions.scale_K`. Renders for scoring must still be 1920×1080.

## How the poses were made

1. **Released poses.** The dataset ships per-frame poses estimated jointly from all images with COLMAP + hloc. They are
   world-to-camera, OpenCV axes, and **not metric** (1 unit ≈ 100–140 m, different per scene). Intrinsics are stored
   for a 960×540 reference and scale ×2 to the 1920×1080 images. `transform.npy` / `scale_factor.npy` in the dataset
   are not needed (the released poses are already consistent across streams).
2. **Joint refinement.** One bundle adjustment per scene over all four streams (ALIKED + LightGlue matches, COLMAP 4.2
   triangulation and BA; one focal length per stream refined, principal point fixed, pinhole), then similarity-aligned
   back to the released frame. Changes relative to the released poses are small (median well below 0.1° rotation); the
   refinement mostly fixes cross-stream consistency and focal lengths. Target poses were verified independently with
   dense matching (see the `status` of each target).
3. **Metric scale.** Each scene's poses are multiplied by a per-scene metres-per-unit factor (`metric_scale.json`,
   the scale of the MV² replay page, estimated as the median of metric monocular depth (MetricAnything) on the car
   cameras; expect a few percent error per scene. All streams of a scene share one factor, so this does not affect image
   metrics; use `--median-scale` if absolute depth scale matters). Rotations are unchanged; camera centres and SfM points
   are scaled.

So: `c2w_release = inv(w2c_refined)` with the translation multiplied by `metres_per_unit`. The original value is kept in
`scene.json` if you need to go back to the dataset's units.

## Pitfalls that silently break a method

**Near-plane culling.** Many rasterisers and NeRF samplers drop geometry closer than a fixed near distance *in their
own world units*. Inria's diff-gaussian-rasterization culls every Gaussian with view-space depth ≤ 0.2 units. In the
dataset's original units (≈ 100–140 m per unit) that is 20–27 m: the road, kerbs and median in front of the car are
never rendered and the model compensates with a "shell" of geometry far away. Renders still look plausible from the
training views but are wrong from every other viewpoint. **Use the metric poses** (0.2 m), and check your method's
near plane against `python -m mv2bench.check near --data DATA --scene seq1 --direction C2S`.

**Normalisation fitted on the wrong cameras.** Methods that recentre / rescale the scene (nerfstudio's auto-orient and
auto-scale, PCA normalisation in many driving codebases) must fit the transform on the **training cameras only** and apply
the *same* transform to the target cameras before rendering. Fitting it on the targets, or on train and targets
separately, moves the target viewpoint. Some normalisations also clamp the scale (e.g. `scale = min(1/10, 1/max|t|)`):
with non-metric poses this shrinks the scene and, combined with a fixed near plane, culls everything. Metric poses avoid
both problems for codebases tuned on metric driving data (Waymo, KITTI, nuScenes).

**Camera pose optimisation.** If your method refines camera poses during training, the target poses are not refined
with them. Either disable pose optimisation or register the target cameras to the refined frame without using target
pixels (e.g. apply the similarity between initial and refined training cameras).

**Wrong axis convention.** The most common bug is passing OpenCV c2w where OpenGL is expected (or c2w where w2c is
expected). Renders then look upside-down, mirrored, or show sky/road from a wrong angle. Run
`python -m mv2bench.check overlay` with your converted cameras: projected SfM points must land on the structures in the
image.

**Principal point.** `cx = W/2, cy = H/2` exactly, so symmetric-FoV renderers are exact. Do not assume this for other
datasets.

## Verifying your pipeline

```bash
python -m mv2bench.check overlay --data DATA --images MV2 --scene seq1 --stream C --frame 1 --out overlay.jpg
python -m mv2bench.check near    --data DATA --scene seq1 --direction C2S
```

```python
from mv2bench.check import compare_c2w
compare_c2w(sc.camera("S", 0).c2w, my_c2w_for_scooter_frame_0)   # rotation_deg, centre_m should be ~0
```

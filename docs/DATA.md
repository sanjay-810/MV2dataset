# Benchmark release layout

The release lives next to the images in the Hugging Face dataset `sanjay810/mv2-dataset`
(`<scene>/<folder>/images/`), so one download is both `DATA` and `MV2`.

```text
DATA/
├── RELEASE.json                 format version, image revision, list of scenes, applied fixes
├── metric_scale.json            metres per original dataset unit, per scene
└── seq1/
    ├── scene.json               metres_per_unit, image size, fps, stream folders/prefixes, frames per stream
    ├── cameras/
    │   ├── C.json               car_front
    │   ├── L.json               car_front_left_forward
    │   ├── S.json               scooty_front
    │   └── D.json               drone
    ├── splits/
    │   └── C2C.json … D2S.json  train_frames, train_flagged, targets [{frame_id, status}]
    ├── sfm/
    │   ├── C/                   source-only SfM (car-front training images), COLMAP text, metres
    │   └── D/                   source-only SfM (drone training images), COLMAP text, metres
    ├── masks/
    │   ├── train/{C,D}/<fid>.png   dynamic objects in the source-training images (255 = dynamic)   [training]
    │   └── eval/{C,L,S,D}/<fid>.png dynamic objects in the held-out frames (255 = dynamic)          [evaluation only]
    └── depth_gt/
        ├── info.json
        └── {C,L,S,D}/<fid>.npz  sparse metric depth of held-out frames: uv (N×2 px), depth (N, m)  [evaluation only]
```

## cameras/&lt;stream&gt;.json

```json
{"stream": "S", "folder": "scooty", "prefix": "scooty_front",
 "frames": [{"frame_id": 0, "time_s": 0.0,
             "image": "seq1/scooty/images/scooty_front_000000.jpg",
             "image_in_release": true,
             "K":   [[fx, 0, 960], [0, fy, 540], [0, 0, 1]],
             "c2w": [[...4x4, OpenCV camera-to-world, metres...]]}]}
```

`image` is relative to the root of the Hugging Face dataset download. Only frames that have a pose are listed.

## splits/&lt;DIR&gt;.json

```json
{"direction": "C2S", "source": "C", "target": "S",
 "train_frames": [1, 2, 3, 4, 6, ...],
 "train_flagged": [],
 "targets": [{"frame_id": 0, "status": "accepted"}, {"frame_id": 5, "status": "rejected:epipolar"}, ...]}
```

## sfm/&lt;source&gt;/

COLMAP text model (`cameras.txt`, `images.txt`, `points3D.txt`) reconstructed from the **source-training images only**
with the release poses held fixed, then scaled to metres. Only keypoints that have a 3D point are kept in `images.txt`.
Use it to initialise point-based methods (`Scene.sfm_points(source)`), or as sparse depth supervision on training views.

## masks

Dynamic objects (car, bus, truck, motorcycle, bicycle, person): COCO Faster R-CNN boxes (score ≥ 0.5) → SAM ViT-H box
prompts → union → 5 px dilation. `masks/train` exists only for source-training frames; `masks/eval` only for held-out
frames and is used by the evaluator.

## depth_gt

For each held-out frame, the 3D points of the per-scene joint bundle adjustment that are observed in that frame,
projected with the frame's own refined pose. `info.json` gives the model-to-metres scale, the camera-centre residual of
the alignment, and any camera whose release pose does not match the joint model (those frames get no depth GT). Sparse (a few hundred to a few thousand points per image) but multi-view consistent. Evaluation only.

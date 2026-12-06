"""Skeleton for a new method. Replace `train` and `render` with your model; keep the data flow.

    python adapters/template/render_targets.py --data DATA --images MV2 --scene seq1 --source C --out renders/mymethod
"""
import argparse, pathlib
import numpy as np
from PIL import Image
from mv2bench import Scene

DIRS_OF = {"C": ["C2C", "C2L", "C2S"], "D": ["D2D", "D2C", "D2S"]}


def train(train_cams, sfm_points):
    """train_cams: list of mv2bench.Camera (K, c2w OpenCV metres, load_image(), train_mask(), time_s).
    sfm_points: (xyz, rgb, err) source-only SfM. Return your model."""
    raise NotImplementedError


def render(model, cam) -> np.ndarray:
    """Render 1080 x 1920 x 3 uint8 for cam.K / cam.c2w (and cam.time_s for dynamic models)."""
    raise NotImplementedError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--images", required=True)
    ap.add_argument("--scene", required=True); ap.add_argument("--source", required=True, choices=["C", "D"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sc = Scene(a.data, a.scene, a.images)
    first = sc.task(DIRS_OF[a.source][0])            # the 3 directions of a source share the training views
    model = train(first.train, sc.sfm_points(a.source))
    for d in DIRS_OF[a.source]:
        for cam in sc.task(d).targets:               # poses only: never call cam.load_image() on a target
            img = render(model, cam)
            assert img.shape == (cam.height, cam.width, 3) and img.dtype == np.uint8
            p = pathlib.Path(a.out) / a.scene / d / f"{cam.frame_id:06d}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(p)


if __name__ == "__main__":
    main()

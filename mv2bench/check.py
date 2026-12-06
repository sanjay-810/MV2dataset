"""Sanity checks for your pose handling, before you train anything.

1. Overlay: project the source-only SfM points (metres) into a training image with the release K/c2w. Points must land on
   the corresponding structures (kerbs, poles, lane marks). Run the same overlay with YOUR converted cameras: if it differs,
   your conversion is wrong.
       python -m mv2bench.check overlay --data DATA --images MV2 --scene seq1 --stream C --frame 1 --out overlay.jpg
2. Camera comparison: give your 4x4 camera-to-world (OpenCV) for a frame and compare with the release.
       from mv2bench.check import compare_c2w; compare_c2w(sc.camera("S", 0).c2w, my_c2w)
3. Near-plane: report the distance distribution of SfM points from the target cameras. A method that clips or culls
   geometry closer than some near distance must keep that distance below the reported 1st percentile (in its own units).
       python -m mv2bench.check near --data DATA --scene seq1 --direction C2S
"""
from __future__ import annotations
import argparse
import numpy as np

from .scene import Scene
from .conventions import project


def overlay(sc: Scene, stream: str, frame: int, source: str | None = None):
    import cv2
    cam = sc.camera(stream, frame)
    xyz, rgb, _ = sc.sfm_points(source or ("D" if stream == "D" else "C"))
    uv, z = project(cam.K, cam.c2w, xyz)
    ok = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
    img = cv2.cvtColor(cam.load_image(), cv2.COLOR_RGB2BGR)
    zz = np.clip(np.log(z[ok]) / np.log(100.0), 0, 1)
    col = cv2.applyColorMap((zz * 255).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]
    for (u, v), c in zip(uv[ok].astype(int), col):
        cv2.circle(img, (u, v), 3, tuple(int(x) for x in c), -1)
    return img, int(ok.sum())


def compare_c2w(ref: np.ndarray, mine: np.ndarray) -> dict:
    """Rotation difference (deg) and camera-centre distance (m) between two OpenCV c2w matrices."""
    dR = ref[:3, :3].T @ mine[:3, :3]
    ang = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
    d = float(np.linalg.norm(ref[:3, 3] - mine[:3, 3]))
    fwd = float(np.degrees(np.arccos(np.clip(ref[:3, 2] @ mine[:3, 2], -1, 1))))
    return dict(rotation_deg=ang, centre_m=d, forward_axis_deg=fwd)


def near_report(sc: Scene, direction: str) -> dict:
    task = sc.task(direction)
    xyz, _, _ = sc.sfm_points(direction[0])
    zs = []
    for c in task.targets:
        uv, z = project(c.K, c.c2w, xyz)
        ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < c.width) & (uv[:, 1] >= 0) & (uv[:, 1] < c.height)
        zs.append(z[ok])
    z = np.concatenate(zs)
    return dict(n=int(len(z)), p1_m=float(np.percentile(z, 1)), p5_m=float(np.percentile(z, 5)),
                median_m=float(np.median(z)), p99_m=float(np.percentile(z, 99)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["overlay", "near"])
    ap.add_argument("--data", required=True); ap.add_argument("--images"); ap.add_argument("--scene", required=True)
    ap.add_argument("--stream", default="C"); ap.add_argument("--frame", type=int, default=1)
    ap.add_argument("--direction", default="C2S"); ap.add_argument("--out", default="overlay.jpg")
    a = ap.parse_args(argv)
    sc = Scene(a.data, a.scene, a.images)
    if a.what == "overlay":
        import cv2
        img, n = overlay(sc, a.stream, a.frame)
        cv2.imwrite(a.out, img); print(a.out, n, "points")
    else:
        print(near_report(sc, a.direction))


if __name__ == "__main__":
    main()

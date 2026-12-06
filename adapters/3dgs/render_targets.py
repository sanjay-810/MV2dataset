"""Render the target cameras of a trained Inria 3DGS model from POSES ONLY (no target image is read).

Run inside the gaussian-splatting checkout (graphdeco-inria/gaussian-splatting @54c035f) with its environment, plus
mv2bench installed:
    cd gaussian-splatting
    python /path/to/mv2-bench/adapters/3dgs/render_targets.py --model output/seq1_C --data DATA --scene seq1 --source C \
        --out renders/3dgs
Writes <out>/<scene>/<DIR>/<frame_id:06d>.png for every posed target of the source's three directions (C: C2C, C2L, C2S;
D: D2D, D2C, D2S). The cameras are the release's metric cameras, i.e. the same frame the model was trained in
(prepare.py exports metric poses), so no rescaling is needed.
Inria camera: R = w2c rotation transposed, T = w2c translation, symmetric FoV from fx, fy (cx = W/2, cy = H/2 holds).
"""
import argparse, math, pathlib, sys
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, ".")            # gaussian-splatting checkout
from scene.cameras import Camera   # noqa: E402
from gaussian_renderer import render, GaussianModel  # noqa: E402
from mv2bench import Scene         # noqa: E402

DIRS_OF = {"C": ["C2C", "C2L", "C2S"], "D": ["D2D", "D2C", "D2S"]}


class Pipe:  # PipelineParams defaults of the pinned repo
    convert_SHs_python = False; compute_cov3D_python = False; debug = False; antialiasing = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--scene", required=True); ap.add_argument("--source", required=True, choices=["C", "D"])
    ap.add_argument("--out", required=True); ap.add_argument("--iteration", default="30000")
    a = ap.parse_args()
    gs = GaussianModel(3)
    gs.load_ply(str(pathlib.Path(a.model) / "point_cloud" / f"iteration_{a.iteration}" / "point_cloud.ply"))
    bg = torch.zeros(3, device="cuda")
    sc = Scene(a.data, a.scene)
    n = 0
    for d in DIRS_OF[a.source]:
        for cam in sc.task(d).targets:
            W, H, K = cam.width, cam.height, cam.K
            assert abs(K[0, 2] - W / 2) < 1e-6 and abs(K[1, 2] - H / 2) < 1e-6
            w2c = cam.w2c
            c = Camera(resolution=(W, H), colmap_id=n, R=w2c[:3, :3].T, T=w2c[:3, 3],
                       FoVx=2 * math.atan(W / (2 * K[0, 0])), FoVy=2 * math.atan(H / (2 * K[1, 1])),
                       depth_params=None, image=Image.new("RGB", (W, H)), invdepthmap=None,
                       image_name=f"{d}_{cam.frame_id}", uid=n, data_device="cuda")
            with torch.no_grad():
                img = render(c, gs, Pipe(), bg)["render"].clamp(0, 1)
            arr = (img.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
            p = pathlib.Path(a.out) / a.scene / d / f"{cam.frame_id:06d}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr).save(p); n += 1
    print(f"rendered {n} targets ({a.scene} {a.source})")


if __name__ == "__main__":
    main()

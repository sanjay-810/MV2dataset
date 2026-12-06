"""Export one benchmark task to formats existing codebases read directly.

    python -m mv2bench.export colmap     --data DATA --images MV2 --scene seq1 --direction C2S --out work/seq1_C2S
    python -m mv2bench.export nerfstudio --data DATA --images MV2 --scene seq1 --direction C2S --out work/seq1_C2S_ns
    python -m mv2bench.export json       --data DATA --images MV2 --scene seq1 --direction C2S --out work/seq1_C2S.json

Every export contains the TRAINING views only (images + poses); target views are listed separately (poses only, in
targets.json) so that nothing reads target pixels during training. All poses are metric (metres).

colmap:     <out>/images/<name>.png (RGBA if --alpha-masks: alpha 0 on dynamic objects), <out>/sparse/0/{cameras,images,
            points3D}.txt (OpenCV w2c, PINHOLE; points = source-only SfM, metres), <out>/targets.json
nerfstudio: <out>/transforms.json (OpenGL c2w, fl_x/fl_y/cx/cy/w/h, "mask_path" with 255 = keep), <out>/images, <out>/masks,
            <out>/sparse_pc.ply (SfM points), <out>/targets.json; leave the dataparser's auto scale/orientation OFF or make
            sure the same transform is applied to targets (see docs/ADDING_A_METHOD.md)
json:       one file with K / c2w (OpenCV, metres) / w2c / image path for train and targets
"""
from __future__ import annotations
import argparse, json, pathlib, shutil
import numpy as np

from .scene import Scene, Camera


def _rotmat_to_qvec(R):
    R = np.asarray(R)
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
                  [R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]]]) / 3.0
    w, V = np.linalg.eigh(K)
    q = V[[3, 0, 1, 2], np.argmax(w)]
    return q if q[0] >= 0 else -q


def _cam_dict(c: Camera, image=None):
    return dict(name=c.name, stream=c.stream, frame_id=c.frame_id, time_s=c.time_s, width=c.width, height=c.height,
                K=c.K.tolist(), c2w_opencv=c.c2w.tolist(), w2c_opencv=c.w2c.tolist(), image=image)


def _targets_json(task, out: pathlib.Path):
    d = dict(scene=task.scene, direction=task.direction,
             render_to=f"<renders>/{task.scene}/{task.direction}/<frame_id:06d>.png",
             targets=[{**_cam_dict(c), "status": task.target_status[c.frame_id]} for c in task.targets])
    (out / "targets.json").write_text(json.dumps(d, indent=1))


def _write_image(c: Camera, path: pathlib.Path, alpha: bool):
    from PIL import Image
    img = c.load_image()
    if alpha:
        m = c.train_mask()
        a = np.full(img.shape[:2], 255, np.uint8)
        if m is not None:
            a[m] = 0
        Image.fromarray(np.dstack([img, a])).save(path)
    else:
        Image.fromarray(img).save(path)


def export_colmap(sc: Scene, direction: str, out, alpha_masks=True):
    out = pathlib.Path(out); task = sc.task(direction)
    (out / "images").mkdir(parents=True, exist_ok=True); (out / "sparse/0").mkdir(parents=True, exist_ok=True)
    K = task.train[0].K
    with open(out / "sparse/0/cameras.txt", "w") as f:
        f.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        for i, c in enumerate(task.train, 1):
            f.write(f"{i} PINHOLE {c.width} {c.height} {c.K[0,0]!r} {c.K[1,1]!r} {c.K[0,2]!r} {c.K[1,2]!r}\n")
    with open(out / "sparse/0/images.txt", "w") as f:
        f.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME  (OpenCV world-to-camera, metres)\n#\n")
        for i, c in enumerate(task.train, 1):
            w2c = c.w2c; q = _rotmat_to_qvec(w2c[:3, :3]); t = w2c[:3, 3]
            name = f"{c.name}.png"
            f.write(f"{i} {' '.join(repr(float(x)) for x in q)} {' '.join(repr(float(x)) for x in t)} {i} {name}\n\n")
            _write_image(c, out / "images" / name, alpha_masks)
    xyz, rgb, err = sc.sfm_points(direction[0])
    with open(out / "sparse/0/points3D.txt", "w") as f:
        f.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]  (source-only SfM, metres; tracks omitted)\n")
        for i, (p, c, e) in enumerate(zip(xyz, rgb, err), 1):
            f.write(f"{i} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]} {e:.3f}\n")
    _targets_json(task, out)
    return out


def export_nerfstudio(sc: Scene, direction: str, out):
    from PIL import Image
    out = pathlib.Path(out); task = sc.task(direction)
    (out / "images").mkdir(parents=True, exist_ok=True); (out / "masks").mkdir(exist_ok=True)
    frames = []
    for c in task.train:
        Image.fromarray(c.load_image()).save(out / "images" / f"{c.name}.png")
        m = c.train_mask()
        keep = np.full((c.height, c.width), 255, np.uint8)
        if m is not None:
            keep[m] = 0
        Image.fromarray(keep).save(out / "masks" / f"{c.name}.png")
        frames.append(dict(file_path=f"images/{c.name}.png", mask_path=f"masks/{c.name}.png",
                           transform_matrix=c.c2w_opengl.tolist(), fl_x=c.K[0, 0], fl_y=c.K[1, 1], cx=c.K[0, 2],
                           cy=c.K[1, 2], w=c.width, h=c.height, frame_id=c.frame_id, time_s=c.time_s))
    xyz, rgb, _ = sc.sfm_points(direction[0])
    _write_ply(out / "sparse_pc.ply", xyz, rgb)
    (out / "transforms.json").write_text(json.dumps(dict(camera_model="OPENCV", frames=frames, ply_file_path="sparse_pc.ply",
                                                         applied_transform=np.eye(4)[:3].tolist()), indent=1))
    _targets_json(task, out)
    return out


def _write_ply(path, xyz, rgb):
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\n"
                 "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        arr = np.zeros(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        arr["x"], arr["y"], arr["z"] = xyz.T; arr["r"], arr["g"], arr["b"] = rgb.T
        f.write(arr.tobytes())


def export_json(sc: Scene, direction: str, out):
    task = sc.task(direction); out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    d = dict(scene=sc.name, direction=direction, metres_per_unit=sc.metres_per_unit,
             convention="K for 1920x1080; c2w/w2c OpenCV (+x right, +y down, +z forward), metres",
             train=[_cam_dict(c, str(c.image_path)) for c in task.train],
             targets=[{**_cam_dict(c), "status": task.target_status[c.frame_id]} for c in task.targets])
    out.write_text(json.dumps(d, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fmt", choices=["colmap", "nerfstudio", "json"])
    ap.add_argument("--data", required=True); ap.add_argument("--images")
    ap.add_argument("--scene", required=True); ap.add_argument("--direction", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--no-alpha-masks", action="store_true")
    a = ap.parse_args(argv)
    sc = Scene(a.data, a.scene, a.images)
    if a.fmt != "json" and not a.images:
        ap.error("--images is required")
    if a.fmt == "colmap":
        print(export_colmap(sc, a.direction, a.out, not a.no_alpha_masks))
    elif a.fmt == "nerfstudio":
        print(export_nerfstudio(sc, a.direction, a.out))
    else:
        print(export_json(sc, a.direction, a.out))


if __name__ == "__main__":
    main()

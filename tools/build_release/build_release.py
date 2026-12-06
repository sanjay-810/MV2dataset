"""Build the MV² benchmark data release (metric poses, splits, masks, source-only SfM) from the reproduction workspace.

This documents exactly how the release in DATA_ROOT was produced; users of the benchmark do not need to run it.

Inputs (reproduction workspace REPRO):
  data/poses_v3/<scene>/<folder>/{poses,intrinsics}/<prefix>_<fid>.npy   joint-BA refined poses (w2c OpenCV, released units)
                                                                         and intrinsics [fx, fy, cx, cy, W_ref, H_ref]
  prep/metric_scale.json                                                 metres per released unit, per scene
  manifests/<scene>/<DIR>_all.csv                                        split + target verification status
  prep/masks/<scene>/<C|D>/objects/<fid>.png                             dynamic masks, source-train frames
  prep/eval_masks/<scene>/<prefix>/<fid>.png                             dynamic masks, target frames (scoring only)
  prep/sfm/<scene>/<C|D>/model_txt                                       source-only SfM (poses = poses_v3), released units

Output (DATA_ROOT/<scene>/): see docs/DATA.md. Every pose is OpenCV camera-to-world in METRES:
  c2w = inv(w2c_v3); c2w[:3, 3] *= metres_per_unit.   K is scaled from the 960x540 reference to 1920x1080.
Usage: python tools/build_release/build_release.py REPRO DATA_ROOT [--scene seq1 ...]
"""
import argparse, csv, json, pathlib, shutil, datetime
import numpy as np

STREAMS = {"C": ("car", "car_front"), "L": ("car_front_left_forward", "car_front_left_forward"),
           "S": ("scooty", "scooty_front"), "D": ("drone", "drone")}
DIRECTIONS = ["C2C", "C2L", "C2S", "D2D", "D2C", "D2S"]
WH = (1920, 1080)
N_FRAMES = 100
FPS = 2.0


def inv_se3(T):
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4); out[:3, :3] = R.T; out[:3, 3] = -R.T @ t
    return out


def K_from(vec6):
    fx, fy, cx, cy, wr, hr = map(float, vec6)
    sx, sy = WH[0] / wr, WH[1] / hr
    return [[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]]


def check_w2c(w):
    assert w.shape == (4, 4) and np.allclose(w[3], [0, 0, 0, 1])
    R = w[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-5) and abs(np.linalg.det(R) - 1) < 1e-5


def cameras(repro, scene, S):
    out = {}
    for code, (folder, prefix) in STREAMS.items():
        frames = []
        for fid in range(N_FRAMES):
            stem = f"{prefix}_{fid:06d}"
            pp = repro / f"data/poses_v3/{scene}/{folder}/poses/{stem}.npy"
            kp = repro / f"data/poses_v3/{scene}/{folder}/intrinsics/{stem}.npy"
            if not (pp.exists() and kp.exists()):
                continue
            w2c = np.load(pp).astype(np.float64); check_w2c(w2c)
            c2w = inv_se3(w2c); c2w[:3, 3] *= S
            img = f"{scene}/{folder}/images/{stem}.jpg"
            frames.append(dict(frame_id=fid, time_s=fid / FPS, image=img,
                               image_in_release=(repro / "data/mv2-dataset" / img).exists(),
                               K=K_from(np.load(kp)), c2w=np.round(c2w, 10).tolist()))
        out[code] = dict(stream=code, folder=folder, prefix=prefix, frames=frames)
    return out


def splits(repro, scene):
    out = {}
    for d in DIRECTIONS:
        rows = list(csv.DictReader(open(repro / f"manifests/{scene}/{d}_all.csv")))
        train = [r for r in rows if r["role"] == "train"]
        tgt = [r for r in rows if r["role"] == "target"]
        out[d] = dict(direction=d, source=d[0], target=d[2],
                      train_frames=[int(r["original_frame_id"]) for r in train if r["status"].startswith("train")],
                      train_flagged=[int(r["original_frame_id"]) for r in train if r["status"] == "train_flagged"],
                      targets=[dict(frame_id=int(r["original_frame_id"]), status=r["status"]) for r in tgt])
        assert not set(out[d]["train_frames"]) & set(range(0, N_FRAMES, 5))
    return out


def copy_sfm(repro, scene, src, dst, S):
    """Source-only SfM model (COLMAP text) with translations and points multiplied by S (metres).
    Unmatched 2D keypoints (POINT3D_ID = -1) are dropped and the tracks re-indexed accordingly."""
    m = repro / f"prep/sfm/{scene}/{src}/model_txt"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(m / "cameras.txt", dst / "cameras.txt")
    body = [l for l in open(m / "images.txt") if not l.startswith("#")]
    out = ["# Image list with two lines of data per image:\n", "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n",
           "#   POINTS2D[] as (X, Y, POINT3D_ID)   -- metres; only keypoints with a 3D point are kept\n"]
    remap = {}
    for i in range(0, len(body) - 1, 2):
        p = body[i].split()
        if len(p) < 10:
            continue
        iid = int(p[0])
        p[5:8] = [f"{float(v) * S:.9f}" for v in p[5:8]]
        o = body[i + 1].split()
        kept = []
        for j in range(0, len(o), 3):
            if int(o[j + 2]) >= 0:
                remap[(iid, j // 3)] = len(kept)
                kept.append(f"{float(o[j]):.2f} {float(o[j + 1]):.2f} {o[j + 2]}")
        out += [" ".join(p) + "\n", " ".join(kept) + "\n"]
    (dst / "images.txt").write_text("".join(out))
    with open(dst / "points3D.txt", "w") as f:
        f.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)   -- metres\n")
        for l in open(m / "points3D.txt"):
            if l.startswith("#") or not l.strip():
                continue
            v = l.split()
            xyz = [f"{float(x) * S:.4f}" for x in v[1:4]]
            tr = []
            for j in range(8, len(v), 2):
                k = (int(v[j]), int(v[j + 1]))
                if k in remap:
                    tr.append(f"{k[0]} {remap[k]}")
            f.write(" ".join([v[0], *xyz, *v[4:7], f"{float(v[7]):.3f}", *tr]) + "\n")


def copy_masks(repro, scene, dst, split_info):
    n = 0
    for src in ["C", "D"]:
        d = repro / f"prep/masks/{scene}/{src}/objects"
        o = dst / "masks/train" / src
        o.mkdir(parents=True, exist_ok=True)
        for fid in split_info[f"{src}2{src}"]["train_frames"]:
            p = d / f"{fid:06d}.png"
            if p.exists():
                shutil.copy(p, o / p.name); n += 1
    for code, (_, prefix) in STREAMS.items():
        d = repro / f"prep/eval_masks/{scene}/{prefix}"
        if not d.exists():
            continue
        o = dst / "masks/eval" / code
        o.mkdir(parents=True, exist_ok=True)
        for p in sorted(d.glob("*.png")):
            assert int(p.stem) % 5 == 0, p      # eval masks exist only for held-out frames
            shutil.copy(p, o / p.name); n += 1
    return n


def build_scene(repro, root, scene, S):
    dst = root / scene
    dst.mkdir(parents=True, exist_ok=True)
    cams = cameras(repro, scene, S)
    (dst / "cameras").mkdir(exist_ok=True)
    for code, c in cams.items():
        (dst / "cameras" / f"{code}.json").write_text(json.dumps(c))
    sp = splits(repro, scene)
    (dst / "splits").mkdir(exist_ok=True)
    for d, s in sp.items():
        (dst / "splits" / f"{d}.json").write_text(json.dumps(s, indent=1))
    for src in ["C", "D"]:
        copy_sfm(repro, scene, src, dst / "sfm" / src, S)
    nm = copy_masks(repro, scene, dst, sp)
    meta = dict(scene=scene, metres_per_unit=S, image_size=list(WH), fps=FPS,
                streams={k: dict(folder=v[0], prefix=v[1]) for k, v in STREAMS.items()},
                n_frames={k: len(c["frames"]) for k, c in cams.items()})
    (dst / "scene.json").write_text(json.dumps(meta, indent=1))
    print(scene, meta["n_frames"], "masks", nm, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repro"); ap.add_argument("out"); ap.add_argument("--scene", action="append")
    a = ap.parse_args()
    repro, root = pathlib.Path(a.repro), pathlib.Path(a.out)
    scale = json.load(open(repro / "prep/metric_scale.json"))
    scenes = a.scene or sorted(scale, key=lambda s: int(s[3:]))
    root.mkdir(parents=True, exist_ok=True)
    for s in scenes:
        build_scene(repro, root, s, float(scale[s]))
    rel = dict(name="MV2 benchmark release", format_version=1, created=datetime.date.today().isoformat(),
               hf_dataset="sanjay810/mv2-dataset", hf_revision=(repro / "data/REVISION").read_text().strip(),
               poses="joint-BA refined (v3), OpenCV camera-to-world, metres", image_size=list(WH),
               scenes=sorted(set(scenes) | {p.name for p in root.glob("seq*")}, key=lambda s: int(s[3:])))
    (root / "RELEASE.json").write_text(json.dumps(rel, indent=1))
    (root / "metric_scale.json").write_text(json.dumps(scale, indent=1))


if __name__ == "__main__":
    main()

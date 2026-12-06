"""Sparse metric depth ground truth for held-out frames, from the per-scene joint bundle adjustment (all 4 streams).

For every held-out frame (frame_id % 5 == 0) of every stream, the joint-BA 3D points observed in that image are
projected with that image's own joint-BA pose: depth = camera-axis z. The joint model is similarity-aligned to the
release frame (umeyama on camera centres vs. the released metric cameras), so depth (model units) x scale = metres.
Only points with track length >= 3 and reprojection error <= 2 px are kept.
Output: <DATA_ROOT>/<scene>/depth_gt/<stream>/<fid:06d>.npz with uv (N x 2 float32, pixels, 1920x1080) and depth
(N float32, metres); <DATA_ROOT>/<scene>/depth_gt/info.json.  Scoring only: never give these to a method.
Usage: python tools/build_release/build_depth_gt.py JOINT_MODELS_ROOT DATA_ROOT [--scene seq1 ...]
       (JOINT_MODELS_ROOT/<scene>/model_rt_reg_txt if present, else model_rt1_txt = COLMAP text model of the final joint
        BA; model_rt_reg exists for scenes where frames unposed in the release were registered and re-adjusted)
"""
import argparse, json, pathlib
import numpy as np

PREFIX = {"car_front": "C", "car_front_left_forward": "L", "scooty_front": "S", "drone": "D"}
WH = (1920, 1080)


def qrot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def umeyama_scale(A, B, inlier_m=0.05):
    """Similarity A -> B (two passes: the second only on cameras within inlier_m of the first fit).
    Returns (scale, per-camera residual in metres)."""
    keep = np.ones(len(A), bool)
    for _ in range(2):
        ma, mb = A[keep].mean(0), B[keep].mean(0); X, Y = A[keep] - ma, B[keep] - mb
        U, S, Vt = np.linalg.svd(Y.T @ X); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
        R = U @ D @ Vt; s = (S * np.diag(D)).sum() / (X ** 2).sum()
        res = np.linalg.norm((s * (R @ A.T)).T + (mb - s * R @ ma) - B, axis=1)
        keep = res <= max(inlier_m, np.median(res) * 3)
    return s, res


def run(model, root, scene):
    P = {}
    for l in open(model / "points3D.txt"):
        if l.startswith("#") or not l.strip():
            continue
        v = l.split()
        if float(v[7]) <= 2.0 and (len(v) - 8) // 2 >= 3:
            P[int(v[0])] = np.array(list(map(float, v[1:4])))
    L = [l for l in open(model / "images.txt") if not l.startswith("#")]
    cams = {code: {f["frame_id"]: np.array(f["c2w"]) for f in json.load(open(root / scene / "cameras" / f"{code}.json"))["frames"]}
            for code in "CLSD"}
    A, B, per, names = [], [], [], []
    for i in range(0, len(L) - 1, 2):
        p = L[i].split()
        if len(p) < 10:
            continue
        stem = pathlib.Path(p[9]).stem
        prefix, fid = stem.rsplit("_", 1); fid = int(fid)
        code = PREFIX.get(prefix)
        if code is None or fid not in cams[code]:
            continue
        R = qrot(list(map(float, p[1:5]))); t = np.array(list(map(float, p[5:8])))
        A.append(-R.T @ t); B.append(cams[code][fid][:3, 3]); names.append(stem)
        if fid % 5:
            continue
        o = np.array(L[i + 1].split(), dtype=float).reshape(-1, 3) if L[i + 1].strip() else np.zeros((0, 3))
        o = o[[int(j) in P for j in o[:, 2]]] if len(o) else o
        if not len(o):
            continue
        X = np.array([P[int(j)] for j in o[:, 2]])
        z = X @ R[2] + t[2]
        ok = (z > 0) & (o[:, 0] >= 0) & (o[:, 0] < WH[0]) & (o[:, 1] >= 0) & (o[:, 1] < WH[1])
        per.append((code, fid, o[ok, :2], z[ok], stem))
    s, res = umeyama_scale(np.array(A), np.array(B))
    bad = {nm for nm, r in zip(names, res) if r > 0.05}      # release pose differs from the joint model: no GT
    n = 0
    for code, fid, uv, z, stem in per:
        if stem in bad:
            continue
        d = root / scene / "depth_gt" / code
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{fid:06d}.npz", uv=uv.astype(np.float32), depth=(z * s).astype(np.float32)); n += 1
    ok = res <= 0.05
    info = dict(model=str(model.name), scale_model_to_metres=float(s),
                camera_centre_residual_m_median=float(np.median(res[ok])), camera_centre_residual_m_max=float(res[ok].max()),
                cameras_not_matching_release=sorted(bad), n_frames=n, min_track_len=3, max_reproj_px=2.0)
    (root / scene / "depth_gt" / "info.json").write_text(json.dumps(info, indent=1))
    print(scene, info, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models"); ap.add_argument("out"); ap.add_argument("--scene", action="append")
    a = ap.parse_args()
    root = pathlib.Path(a.out)
    scenes = a.scene or sorted((p.name for p in root.glob("seq*")), key=lambda s: int(s[3:]))
    for s in scenes:
        m = pathlib.Path(a.models) / s
        run(m / "model_rt_reg_txt" if (m / "model_rt_reg_txt").exists() else m / "model_rt1_txt", root, s)


if __name__ == "__main__":
    main()

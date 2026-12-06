"""Pose fixes applied to the release after build_release.py (run once, in place).

    python tools/build_release/pose_fixes.py DATA_ROOT

FIXES lists frames whose pose is wrong in both the original dataset and the joint bundle adjustment (the image is
fine, but too few keypoints were matched to register it). Such a frame gets the pose interpolated between its two
neighbours (camera centre: midpoint; rotation: slerp). Its observations are removed from the source-only SfM model,
and so is any point left with fewer than two observing images; keypoints are re-indexed.

Checked with `python -m mv2bench.check overlay --scene seq34 --stream C --frame 63`: with the interpolated pose the
SfM points fall on the kerb and road, as in frames 62 and 64.
"""
import json, pathlib, sys
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

FIXES = [("seq34", "C", 63)]       # (scene, stream, frame_id)
PREFIX = {"C": "car_front", "D": "drone"}


def interp_pose(frames, fid):
    A, B = np.array(frames[fid - 1]["c2w"]), np.array(frames[fid + 1]["c2w"])
    N = np.eye(4)
    N[:3, :3] = Slerp([0, 1], Rotation.from_matrix([A[:3, :3], B[:3, :3]]))([0.5]).as_matrix()[0]
    N[:3, 3] = (A[:3, 3] + B[:3, 3]) / 2
    return N


def fix_sfm(sfm_dir, image_name, c2w):
    L = (sfm_dir / "images.txt").read_text().split("\n")
    hdr = [l for l in L if l.startswith("#")]
    body = [l for l in L if not l.startswith("#")]
    imgs = []
    for i in range(0, len(body) - 1, 2):
        if body[i].strip():
            o = np.array(body[i + 1].split(), float).reshape(-1, 3) if body[i + 1].strip() else np.zeros((0, 3))
            imgs.append([body[i].split(), o])
    pts = {}
    for l in open(sfm_dir / "points3D.txt"):
        if not l.startswith("#") and l.strip():
            v = l.split(); pts[int(v[0])] = v
    w2c = np.linalg.inv(c2w)
    x, y, z, w = Rotation.from_matrix(w2c[:3, :3]).as_quat()
    obs = {}
    for e in imgs:
        h = e[0]
        if h[9].endswith(image_name):
            h[1:8] = [repr(float(v)) for v in (w, x, y, z, *w2c[:3, 3])]
            e[1] = np.zeros((0, 3))
        for _, _, pid in e[1]:
            obs.setdefault(int(pid), set()).add(int(h[0]))
    keep = {pid for pid, ims in obs.items() if len(ims) >= 2 and pid in pts}
    track, out = {}, hdr[:]
    for h, o in imgs:
        o = o[[int(p) in keep for p in o[:, 2]]] if len(o) else o
        for k, (_, _, pid) in enumerate(o):
            track.setdefault(int(pid), []).append((int(h[0]), k))
        out += [" ".join(h), " ".join(f"{u!r} {v!r} {int(pid)}" for u, v, pid in o)]
    (sfm_dir / "images.txt").write_text("\n".join(out) + "\n")
    with open(sfm_dir / "points3D.txt", "w") as f:
        f.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        for pid in sorted(keep):
            f.write(" ".join(pts[pid][:8] + [f"{i} {k}" for i, k in track[pid]]) + "\n")
    return len(pts), len(keep)


def main():
    root = pathlib.Path(sys.argv[1])
    for scene, code, fid in FIXES:
        p = root / scene / "cameras" / f"{code}.json"
        cams = json.loads(p.read_text())
        frames = {f["frame_id"]: f for f in cams["frames"]}
        N = interp_pose(frames, fid)
        moved = float(np.linalg.norm(np.array(frames[fid]["c2w"])[:3, 3] - N[:3, 3]))
        frames[fid]["c2w"] = N.tolist()
        p.write_text(json.dumps(cams))
        n0, n1 = fix_sfm(root / scene / "sfm" / code, f"{PREFIX[code]}_{fid:06d}.jpg", N)
        print(f"{scene} {code} {fid}: camera moved {moved:.2f} m; SfM points {n0} -> {n1}")


if __name__ == "__main__":
    main()

"""Score a method on the MV² benchmark.

NVS (renders):   <renders>/<scene>/<DIR>/<frame_id:06d>.png   RGB, exactly 1920x1080
Depth (z-depth): <depths>/<scene>/<DIR>/<frame_id:06d>.npy    float H x W metres along the optical axis
                 (--depth-per-stream: <depths>/<scene>/<stream>/<frame_id:06d>.npy, for models that do not train per task)

    python -m mv2bench.evaluate nvs   --data DATA --images MV2_DATASET --pred renders/mymethod --out results/mymethod
    python -m mv2bench.evaluate depth --data DATA --pred depths/mymethod --out results/mymethod_depth [--median-scale]

Targets: every target of the split with status == "accepted" (--set all: every posed target). A missing prediction is
recorded as status "missing" (NaN metrics) and counted as a failure in the summary; do not drop targets.
Writes <out>/per_image.csv and <out>/summary.csv (mean per direction over images of all requested scenes).
"""
from __future__ import annotations
import argparse, csv, json, math, pathlib, sys
import numpy as np

from .scene import Scene, DIRECTIONS, list_scenes


def _targets(sc: Scene, d: str, which: str):
    t = sc.task(d)
    return t.scored_targets if which == "accepted" else t.targets


def eval_nvs(a):
    from .metrics.nvs import score_pair, load_rgb
    rows = []
    for s in a.scenes:
        sc = Scene(a.data, s, a.images)
        for d in a.directions:
            for cam in _targets(sc, d, a.set):
                p = pathlib.Path(a.pred) / s / d / f"{cam.frame_id:06d}.png"
                row = dict(scene=s, direction=d, frame_id=cam.frame_id, render=str(p))
                if not p.exists():
                    rows.append({**row, "status": "missing"}); continue
                gt = load_rgb(cam.image_path)
                static = sc.eval_mask(cam.stream, cam.frame_id)
                rows.append({**row, "status": "ok", **score_pair(gt, load_rgb(p), static, lpips=not a.no_lpips)})
            print(s, d, flush=True)
    return rows, ["psnr_s", "ssim_s", "lpips_s", "psnr", "ssim", "lpips"]


def eval_depth(a):
    from .metrics.depth import score_depth
    rows = []
    for s in a.scenes:
        sc = Scene(a.data, s, a.images)
        for d in a.directions:
            for cam in _targets(sc, d, a.set):
                sub = cam.stream if a.depth_per_stream else d
                p = pathlib.Path(a.pred) / s / sub / f"{cam.frame_id:06d}.npy"
                row = dict(scene=s, direction=d, frame_id=cam.frame_id, pred=str(p))
                g = sc.depth_gt(cam.stream, cam.frame_id)
                if g is None:
                    continue
                if not p.exists():
                    rows.append({**row, "status": "missing"}); continue
                r = score_depth(np.load(p), g[0], g[1], sc.eval_mask(cam.stream, cam.frame_id), a.median_scale,
                                a.min_depth, a.max_depth)
                rows.append({**row, "status": "ok" if r.get("n") else "no_valid_points", **r})
    return rows, ["abs_rel", "rmse", "d1", "sq_rel", "rmse_log", "d2", "d3"]


def write(rows, keys, out: pathlib.Path, scenes):
    out.mkdir(parents=True, exist_ok=True)
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("scene", "direction", "frame_id", "status"), k))
    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
    summ = []
    for d in DIRECTIONS:
        rs = [r for r in rows if r["direction"] == d]
        if not rs:
            continue
        ok = [r for r in rs if r["status"] == "ok"]
        e = dict(direction=d, n_targets=len(rs), n_missing=sum(r["status"] == "missing" for r in rs),
                 n_scenes=len({r["scene"] for r in rs}))
        for k in keys:
            v = [r[k] for r in ok if k in r and not (isinstance(r[k], float) and math.isnan(r[k]))]
            e[k] = float(np.mean(v)) if v else float("nan")
        summ.append(e)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(summ[0])); w.writeheader(); w.writerows(summ)
    for e in summ:
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in e.items()))
    if any(e["n_missing"] for e in summ):
        print("WARNING: missing predictions are failures; the benchmark requires every target", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["nvs", "depth"])
    ap.add_argument("--data", required=True, help="benchmark release root (RELEASE.json)")
    ap.add_argument("--images", help="mv2-dataset root (HF download); required for nvs")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scene", action="append", help="default: all scenes in the release")
    ap.add_argument("--direction", action="append", choices=DIRECTIONS)
    ap.add_argument("--set", default="accepted", choices=["accepted", "all"])
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--median-scale", action="store_true", help="depth: per-image median scaling")
    ap.add_argument("--depth-per-stream", action="store_true")
    ap.add_argument("--min-depth", type=float, default=1.0)
    ap.add_argument("--max-depth", type=float, default=80.0)
    a = ap.parse_args(argv)
    a.scenes = a.scene or list_scenes(a.data)
    a.directions = a.direction or list(DIRECTIONS)
    if a.kind == "nvs" and not a.images:
        ap.error("--images is required for nvs")
    rows, keys = eval_nvs(a) if a.kind == "nvs" else eval_depth(a)
    write(rows, keys, pathlib.Path(a.out), a.scenes)
    (pathlib.Path(a.out) / "config.json").write_text(json.dumps({k: v for k, v in vars(a).items()}, indent=1, default=str))


if __name__ == "__main__":
    main()

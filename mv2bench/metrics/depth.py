"""Depth metrics against the release's sparse metric depth GT (depth_gt/<stream>/<fid>.npz).

A prediction is an H x W z-depth map (distance along the optical axis, NOT ray length), 1920x1080 or any size with the
same aspect ratio (it is sampled at the GT pixel positions, bilinear). Two protocols:
  * metric:        prediction used as is (metres)
  * median-scaled: prediction multiplied by median(gt) / median(pred) per image (for relative / affine-free models)
Only GT points with depth in [min_depth, max_depth] (default 1-80 m) and outside dynamic objects are used.
Metrics: AbsRel, SqRel, RMSE, RMSE_log, delta<1.25, delta<1.25^2, delta<1.25^3.
"""
from __future__ import annotations
import numpy as np


def sample(depth: np.ndarray, uv: np.ndarray, wh=(1920, 1080)) -> np.ndarray:
    """Bilinear sample of an H x W map at release pixel coordinates uv (N x 2, in the 1920x1080 frame)."""
    H, W = depth.shape
    x = np.clip(uv[:, 0] * W / wh[0] - 0.5, 0, W - 1.001)
    y = np.clip(uv[:, 1] * H / wh[1] - 0.5, 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int); fx, fy = x - x0, y - y0
    d = depth
    return (d[y0, x0] * (1 - fx) * (1 - fy) + d[y0, x0 + 1] * fx * (1 - fy) +
            d[y0 + 1, x0] * (1 - fx) * fy + d[y0 + 1, x0 + 1] * fx * fy)


def depth_errors(gt: np.ndarray, pred: np.ndarray) -> dict:
    thr = np.maximum(gt / pred, pred / gt)
    return dict(abs_rel=float(np.mean(np.abs(gt - pred) / gt)), sq_rel=float(np.mean((gt - pred) ** 2 / gt)),
                rmse=float(np.sqrt(np.mean((gt - pred) ** 2))),
                rmse_log=float(np.sqrt(np.mean((np.log(gt) - np.log(pred)) ** 2))),
                d1=float(np.mean(thr < 1.25)), d2=float(np.mean(thr < 1.25 ** 2)), d3=float(np.mean(thr < 1.25 ** 3)))


def score_depth(pred: np.ndarray, uv: np.ndarray, gt: np.ndarray, static: np.ndarray | None = None,
                median_scale: bool = False, min_depth: float = 1.0, max_depth: float = 80.0) -> dict:
    keep = (gt >= min_depth) & (gt <= max_depth)
    if static is not None:
        H, W = static.shape
        ui = np.clip(uv[:, 0].astype(int), 0, W - 1); vi = np.clip(uv[:, 1].astype(int), 0, H - 1)
        keep &= static[vi, ui]
    p = sample(pred.astype(np.float64), uv[keep]); g = gt[keep].astype(np.float64)
    ok = np.isfinite(p) & (p > 0)
    p, g = p[ok], g[ok]
    if len(g) == 0:
        return dict(n=0)
    s = float(np.median(g) / np.median(p)) if median_scale else 1.0
    return dict(n=int(len(g)), scale=s, **depth_errors(g, np.clip(p * s, 1e-3, None)))

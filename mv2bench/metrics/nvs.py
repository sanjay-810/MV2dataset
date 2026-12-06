"""Image metrics for novel view synthesis (identical definitions to the reproduction's evaluator).

* RGB uint8 -> float64 in [0, 1]. No resampling: renders must be exactly 1920x1080 (a size mismatch raises).
* PSNR = -10 log10(MSE), MSE floored at 1e-10.
* SSIM: skimage structural_similarity, data_range=1, channel_axis=-1, gaussian_weights=True, sigma=1.5,
  use_sample_covariance=False.
* LPIPS: AlexNet (lpips==0.1.4), inputs scaled to [-1, 1].
* Static-pixel ("masked") variants psnr_s / ssim_s / lpips_s: dynamic objects in the TARGET frame are excluded
  (release masks/eval). PSNR from the MSE over static pixels; SSIM = mean of the SSIM map over static pixels (with
  skimage's border crop); LPIPS = mean of the spatial LPIPS map over static pixels. These are the headline metrics.
"""
from __future__ import annotations
import numpy as np
from PIL import Image

MSE_FLOOR = 1e-10
_lp = {}


def load_rgb(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0


def psnr(gt, pred) -> float:
    return -10.0 * np.log10(max(float(np.mean((gt - pred) ** 2)), MSE_FLOOR))


def _ssim(gt, pred, full=False):
    from skimage.metrics import structural_similarity
    return structural_similarity(gt, pred, data_range=1.0, channel_axis=-1, gaussian_weights=True, sigma=1.5,
                                 use_sample_covariance=False, full=full)


def _lpips_net(spatial: bool):
    import torch, lpips
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if spatial not in _lp:
        _lp[spatial] = (lpips.LPIPS(net="alex", spatial=spatial, verbose=False).to(dev).eval(), dev)
    return _lp[spatial]


def _lpips(gt, pred, spatial=False):
    import torch
    net, dev = _lpips_net(spatial)
    t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].float().to(dev) * 2 - 1
    with torch.no_grad():
        out = net(t(gt), t(pred))
    return out[0, 0].cpu().numpy() if spatial else float(out.item())


def score_pair(gt: np.ndarray, pred: np.ndarray, static: np.ndarray | None = None, lpips: bool = True) -> dict:
    """gt, pred: H x W x 3 float in [0, 1]. static: optional H x W bool (True = scored pixel)."""
    if gt.shape != pred.shape:
        raise ValueError(f"size mismatch: GT {gt.shape} vs render {pred.shape}")
    out = dict(psnr=psnr(gt, pred), ssim=float(_ssim(gt, pred)))
    if lpips:
        out["lpips"] = _lpips(gt, pred)
    if static is None:
        return out
    if static.shape != gt.shape[:2]:
        raise ValueError(f"mask size {static.shape} vs GT {gt.shape}")
    if not static.any():
        return {**out, "psnr_s": np.nan, "ssim_s": np.nan, "lpips_s": np.nan}
    mse = max(float(((gt - pred) ** 2)[static].mean()), MSE_FLOOR)
    _, smap = _ssim(gt, pred, full=True)
    pad = (2 * int(3.5 * 1.5 + 0.5) + 1 - 1) // 2          # skimage crops this border before averaging
    sm, st = smap.mean(-1)[pad:-pad, pad:-pad], static[pad:-pad, pad:-pad]
    out.update(psnr_s=-10.0 * np.log10(mse), ssim_s=float(sm[st].mean()) if st.any() else np.nan)
    if lpips:
        out["lpips_s"] = float(_lpips(gt, pred, spatial=True)[static].mean())
    return out

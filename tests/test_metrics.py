import numpy as np
import pytest
from mv2bench.metrics.nvs import score_pair
from mv2bench.metrics.depth import score_depth, sample


def test_identical_images():
    rng = np.random.default_rng(0)
    img = rng.uniform(size=(64, 96, 3))
    r = score_pair(img, img.copy(), np.ones((64, 96), bool), lpips=False)
    assert r["psnr"] == pytest.approx(100.0) and r["psnr_s"] == pytest.approx(100.0)
    assert r["ssim"] == pytest.approx(1.0) and r["ssim_s"] == pytest.approx(1.0)


def test_static_mask_ignores_dynamic_pixels():
    rng = np.random.default_rng(1)
    gt = rng.uniform(size=(64, 96, 3)); pred = gt.copy()
    pred[:, :20] = 0.0                       # error only inside the dynamic region
    static = np.ones((64, 96), bool); static[:, :20] = False
    r = score_pair(gt, pred, static, lpips=False)
    assert r["psnr_s"] == pytest.approx(100.0) and r["psnr"] < 40


def test_size_mismatch_raises():
    with pytest.raises(ValueError):
        score_pair(np.zeros((4, 4, 3)), np.zeros((4, 5, 3)), lpips=False)


def test_depth_perfect_and_scaled():
    rng = np.random.default_rng(2)
    depth = rng.uniform(2, 60, size=(108, 192))
    uv = np.stack([rng.uniform(20, 1900, 500), rng.uniform(20, 1060, 500)], 1)
    gt = sample(depth, uv)
    r = score_depth(depth, uv, gt)
    assert r["abs_rel"] < 1e-9 and r["d1"] == 1.0
    r2 = score_depth(depth * 3.0, uv, gt, median_scale=True)
    assert r2["abs_rel"] < 1e-9 and r2["scale"] == pytest.approx(1 / 3)

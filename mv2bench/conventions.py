"""Camera conventions used by the MV² benchmark release, and conversions to the conventions other codebases expect.

Release convention (every pose in DATA_ROOT/<scene>/cameras/*.json):
  * camera-to-world (c2w), 4x4, float64
  * OpenCV camera axes: +x right, +y down, +z forward (looking direction)
  * world units: METRES (released poses x metres_per_unit); world +z is approximately up
  * K: 3x3 pinhole for the 1920x1080 images, principal point at the image centre, no distortion

Common target conventions:
  * COLMAP / Inria 3DGS / OpenCV projection: world-to-camera OpenCV  ->  opencv_w2c(c2w)
  * NeRF / nerfstudio / Blender / instant-ngp transforms.json: c2w OpenGL (+y up, +z backward)  ->  opengl_c2w(c2w)
  * PyTorch3D: different axes (+x left, +y up); use pytorch3d.utils.cameras_from_opencv_projection with opencv_w2c.
"""
from __future__ import annotations
import math
import numpy as np

CV_FROM_GL = np.diag([1.0, -1.0, -1.0, 1.0])  # flips camera y and z; its own inverse


def inv_se3(T: np.ndarray) -> np.ndarray:
    """Inverse of a rigid 4x4 transform (or a batch ...x4x4)."""
    T = np.asarray(T, dtype=np.float64)
    R, t = T[..., :3, :3], T[..., :3, 3]
    out = np.zeros_like(T)
    Rt = np.swapaxes(R, -1, -2)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, t)
    out[..., 3, 3] = 1.0
    return out


def opencv_w2c(c2w: np.ndarray) -> np.ndarray:
    """Release c2w -> world-to-camera, OpenCV axes (COLMAP, 3DGS, cv2.projectPoints)."""
    return inv_se3(c2w)


def opengl_c2w(c2w: np.ndarray) -> np.ndarray:
    """Release c2w -> camera-to-world, OpenGL axes (NeRF/nerfstudio/Blender transforms.json)."""
    return np.asarray(c2w, dtype=np.float64) @ CV_FROM_GL


def from_opengl_c2w(c2w_gl: np.ndarray) -> np.ndarray:
    """OpenGL c2w -> release convention (OpenCV c2w)."""
    return np.asarray(c2w_gl, dtype=np.float64) @ CV_FROM_GL


def fov(K: np.ndarray, wh=(1920, 1080)) -> tuple[float, float]:
    """(FoVx, FoVy) in radians, as used by 3DGS-style symmetric projections (valid since cx = W/2, cy = H/2)."""
    return 2 * math.atan(wh[0] / (2 * K[0, 0])), 2 * math.atan(wh[1] / (2 * K[1, 1]))


def scale_K(K: np.ndarray, src_wh, dst_wh) -> np.ndarray:
    """Rescale intrinsics when you resize the image (pixel-corner convention)."""
    sx, sy = dst_wh[0] / src_wh[0], dst_wh[1] / src_wh[1]
    K = np.array(K, dtype=np.float64)
    K[0] *= sx; K[1] *= sy
    return K


def project(K: np.ndarray, c2w: np.ndarray, X: np.ndarray):
    """Project N x 3 world points (metres). Returns (uv N x 2 pixels, z N metres along the optical axis)."""
    w2c = inv_se3(c2w)
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]
    uv = (Xc @ np.asarray(K).T)[:, :2] / z[:, None]
    return uv, z


def unproject(K: np.ndarray, c2w: np.ndarray, depth: np.ndarray, stride: int = 1) -> np.ndarray:
    """Back-project an H x W z-depth map (metres, 0 = invalid) to world points (M x 3)."""
    H, W = depth.shape
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    z = depth[v, u]; ok = z > 0
    u, v, z = u[ok] + 0.5, v[ok] + 0.5, z[ok]     # pixel centres
    x = (u - K[0, 2]) / K[0, 0] * z; y = (v - K[1, 2]) / K[1, 1] * z
    Xc = np.stack([x, y, z], 1)
    c2w = np.asarray(c2w)
    return Xc @ c2w[:3, :3].T + c2w[:3, 3]


def normalize_cameras(c2ws: np.ndarray, target_radius: float = 1.0):
    """Similarity that centres the given cameras and scales them into a ball of target_radius.

    Many methods normalise the scene internally. If yours does, fit the normalisation on the TRAINING cameras only and
    apply the SAME transform to the target cameras before rendering; return the transform so renders stay in the release
    frame. Returns (c2ws_normalised, scale, offset) with x_norm = scale * (x - offset).
    """
    c = c2ws[:, :3, 3]
    offset = c.mean(0)
    scale = target_radius / max(np.linalg.norm(c - offset, axis=1).max(), 1e-9)
    out = np.array(c2ws, dtype=np.float64)
    out[:, :3, 3] = (c - offset) * scale
    return out, scale, offset

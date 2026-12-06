import numpy as np
from mv2bench.conventions import inv_se3, opencv_w2c, opengl_c2w, from_opengl_c2w, project, unproject, scale_K
from mv2bench.export import _rotmat_to_qvec


def _rand_pose(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([[1 - 2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1 - 2*(x*x+z*z), 2*(y*z-w*x)],
                  [2*(x*z-w*y), 2*(y*z+w*x), 1 - 2*(x*x+y*y)]])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = rng.normal(size=3) * 50
    return T, q if q[0] >= 0 else -q


def test_inverse_and_gl_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        T, _ = _rand_pose(rng)
        assert np.allclose(inv_se3(T) @ T, np.eye(4))
        assert np.allclose(from_opengl_c2w(opengl_c2w(T)), T)
        assert np.allclose(opencv_w2c(T), np.linalg.inv(T))


def test_project_unproject():
    rng = np.random.default_rng(1)
    K = np.array([[1230.0, 0, 960], [0, 1244.0, 540], [0, 0, 1]])
    c2w, _ = _rand_pose(rng)
    depth = np.full((1080, 1920), 0.0); depth[100:900:50, 200:1700:50] = rng.uniform(2, 80, size=(16, 30))
    X = unproject(K, c2w, depth)
    uv, z = project(K, c2w, X)
    assert np.all(z > 0)
    assert np.allclose(np.sort(z), np.sort(depth[depth > 0]))


def test_qvec():
    rng = np.random.default_rng(2)
    for _ in range(20):
        T, q = _rand_pose(rng)
        assert np.allclose(_rotmat_to_qvec(T[:3, :3]), q, atol=1e-8)


def test_scale_K():
    K = np.array([[1230.0, 0, 960], [0, 1244.0, 540], [0, 0, 1]])
    K2 = scale_K(K, (1920, 1080), (960, 540))
    assert np.allclose(K2[:2, :3], K[:2, :3] / 2)

"""Load an MV² benchmark scene: metric cameras, images, splits, masks, source-only SfM points and sparse depth GT.

    from mv2bench import Scene
    sc = Scene("/path/to/mv2_bench_data", "seq1", images="/path/to/mv2-dataset")   # images = HF dataset root
    task = sc.task("C2S")                       # train on car-front, render scooter targets
    for cam in task.train:  cam.K, cam.c2w, cam.image_path, cam.load_image(), cam.train_mask()
    for cam in task.targets: cam.K, cam.c2w  (render these; never read their images while training)

Streams: C = car front, L = car front-left (forward), S = scooter front, D = drone.
Directions (source -> target): C2C, C2L, C2S, D2D, D2C, D2S.
"""
from __future__ import annotations
import dataclasses, json, pathlib
import numpy as np

from .conventions import inv_se3, opengl_c2w

STREAMS = ("C", "L", "S", "D")
DIRECTIONS = ("C2C", "C2L", "C2S", "D2D", "D2C", "D2S")
HOLDOUT = frozenset(range(0, 100, 5))


@dataclasses.dataclass
class Camera:
    scene: str
    stream: str
    frame_id: int
    time_s: float
    K: np.ndarray          # 3x3, 1920x1080
    c2w: np.ndarray        # 4x4 OpenCV camera-to-world, metres
    image_path: pathlib.Path | None
    width: int = 1920
    height: int = 1080
    _root: pathlib.Path | None = None

    @property
    def w2c(self) -> np.ndarray:
        """4x4 OpenCV world-to-camera (COLMAP / 3DGS convention)."""
        return inv_se3(self.c2w)

    @property
    def c2w_opengl(self) -> np.ndarray:
        """4x4 OpenGL camera-to-world (NeRF / nerfstudio transforms.json convention)."""
        return opengl_c2w(self.c2w)

    @property
    def name(self) -> str:
        return f"{self.stream}_{self.frame_id:06d}"

    def load_image(self) -> np.ndarray:
        """H x W x 3 uint8 RGB."""
        from PIL import Image
        if self.image_path is None:
            raise FileNotFoundError("pass images=<mv2-dataset root> to Scene to load images")
        return np.asarray(Image.open(self.image_path).convert("RGB"))

    def train_mask(self) -> np.ndarray | None:
        """H x W bool, True = dynamic object (exclude from the training loss). Source-train frames of C and D only."""
        p = self._root / "masks/train" / self.stream / f"{self.frame_id:06d}.png"
        if not p.exists():
            return None
        from PIL import Image
        return np.asarray(Image.open(p).convert("L")) > 127


@dataclasses.dataclass
class Task:
    """One benchmark task = (scene, direction): train on `train`, render `targets` (scored: status == 'accepted')."""
    scene: str
    direction: str
    train: list[Camera]
    targets: list[Camera]
    target_status: dict[int, str]
    train_flagged: list[int]

    @property
    def scored_targets(self) -> list[Camera]:
        return [c for c in self.targets if self.target_status.get(c.frame_id) == "accepted"]

    def context(self, target: Camera, k: int = 4, by: str = "distance") -> list[Camera]:
        """k source-train views closest to `target` (by camera-centre distance or by time). For feed-forward /
        generative methods that condition on a few views. Uses poses only, never target pixels."""
        if by == "time":
            key = lambda c: (abs(c.frame_id - target.frame_id), c.frame_id)
        else:
            key = lambda c: (float(np.linalg.norm(c.c2w[:3, 3] - target.c2w[:3, 3])), c.frame_id)
        return sorted(self.train, key=key)[:k]


class Scene:
    def __init__(self, data_root, scene: str, images=None):
        self.root = pathlib.Path(data_root) / scene
        self.name = scene
        self.images = pathlib.Path(images) if images else None
        self.meta = json.loads((self.root / "scene.json").read_text())
        self.metres_per_unit = self.meta["metres_per_unit"]
        self._cams = {}

    def cameras(self, stream: str) -> dict[int, Camera]:
        """All posed frames of a stream: {frame_id: Camera}."""
        if stream not in self._cams:
            d = json.loads((self.root / "cameras" / f"{stream}.json").read_text())
            self._cams[stream] = {
                f["frame_id"]: Camera(self.name, stream, f["frame_id"], f["time_s"], np.array(f["K"]), np.array(f["c2w"]),
                                      (self.images / f["image"]) if self.images else None, _root=self.root)
                for f in d["frames"]}
        return self._cams[stream]

    def camera(self, stream: str, frame_id: int) -> Camera:
        return self.cameras(stream)[frame_id]

    def task(self, direction: str) -> Task:
        s = json.loads((self.root / "splits" / f"{direction}.json").read_text())
        src, tgt = self.cameras(s["source"]), self.cameras(s["target"])
        train = [src[f] for f in s["train_frames"] if f in src]
        status = {t["frame_id"]: t["status"] for t in s["targets"]}
        targets = [tgt[f] for f in sorted(status) if f in tgt]
        assert not {c.frame_id for c in train} & HOLDOUT
        return Task(self.name, direction, train, targets, status, s.get("train_flagged", []))

    def sfm_points(self, source: str):
        """Source-only SfM points (metres): (xyz N x 3, rgb N x 3 uint8, reprojection error N). Built from the
        source-train images only, so it is legal initialisation for that source's tasks."""
        xyz, rgb, err = [], [], []
        for l in open(self.root / "sfm" / source / "points3D.txt"):
            if l.startswith("#") or not l.strip():
                continue
            v = l.split()
            xyz.append(list(map(float, v[1:4]))); rgb.append(list(map(int, v[4:7]))); err.append(float(v[7]))
        return np.array(xyz), np.array(rgb, dtype=np.uint8), np.array(err)

    def eval_mask(self, stream: str, frame_id: int) -> np.ndarray:
        """H x W bool, True = STATIC pixel (scored). Target frames only; for evaluation, never for training."""
        from PIL import Image
        p = self.root / "masks/eval" / stream / f"{frame_id:06d}.png"
        return np.asarray(Image.open(p).convert("L")) <= 127

    def depth_gt(self, stream: str, frame_id: int):
        """Sparse metric depth GT of a held-out frame: (uv N x 2 pixels, depth N metres) or None. Evaluation only."""
        p = self.root / "depth_gt" / stream / f"{frame_id:06d}.npz"
        if not p.exists():
            return None
        z = np.load(p)
        return z["uv"], z["depth"]


def list_scenes(data_root) -> list[str]:
    rel = json.loads((pathlib.Path(data_root) / "RELEASE.json").read_text())
    return rel["scenes"]

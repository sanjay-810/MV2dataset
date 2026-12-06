<div align="center">

# MV² Benchmark

**Cross-platform novel view synthesis, depth and generative evaluation on synchronised car, scooter and drone cameras**

[![Paper](https://img.shields.io/badge/arXiv-2608.12442-b31b1b.svg?logo=arxiv)](https://arxiv.org/abs/2608.12442)
[![Project page](https://img.shields.io/badge/Project-mv2--dataset.github.io-1f7a6d.svg)](https://mv2-dataset.github.io/)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-sanjay810%2Fmv2--dataset-ffcc4d.svg)](https://huggingface.co/datasets/sanjay810/mv2-dataset)
[![Tests](https://github.com/sanjay-810/MV2dataset/actions/workflows/tests.yml/badge.svg)](https://github.com/sanjay-810/MV2dataset/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg?logo=python&logoColor=white)

<img src="assets/teaser.jpg" width="100%" alt="The same instant seen by the four MV² cameras (car front, car front-left, scooter, drone) in three scenes">

<sub>The same instant seen by the four MV² cameras, in three of the 50 scenes.</sub>

</div>

---

MV² is a multi-vehicle urban dataset: a **car** (two cameras), a **scooter** and a **drone** drive the same streets at the
same time. This repository turns it into a benchmark. You train a model on one platform's images and render, or predict
depth for, another platform's viewpoint. Car → scooter and drone → ground are viewpoint gaps that single-vehicle driving
datasets do not have.

## ✨ Highlights

- 📐 **Metric poses for all four cameras.** One shared world frame per scene, in metres, refined by a joint bundle
  adjustment over all streams. You do not have to run SfM.
- 🎯 **300 frozen tasks.** 50 scenes × 6 directions (`C2C C2L C2S D2D D2C D2S`), with fixed train/target frames and a
  pose-verification status for every target.
- 🧮 **One evaluator for every method.** PSNR / SSIM / LPIPS on static pixels (moving objects in the target are masked
  out), plus depth metrics against sparse multi-view depth ground truth.
- 🔌 **Works with existing codebases.** One command exports a task to COLMAP or nerfstudio format or to plain JSON. Helpers convert
  poses to OpenCV, OpenGL and world-to-camera conventions.
- 🧠 **Any model type.** Per-scene NeRF / 3DGS, feed-forward and generative models (context-view selection built in),
  and monocular or multi-view depth models.
- 🩺 **Pose sanity checks.** SfM overlays and near-plane reports catch most camera-convention bugs before you train.

## 🗺️ How it works

```mermaid
flowchart LR
    A["🤗 MV² images<br/>(Hugging Face)"] --> S
    B["📦 Benchmark release<br/>metric poses · splits · masks<br/>SfM points · depth GT"] --> S
    S["mv2bench.Scene<br/>task('C2S')"] --> T["train views<br/>images · K · c2w · masks"]
    S --> Q["target cameras<br/>K · c2w only"]
    T --> M(("your model"))
    Q --> M
    M --> R["renders/&lt;scene&gt;/&lt;DIR&gt;/&lt;frame&gt;.png<br/>(+ optional depth .npy)"]
    R --> E["python -m mv2bench.evaluate"]
    E --> O["per_image.csv · summary.csv"]
```

## 🚦 Tasks

| Direction | Train on → render | What it tests |
|:---:|---|---|
| `C2C` | car front → car front | interpolation along the driving trajectory |
| `C2L` | car front → car front-left | small lateral / rotational shift on the same vehicle |
| `C2S` | car front → scooter | ground-level cross-vehicle view: other lane, height, heading |
| `D2D` | drone → drone | aerial interpolation |
| `D2C` | drone → car front | aerial-to-ground |
| `D2S` | drone → scooter | aerial-to-ground, second vehicle |

Each scene has 100 synchronised frames per camera at 2 fps (1920×1080). Frames `0, 5, …, 95` are held out: the
other 80 source frames are for training, and the target camera at the held-out frames is evaluated. Full rules are in
[docs/PROTOCOL.md](docs/PROTOCOL.md).

## 📦 Install

```bash
git clone https://github.com/sanjay-810/MV2dataset.git && cd MV2dataset
pip install -e ".[all]"       # core needs only numpy + pillow; [all] adds scikit-image, torch, lpips, opencv
```

## 💾 Data

You need two downloads:

| | What | Where |
|---|---|---|
| `MV2` | the images | `huggingface-cli download sanjay810/mv2-dataset --repo-type dataset --local-dir MV2` |
| `DATA` | the benchmark release: metric poses, splits, masks, SfM points, depth GT (~0.7 GB) | Hugging Face (see [docs/DATA.md](docs/DATA.md)) |

The release pins the Hugging Face revision of the images it was built from (`RELEASE.json`).

## 🚀 Quick start

```python
from mv2bench import Scene

sc = Scene(DATA, "seq1", images=MV2)
task = sc.task("C2S")                      # train on car-front, render the scooter camera

for cam in task.train:                     # 80 car-front training views
    rgb = cam.load_image()                 # H×W×3 uint8
    dyn = cam.train_mask()                 # H×W bool, True = moving object → leave out of your loss
    K, c2w = cam.K, cam.c2w                # 3×3 intrinsics, 4×4 OpenCV camera-to-world (metres)
    w2c, c2w_gl = cam.w2c, cam.c2w_opengl  # COLMAP / 3DGS and NeRF / nerfstudio conventions

xyz, rgb, err = sc.sfm_points("C")         # source-only SfM points (metres): allowed for initialisation

for cam in task.targets:                   # 20 scooter cameras: poses only, never their pixels
    img = render(model, cam.K, cam.c2w)    # → renders/mymethod/seq1/C2S/{cam.frame_id:06d}.png
```

**Feed-forward / generative models:** pick context views per target from the training set.

```python
ctx = task.context(target, k=4, by="distance")   # or by="time"
```

**Existing codebases:** export a task and train as usual.

```bash
python -m mv2bench.export colmap     --data DATA --images MV2 --scene seq1 --direction C2C --out work/seq1_C
python -m mv2bench.export nerfstudio --data DATA --images MV2 --scene seq1 --direction C2C --out work/seq1_C_ns
python -m mv2bench.export json       --data DATA --images MV2 --scene seq1 --direction C2S --out work/seq1_C2S.json
```

## 📊 Evaluate

```bash
# novel view synthesis: PSNR / SSIM / LPIPS, full image and static pixels (headline)
python -m mv2bench.evaluate nvs   --data DATA --images MV2 --pred renders/mymethod --out results/mymethod

# depth: AbsRel, SqRel, RMSE, RMSE-log, δ<1.25ⁿ against sparse metric ground truth
python -m mv2bench.evaluate depth --data DATA --pred depth/mymethod --out results/mymethod_depth [--median-scale]
```

Renders go in `<pred>/<scene>/<DIR>/<frame_id:06d>.png` (1920×1080 RGB). A missing render counts as a failure; it is not
skipped. Scores are image-weighted means over the accepted targets of each direction. Report each direction separately.

## 🩺 Check your poses first

Most failures on this dataset come from camera-convention bugs, not from the model. Before training:

```bash
python -m mv2bench.check overlay --data DATA --images MV2 --scene seq1 --stream S --frame 50 --out check.jpg
python -m mv2bench.check near    --data DATA --scene seq1 --direction C2S
```

The overlay projects the metric SfM points into a frame: they should sit on kerbs, lane marks and poles. The near report
shows how much of the scene is closer than common near-plane / culling constants. Details are in
[docs/POSES.md](docs/POSES.md).

## 🧩 Adding your method

| Model type | Start here |
|---|---|
| Per-scene NeRF / 3DGS / variants | `mv2bench.export colmap\|nerfstudio`, then [`adapters/3dgs/`](adapters/3dgs) as a worked example |
| Feed-forward / generative NVS | `task.context(target, k)` for context views, [`adapters/template/`](adapters/template) |
| Depth (monocular or multi-view) | `python -m mv2bench.evaluate depth`, see [docs/ADDING_A_METHOD.md](docs/ADDING_A_METHOD.md#3-depth-models) |

The Inria 3DGS baseline recipe is in [docs/BASELINE_3DGS.md](docs/BASELINE_3DGS.md).

## 📚 Documentation

| | |
|---|---|
| [PROTOCOL.md](docs/PROTOCOL.md) | tasks, splits, what may be used for training, metrics, rules |
| [POSES.md](docs/POSES.md) | pose convention, metric scale, how the poses were made, conversions, pitfalls |
| [DATA.md](docs/DATA.md) | layout of the benchmark release |
| [ADDING_A_METHOD.md](docs/ADDING_A_METHOD.md) | running NVS, feed-forward / generative and depth models |
| [BASELINE_3DGS.md](docs/BASELINE_3DGS.md) | how the Inria 3DGS baseline was run |
| [KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) | known problems in the data |

## 🗂️ Repository layout

```text
mv2bench/            python package: Scene loader, conventions, exporters, evaluator, checks
adapters/3dgs/       Inria 3DGS baseline (export → train → render targets)
adapters/template/   minimal skeleton for a new method
tools/build_release/ scripts that built the benchmark release from the dataset
examples/            small runnable examples
tests/               unit tests for conventions, exporters and metrics
```

## 📝 Citation

If you use MV² or this benchmark, please cite the paper ([arXiv:2608.12442](https://arxiv.org/abs/2608.12442)).

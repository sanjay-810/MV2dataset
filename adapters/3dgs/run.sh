#!/bin/bash
# Inria 3DGS baseline on one (scene, source) of the MV² benchmark, as run for the reproduction.
#   bash adapters/3dgs/run.sh seq1 C
# Env vars: GS = gaussian-splatting checkout (graphdeco-inria/gaussian-splatting @54c035f, built with its submodules),
#           DATA = benchmark release root, MV2 = mv2-dataset root (HF), WORK = scratch dir, RENDERS = renders root.
set -euo pipefail
SCENE=$1; SRC=$2
BENCH=$(cd "$(dirname "$0")/../.." && pwd)
: "${GS:?set GS}" "${DATA:?set DATA}" "${MV2:?set MV2}"; WORK=${WORK:-$BENCH/work}; RENDERS=${RENDERS:-$BENCH/renders/3dgs}
DIR=$([ "$SRC" = C ] && echo C2C || echo D2D)          # the training views of a source are identical for its 3 directions
DS=$WORK/3dgs/$SCENE/$SRC/data; OUT=$WORK/3dgs/$SCENE/$SRC/model
# 1) dataset: source-train images (RGBA, alpha 0 = dynamic object), metric OpenCV poses, source-only SfM points
python -m mv2bench.export colmap --data "$DATA" --images "$MV2" --scene $SCENE --direction $DIR --out "$DS"
# 2) train: default hyperparameters, full resolution (-r 1), 30k iterations
(cd "$GS" && python train.py -s "$DS" -m "$OUT" -r 1 --data_device cpu --quiet)
# 3) render the targets of the 3 directions of this source from poses only
(cd "$GS" && python "$BENCH/adapters/3dgs/render_targets.py" --model "$OUT" --data "$DATA" --scene $SCENE --source $SRC --out "$RENDERS")
echo "done: $RENDERS/$SCENE"

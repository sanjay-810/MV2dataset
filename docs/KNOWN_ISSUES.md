# Known issues

| scene | frame | issue | effect | status |
|---|---|---|---|---|
| seq34 | `car_front_000063` | The released pose is ~59 m off the car trajectory (neighbouring frames are ~2.3 m apart). The joint bundle adjustment has a consistent pose for this image, but the release keeps the original pose. | Training frame of C2C / C2L / C2S (listed in `train_flagged`). Methods that trust poses will see a misplaced view; consider dropping it from training. Not a target, so scoring is unaffected. | open |

`train_flagged` (per split) lists training frames whose pose failed the consecutive-pair check. Using or dropping them
is up to the method; state which.

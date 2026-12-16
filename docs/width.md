# Gripper width from the wrist image

A ResNet-18 reads how far the gripper is open from the wrist picture, so no motor reading
is needed. It looks at the part of the image that holds the fingers. The reading is on the
gripper servo's own 0 to 100 scale, about 1 when closed. Above 40 the moving finger leaves
the picture, so the reading is capped at 40.

    umi101 width episodes/cap/ep*        # -> width.csv in each take

It uses `models/gripper_width.pt` if that file exists. Otherwise it downloads the trained
model from [Hugging Face](https://huggingface.co/wlter/umi-101-gripper-width) (45 MB),
which fits the standard SO-101 gripper and camera mount. On 50 handheld takes it showed
the gripper opening before the grasp and at the release in all 50.

## Training your own

The published model works with the standard gripper, but one trained on your own gripper
and light works better. With another gripper or camera mount you have to train your own,
and redo the crop region (`ROI` in `width.py`) too. Reach out on X if you want help.

Training data are takes recorded on the arm: every frame is labelled with the gripper
servo reading at that moment. Open and close the gripper a lot in them, slowly and fast,
empty and on objects, in the light you will record in.

Takes recorded on the arm are episode folders like the handheld ones, plus a `joints.csv`
with one row per video frame: `t_monotonic` (the same clock as `frames.csv`),
`shoulder_pan_deg`, `shoulder_lift_deg`, `elbow_flex_deg`, `wrist_flex_deg`,
`wrist_roll_deg`, `gripper_deg`. There is no command in this repo that records them yet.

    umi101 width-data episodes/arm/ep* --out data/width
    umi101 width-train data/width              # detached on Modal, 40 epochs
    umi101 width-train --fetch <run name>      # -> models/gripper_width.pt

Every fifth take is held out as test and every fifth as validation. Frames where the
gripper moves fast are blurred and left out of training. `--local` trains on your machine,
for smoke tests. The Modal training job has not been run from this repo; the published
model (0.23 mean error on held-out sessions) was trained with the same recipe elsewhere.

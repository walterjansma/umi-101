# Dataset, training and running the policy

## Dataset

    umi101 dataset episodes/cap/ep* --out data/cap --task "Put the bottle cap in the bowl."

A [LeRobot](https://github.com/huggingface/lerobot) dataset in which the arm is described
only by where the gripper camera is, UMI style. Takes that `validate` did not accept are
skipped and listed.

| Field | Size | Content |
| --- | --- | --- |
| `observation.images.wrist` | 720x1280 | The wrist picture |
| `observation.state` | 17 | Previous pose relative to now, rotation relative to the start of the take, gripper width now and 2 frames ago |
| `observation.pose_now` | 9 | Pose at this frame in the SLAM path's own world (position, 6D rotation) |
| `action` | 10 | Pose 4 frames ahead in the same world, and the gripper width then |

No motor reading goes in: poses come from the scaled SLAM path, the gripper from the width
model. The action leads by 4 frames because the arm trails its command by about that much.
A width under 3 is commanded as 1 (closed), so the gripper squeezes what it holds.

## Training

    umi101 train data/cap                  # uploads the dataset, starts a detached Modal job
    umi101 train --fetch <run name>        # -> outputs/<run>/<step>/pretrained_model

ACT from LeRobot, with one extra step: during training the action chunk is rewritten
relative to the pose at the moment of prediction. The SLAM world frame cancels out, so no
robot base frame is involved. Chunks are 1 s (30 steps), with image augmentation, 30k
steps at batch size 8. That takes 2 to 3 hours on an L4.

`--local --steps 2` runs it on your machine as a smoke test.

## Running on the arm

This moves the arm.

    umi101 run outputs/<run>/<step>/pretrained_model --num-episodes 10 --task "..."
    umi101 run --check        # kinematics self-check, no robot

A loop at 30 Hz: read the joints, compute where the camera is (forward kinematics), give
the policy the same 17 numbers it was trained on, take the predicted relative pose, and
turn it into joint targets (inverse kinematics). The model never sees a joint angle.

Two corrections sit in that loop, both described in [calibration](calibration.md):

- **Camera mount.** SLAM's camera frame is turned about 4 degrees against the arm model's
  camera link.
- **Sag.** The servos stop short of their command under the arm's weight, so a measured
  constant is added. `--servo-gap adapt` measures it while running, `--servo-gap 0` turns
  it off.

Ports and ids of the arms come from `robot.json`. The policy drives for up to 30 s per
episode; during the 20 s reset the leader arm drives the follower.

| Key | Effect |
| --- | --- |
| Right arrow | Episode done |
| Left arrow | Redo the episode |
| Esc | Stop |

Use the reset pause to put the arm, with the leader, where your hand started the takes,
and run in the light you recorded in.

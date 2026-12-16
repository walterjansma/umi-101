![umi-101: a UMI-style data collection pipeline for the SO-101](docs/banner.png)

# umi-101

umi-101 is a [UMI](https://umi-gripper.github.io/)-style data collection pipeline for the
SO-101. Take the gripper off the arm, do the task by hand, and the wrist camera video
becomes a [LeRobot](https://github.com/huggingface/lerobot) dataset you can train a policy on.

The only sensor is the arm's own USB wrist camera. No IMU, no second camera, no markers on
the gripper, no printed parts.

- **Gripper pose:** monocular SLAM on the wrist video
  ([DROID-W](https://github.com/MoyangLi00/DROID-W) with a
  [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) depth prior), run
  on a Modal GPU.
- **Metric scale:** an AprilTag sheet on the table, or a scale model you train yourself.
- **Gripper width:** a small ResNet-18 reads it from the image.
- **Reachability:** every take is checked against the kinematics of the 5-DoF arm. Takes
  the arm could not follow are rejected.

The dataset holds relative end-effector poses and gripper widths, so a policy trained on
it runs on the arm through inverse kinematics.

## What you need

- An SO-101 (follower and leader) with the USB wrist camera at 1280x720.
- The tag sheet, printed on A4 at 100%: [hardware/tag_board_a4.pdf](hardware/tag_board_a4.pdf).
- A [Modal](https://modal.com) account to run the GPU workloads.

## Make the gripper handheld

1. Unscrew the gripper from the arm. The wrist camera stays on it.
2. Unscrew the moving finger from the servo horn, so the finger turns without moving the
   servo. Leave the servo in place: it is the hinge the finger turns on.
3. Optional: a strip of tape on top of the servo, where the finger sits, keeps the finger
   better in place.

## Install

    git clone https://github.com/walterjansma/umi-101
    cd umi-101
    uv sync
    source .venv/bin/activate
    modal setup

Then put your own arm's ports and ids in `robot.json`.

## Usage

    umi101 calibrate camera                         # once per camera
    umi101 record episodes/cap --episodes 50        # handheld takes

    umi101 slam episodes/cap/ep*                    # starts the GPU jobs and returns
    umi101 process episodes/cap/ep*                 # fetch the paths, then scale, validate, width

    umi101 dataset episodes/cap/ep* --out data/cap --task "Put the bottle cap in the bowl."
    umi101 train data/cap                           # ACT on a Modal GPU, 2 to 3 hours
    umi101 train --fetch <run name>
    umi101 run outputs/<run name>/<step>/pretrained_model      # moves the arm

How you record decides whether a take is usable. Read the checklist in
[docs/recording.md](docs/recording.md) first, and run your first five takes through `slam`
and `process` before recording the rest.

`umi101 process --method model` uses the learned scale model instead of the tag sheet.
`umi101 --help` lists every command.

## Docs

| | |
| --- | --- |
| [Recording](docs/recording.md) | The checklist for usable takes, the recorder, what an episode folder holds |
| [Calibration](docs/calibration.md) | Lens, camera mount, arm sag |
| [SLAM](docs/slam.md) | What happens to the video and how DROID-W is built |
| [Scale](docs/scale.md) | Tag sheet, loose tags, and training the scale model |
| [Validate](docs/validate.md) | The checks that accept or reject a take |
| [Gripper width](docs/width.md) | The width model and training your own |
| [Dataset and policy](docs/policy.md) | Dataset format, training, running on the arm |

## Limits

- Tested on one arm, one camera and one table, on a Mac.
- Mono SLAM has an occasional bad run that passes every check. Running each take twice
  catches it, at twice the GPU time: [docs/validate.md](docs/validate.md).
- The pretrained [width model](https://huggingface.co/wlter/umi-101-gripper-width) works out
  of the box with the standard gripper; training your own on your gripper and light works
  better. Training a width or scale model needs takes recorded on the arm with joint
  readings, and there is no recorder for those in here yet. Reach out on X if you want
  help with either.

## Contributing

Contributions are welcome. If you try it, I would love to hear how it went! Feel free to reach out on X

## Licence

Apache-2.0, see [LICENSE](LICENSE). DROID-W and Depth Anything 3 are downloaded at build
time and have their own licences.

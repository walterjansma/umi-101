# Calibration

Three things are measured once. Only the first is needed for a new camera on a standard arm.

| What | Command | When to redo | Result |
| --- | --- | --- | --- |
| Lens | `umi101 calibrate camera` | New camera, new resolution, or the focus ring was turned | `calibration_wrist_1280x720.json` |
| Camera mount rotation | `umi101 calibrate hand-eye <episode...>` | Another camera mount | `src/umi101/hand_eye.json` |
| Sag of the arm | by hand | Other servos, or a much bigger workspace | `SERVO_GAP_DEG` in `run.py` |

## Lens

The camera matrix and distortion of the wrist camera. SLAM and the tag methods need it, and
`umi101 record` copies it into every new episode.

Run the command and hold the camera 20 to 60 cm from the screen, which shows a
checkerboard. Move it around. The window shows where the board sits in the picture and
saves sharp, varied views on its own. When 30 views cover the whole image it calibrates.
`q` finishes early, `r` restarts. Expect a reprojection error under 1 px.

## Camera mount rotation (hand-eye)

SLAM's camera frame and the camera link of the arm model differ by a fixed rotation, 3.9
degrees with the standard mount. `validate` and `run` use it. The stored value fits the
standard mount; to re-measure it, give the command takes recorded on the arm that have a
SLAM track:

    umi101 calibrate hand-eye episodes/arm/ep03 episodes/arm/ep04 ...

It compares how the arm model and SLAM rotate over the same short time spans. Six takes
reproduce the stored rotation within 0.7 degrees.

## Sag

Under the arm's weight the servos stop short of their command: about 0.5 degrees at the
shoulder lift and 2.3 at the elbow, which leaves the camera about 13 mm low. In teleop this
is invisible, because the leader simply asks for more. A pose target says where the gripper
must be, so `umi101 run` adds that constant to its commands.

To re-measure: command a pose and read the encoders. It is one constant for a table-top
workspace; the real gap varies from 5 to 16 mm by pose.

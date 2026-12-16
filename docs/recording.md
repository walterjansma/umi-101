# Recording

## Checklist for a handheld take

Mono SLAM has no IMU and no second lens, so what the camera sees decides whether a take is
usable. With these rules, 50 of 50 handheld takes were accepted.

1. **Tag sheet in view at the start and at the end**, a few seconds each, while the camera
   moves at least 5 cm. It is the only source of size: no tag, no scale, take rejected.
2. **Start and end at the same spot.** A path that ends more than 8 cm from its start is
   rejected. A mark on the table helps.
3. **Open the gripper wide before a grasp**, and clearly at the release. The arm copies
   the opening it saw.
4. **Move at arm speed**: about 10 s for a short pick and place, 20 cm/s at most. A hand
   is easily twice as fast as the arm.
5. **Hold the gripper the way the arm can**: level left to right, no sideways wrist roll.
   The SO-101 has 5 joints and cannot copy every hand pose.
6. **Keep texture in view.** A plain mat gives the camera nothing to track. Put a cloth,
   printed sheets or a few objects around the work area.
7. **Move the camera, do not twist it in place.** Pure rotation gives a single camera no
   depth.
8. **Do not let a grasped object fill the view for long.** It moves with the camera, so it
   looks like no motion.
9. **Do not touch the focus ring after calibrating.** A small turn changes the focal length.
10. **Record in the light you will run the arm in.**
11. **Process the first five takes before recording the rest.** A setup that keeps failing
    shows up early.

## The recorder

    umi101 record episodes/cap --episodes 20 --episode-time 30 --reset-time 10

It records with only the wrist camera plugged into the computer, no robot. A window shows
the live picture with a red bar while recording and a green bar during the reset pause.
Click the window once so it receives the keys.

| Key | During a take | During the reset pause |
| --- | --- | --- |
| Right arrow or space | Save the take | Start the next take now |
| Left arrow or r | Throw the take away and record it again | Start the next take now |
| Esc or q | Stop; finished takes are kept | Stop |

A take also ends by itself after `--episode-time`. Each take becomes a folder `ep000`,
`ep001`, and so on. Running the command again on the same folder continues the numbering.
If the preview shows the wrong camera, pick another with `--camera 1`.

## The tag sheet

One A4 page with 3 x 3 AprilTags (family tag36h11, ids 18 to 26, 55 mm tags with 16.5 mm
gaps). Print [hardware/tag_board_a4.pdf](../hardware/tag_board_a4.pdf) at 100%, not "fit to
page", and check with a ruler that the line under the tags is 100 mm. Lay it flat next to
the work area.

## An episode folder

    wrist.mp4             1280x720 wrist video
    frames.csv            capture time of every video frame
    calibration.json      camera matrix and distortion of the wrist camera
    slam_da3.tum          from `slam --fetch`: t x y z qx qy qz qw, seconds from the first frame
    scale.json            from `scale`: metres per SLAM unit and the tag evidence
    validate.json         from `validate`: accepted, or the reason it was rejected
    width.csv             from `width`: gripper opening per frame
    joints.csv            only for takes recorded on the arm: joint readings

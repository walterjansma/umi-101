# Scale: how big the path is

SLAM gives the shape of the camera path in its own units. This step finds one number per
take, metres per SLAM unit, and writes it to `scale.json`.

| Method | Command | Needs |
| --- | --- | --- |
| Tag sheet (default) | `umi101 scale <episode>` | The printed sheet in view for a few seconds |
| Loose tags | `umi101 scale <episode> --tag-size-mm 40` | Any tag36h11 AprilTags of one known size in the scene |
| Learned model | `umi101 scale <episode> --method model` | A scale model trained on your arm and table |

`umi101 process` takes the same options.

## Which one

Use the tag sheet. On 50 handheld takes it gave a scale for all 50. Against the true scale
from the arm's joints, on 8 takes recorded on the arm, it was 7% off (median).

The learned model needs nothing in the scene. In my setup it was 2 to 7% off the true
scale on takes it had not seen. It is tied to the table and light it was trained on, so
train your own to make it work reliably.

Loose tags work in a test that used the sheet's own tags one by one. They have not been
tried with real loose tags.

## How the tag methods work

A tag of known size gives the camera's position in metres. A similarity fit between those
positions and the SLAM positions at the same times gives the scale. The tag only has to be
in view briefly, so it can lie next to the work area.

- **Sheet:** all visible tags are solved together, which is more precise.
- **Loose tags:** every tag id is fitted on its own. The tag seen most often decides; the
  others are listed in `scale.json` under `other_tags` so you can see whether they agree.
  `--tag-id` restricts it to one tag. Measure the black square with a ruler.
- A single flat tag seen face-on has two near-equal pose solutions. The code keeps the one
  that fits best and stays close to the previous sighting, but the sheet is safer.

`certified` in `scale.json` is a strict quality mark: at least 30 sightings, at least 5 cm
of camera motion while the tag is in view, glimpses agreeing within 10%, tag and SLAM paths
within 1 cm. Whether a take is used is decided by [validate](validate.md), not by this mark.

Tags on the gripper cannot give the scale: a tag that moves with the camera says nothing
about the camera's motion.

## Training the scale model

A ResNet-18 looks at two wrist frames 0.33 s apart and says how many cm the camera moved.
The scale of a take is the median of predicted distance over SLAM distance across its frame
pairs. Pairs with a tag in view are left out, so it cannot read size off a tag.

Training data are takes recorded on the arm, where the joints say how far the camera
really moved. Record them on the table and in the light you will collect handheld takes in.
Reach out on X if you want help.

Takes recorded on the arm are episode folders like the handheld ones, plus a `joints.csv`
with one row per video frame: `t_monotonic` (the same clock as `frames.csv`),
`shoulder_pan_deg`, `shoulder_lift_deg`, `elbow_flex_deg`, `wrist_flex_deg`,
`wrist_roll_deg`, `gripper_deg`. There is no command in this repo that records them yet.

    umi101 scale-data episodes/arm/ep* --out data/scale
    umi101 scale-train data/scale                 # detached on Modal, 12 epochs
    umi101 scale-train --fetch <run name>         # -> models/scale_model.pt

Every fifth take is held out as test and every fifth as validation. `--local` trains on
your machine, for smoke tests. The Modal training job has not been run from this repo; the
model behind the numbers above was trained with the same recipe elsewhere.

# Validate: can this take be used?

The gate between SLAM and the training data. Mono SLAM sometimes returns a path that looks
fine but is wrong: collapsed to a fraction of its size, or drifting away.

    umi101 validate episodes/cap/ep*

It writes `validate.json` with `accepted` and, if rejected, the reason in plain words.
`umi101 dataset` only takes accepted takes. `umi101 process` runs it for you.

## The checks

1. **Tag agreement.** Where the tag is in view, the tag path and the scaled SLAM path must
   agree within 1 cm. Skipped with the learned scale model, which has no tag path.
2. **Collapsed path.** A collapsed path fits a far too small scale. The limit is 0.15
   (`--min-scale`); good paths had 0.39 to 0.72 and the one collapsed path seen so far
   0.05, so the limit rests on one sample.
3. **Return.** Every take starts and ends at the same spot, so the path must end within
   8 cm of its start. Good paths ended 6 to 58 mm away, drifted ones 110 to 289 mm.
4. **Reach.** The 5-joint arm model is asked to follow the path (inverse kinematics). A
   median miss over 5 mm means the arm cannot follow the take, and it is rejected. Accepted
   takes miss by under 0.5 mm.

The reach check uses the median, so a take with a short moment out of reach still passes.
`frames_out_of_reach` in `validate.json` counts the frames that miss by over 1 cm. Of 50
handheld takes, 5 had such frames (1 to 30 frames each). Re-record a take that has many.

## A bad run that passes

SLAM runs once per take by default. Now and then a bad run passes all four checks: its
path is wrong in shape but returns home and stays reachable. On a set of 11 hard takes
this happened in 1 of 22 runs.

A second run catches it. Two good runs of the same take differ by about 1 mm; a bad run
differs from a good one by centimetres. When a take has more than one run, a path is
accepted only if it passes the four checks and matches another run within 5 mm.

| Situation | Verdict |
| --- | --- |
| One run | Judged on the four checks alone |
| Two runs that agree | Accepted, if the path passes its checks |
| Two runs that disagree | Rejected as unstable: run it once more, or record it again |
| Three runs, one bad | Accepted on the two that agree |

To run every take twice, at twice the GPU time:

    umi101 slam --repeat 1 2 episodes/cap/ep*

To rerun only rejected takes, twice, so the new runs can confirm each other:

    umi101 slam --retry episodes/cap/ep*
    umi101 slam --retry --fetch episodes/cap/ep*
    umi101 validate episodes/cap/ep*

`validate` then keeps the first run that is accepted. Takes rejected because no tag was in
view are not retried: another run cannot help them. `--retry` has been tested with copied
runs, not yet with real reruns on Modal.

What two runs cannot catch is a take that goes wrong the same way every time and still
passes the four checks. None has been seen.

## Takes recorded on the arm

If a take has `joints.csv`, the report also says how far the camera is from where the
joints put it (`camera_error_mm_median`). That is information, not a check.

# SLAM: the camera path from the wrist video

SLAM turns `wrist.mp4` into a camera path: where the wrist camera was, and how it was
turned, at every frame. The path has the right shape but no trustworthy size. Size comes
from the [scale step](scale.md).

    umi101 slam episodes/cap/ep*          # prepare, upload, start the GPU jobs
    umi101 process episodes/cap/ep*       # later: fetch the paths, then scale, validate, width

`slam` prepares the frames on your machine, uploads them to the Modal Volume `umi-101` and
starts one detached job per take on an L4 GPU. Closing the laptop does not cancel it. A 10
second take needs about 2 minutes of GPU. `slam --fetch` only downloads the paths, as
`slam_da3.tum`.

`--repeat 1 2` runs every take twice and `--retry` reruns only rejected takes; see
[validate](validate.md).

## What happens to the video

1. Frames nearest a 15 Hz grid are picked by capture time, because a USB camera's rate varies.
2. Each is undistorted with the lens calibration into a 512 px square.
3. The black padding and the gripper fingers are marked as areas SLAM must ignore.
4. [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) Metric-Large
   estimates depth in metres for every frame.
5. [DROID-W](https://github.com/MoyangLi00/DROID-W) tracks the camera with that depth as
   its prior. Only the camera path is saved; its Gaussian mapper stays off.

## How DROID-W is built

Upstream at commit `c3414af` on CUDA 12.8 and PyTorch 2.8.0, with its CUDA kernels compiled
for the L4. Depth Anything 3 runs first in its own image, because it needs another PyTorch,
and saves its depth maps. The patches in `src/umi101/droidw/patches/` change this against
upstream:

| Change | Why |
| --- | --- |
| Build fixes | Upstream targets CUDA 11.8 and PyTorch 2.1.0 |
| Flow weights are zeroed in ignored areas | Upstream cannot ignore fixed image areas, and the gripper is always in view |
| The depth slot loads the saved Depth Anything 3 depth | Upstream ships Metric3D there |
| Speed: cached intermediate results, a fused network step, no dense outputs, one process, one refinement round per frame | About 1.3x faster than upstream |

The "195 fps" solver shortcuts in those patches stay off: they made wrist-camera paths
about 4x worse.

## How good it is

On two takes recorded on the arm, where the joints give the true camera path, the median
path error was 9 to 10 mm, the same as unpatched upstream. Handheld takes have no ground
truth, so their path error is not known; 50 of 50 tracked and passed [validate](validate.md).

Mono SLAM is not fully repeatable on hard takes: the same video can track well on one run
and badly on the next. [Validate](validate.md) explains how a second run catches that.

`umi101 score <episode>` scores a path against the joints for takes that have `joints.csv`.

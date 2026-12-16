"""Turn a wrist video into the frames mono SLAM reads.

The USB camera records 1280x720 at a variable rate, with lens distortion. SLAM wants a
square, undistorted pinhole image at a steady rate. So: pick the frames nearest a 15 Hz
grid (by capture time), undistort them into a 512 px square whose middle band holds the
16:9 picture, and mark what SLAM must ignore: the black padding and the gripper fingers.
"""

import json
from pathlib import Path

import cv2
import numpy as np

RESOLUTION = 512  # a 16:9 frame fills only a band of the square, so 512 rather than 320
INPUT_HZ = 15.0  # 15 Hz beat 10 Hz on SO-101 teleop takes and rescued collapsed tracks
MAX_FOV_DEG = 100.0
# Both fingers rise from the bottom centre of the wrist image. Normalised (x, y) in the
# source image, generous enough for an open gripper.
GRIPPER_POLYGON = ((0.18, 1.0), (0.24, 0.58), (0.86, 0.58), (0.97, 1.0))
# A 1/8-size cell (what SLAM tracks on) is ignored once this much of it is excluded.
EXCLUDED_CELL_FRACTION = 0.15


def select_frames(times_s: np.ndarray, hz: float = INPUT_HZ) -> list[int]:
    """Indexes of the frames nearest a regular `hz` grid, without repeats."""
    times = np.asarray(times_s, dtype=np.float64)
    if times.ndim != 1 or len(times) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("frame times must be strictly increasing")
    grid = np.arange(times[0], times[-1] + 1e-9, 1.0 / hz)
    nearest = np.clip(np.searchsorted(times, grid), 1, len(times) - 1)
    nearest -= (grid - times[nearest - 1]) < (times[nearest] - grid)
    return sorted(set(int(i) for i in nearest))


def frame_times(episode: Path) -> np.ndarray:
    """Capture time of every video frame in seconds from the first, from frames.csv."""
    t = np.loadtxt(episode / "frames.csv", delimiter=",", skiprows=1, usecols=1)
    return t - t[0]


def prepare(episode: Path, out: Path) -> dict:
    """Write frame000000.jpg..., mask.npy, mask.png and job.json into `out`; returns the job."""
    calibration = json.loads((episode / "calibration.json").read_text())
    if calibration["model"] != "pinhole":
        raise ValueError("only the pinhole calibration of the USB wrist camera is supported")
    K, D = np.array(calibration["camera_matrix"]), np.array(calibration["distortion"])
    capture = cv2.VideoCapture(str(episode / "wrist.mp4"))
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (width, height) != (calibration["width"], calibration["height"]):
        raise ValueError(f"video is {width}x{height}, calibration is {calibration['width']}x{calibration['height']}")
    times = frame_times(episode)
    if len(times) != int(capture.get(cv2.CAP_PROP_FRAME_COUNT)):
        raise ValueError(f"{len(times)} rows in frames.csv for {int(capture.get(cv2.CAP_PROP_FRAME_COUNT))} video frames")
    indexes = select_frames(times)

    # Square pinhole view: the source keeps its aspect ratio in a centred band.
    fov = min(np.degrees(2 * np.arctan(width / 2 / K[0, 0])), MAX_FOV_DEG)
    focal = RESOLUTION / 2 / np.tan(np.radians(fov) / 2)
    rows = round(RESOLUTION * height / width / 2) * 2
    top = (RESOLUTION - rows) // 2
    band_K = np.array([[focal, 0, RESOLUTION / 2], [0, focal, RESOLUTION / 2 - top], [0, 0, 1.0]])
    map_x, map_y = cv2.initUndistortRectifyMap(K, D, None, band_K, (RESOLUTION, rows), cv2.CV_32FC1)

    excluded_src = np.zeros((height, width), np.uint8)
    cv2.fillPoly(excluded_src, [np.array([[x * width, y * height] for x, y in GRIPPER_POLYGON], np.int32)], 255)
    inside = (map_x >= 0) & (map_x <= width - 1) & (map_y >= 0) & (map_y <= height - 1)
    excluded = np.full((RESOLUTION, RESOLUTION), 255, np.uint8)
    excluded[top : top + rows] = np.where(inside & (cv2.remap(excluded_src, map_x, map_y, cv2.INTER_NEAREST) == 0), 0, 255)
    excluded[:, :4] = excluded[:, -4:] = 255
    cells = RESOLUTION // 8
    valid = cv2.resize(excluded, (cells, cells), interpolation=cv2.INTER_AREA) < EXCLUDED_CELL_FRACTION * 255

    out.mkdir(parents=True, exist_ok=True)
    wanted, written = set(indexes), 0
    canvas = np.zeros((RESOLUTION, RESOLUTION, 3), np.uint8)
    for index in range(indexes[-1] + 1):
        ok, frame = capture.read()
        if not ok:
            break
        if index in wanted:
            canvas[top : top + rows] = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)
            cv2.imwrite(str(out / f"frame{written:06d}.jpg"), canvas)
            written += 1
    if written != len(indexes):
        raise ValueError(f"decoded {written} of {len(indexes)} selected frames")
    np.save(out / "mask.npy", valid)
    cv2.imwrite(str(out / "mask.png"), excluded)  # the same mask at full size (white = ignore), which DROID-W reads
    job = {
        "resolution": RESOLUTION,
        "focal": float(focal),
        "band": [top, rows],
        "frames": written,
        "times_s": [float(times[i]) for i in indexes],
    }
    (out / "job.json").write_text(json.dumps(job))
    return job

"""Record handheld takes with only the wrist camera, LeRobot style. See docs/recording.md.

    umi101 record sessions/cap --episodes 20 --episode-time 30 --reset-time 10

A window shows the live picture. Keys (click the window first):

    Right arrow (or space)   this episode is done, or skip the rest of the reset pause
    Left arrow  (or r)       throw this episode away and record it again
    Esc         (or q)       stop; finished episodes are kept

Each episode becomes a folder ep000, ep001, ... with wrist.mp4, frames.csv (capture time
of every frame; the USB camera's rate varies, so SLAM goes by these times) and a copy of
the camera calibration. No arm is involved. MJPG is required for 30 fps at 1280x720;
without it the camera falls back to 5 fps.
"""

import csv
import shutil
import time
from pathlib import Path

import cv2

CALIBRATION = Path("calibration_wrist_1280x720.json")
WIDTH, HEIGHT, FPS = 1280, 720, 30


def open_camera(index: int | str = 0) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(index)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    capture.set(cv2.CAP_PROP_FPS, FPS)
    if not capture.isOpened():
        raise SystemExit("the camera did not open (is it plugged in, and may this terminal use the camera?)")
    if (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (WIDTH, HEIGHT):
        raise SystemExit(f"the camera is not in {WIDTH}x{HEIGHT} mode; the calibration would not apply")
    for _ in range(60):  # some cameras deliver nothing for the first second or two
        if capture.read()[0]:
            return capture
        time.sleep(0.05)
    raise SystemExit(f"camera {index} opened but delivers no frames; try another number with --camera (1, 2, ...)")


DONE, REDO, STOP = "done", "redo", "stop"
# Arrow codes from cv2.waitKeyEx differ per platform (macOS, Linux GTK); letters work everywhere.
KEYS = {63235: DONE, 65363: DONE, ord(" "): DONE, 63234: REDO, 65361: REDO, ord("r"): REDO, 27: STOP, ord("q"): STOP}


def show(frame, text: str, colour: tuple[int, int, int]) -> str | None:
    """Draw the preview with a status line; returns "done", "redo", "stop" or None."""
    small = cv2.resize(frame, (WIDTH // 2, HEIGHT // 2))
    cv2.rectangle(small, (0, 0), (small.shape[1], 34), colour, -1)
    cv2.putText(small, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow("umi101 record", small)
    return KEYS.get(cv2.waitKeyEx(1))


def session(root: Path, episodes: int, episode_time_s: float, reset_time_s: float, camera: int | str = 0,
            show=show, clock=time.monotonic) -> int:
    """Record up to `episodes` takes into root/ep000...; returns how many were kept."""
    if not CALIBRATION.exists():
        raise SystemExit(f"no {CALIBRATION} here; run `umi101 calibrate camera` first")
    capture = open_camera(camera)
    root.mkdir(parents=True, exist_ok=True)
    kept = len(list(root.glob("ep[0-9][0-9][0-9]")))  # continue an earlier session
    target, key = kept + episodes, None
    while kept < target and key != STOP:
        episode = root / f"ep{kept:03d}"
        episode.mkdir()
        shutil.copy(CALIBRATION, episode / "calibration.json")
        writer = cv2.VideoWriter(str(episode / "wrist.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
        with (episode / "frames.csv").open("w", newline="") as f:
            rows = csv.writer(f)
            rows.writerow(["frame", "t_monotonic"])
            start, n, key = clock(), 0, None
            while key is None and clock() - start < episode_time_s:
                ok, frame = capture.read()
                if not ok:
                    key = STOP  # the camera went away
                    break
                rows.writerow([n, f"{clock():.6f}"])
                writer.write(frame)
                n += 1
                if n % 3 == 0:  # drawing every frame would slow the recording down
                    key = show(frame, f"REC episode {kept + 1}/{target}   {episode_time_s - (clock() - start):.0f} s   right: done  left: redo  esc: stop", (0, 0, 200))
        writer.release()
        if key == REDO or n < FPS:  # under a second of video is never a take
            shutil.rmtree(episode)
            print(f"episode {kept + 1}: " + ("the camera stopped delivering frames" if key == STOP and n < FPS else "thrown away, record it again"))
        else:
            kept += 1
            print(f"episode {kept}: saved {n} frames to {episode}")
        if key == STOP or kept == target:
            break
        start, key = clock(), None
        while key is None and clock() - start < reset_time_s:  # the reset pause: nothing is recorded
            ok, frame = capture.read()
            if not ok:
                key = STOP
                break
            key = show(frame, f"RESET the scene   {reset_time_s - (clock() - start):.0f} s   right: start now  esc: stop", (0, 140, 0))
        key = None if key in (DONE, REDO) else key
    capture.release()
    cv2.destroyAllWindows()
    return kept

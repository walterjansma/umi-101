"""Calibrations that are measured once per camera or arm.

    umi101 calibrate camera                 lens calibration -> calibration_wrist_1280x720.json
    umi101 calibrate hand-eye <episode...>  camera mount rotation -> src/umi101/hand_eye.json

camera: guided calibration against a checkerboard shown on this screen. Hold the camera
(unplugged from the arm, USB still connected) 20-60 cm in front of the screen and move it
around. The window shows the board plus a map of where the board sits in the camera image;
it saves sharp, varied views on its own. When enough views cover the whole image, it
calibrates. Keys: q quits early (calibrates if enough views), r restarts.

hand-eye: SLAM's camera frame and the URDF camera link differ by a fixed rotation of a few
degrees. It is solved from takes recorded on the arm (they need joints.csv and a SLAM
track), by comparing how both rotate over the same short time spans.
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from umi101 import record, reference, validate

CAMERA_INDEX, WIDTH, HEIGHT = 0, 1280, 720  # same mode as the robot recordings
COLS, ROWS = 9, 6  # inner corners
TARGET_VIEWS, MIN_VIEWS = 30, 18
VIEW_DIR = Path("calibration_views")

# --- board image, sized for a laptop screen; squares stay square ----------------
SQUARE = 90
MARGIN = SQUARE
board = np.full(((ROWS + 1) * SQUARE + 2 * MARGIN, (COLS + 1) * SQUARE + 2 * MARGIN), 255, np.uint8)
for r in range(ROWS + 1):
    for c in range(COLS + 1):
        if (r + c) % 2 == 0:
            y, x = MARGIN + r * SQUARE, MARGIN + c * SQUARE
            board[y : y + SQUARE, x : x + SQUARE] = 0
PANEL_W = 420
canvas_h = board.shape[0]


def panel(views, cells, sizes, tilts, quad, status, flash):
    """Right-hand status panel: progress, coverage map, hints. No checker pattern."""
    p = np.full((canvas_h, PANEL_W, 3), 30, np.uint8)
    put = lambda text, y, scale=0.6, color=(230, 230, 230): cv2.putText(  # noqa: E731
        p, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA
    )
    put(f"views {len(views)}/{TARGET_VIEWS}", 40, 0.9)
    put("where the board is in the camera image:", 80, 0.5)
    mx, my, mw = 16, 95, PANEL_W - 32
    mh = int(mw * HEIGHT / WIDTH)
    cv2.rectangle(p, (mx, my), (mx + mw, my + mh), (90, 90, 90), 1)
    for i in range(3):
        for j in range(3):
            x0, y0 = mx + j * mw // 3, my + i * mh // 3
            color = (40, 110, 40) if cells[i, j] >= 2 else (40, 70, 90) if cells[i, j] else (45, 45, 45)
            cv2.rectangle(p, (x0 + 2, y0 + 2), (x0 + mw // 3 - 2, y0 + mh // 3 - 2), color, -1)
    if quad is not None:
        pts = np.array([[mx + x / WIDTH * mw, my + y / HEIGHT * mh] for x, y in quad], np.int32)
        cv2.polylines(p, [pts], True, (0, 220, 255), 2)
    y = my + mh + 35
    put(status, y, 0.55, (0, 220, 255) if quad is not None else (120, 160, 255))
    hints = []
    missing = [f"{'top mid bottom'.split()[i]}-{'left centre right'.split()[j]}"
               for i in range(3) for j in range(3) if cells[i, j] < 2]
    if missing:
        hints.append("aim so the board lands in: " + ", ".join(missing[:3]))
    if sizes and max(sizes) < 0.35:
        hints.append("come closer: board should fill most of the image")
    if sizes and min(sizes) > 0.15:
        hints.append("also step back: board small in the image")
    if tilts and max(tilts) < 25:
        hints.append("tilt the camera more (30-45 degrees) sideways / up-down")
    y += 40
    for h in hints[:3]:
        for k in range(0, len(h), 42):
            put(h[k : k + 42], y, 0.5, (200, 200, 120)); y += 24
        y += 6
    put("q: finish   r: restart", canvas_h - 20, 0.5, (150, 150, 150))
    if flash:
        cv2.rectangle(p, (0, 0), (PANEL_W - 1, canvas_h - 1), (0, 200, 0), 8)
    return p


def tilt_deg(corners):
    """Rough board tilt from how unequal opposite edges look."""
    c = corners.reshape(ROWS, COLS, 2)
    top, bottom = np.linalg.norm(c[0, -1] - c[0, 0]), np.linalg.norm(c[-1, -1] - c[-1, 0])
    left, right = np.linalg.norm(c[-1, 0] - c[0, 0]), np.linalg.norm(c[-1, -1] - c[0, -1])
    ratio = max(top / bottom, bottom / top, left / right, right / left)
    return float(np.degrees(np.arccos(min(1.0, 1.0 / ratio))))


def calibrate(views):
    obj = np.zeros((ROWS * COLS, 3), np.float32)
    obj[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * 0.025  # nominal; size does not matter
    imgs = [v.astype(np.float32).reshape(-1, 1, 2) for v in views]
    rms_p, K_p, D_p, r, t = cv2.calibrateCamera([obj] * len(imgs), imgs, (WIDTH, HEIGHT), None, None)
    # A view smeared by motion fits several px worse than the rest and spoils the whole fit
    # (11 of 31 views did on 2026-12-01: 2.2 px with them, 0.3 px without). Drop those, fit again.
    error = [np.sqrt(np.mean(np.sum((cv2.projectPoints(obj, r[i], t[i], K_p, D_p)[0] - imgs[i]) ** 2, axis=2))) for i in range(len(imgs))]
    good = [v for v, e in zip(imgs, error) if e < 2 * np.median(error)]
    if MIN_VIEWS <= len(good) < len(imgs):
        print(f"dropped {len(imgs) - len(good)} of {len(imgs)} views that fit over {2 * np.median(error):.1f} px off (blurred)")
        imgs = good
        rms_p, K_p, D_p, _, _ = cv2.calibrateCamera([obj] * len(imgs), imgs, (WIDTH, HEIGHT), None, None)
    objs = [obj] * len(imgs)
    result = {"model": "pinhole", "K": K_p, "D": D_p.ravel(), "rms": rms_p, "views": len(imgs)}
    try:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-6)
        rms_f, K_f, D_f, _, _ = cv2.fisheye.calibrate(
            [o[:, None, :].astype(np.float64) for o in objs],
            [i.astype(np.float64) for i in imgs],
            (WIDTH, HEIGHT), np.zeros((3, 3)), np.zeros((4, 1)),
            flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW, criteria=crit)
        print(f"pinhole rms {rms_p:.3f} px, fisheye rms {rms_f:.3f} px")
        if rms_f < 0.8 * rms_p:
            result = {"model": "fisheye", "K": K_f, "D": D_f.ravel(), "rms": rms_f, "views": len(imgs)}
    except cv2.error as e:
        print("fisheye fit failed:", e)
    return result


def camera() -> None:
    cap = record.open_camera(CAMERA_INDEX)  # same mode as the recordings
    VIEW_DIR.mkdir(parents=True, exist_ok=True)
    cv2.namedWindow("calibration", cv2.WINDOW_AUTOSIZE)

    views, cells, sizes, tilts, last_accept, flash_until = [], np.zeros((3, 3), int), [], [], 0.0, 0.0
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (WIDTH // 2, HEIGHT // 2))
        found, corners = cv2.findChessboardCorners(small, (COLS, ROWS), flags)
        quad, status = None, "board not found: point the camera at the screen"
        if found:
            corners = cv2.cornerSubPix(gray, (corners * 2).astype(np.float32), (7, 7), (-1, -1), crit)
            pts = corners.reshape(-1, 2)
            quad = pts[[0, COLS - 1, ROWS * COLS - 1, (ROWS - 1) * COLS]]
            area = cv2.contourArea(quad.astype(np.float32)) / (WIDTH * HEIGHT)
            sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
            centre = pts.mean(0)
            moved = all(np.abs(pts - v).mean() > 40 for v in views)
            status = f"found  size {area * 100:.0f}%  sharp {sharp:.0f}"
            if sharp < 60:
                status = "hold still: image is blurry"
            elif moved and time.time() - last_accept > 0.7:
                views.append(pts.copy())
                cv2.imwrite(str(VIEW_DIR / f"view_{len(views):03d}.png"), frame)
                for x, y in pts[:: max(1, len(pts) // 12)]:
                    cells[min(2, int(y / HEIGHT * 3)), min(2, int(x / WIDTH * 3))] += 1
                sizes.append(area)
                tilts.append(tilt_deg(pts))
                last_accept, flash_until = time.time(), time.time() + 0.3
                status = f"saved view {len(views)}"
        board_bgr = cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)
        shown = np.hstack([board_bgr, panel(views, cells, sizes, tilts, quad, status, time.time() < flash_until)])
        cv2.imshow("calibration", shown)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("r"):
            views, cells, sizes, tilts = [], np.zeros((3, 3), int), [], []
        done = len(views) >= TARGET_VIEWS and (cells >= 2).all()
        if key == ord("q") or done:
            break
    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)

    if len(views) < MIN_VIEWS:
        raise SystemExit(f"only {len(views)} views; need at least {MIN_VIEWS}. Run again.")
    fit = calibrate(views)
    K, D = fit["K"], fit["D"]
    calibration = {
        "model": fit["model"],
        "width": WIDTH,
        "height": HEIGHT,
        "camera_matrix": K.tolist(),
        "distortion": [float(v) for v in D],
        "rms_px": float(fit["rms"]),
        "views": fit["views"],
    }
    path = record.CALIBRATION
    path.write_text(json.dumps(calibration, indent=2) + "\n")
    hfov = np.degrees(2 * np.arctan(WIDTH / 2 / K[0, 0]))
    print(f"model {fit['model']}, reprojection error {fit['rms']:.3f} px over {fit['views']} views" + ("" if fit["rms"] < 1 else "  <- over 1 px: do it again, slower and with more light"))
    print(f"fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f}  (~{hfov:.0f} deg horizontal)")
    print("saved", path)


def hand_eye(episodes: list[Path], track: str) -> dict:
    """Mount rotation (camera link from SLAM camera) from relative rotations: A X = X B."""
    chain, a_axes, b_axes = reference.chain(), [], []
    for episode in episodes:
        joint_t, link = reference.joint_track(episode)
        slam_t, slam = reference.tum_track(np.loadtxt(episode / f"{track}.tum"))
        t = slam_t - validate.LAG_S
        keep = (t >= joint_t[0]) & (t <= joint_t[-1])
        link_r = reference.interpolate(joint_t, link, t[keep])[:, :3, :3]
        slam_r = slam[keep, :3, :3]
        for i in range(0, len(link_r) - 5, 2):
            a = Rotation.from_matrix(link_r[i].T @ link_r[i + 5]).as_rotvec()
            if np.linalg.norm(a) > np.radians(3):
                a_axes.append(a)
                b_axes.append(Rotation.from_matrix(slam_r[i].T @ slam_r[i + 5]).as_rotvec())
    A, B = np.array(a_axes), np.array(b_axes)
    u, _, vt = np.linalg.svd(A.T @ B)  # Kabsch: A ~ R B
    R = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    residual = np.degrees(np.linalg.norm(A - B @ R.T, axis=1))
    return {"link_from_slam_camera": R.tolist(), "pairs": len(A), "axis_residual_deg_median": float(np.median(residual))}

"""Metric scale of a SLAM track. See docs/scale.md.

Mono SLAM gets the shape of the camera path but not its size. Something of known size,
seen for a few seconds, gives the camera's position in metres. Fitting the SLAM positions
onto those gives one number per episode: metres per SLAM unit.

    umi101 scale <episode>                          the printed 3x3 tag board (default)
    umi101 scale <episode> --tag-size-mm 40         any single AprilTag lying on the table
    umi101 scale <episode> --method model           no tag: the learned motion model

All write <episode>/scale.json. `certified` in that file is the strict verdict: enough
sightings, enough camera motion, all glimpses agreeing. Most short teleop takes fail it only
because the tag is glimpsed briefly; `umi101 validate` applies the checks that were used
to accept training episodes.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from umi101 import frames, reference

# The printed A4 board: 3 x 3 tags of family tag36h11, ids 18 to 26 in rows, 55 mm tags,
# 16.5 mm gaps. Origin at the top-left tag's top-left corner.
BOARD = {"cols": 3, "rows": 3, "tag_m": 0.055, "gap_ratio": 0.3, "first_id": 18}
MIN_SIGHTINGS = 30  # an 8 s, 10 cm glimpse measured within 1%; a 1 s glimpse was unreliable
MIN_TRAVEL_M = 0.05
MAX_RESIDUAL_M = 0.01
MAX_REPROJECTION_PX = 2.0
GLIMPSE_GAP_S = 2.0  # sightings further apart are separate glimpses (start and end)
MAX_GLIMPSE_SPREAD = 0.1  # a track whose scale drifts between glimpses can still fit both closely


def board_corners() -> dict[int, np.ndarray]:
    """Each tag's corners in the board frame, in the detector's order (TR, TL, BL, BR)."""
    size, gap = BOARD["tag_m"], BOARD["tag_m"] * BOARD["gap_ratio"]
    corners = {}
    for row in range(BOARD["rows"]):
        for col in range(BOARD["cols"]):
            x0, y0 = col * (size + gap), row * (size + gap)
            x1, y1 = x0 + size, y0 + size
            corners[BOARD["first_id"] + row * BOARD["cols"] + col] = np.array([[x1, y0, 0.0], [x0, y0, 0.0], [x0, y1, 0.0], [x1, y1, 0.0]])
    return corners


def board_page(dpi: int = 600) -> np.ndarray:
    """The board as an A4 page (white = 255) to print at 100%, with a 100 mm line to check
    the print with a ruler."""
    px = dpi / 25.4  # pixels per mm
    page = np.full((round(297 * px), round(210 * px)), 255, np.uint8)
    tags = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    size, pitch = BOARD["tag_m"] * 1000, BOARD["tag_m"] * 1000 * (1 + BOARD["gap_ratio"])
    left, top = (210 - 2 * pitch - size) / 2, 30.0
    side = round(size * px)
    for i in range(BOARD["rows"] * BOARD["cols"]):
        x, y = round((left + i % BOARD["cols"] * pitch) * px), round((top + i // BOARD["cols"] * pitch) * px)
        page[y : y + side, x : x + side] = cv2.resize(tags.generateImageMarker(BOARD["first_id"] + i, 8), (side, side), interpolation=cv2.INTER_NEAREST)
    y = round((top + 2 * pitch + size + 25) * px)
    cv2.line(page, (round(55 * px), y), (round(155 * px), y), 0, round(0.4 * px))
    cv2.putText(page, "this line is 100 mm: print at 100%, not 'fit to page'", (round(55 * px), y + round(8 * px)), cv2.FONT_HERSHEY_SIMPLEX, px / 8, 0, round(px / 4))
    return page


def sightings(episode: Path) -> list[tuple[float, float, np.ndarray]]:
    """(time s, reprojection error px, camera position in the board frame) for every video
    frame that shows at least two board tags."""
    import pupil_apriltags

    calibration = json.loads((episode / "calibration.json").read_text())
    K, D = np.array(calibration["camera_matrix"]), np.array(calibration["distortion"])
    layout, times = board_corners(), frames.frame_times(episode)
    detector = pupil_apriltags.Detector(families="tag36h11", quad_decimate=1.0, refine_edges=True)
    capture, out = cv2.VideoCapture(str(episode / "wrist.mp4")), []
    for t in times:
        ok, frame = capture.read()
        if not ok:
            break
        found = []
        for d in detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)):
            corners = np.asarray(d.corners, dtype=np.float64)
            side = np.mean(np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1))
            if d.hamming <= 1 and d.tag_id in layout and side >= 20.0:
                found.append((d.tag_id, corners))
        if len(found) < 2:
            continue
        object_points = np.concatenate([layout[tag] for tag, _ in found])
        # Undistorted, normalised image points: the camera matrix is the identity from here on.
        points = cv2.undistortPoints(np.concatenate([c for _, c in found]).reshape(-1, 1, 2), K, D).reshape(-1, 2)
        ok, rvec, tvec = cv2.solvePnP(object_points, points, np.eye(3), None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            continue
        rvec, tvec = cv2.solvePnPRefineLM(object_points, points, np.eye(3), None, rvec, tvec)
        projected, _ = cv2.projectPoints(object_points, rvec, tvec, np.eye(3), None)
        error = np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - points) ** 2, axis=1))) * K[0, 0]
        R, _ = cv2.Rodrigues(rvec)
        out.append((float(t), float(error), -R.T @ np.asarray(tvec).ravel()))
    return out


def tag_sightings(episode: Path, size_m: float, tag_id: int | None = None) -> dict[int, list]:
    """Sightings per tag id of single tags (family tag36h11) of one known size. Each tag has
    its own frame, so each is fitted on its own.

    A single flat tag seen face-on has two near-equal pose solutions. Each sighting keeps
    the one that fits the image best, and when both fit about equally, the one closest to
    the previous sighting of that tag. A board of several tags does not have this problem.
    """
    import pupil_apriltags

    calibration = json.loads((episode / "calibration.json").read_text())
    K, D = np.array(calibration["camera_matrix"]), np.array(calibration["distortion"])
    h = size_m / 2
    corners_m = np.array([[h, -h, 0.0], [-h, -h, 0.0], [-h, h, 0.0], [h, h, 0.0]])  # detector order: TR, TL, BL, BR
    detector = pupil_apriltags.Detector(families="tag36h11", quad_decimate=1.0, refine_edges=True)
    capture, out = cv2.VideoCapture(str(episode / "wrist.mp4")), {}
    for t in frames.frame_times(episode):
        ok, frame = capture.read()
        if not ok:
            break
        for d in detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)):
            corners = np.asarray(d.corners, dtype=np.float64)
            side = np.mean(np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1))
            if d.hamming > 1 or side < 20.0 or (tag_id is not None and d.tag_id != tag_id):
                continue
            points = cv2.undistortPoints(corners.reshape(-1, 1, 2), K, D).reshape(-1, 2)
            count, rvecs, tvecs, errors = cv2.solvePnPGeneric(corners_m, points, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
            candidates = []
            for i in range(count):
                R, _ = cv2.Rodrigues(rvecs[i])
                candidates.append((float(np.ravel(errors[i])[0]), -R.T @ np.ravel(tvecs[i])))
            candidates = sorted((c for c in candidates if np.isfinite(c[1]).all()), key=lambda c: c[0])
            if not candidates:
                continue
            best, seen = candidates[0], out.setdefault(int(d.tag_id), [])
            if seen and len(candidates) > 1 and candidates[1][0] < 1.5 * max(candidates[0][0], 1e-12):
                best = min(candidates[:2], key=lambda c: np.linalg.norm(c[1] - seen[-1][2]))
            seen.append((float(t), best[0] * K[0, 0], best[1]))
    return out


def fit(track_t: np.ndarray, track: np.ndarray, seen: list) -> dict:
    """Metres per SLAM unit from the sightings that fall inside the SLAM track."""
    usable = [s for s in seen if s[1] <= MAX_REPROJECTION_PX and track_t[0] <= s[0] <= track_t[-1]]
    if len(usable) < 5:
        raise ValueError(f"only {len(usable)} usable board sightings overlap the SLAM track")
    times = np.array([s[0] for s in usable])
    slam = reference.interpolate(track_t, track, times)[:, :3, 3]
    board = np.stack([s[2] for s in usable])
    scale, R, t = reference.umeyama(slam, board)
    residual = np.linalg.norm(scale * slam @ R.T + t - board, axis=1)
    return {
        "scale": scale,
        "sightings": len(usable),
        "time_span_s": [float(times[0]), float(times[-1])],
        "camera_travel_m": float(np.linalg.norm(board.max(0) - board.min(0))),
        "residual_m": {"median": float(np.median(residual)), "max": float(residual.max())},
    }


def glimpse_scales(track_t: np.ndarray, track: np.ndarray, seen: list) -> list[float]:
    """Scale of each separate board glimpse that has enough sightings on its own."""
    if not seen:
        return []
    breaks = np.flatnonzero(np.diff([s[0] for s in seen]) > GLIMPSE_GAP_S) + 1
    scales = []
    for chunk in np.split(np.arange(len(seen)), breaks):
        try:
            scales.append(fit(track_t, track, [seen[i] for i in chunk])["scale"])
        except ValueError:
            continue
    return scales if len(scales) > 1 else []


def not_certified(report: dict) -> str | None:
    """Why this board fit cannot certify the scale on its own, or None when it can."""
    if report["sightings"] < MIN_SIGHTINGS:
        return f"only {report['sightings']} board sightings (need {MIN_SIGHTINGS})"
    if report["camera_travel_m"] < MIN_TRAVEL_M:
        return f"camera moved {report['camera_travel_m'] * 100:.1f} cm while the tag was in view (need {MIN_TRAVEL_M * 100:.0f} cm)"
    scales = [*report["glimpse_scales"], report["scale"]]
    if max(scales) > (1 + MAX_GLIMPSE_SPREAD) * min(scales):
        return "board glimpses disagree on the scale (" + ", ".join(f"{v:.3g}" for v in scales[:-1]) + f"; combined {scales[-1]:.3g})"
    if report["residual_m"]["median"] > MAX_RESIDUAL_M:
        return f"board and SLAM paths disagree by {report['residual_m']['median'] * 100:.1f} cm (limit {MAX_RESIDUAL_M * 100:.1f} cm)"
    return None


def run(episode: Path, track: str, method: str = "board", tag_size_mm: float | None = None, tag_id: int | None = None) -> dict:
    """method: "board", "tag" (needs tag_size_mm) or "model"."""
    if method == "model":
        from umi101 import scale_model

        report = scale_model.scale(episode, track)
    else:
        track_t, poses = reference.tum_track(np.loadtxt(episode / f"{track}.tum"))
        others = {}
        if method == "tag":
            per_tag = tag_sightings(episode, tag_size_mm / 1000, tag_id)
            # The tag seen most often decides; the others are reported so you can see whether they agree.
            order = sorted(per_tag, key=lambda k: -len(per_tag[k]))
            seen = per_tag[order[0]] if order else []
            for other in order[1:]:
                try:
                    others[other] = fit(track_t, poses, per_tag[other])["scale"]
                except ValueError:
                    pass
        else:
            seen = sightings(episode)
        try:
            report = fit(track_t, poses, seen)
        except ValueError as error:
            report = {"scale": None, "certified": False, "reason": str(error)}
        else:
            report["glimpse_scales"] = glimpse_scales(track_t, poses, seen)
            reason = not_certified(report)
            report |= {"certified": reason is None, "reason": reason}
            if method == "tag":
                report |= {"tag_id": order[0], "tag_size_mm": tag_size_mm, "other_tags": others}
        report |= {"track": track, "method": method}
    (episode / "scale.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

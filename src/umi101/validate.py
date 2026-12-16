"""Decide whether a scaled SLAM track can be used as training data.

    umi101 validate <episode>      needs scale.json; writes <episode>/validate.json

Checks, in order (each was the thing that separated good from bad teleop takes):

1. The board and SLAM paths agree where the board is in view.
2. The scale is not far too small: a collapsed track fits a scale under 0.15. The upper
   limit (a bad tag glimpse) is off unless --max-scale is given: it is not measured for
   Depth Anything 3, and the old 0.6 would reject good tracks.
3. Return check: every take starts and ends at the rest pose, so the scaled path must end
   within 8 cm of its start. A board glimpse only certifies the scale near that glimpse;
   this catches tracks that drift elsewhere.
4. Reach check: anchored at the rest pose, the arm must be able to follow the path
   (median inverse-kinematics miss under 5 mm). The demos are made for this arm, so a path
   it cannot follow has a wrong scale or a broken track.
5. Repeat check, only when the take has more than one SLAM run (umi101 slam --repeat 2):
   the track must agree with another run within 5 mm. Mono SLAM sometimes has a bad run on
   a fine take, and this is the only check that sees a wrong path that still returns home.
"""

import json
import re
from pathlib import Path

import numpy as np

from umi101 import frames, reference, scale as scale_step

LAG_S = 0.05  # the camera shows the arm 50 ms ago (median over 50 scored takes)
MAX_RESIDUAL_M = 0.01
# Below this the track has collapsed. With this build and Depth Anything 3, 8 good
# tracks had board scales of 0.39 to 0.69 and the one collapsed track 0.05 (2026-11-29).
# shortcut: one collapsed sample; re-measure once more collapsed tracks exist.
MIN_SCALE = 0.15
MAX_RETURN_GAP_M = 0.08  # good tracks ended 6-58 mm from their start, failed ones 110-289 mm
MAX_IK_MISS_M = 0.005  # accepted takes missed by under 0.5 mm; a 1.8x wrong scale missed by 19 mm
# Two SLAM runs of one take, fitted onto each other: good takes repeat within about 1 mm,
# unstable ones differed by 21 and 46 mm (11 teleop episodes, 2026-11-30).
MAX_RUN_DIFFERENCE_M = 0.005
# Rest pose in LeRobot degrees, where every take starts (first reading of teleop ep00).
# Only used when the episode has no joints.csv, i.e. a handheld take.
REST_DEG = np.array([-0.70, -102.29, 96.57, 57.01, 6.81])


def mount() -> np.ndarray:
    """SLAM's camera frame in the URDF camera link: a fixed rotation of about 4 degrees,
    solved once from teleop takes (`umi101 calibrate hand-eye`)."""
    X = np.eye(4)
    X[:3, :3] = json.loads((Path(__file__).parent / "hand_eye.json").read_text())["link_from_slam_camera"]
    return X


def scaled_frames(episode: Path, track: str, scale: float) -> np.ndarray:
    """The camera pose at every video frame, in metres, in SLAM's own world. Frames before
    the first or after the last SLAM pose hold that pose."""
    t, poses = reference.tum_track(np.loadtxt(episode / f"{track}.tum"))
    poses[:, :3, 3] *= scale
    return reference.interpolate(t, poses, np.clip(frames.frame_times(episode), t[0], t[-1]))


def other_runs_differ(episode: Path, track: str, scale: float) -> float | None:
    """Median distance in metres to the closest other SLAM run of this take (same name with
    or without _r2, _r3, ...), after fitting that run onto this one. None without another run."""
    base = re.sub(r"_r\d+$", "", track)
    others = [p for p in [episode / f"{base}.tum", *episode.glob(f"{base}_r[0-9]*.tum")] if p.exists() and p.stem != track]
    if not others:
        return None
    t1, p1 = reference.tum_track(np.loadtxt(episode / f"{track}.tum"))
    differences = []
    for other in others:
        t2, p2 = reference.tum_track(np.loadtxt(other))
        t = t1[(t1 >= t2[0]) & (t1 <= t2[-1])]
        a, b = reference.interpolate(t1, p1, t)[:, :3, 3], reference.interpolate(t2, p2, t)[:, :3, 3]
        s, R, shift = reference.umeyama(b, a)  # the runs have their own units, so any scale is allowed
        differences.append(float(np.median(np.linalg.norm(s * b @ R.T + shift - a, axis=1)) * scale))
    return min(differences)


def run(episode: Path, min_scale: float | None = MIN_SCALE, max_scale: float | None = None) -> dict:
    report = json.loads((episode / "scale.json").read_text())
    track, scale = report["track"], report["scale"]
    out = {"track": track, "scale": scale, "min_scale": min_scale, "max_scale": max_scale}

    def verdict(reason: str | None, **extra) -> dict:
        out.update(accepted=reason is None, reason=reason, **extra)
        (episode / "validate.json").write_text(json.dumps(out, indent=2) + "\n")
        return out

    if scale is None:
        return verdict(report["reason"])
    if "residual_m" in report and report["residual_m"]["median"] > MAX_RESIDUAL_M:  # the learned model has no tag path to compare
        return verdict(f"board and SLAM paths disagree by {report['residual_m']['median'] * 100:.1f} cm")
    if min_scale and scale < min_scale:
        return verdict(f"board scale {scale:.3g} is below {min_scale:.3g}, so the SLAM track has collapsed")
    if max_scale is not None and scale > max_scale:
        return verdict(f"board scale {scale:.3g} is above {max_scale:.3g}: a bad board glimpse, not a real scale")
    S = scaled_frames(episode, track, scale)
    tum = np.loadtxt(episode / f"{track}.tum")
    gap = float(np.linalg.norm(tum[-1, 1:4] - tum[0, 1:4]) * scale)
    if gap > MAX_RETURN_GAP_M:
        return verdict(f"SLAM path ends {gap * 1000:.0f} mm from its start, but the take returns to the rest pose")

    chain, X = reference.chain(), mount()
    has_joints = (episode / "joints.csv").exists()
    if has_joints:
        header = (episode / "joints.csv").read_text().splitlines()[0].split(",")
        rows = np.loadtxt(episode / "joints.csv", delimiter=",", skiprows=1)
        offsets = json.loads((episode / "urdf_offsets_deg.json").read_text()) if (episode / "urdf_offsets_deg.json").exists() else {}
        offsets = np.array([offsets.get(j, 0.0) for j in reference.JOINTS]) if offsets else reference.OFFSETS_DEG
        true_deg = rows[:, [header.index(f"{j}_deg") for j in reference.JOINTS]]
        joint_t = rows[:, header.index("t_monotonic")] - np.loadtxt(episode / "frames.csv", delimiter=",", skiprows=1, usecols=1)[0]
        q0 = np.radians(true_deg[0] + offsets)
    else:
        q0 = np.radians(REST_DEG + reference.OFFSETS_DEG)
    # Anchor the SLAM path at the rest pose, then ask the arm to follow it.
    anchor = reference.fk5(chain, q0) @ X @ np.linalg.inv(S[0])
    q, seed, miss = [], q0, []
    for pose in S:
        seed, m = reference.solve(chain, anchor @ pose @ np.linalg.inv(X), seed)
        q.append(seed)
        miss.append(m)
    extra = {"frames": len(S), "return_gap_mm": gap * 1000, "ik_miss_mm_median": float(np.median(miss) * 1000), "ik_miss_mm_max": float(np.max(miss) * 1000),
             "frames_out_of_reach": int(np.sum(np.array(miss) > 0.01))}  # over 1 cm; teleop takes peak at 3 to 7 mm
    if has_joints:
        # Only a report: how far the camera is from where the real joints put it.
        times = frames.frame_times(episode) - LAG_S
        truth = np.column_stack([np.interp(times, joint_t, true_deg[:, k]) for k in range(5)])
        error = np.array([np.linalg.norm(reference.fk5(chain, np.radians(truth[i] + offsets))[:3, 3] - reference.fk5(chain, q[i])[:3, 3]) for i in range(len(S))])
        extra |= {"camera_error_mm_median": float(np.median(error) * 1000), "camera_error_mm_p95": float(np.quantile(error, 0.95) * 1000)}
    if np.median(miss) > MAX_IK_MISS_M:
        return verdict(f"the arm cannot follow the SLAM path (median IK miss {np.median(miss) * 1000:.0f} mm)", **extra)
    differ = other_runs_differ(episode, track, scale)
    if differ is not None:
        extra["runs_differ_mm"] = differ * 1000
        if differ > MAX_RUN_DIFFERENCE_M:
            return verdict(f"SLAM was unstable on this take: its runs disagree by {differ * 1000:.0f} mm. "
                           "Run it once more (umi101 slam --repeat N); a track counts once two runs agree", **extra)
    return verdict(None, **extra)


def pick(episode: Path, min_scale: float | None = MIN_SCALE, max_scale: float | None = None) -> dict:
    """`run`, and when the track in scale.json is rejected and the take has other SLAM runs:
    scale and validate those the same way and keep the first that is accepted. If none is,
    scale.json and validate.json stay as they were for the first track."""
    verdict = run(episode, min_scale, max_scale)
    first = json.loads((episode / "scale.json").read_text())
    if verdict["accepted"] or first["scale"] is None:  # no tag in view: another run cannot help
        return verdict
    kept = [(episode / n, (episode / n).read_text()) for n in ("scale.json", "validate.json")]
    base = re.sub(r"_r\d+$", "", first["track"])
    for other in sorted(p.stem for p in [episode / f"{base}.tum", *episode.glob(f"{base}_r[0-9]*.tum")] if p.exists()):
        if other == first["track"]:
            continue
        scale_step.run(episode, other, first["method"], first.get("tag_size_mm"), first.get("tag_id"))
        if run(episode, min_scale, max_scale)["accepted"]:
            return json.loads((episode / "validate.json").read_text())
    for path, text in kept:
        path.write_text(text)
    return verdict

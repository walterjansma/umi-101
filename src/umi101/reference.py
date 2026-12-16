"""Score a camera track against the arm's own joints.

The camera rides on the arm, so the measured joint angles give its true path through
forward kinematics. No tags or motion capture needed.

  ate_sim3_m    best scale allowed: only the shape of the path is tested
  ate_metric_m  no scale fit: the track's own scale is tested too
  sim3_scale    metres per SLAM unit (1.0 would mean the depth model's scale is right)
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

URDF = Path(__file__).parent / "so101.urdf"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
CAMERA_LINK, BASE_LINK = "wrist_camera_link", "base_link"


def chain(link: str = CAMERA_LINK, base: str = BASE_LINK) -> list[tuple[str, bool, np.ndarray, np.ndarray]]:
    """(name, moves, origin 4x4, axis) of every joint from `base` to `link`."""
    by_child = {}
    for joint in ET.parse(URDF).getroot().findall("joint"):
        origin, axis = joint.find("origin"), joint.find("axis")
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in origin.get("rpy", "0 0 0").split()]).as_matrix()
        T[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
        a = np.array([float(v) for v in axis.get("xyz").split()]) if axis is not None else np.array([1.0, 0, 0])
        by_child[joint.find("child").get("link")] = (joint.find("parent").get("link"), (joint.get("name"), joint.get("type") != "fixed", T, a / (np.linalg.norm(a) or 1.0)))
    joints = []
    while link != base:
        link, joint = by_child[link]
        joints.append(joint)
    return joints[::-1]


def fk(joints: list, angles_rad: dict[str, float]) -> np.ndarray:
    T = np.eye(4)
    for name, moves, origin, axis in joints:
        T = T @ origin
        if moves:
            motion = np.eye(4)
            motion[:3, :3] = Rotation.from_rotvec(axis * angles_rad[name]).as_matrix()
            T = T @ motion
    return T


# URDF angle minus LeRobot reading, in degrees; identical in all 111 teleop takes of this arm.
OFFSETS_DEG = np.array([-0.571, -0.088, 0.967, 2.945, -90.022])
LOW = np.array([-1.91986, -1.74533, -1.69, -1.65806, -2.74385])  # URDF joint limits, radians
HIGH = np.array([1.91986, 1.74533, 1.69, 1.65806, 2.84121])
ROT_WEIGHT_M = 0.05  # position first: one radian of orientation error counts as 5 cm


def fk5(joints: list, q: np.ndarray) -> np.ndarray:
    """Camera link pose from the five arm joints in URDF radians."""
    return fk(joints, dict(zip(JOINTS, q)))


def solve(joints: list, target: np.ndarray, seed: np.ndarray) -> tuple[np.ndarray, float]:
    """Joints (URDF radians, within limits) that bring the camera link to `target`, and the
    position miss in metres. A 5-joint arm cannot reach every pose, so position wins."""

    def residual(q: np.ndarray) -> np.ndarray:
        T = fk5(joints, q)
        return np.r_[T[:3, 3] - target[:3, 3], ROT_WEIGHT_M * Rotation.from_matrix(target[:3, :3].T @ T[:3, :3]).as_rotvec()]

    eps = 1e-6
    q = np.clip(seed, LOW, HIGH)
    r = residual(q)
    for _ in range(40):
        jac = np.column_stack([(residual(q + eps * e) - r) / eps for e in np.eye(5)])
        step = np.linalg.solve(jac.T @ jac + 1e-9 * np.eye(5), -jac.T @ r)
        pinned = ((q <= LOW) & (step < 0)) | ((q >= HIGH) & (step > 0))
        if pinned.any():  # joints held at a limit must not steer the others
            free = ~pinned
            step = np.zeros(5)
            step[free] = np.linalg.solve(jac[:, free].T @ jac[:, free] + 1e-9 * np.eye(free.sum()), -jac[:, free].T @ r)
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
            candidate = np.clip(q + scale * step, LOW, HIGH)
            new = residual(candidate)
            if new @ new < r @ r:
                break
        else:
            break
        done = np.abs(candidate - q).max() < 1e-7
        q, r = candidate, new
        if done:
            break
    return q, float(np.linalg.norm(r[:3]))


def joint_track(episode: Path) -> tuple[np.ndarray, np.ndarray]:
    """Times (s from the first video frame) and camera poses (N, 4, 4) from joints.csv."""
    header = (episode / "joints.csv").read_text().splitlines()[0].split(",")
    rows = np.loadtxt(episode / "joints.csv", delimiter=",", skiprows=1)
    t0 = np.loadtxt(episode / "frames.csv", delimiter=",", skiprows=1, usecols=1)[0]
    # Optional per-take map from the arm's calibration to the URDF zero pose (urdf = reading + offset).
    offsets_file = episode / "urdf_offsets_deg.json"
    offsets = json.loads(offsets_file.read_text()) if offsets_file.exists() else {}
    degrees = {j: rows[:, header.index(f"{j}_deg")] + offsets.get(j, 0.0) for j in JOINTS}
    joints = chain()
    poses = np.stack([fk(joints, {j: np.radians(degrees[j][i]) for j in JOINTS}) for i in range(len(rows))])
    return rows[:, header.index("t_monotonic")] - t0, poses


def tum_track(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """TUM rows `t x y z qx qy qz qw` as times and poses."""
    poses = np.repeat(np.eye(4)[None], len(rows), axis=0)
    poses[:, :3, :3] = Rotation.from_quat(rows[:, 4:8]).as_matrix()
    poses[:, :3, 3] = rows[:, 1:4]
    return rows[:, 0], poses


def interpolate(times: np.ndarray, poses: np.ndarray, at: np.ndarray) -> np.ndarray:
    out = np.repeat(np.eye(4)[None], len(at), axis=0)
    out[:, :3, :3] = Slerp(times, Rotation.from_matrix(poses[:, :3, :3]))(at).as_matrix()
    out[:, :3, 3] = np.column_stack([np.interp(at, times, poses[:, i, 3]) for i in range(3)])
    return out


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares scale, rotation, translation with dst ~ scale * R @ src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s_c, d_c = src - mu_s, dst - mu_d
    u, d, vt = np.linalg.svd(d_c.T @ s_c / len(src))
    sign = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[-1] = -1.0
    R = u @ np.diag(sign) @ vt
    scale = float((d * sign).sum() / ((s_c**2).sum() / len(src))) if with_scale else 1.0
    return scale, R, mu_d - scale * R @ mu_s


def _apply(fit, points):
    return fit[0] * points @ fit[1].T + fit[2]


def _paired(est_t, est, ref_t, ref, offset):
    t = est_t - offset
    keep = (t >= ref_t[0]) & (t <= ref_t[-1])
    return est_t[keep], est[keep], interpolate(ref_t, ref, t[keep])


def _stats(errors: np.ndarray) -> dict[str, float]:
    return {"rmse": float(np.sqrt(np.mean(errors**2))), "median": float(np.median(errors)),
            "p95": float(np.quantile(errors, 0.95)), "max": float(errors.max())}


def evaluate(est_t: np.ndarray, est: np.ndarray, ref_t: np.ndarray, ref: np.ndarray, window_s: float = 1.0) -> dict:
    """Compare a SLAM track with the joint reference. The camera's lag behind the joint
    readings is searched (+-0.4 s) instead of assumed."""
    best, best_rmse = 0.0, np.inf
    for offset in np.arange(-0.4, 0.405, 0.01):
        _, e, r = _paired(est_t, est, ref_t, ref, float(offset))
        if len(e) < 10:
            continue
        rmse = np.sqrt(np.mean(np.sum((_apply(umeyama(e[:, :3, 3], r[:, :3, 3]), e[:, :3, 3]) - r[:, :3, 3]) ** 2, axis=1)))
        if rmse < best_rmse:
            best, best_rmse = float(offset), rmse
    t, e, r = _paired(est_t, est, ref_t, ref, best)
    if len(t) < 10:
        raise ValueError("fewer than 10 SLAM poses overlap the joint readings")
    p_est, p_ref = e[:, :3, 3], r[:, :3, 3]
    sim3 = umeyama(p_est, p_ref)
    aligned = _apply(sim3, p_est)

    # Motion over 1 s windows after the scale fit: what a policy on relative poses sees.
    later = np.searchsorted(t, t + window_s)
    valid = (later < len(t)) & (np.abs(t[np.minimum(later, len(t) - 1)] - t - window_s) < 0.15)
    i, j = np.flatnonzero(valid), later[valid]
    angle = lambda R: Rotation.from_matrix(np.einsum("nji,njk->nik", R[i, :3, :3], R[j, :3, :3])).magnitude()
    return {
        "poses_compared": len(t),
        "time_offset_s": best,
        "reference_path_m": float(np.sum(np.linalg.norm(np.diff(p_ref, axis=0), axis=1))),
        "ate_metric_m": _stats(np.linalg.norm(_apply(umeyama(p_est, p_ref, with_scale=False), p_est) - p_ref, axis=1)),
        "ate_sim3_m": _stats(np.linalg.norm(aligned - p_ref, axis=1)),
        "sim3_scale": sim3[0],
        "relative_translation_m": _stats(np.linalg.norm((aligned[j] - aligned[i]) - (p_ref[j] - p_ref[i]), axis=1)) if len(i) else None,
        "relative_rotation_deg": _stats(np.degrees(np.abs(angle(e) - angle(r)))) if len(i) else None,
    }


def score(episode: Path, name: str) -> dict:
    """Score `<episode>/<name>.tum` against the joints."""
    return evaluate(*tum_track(np.loadtxt(episode / f"{name}.tum")), *joint_track(episode))

"""Build a LeRobot dataset of relative gripper poses from accepted episodes.

    umi101 dataset <episode...> --out data/<name> --task "Pick up the cap ..."

Each episode needs wrist.mp4, frames.csv, validate.json (accepted) and width.csv. Episodes
that were not accepted are skipped and listed. No motor reading goes into the dataset: the
arm's pose comes from the scaled SLAM track, the gripper from the width model.
"""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from umi101 import validate
from umi101.policy import ACTION_LEAD, CHUNK, FPS, POSE_NOW, PREVIOUS, matrix_to_9d, to_relative

# The width model sees the real opening, 1.3 to 2.2 with the cap between the fingers, where
# the teleop command was about 1. Commanding that would hold the cap without squeezing.
# 3 sits between holding and the smallest opening at a release (3.5) in 50 handheld takes.
CLOSED_BELOW, CLOSED_CMD = 3.0, 1.0
POSE_NAMES = ["x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6"]
FEATURES = {
    "observation.images.wrist": {"dtype": "video", "shape": (720, 1280, 3), "names": ["height", "width", "channels"]},
    "observation.state": {"dtype": "float32", "shape": (17,), "names": [f"prev_{n}" for n in POSE_NAMES] + [f"start_r{i}" for i in range(1, 7)] + ["width", "prev_width"]},
    POSE_NOW: {"dtype": "float32", "shape": (9,), "names": POSE_NAMES},
    "action": {"dtype": "float32", "shape": (10,), "names": POSE_NAMES + ["width"]},
}


def episode_arrays(t: np.ndarray, width: np.ndarray) -> dict[str, np.ndarray]:
    """Camera poses (N, 4, 4) and widths (N,) -> the per-frame state, pose_now and action."""
    n = len(t)
    previous = np.maximum(np.arange(n) - PREVIOUS, 0)
    lead = np.minimum(np.arange(n) + ACTION_LEAD, n - 1)
    prev_from_now = np.linalg.inv(t) @ t[previous]
    start_rotation = np.swapaxes(t[0, :3, :3], -1, -2) @ t[:, :3, :3]
    grip = width[lead].copy()
    grip[grip < CLOSED_BELOW] = CLOSED_CMD
    return {
        "state": np.column_stack([matrix_to_9d(prev_from_now), start_rotation[..., 0], start_rotation[..., 1], width, width[previous]]),
        "now": matrix_to_9d(t),
        "action": np.column_stack([matrix_to_9d(t[lead]), grip]),
    }


def relative_action_stats(arrays: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Stats of what the policy really predicts: CHUNK-step chunks relative to each frame's pose."""
    samples = []
    for a in arrays:
        n = len(a["now"])
        index = np.minimum(np.arange(n)[:, None] + np.arange(CHUNK), n - 1)
        samples.append(to_relative(torch.from_numpy(a["action"][index]), torch.from_numpy(a["now"])).reshape(-1, 10).numpy())
    x = np.concatenate(samples)
    out = {"mean": x.mean(0), "std": x.std(0), "min": x.min(0), "max": x.max(0), "count": np.array([len(x)])}
    return out | {f"q{q:02d}": np.quantile(x, q / 100, axis=0) for q in (1, 10, 50, 90, 99)}


def load(episode: Path) -> dict[str, np.ndarray] | None:
    """The arrays of one accepted episode, or None."""
    if not (episode / "validate.json").exists():
        return None
    verdict = json.loads((episode / "validate.json").read_text())
    if not verdict["accepted"]:
        return None
    poses = validate.scaled_frames(episode, verdict["track"], verdict["scale"])
    with (episode / "width.csv").open() as f:
        width = np.array([float(row["width"]) for row in csv.DictReader(f)])
    assert len(width) == len(poses), f"{episode.name}: {len(width)} width readings for {len(poses)} frames"
    return episode_arrays(poses, width)


def build(episodes: list[Path], out: Path, task: str) -> list[str]:
    """Writes the dataset; returns the names of the skipped episodes."""
    if out.exists():
        raise SystemExit(f"{out} exists; remove it or pick another --out")
    dataset = LeRobotDataset.create(repo_id=f"local/{out.name}", fps=FPS, features=FEATURES, root=out, robot_type="so101_follower")
    kept, skipped = [], []
    for episode in episodes:
        arrays = load(episode)
        if arrays is None:
            skipped.append(episode.name)
            continue
        capture = cv2.VideoCapture(str(episode / "wrist.mp4"))
        for i in range(len(arrays["now"])):
            ok, frame = capture.read()
            assert ok, f"{episode.name}: the video has fewer frames than frames.csv"
            dataset.add_frame({
                "observation.images.wrist": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                "observation.state": arrays["state"][i].astype(np.float32),
                POSE_NOW: arrays["now"][i].astype(np.float32),
                "action": arrays["action"][i].astype(np.float32),
                "task": task,
            })
        dataset.save_episode()
        kept.append(arrays)
    if not kept:
        raise SystemExit("no accepted episode; nothing written")
    dataset.finalize()
    # LeRobot computed stats of the absolute action; the policy predicts the relative one.
    stats_path = out / "meta/stats.json"
    stats = json.loads(stats_path.read_text())
    computed = relative_action_stats(kept)
    stats["action"] = {k: computed[k].tolist() for k in stats["action"]}
    stats_path.write_text(json.dumps(stats, indent=4))
    return skipped

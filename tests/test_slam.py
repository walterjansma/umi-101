"""Self-checks for the SLAM step that need no GPU. They read ~/so101_recordings and skip without it."""

import json
from pathlib import Path

import numpy as np
import pytest

from umi101 import frames, reference

EP00 = Path.home() / "so101_recordings/teleop/ep00"
needs_recording = pytest.mark.skipif(not EP00.exists(), reason="no local recordings")


@needs_recording
def test_score_reproduces_the_existing_report():
    old = json.loads((EP00 / "slam_mono_r15_1_eval.json").read_text())["evaluation"]
    new = reference.score(EP00, "slam_mono_r15_1")
    for key in ("ate_sim3_m", "ate_metric_m", "relative_translation_m", "relative_rotation_deg"):
        assert new[key] == pytest.approx(old[key], rel=1e-6), key
    assert new["sim3_scale"] == pytest.approx(old["sim3_scale"], rel=1e-6)


@needs_recording
def test_prepare_matches_the_existing_run(tmp_path):
    old = json.loads((EP00 / "slam_mono_r15_1_eval.json").read_text())["slam"]
    job = frames.prepare(EP00, tmp_path)
    assert job["frames"] == old["selected_frames"] == len(list(tmp_path.glob("frame*.jpg")))
    assert job["focal"] == pytest.approx(old["intrinsics"][0][0])
    valid = np.load(tmp_path / "mask.npy")
    top, rows = job["band"]
    assert valid.shape == (64, 64) and not valid[: top // 8].any() and not valid[(top + rows) // 8 :].any()
    assert 0.3 < valid.mean() < 0.5  # the 16:9 band minus the gripper fingers


def test_select_frames_follows_capture_time():
    times = np.cumsum(np.r_[0, np.random.default_rng(0).uniform(0.02, 0.05, 300)])  # a variable-rate camera
    picked = frames.select_frames(times, 15.0)
    assert picked == sorted(set(picked)) and abs(np.median(np.diff(times[picked])) - 1 / 15) < 0.01


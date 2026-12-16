"""One check per step after SLAM. They compare with results of the earlier scripts in
~/so101_recordings and ~/projects, and skip where those are missing."""

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from umi101 import reference, scale, validate, width

EP04 = Path.home() / "so101_recordings/teleop/ep04"
OLD_TRACK = "slam_mono_r15_1"
pytestmark = pytest.mark.skipif(not (EP04 / f"{OLD_TRACK}.tum").exists(), reason="no local recordings")


@pytest.fixture
def episode(tmp_path):
    """A copy of ep04's inputs, so tests never write into the recordings."""
    for name in ("wrist.mp4", "frames.csv", "joints.csv", "calibration.json", "urdf_offsets_deg.json", f"{OLD_TRACK}.tum"):
        shutil.copy(EP04 / name, tmp_path / name)
    return tmp_path


def test_scale_then_validate_reproduce_the_earlier_verdict(episode):
    old = json.loads((EP04 / "slam_joints.json").read_text())
    report = scale.run(episode, OLD_TRACK)
    assert report["scale"] == pytest.approx(old["board_scale"], rel=1e-6)
    assert not report["certified"] and "was in view" in report["reason"]
    verdict = validate.run(episode, min_scale=0.15, max_scale=0.6)
    assert verdict["accepted"] == old["accepted"]
    assert verdict["ik_miss_mm_median"] == pytest.approx(old["ik_residual_mm_median"], abs=0.01)
    assert verdict["camera_error_mm_median"] == pytest.approx(old["camera_error_mm_median"], abs=0.1)
    # The collapsed-track check must reject when the scale is under the given minimum.
    assert "collapsed" in validate.run(episode, min_scale=0.4, max_scale=0.6)["reason"]


def test_width_matches_the_earlier_run(episode):
    earlier = Path.home() / "projects/gripper-width/runs/resnet18_v2/eval_ep04.csv"
    if not width.MODEL.exists() or not earlier.exists():
        pytest.skip("no width model or earlier readings")
    got = width.run(episode)
    with earlier.open() as f:
        want = np.array([float(row["pred"]) for row in csv.DictReader(f)])
    assert np.abs(got - want).max() < 0.01


def test_inverse_kinematics_returns_to_a_reachable_pose():
    chain = reference.chain()
    q = np.radians([10.0, -40, 50, 20, 30])
    got, miss = reference.solve(chain, reference.fk5(chain, q), q + 0.05)
    assert miss < 1e-5 and np.allclose(got, q, atol=1e-3)


def test_dataset_frames_match_the_earlier_dataset():
    pytest.importorskip("lerobot")
    from umi101 import dataset

    old = EP04 / "pose_frames.npz"
    if not old.exists():
        pytest.skip("no earlier pose frames")
    data = np.load(old)
    arrays = dataset.episode_arrays(data["slam"], data["width"])
    n = len(data["width"])
    assert arrays["state"].shape == (n, 17) and arrays["action"].shape == (n, 10) and arrays["now"].shape == (n, 9)
    # At the first frame nothing has moved: previous pose is the identity, so is the start rotation.
    assert np.allclose(arrays["state"][0, :15], [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0], atol=1e-9)
    # The action is the pose 4 frames ahead; a nearly closed gripper is commanded shut.
    assert np.allclose(arrays["action"][0, :9], arrays["now"][4]) and (arrays["action"][:, 9] != data["width"][np.minimum(np.arange(n) + 4, n - 1)]).any()
    stats = dataset.relative_action_stats([arrays])
    assert stats["mean"].shape == (10,) and abs(stats["mean"][3] - 1) < 0.1  # relative rotation stays near the identity


def test_policy_and_run_self_checks():
    pytest.importorskip("lerobot")
    from umi101 import policy, run

    policy.self_check()
    run.self_check()


def test_single_tag_scale_agrees_with_the_board(episode):
    board = scale.run(episode, OLD_TRACK)["scale"]
    tag = scale.run(episode, OLD_TRACK, "tag", tag_size_mm=55)  # the board's own tags, each used as a loose tag
    assert tag["tag_id"] in range(18, 27) and abs(tag["scale"] / board - 1) < 0.1
    assert tag["residual_m"]["median"] < 0.005


def test_scale_model_labels_and_weights():
    from umi101 import scale_model

    assert scale_model.motion_cm(np.zeros((2, 3)), gap=1)[0] == 0, "identical frames must not move"
    # Turning only the base joint by d swings the camera on a circle around the pan axis
    # (x = 0.0388 m in the URDF), so it must travel the chord 2 r sin(d / 2).
    chain, q, d = reference.chain(), np.radians([10.0, -60, 50, 40, 0]), np.radians(20)
    p = np.array([reference.fk5(chain, q)[:3, 3], reference.fk5(chain, q + [d, 0, 0, 0, 0])[:3, 3]])
    r = np.hypot(p[0, 0] - 0.0388353, p[0, 1])
    assert abs(scale_model.motion_cm(p, gap=1)[0] - 200 * r * np.sin(d / 2)) < 1e-3
    assert scale_model.near_tag(np.array([0, 0, 0, 1, 0, 0, 0], bool), margin=1).tolist() == [0, 0, 1, 1, 1, 0, 0]
    if scale_model.MODEL.exists():  # the trained weights must fit the model defined here
        import torch

        scale_model.build_model().load_state_dict(torch.load(scale_model.MODEL, map_location="cpu"))


def test_learned_scale_is_near_the_board(episode):
    from umi101 import scale_model

    if not scale_model.MODEL.exists():
        pytest.skip("no scale model")
    board = scale.run(episode, OLD_TRACK)["scale"]
    learned = scale.run(episode, OLD_TRACK, "model")
    assert abs(learned["scale"] / board - 1) < 0.15 and not learned["certified"]


def test_record_session_keys(tmp_path, monkeypatch):
    """Camera-only session, with the test video as the camera and scripted key presses."""
    from umi101 import record

    monkeypatch.chdir(tmp_path)
    shutil.copy(EP04 / "calibration.json", tmp_path / record.CALIBRATION.name)
    presses = iter([None] * 15 + ["done"]        # take 1: finished with the right arrow
                   + [None] * 3 + ["done"]       # reset pause skipped
                   + [None] * 12 + ["redo"]      # take 2: thrown away
                   + ["done"]                    # reset pause skipped
                   + [None] * 15 + ["stop"])     # take 2 again, then stop
    kept = record.session(tmp_path / "s", 5, 30.0, 10.0, camera=str(EP04 / "wrist.mp4"), show=lambda *a: next(presses, "stop"))
    assert kept == 2 and sorted(p.name for p in (tmp_path / "s").iterdir()) == ["ep000", "ep001"]
    rows = (tmp_path / "s/ep000/frames.csv").read_text().splitlines()
    assert rows[0] == "frame,t_monotonic" and len(rows) - 1 == 48  # a key is read every third frame
    assert (tmp_path / "s/ep000/wrist.mp4").stat().st_size > 10_000 and (tmp_path / "s/ep001/calibration.json").exists()


def test_validate_uses_a_second_slam_run(episode):
    scale.run(episode, OLD_TRACK)
    assert "runs_differ_mm" not in validate.run(episode)  # one run: nothing to compare
    shutil.copy(episode / f"{OLD_TRACK}.tum", episode / f"{OLD_TRACK}_r2.tum")
    verdict = validate.run(episode)
    assert verdict["accepted"] and verdict["runs_differ_mm"] < 0.01
    bent = np.loadtxt(episode / f"{OLD_TRACK}.tum")
    bent[len(bent) // 2 :, 1] += np.linspace(0, 0.3, len(bent) - len(bent) // 2)  # the second half drifts off
    np.savetxt(episode / f"{OLD_TRACK}_r2.tum", bent, fmt="%.6f")
    verdict = validate.run(episode)
    assert not verdict["accepted"] and "unstable" in verdict["reason"]
    shutil.copy(episode / f"{OLD_TRACK}.tum", episode / f"{OLD_TRACK}_r3.tum")  # a third run that agrees settles it
    assert validate.run(episode)["accepted"]


def test_validate_picks_a_confirmed_run_when_the_first_is_bad(episode):
    good = np.loadtxt(episode / f"{OLD_TRACK}.tum")
    bent = good.copy()
    bent[len(bent) // 2 :, 1] += np.linspace(0, 0.3, len(bent) - len(bent) // 2)
    np.savetxt(episode / f"{OLD_TRACK}.tum", bent, fmt="%.6f")  # run 1 went wrong
    np.savetxt(episode / f"{OLD_TRACK}_r2.tum", good, fmt="%.6f")
    scale.run(episode, OLD_TRACK)
    before = (episode / "scale.json").read_text()
    assert not validate.pick(episode)["accepted"]  # run 2 passes its checks but nothing confirms it
    assert (episode / "scale.json").read_text() == before
    np.savetxt(episode / f"{OLD_TRACK}_r3.tum", good, fmt="%.6f")
    verdict = validate.pick(episode)
    assert verdict["accepted"] and verdict["track"] == f"{OLD_TRACK}_r2"
    assert json.loads((episode / "scale.json").read_text())["track"] == f"{OLD_TRACK}_r2"


def test_board_page_is_the_board_the_scale_step_expects():
    import pupil_apriltags

    dpi = 150
    found = {d.tag_id: d.corners for d in pupil_apriltags.Detector(families="tag36h11").detect(scale.board_page(dpi))}
    layout = scale.board_corners()
    assert sorted(found) == sorted(layout)
    origin = found[18][1] - layout[18][1][:2] * 1000 * dpi / 25.4  # the board frame's origin on the page, px
    for tag, corners in layout.items():
        assert np.abs(found[tag] - (origin + corners[:, :2] * 1000 * dpi / 25.4)).max() < 1.5  # px, i.e. 0.25 mm

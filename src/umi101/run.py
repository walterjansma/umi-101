"""Run a trained pose policy on the SO-101.

    umi101 run <pretrained_model> [--episodes 10] [--servo-gap constant|0|adapt]
    umi101 run --check        kinematics self-check, no robot

THIS MOVES THE ARM. The policy drives the follower for up to 30 s per episode; between
episodes the leader arm drives it during a 20 s reset. Right arrow = episode done,
Left arrow = redo, Esc = stop. Ports and ids come from robot.json in the current folder.

The loop rebuilds the training quantities from the arm: joints -> forward kinematics gives
the camera pose, the 17-value state goes to ACT, each predicted pose is composed onto the
pose its chunk was predicted from, and inverse kinematics turns it into joint targets. The
model never sees a joint angle.
"""

import json
import sys
import time
from collections import deque
from copy import copy
from pathlib import Path

import numpy as np
import torch

from umi101 import reference, validate
from umi101.policy import ACTION_LEAD, FPS, PREVIOUS, matrix_to_9d, rotation_basis

ACTION_KEYS = [f"{j}.pos" for j in (*reference.JOINTS, "gripper")]
# The servos stop short of their command under the arm's weight (about 2 degrees at the
# elbow): median leader command minus follower reading on the 1,682 near-still frames of
# the 70 demos. Without it the camera hangs about 13 mm below the commanded pose. Teleop
# hides this (the leader simply asks for more); a pose target says where the gripper must
# BE, so the command has to ask for more too. To re-measure: command a pose, read the encoders.
# shortcut: one constant for this table-top workspace (the gap varies 5-16 mm by pose);
# fit a gravity model or use --servo-gap adapt if the workspace grows.
SERVO_GAP_DEG = np.array([0.0, -0.5, -2.3, 0.0, 0.0])
# --servo-gap adapt: the loop raises each command until the encoders reach the target. The
# arm is compared with the target of ACTION_LEAD ticks ago, where the training data says it
# should be by now, so ordinary trailing during a move is not mistaken for sag.
ADAPT_RATE = 0.05  # share of the remaining error added per tick
MAX_BIAS_DEG = 4.0  # jaws resting on the table look like sag too; never push further than this
MAX_STEP_DEG = 6.0  # per tick; teleop's 99.99th percentile is 5.6, so this only catches IK or chunk jumps


def adapt_bias(bias: np.ndarray, target_then: np.ndarray, joints_now: np.ndarray) -> np.ndarray:
    """Target of ACTION_LEAD ticks ago and the reading now (degrees) -> the bias after one more step."""
    return np.clip(bias + ADAPT_RATE * (target_then - joints_now), -MAX_BIAS_DEG, MAX_BIAS_DEG)


class PoseLoop:
    """Joints in, policy state out; predicted relative pose in, joint targets out. Knows nothing about LeRobot."""

    def __init__(self, mount: np.ndarray, gap_deg: np.ndarray | None = SERVO_GAP_DEG) -> None:
        """gap_deg None: measure the gap while running (adapt_bias) instead of adding a constant."""
        self.chain, self.mount, self.unmount, self.gap_deg = reference.chain(), mount, np.linalg.inv(mount), gap_deg
        self.reset()

    def reset(self) -> None:
        self.times, self.joints = deque(maxlen=30), deque(maxlen=30)
        self.start = self.now = self.anchor = self.seed = self.sent = None
        self.miss = 0.0
        self.targets, self.bias = deque(maxlen=ACTION_LEAD), np.zeros(5)

    def _camera(self, deg: np.ndarray) -> np.ndarray:
        return reference.fk5(self.chain, np.radians(deg[:5] + reference.OFFSETS_DEG)) @ self.mount

    def observe(self, joints_deg: np.ndarray, t: float) -> np.ndarray:
        """Six joint readings in LeRobot degrees at time t (s) -> the 17-value training state."""
        joints_deg = np.asarray(joints_deg, dtype=float)
        self.times.append(t)
        self.joints.append(joints_deg)
        times, history = np.array(self.times), np.array(self.joints)
        if self.gap_deg is None and len(self.targets) == ACTION_LEAD:
            self.bias = adapt_bias(self.bias, self.targets[0], joints_deg[:5])
        at = lambda s: np.array([np.interp(s, times, history[:, k]) for k in range(6)])
        # A frame shows the arm LAG_S ago, so poses are read that far back, as in the training data.
        current, previous = at(t - validate.LAG_S), at(t - validate.LAG_S - PREVIOUS / FPS)
        self.now, before = self._camera(current), self._camera(previous)
        if self.start is None:
            self.start = self.now[:3, :3].copy()
            self.seed = np.radians(joints_deg[:5] + reference.OFFSETS_DEG)
            self.sent = joints_deg[:5].copy()
        from_start = self.start.T @ self.now[:3, :3]
        return np.r_[matrix_to_9d(np.linalg.inv(self.now) @ before), from_start[:, 0], from_start[:, 1], current[5], previous[5]]

    def command(self, action: np.ndarray) -> np.ndarray:
        """One predicted action (9 pose values relative to the chunk's anchor, then width) -> six joint targets in degrees."""
        action = np.asarray(action, dtype=float)
        relative = np.eye(4)
        relative[:3, :3] = rotation_basis(torch.from_numpy(action[3:9])).numpy()
        relative[:3, 3] = action[:3]
        self.seed, self.miss = reference.solve(self.chain, self.anchor @ relative @ self.unmount, self.seed)
        target = np.degrees(self.seed) - reference.OFFSETS_DEG
        self.targets.append(target)
        wanted = target + (self.bias if self.gap_deg is None else self.gap_deg)
        self.sent = np.clip(wanted, self.sent - MAX_STEP_DEG, self.sent + MAX_STEP_DEG)
        return np.r_[self.sent, np.clip(action[9], 0.0, 100.0)]


def pose_action(engine, loop: PoseLoop, obs_frame: dict, t: float) -> torch.Tensor:
    """One control tick inside LeRobot's rollout engine."""
    from lerobot.policies.utils import prepare_observation_for_inference

    # A swapped joint would still run, and drive the arm somewhere wrong.
    assert engine._ordered_action_keys == ACTION_KEYS, engine._ordered_action_keys
    assert engine._dataset_features["observation.state"]["names"] == ACTION_KEYS
    frame = copy(obs_frame)
    frame["observation.state"] = loop.observe(frame["observation.state"], t).astype(np.float32)
    if len(engine._policy._action_queue) == 0:
        loop.anchor = loop.now
    with torch.inference_mode():
        observation = prepare_observation_for_inference(frame, engine._device, engine._task, engine._robot_type)
        action = engine._postprocessor(engine._policy.select_action(engine._preprocessor(observation)))
    return torch.tensor(loop.command(action.squeeze(0).cpu().numpy()), dtype=torch.float32)


def rollout(policy: Path, episodes: int, servo_gap: str, out: Path, task: str) -> None:
    """Hand over to lerobot-rollout with the pose loop patched in."""
    from lerobot.rollout.inference.sync import SyncInferenceEngine
    from lerobot.scripts.lerobot_rollout import main

    robot = json.loads(Path("robot.json").read_text())
    gap = {"0": np.zeros(5), "adapt": None}.get(servo_gap, SERVO_GAP_DEG)
    print(f"pose rollout: sag correction {'measured while running' if gap is None else f'{gap} deg'}", flush=True)
    loop = PoseLoop(validate.mount(), gap)
    original_reset = SyncInferenceEngine.reset

    def reset(self) -> None:
        original_reset(self)
        loop.reset()

    SyncInferenceEngine.reset = reset
    SyncInferenceEngine.get_action = lambda self, obs_frame: None if obs_frame is None else pose_action(self, loop, obs_frame, time.perf_counter())
    sys.argv = [
        "lerobot-rollout", "--strategy.type=episodic", f"--policy.path={policy}", "--policy.device=mps", "--device=mps",
        "--robot.type=so101_follower", f"--robot.port={robot['follower_port']}", f"--robot.id={robot['follower_id']}",
        f"--robot.cameras={robot['cameras']}", "--teleop.type=so101_leader", f"--teleop.port={robot['leader_port']}",
        f"--teleop.id={robot['leader_id']}", f"--task={task}", f"--dataset.repo_id=local/{out.name}", f"--dataset.root={out}",
        "--dataset.no_stamp=true", f"--dataset.num_episodes={episodes}", "--dataset.episode_time_s=30", "--dataset.reset_time_s=20",
        "--dataset.push_to_hub=false", "--dataset.rgb_encoder.vcodec=auto", "--display_data=false",
    ]
    main()


def self_check() -> None:
    chain = reference.chain()
    q = np.radians([10.0, -40, 50, 20, 30])
    got, miss = reference.solve(chain, reference.fk5(chain, q), q + 0.05)
    assert miss < 1e-5 and np.allclose(got, q, atol=1e-3), (got, q, miss)
    # A policy that predicts "stay here" must command the joints it was given.
    loop = PoseLoop(np.eye(4), np.zeros(5))
    joints = np.r_[np.degrees(q) - reference.OFFSETS_DEG, 40.0]
    state = loop.observe(joints, 0.0)
    assert np.allclose(state[:3], 0) and np.allclose(state[9:15], [1, 0, 0, 0, 1, 0]) and np.allclose(state[15:], 40.0), state
    loop.anchor = loop.now
    stay = np.r_[0, 0, 0, 1, 0, 0, 0, 1, 0, 25.0]
    out = loop.command(stay)
    assert np.allclose(out[:5], joints[:5], atol=0.05) and out[5] == 25.0, (out, joints)
    loop.gap_deg = SERVO_GAP_DEG
    assert np.allclose(loop.command(stay)[:5], joints[:5] + SERVO_GAP_DEG, atol=0.05)
    # A simulated arm that settles 2.3 degrees past its command must end on the target, without overshoot.
    target, arm, bias, worst = np.full(5, 30.0), np.full(5, 32.3), np.zeros(5), 0.0
    for _ in range(150):
        arm = arm + 0.27 * (target + bias + 2.3 - arm)
        bias = adapt_bias(bias, target, arm)
        worst = max(worst, float((target - arm).max()))
    assert np.abs(arm - target).max() < 0.1 and worst < 0.3, (arm, worst)
    print("kinematics self-check passed")

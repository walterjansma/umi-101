"""ACT on UMI-style gripper poses: no joint data in training.

This file has no umi101 imports on purpose: the Modal training job ships it alone.

    python policy.py train <lerobot-train args>

A dataset frame (see dataset.py) holds:
    observation.state     17: previous pose relative to now (position, 6D rotation), rotation
                              relative to the episode start (6D), gripper width now and before
    observation.pose_now   9: pose at this frame in the track's own world (position, 6D rotation)
    action                10: future pose in the same world (position, 6D rotation), gripper width

Training turns the action chunk into poses relative to pose_now, which is UMI's "relative
trajectory": every step of a chunk is relative to the pose at the moment it was predicted.
The track's world frame cancels out, so no robot base frame is involved. The dataset's
action statistics already describe relative poses.
"""

import sys
from dataclasses import dataclass

import numpy as np
import torch
from lerobot.lerobot_types import TransitionKey
from lerobot.processor.pipeline import ProcessorStep, ProcessorStepRegistry

POSE_NOW = "observation.pose_now"
FPS = 30
PREVIOUS = 2  # frames back for the pose history (67 ms; UMI uses 50 ms)
ACTION_LEAD = 4  # the action at frame t is the pose at t + 4: the arm trails its command by about that much
CHUNK = 30  # predict and execute 1 s


def matrix_to_9d(t: np.ndarray) -> np.ndarray:
    """(..., 4, 4) -> (..., 9): position, then the first two rotation columns."""
    return np.concatenate([t[..., :3, 3], t[..., :3, 0], t[..., :3, 1]], axis=-1)


def rotation_basis(six: torch.Tensor) -> torch.Tensor:
    """(..., 6) 6D rotation -> (..., 3, 3) with the columns made orthonormal (Gram-Schmidt)."""
    a = torch.nn.functional.normalize(six[..., :3], dim=-1)
    b = six[..., 3:6] - (a * six[..., 3:6]).sum(-1, keepdim=True) * a
    b = torch.nn.functional.normalize(b, dim=-1)
    return torch.stack([a, b, torch.linalg.cross(a, b)], dim=-1)


def to_relative(action: torch.Tensor, now: torch.Tensor) -> torch.Tensor:
    """Action chunk (..., T, 10) in the world frame -> relative to `now` (..., 9). Width stays absolute."""
    r = rotation_basis(now[..., 3:9]).unsqueeze(-3)
    position = action[..., :3] - now[..., :3].unsqueeze(-2)
    rotate = lambda v: (r.transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1)
    return torch.cat([rotate(position), rotate(action[..., 3:6]), rotate(action[..., 6:9]), action[..., 9:]], dim=-1)


@ProcessorStepRegistry.register("pose_relative_processor")
@dataclass
class PoseRelativeStep(ProcessorStep):
    """Training only: at inference there is no action or pose_now, so it passes through."""

    def __call__(self, transition):
        observation = transition.get(TransitionKey.OBSERVATION) or {}
        action = transition.get(TransitionKey.ACTION)
        if POSE_NOW not in observation or action is None:
            return transition
        observation = dict(observation)
        now = observation.pop(POSE_NOW)
        return {**transition, TransitionKey.OBSERVATION: observation, TransitionKey.ACTION: to_relative(action, now)}

    def transform_features(self, features):
        return features


def patch_training() -> None:
    """Put PoseRelativeStep into ACT's input pipeline, before normalisation."""
    from lerobot.policies.act import processor_act
    from lerobot.processor.factory import make_default_policy_processor_steps, make_policy_processor_pipelines

    def make_pose_act_pre_post_processors(config, dataset_stats=None):
        s = make_default_policy_processor_steps(config, dataset_stats, normalizer_device=config.device)
        return make_policy_processor_pipelines(
            input_steps=[s.rename_observations, s.add_batch_dim, s.to_device, PoseRelativeStep(), s.normalize],
            output_steps=[s.unnormalize, s.to_cpu],
        )

    # The policy factory looks this function up by name at call time.
    processor_act.make_act_pre_post_processors = make_pose_act_pre_post_processors


def self_check() -> None:
    """The torch conversion must match plain matrix math."""
    rng = np.random.default_rng(0)
    a, b = np.eye(4), np.eye(4)
    for t in (a, b):
        q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        t[:3, :3], t[:3, 3] = q * np.sign(np.linalg.det(q)), rng.normal(size=3)
    action = torch.from_numpy(np.r_[matrix_to_9d(b), 7.0])[None]
    got = to_relative(action, torch.from_numpy(matrix_to_9d(a))).numpy()[0]
    assert np.allclose(got, np.r_[matrix_to_9d(np.linalg.inv(a) @ b), 7.0]), got


if __name__ == "__main__":
    assert sys.argv[1] == "train", "usage: python policy.py train <lerobot-train args>"
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    self_check()
    patch_training()
    from lerobot.scripts.lerobot_train import main

    main()

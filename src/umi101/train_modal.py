"""Train ACT on a pose dataset on Modal. Started by `umi101 train` (cli.py):

    modal run --detach src/umi101/train_modal.py --dataset-name <name> --run-name <run> --steps 30000

The recipe: relative gripper poses,
1 s chunks (30 steps), image augmentation, 30k steps at batch 8. Training is spawned, so
closing the laptop cannot cancel it. Checkpoints land every 10k steps in the Volume
"umi-101" under outputs/<run>/checkpoints.
"""

import json
import subprocess
from pathlib import Path

import modal

LEROBOT_VERSION = "0.6.1"  # match the local environment so checkpoints load on the Mac
CHUNK = 30
# LeRobot's default image augmentation, with brightness and contrast widened to cover the
# day/evening gap (about 40% darker). Hue stays small so an object's colour still means something.
AUGMENT = {
    "brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.5, 1.4]}},
    "contrast": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.7, 1.3]}},
    "saturation": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"saturation": [0.5, 1.5]}},
    "hue": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"hue": [-0.05, 0.05]}},
    "sharpness": {"weight": 1.0, "type": "SharpnessJitter", "kwargs": {"sharpness": [0.5, 1.5]}},
    "affine": {"weight": 1.0, "type": "RandomAffine", "kwargs": {"degrees": [-5.0, 5.0], "translate": [0.05, 0.05]}},
}

app = modal.App("umi-101-train")
volume = modal.Volume.from_name("umi-101", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")  # torchcodec decodes the dataset videos with the system FFmpeg
    .uv_pip_install(f"lerobot[training]=={LEROBOT_VERSION}")
    .add_local_file(Path(__file__).parent / "policy.py", "/root/policy.py")
)


def train_args(dataset_root: str, dataset_name: str, output_dir: str, run_name: str, steps: int, batch_size: int, device: str) -> list[str]:
    return [
        f"--dataset.repo_id=local/{dataset_name}", f"--dataset.root={dataset_root}",
        "--policy.type=act", f"--policy.device={device}", "--policy.push_to_hub=false",
        f"--output_dir={output_dir}", f"--job_name={run_name}", f"--steps={steps}", f"--batch_size={batch_size}",
        "--num_workers=4", "--save_freq=10000", "--log_freq=100", "--wandb.enable=false",
        f"--policy.chunk_size={CHUNK}", f"--policy.n_action_steps={CHUNK}",
        "--dataset.image_transforms.enable=true", f"--dataset.image_transforms.tfs={json.dumps(AUGMENT)}",
    ]


# L4 first; Modal falls back to an A10G (a bit faster, a bit dearer) when it has no L4 free.
@app.function(image=image, gpu=["L4", "A10G"], volumes={"/vol": volume}, timeout=8 * 60 * 60)
def train(dataset_name: str, run_name: str, steps: int, batch_size: int) -> None:
    args = train_args(f"/vol/datasets/{dataset_name}", dataset_name, f"/vol/outputs/{run_name}", run_name, steps, batch_size, "cuda")
    try:
        subprocess.run(["python", "/root/policy.py", "train", *args], check=True)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(dataset_name: str, run_name: str, steps: int = 30_000, batch_size: int = 8):
    call = train.spawn(dataset_name, run_name, steps, batch_size)
    print(f"Spawned {call.object_id}. Follow it on modal.com > Apps > umi-101-train.")
    print(f"Download when done: umi101 train --fetch {run_name}")

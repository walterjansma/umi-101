"""Train the two small models (gripper width, scale) on Modal. Started by
`umi101 width-train` and `umi101 scale-train` (cli.py):

    modal run --detach src/umi101/models_modal.py --kind width --data <name> --run-name <run> --epochs 40

Reads /train/<name>.tar from the Volume "umi-101" (uploaded by the CLI) and writes
/models/<run>/{model.pt, metrics.json}. Spawned, so closing the laptop cannot cancel it.
"""

import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).parent
SCRIPTS = {"width": "width.py", "scale": "scale_model.py"}
app = modal.App("umi-101-models")
volume = modal.Volume.from_name("umi-101", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "pillow", "numpy<2", "opencv-python-headless")
    .add_local_file(HERE / "width.py", "/app/width.py")
    .add_local_file(HERE / "scale_model.py", "/app/scale_model.py")
)


@app.function(image=image, gpu=["L4", "A10G", "T4"], cpu=8, memory=16384, timeout=4 * 3600, volumes={"/vol": volume})
def train(kind: str, data: str, run_name: str, epochs: int) -> None:
    subprocess.run(["tar", "-C", "/tmp", "-xf", f"/vol/train/{data}.tar"], check=True)
    try:
        subprocess.run(["python", "-u", f"/app/{SCRIPTS[kind]}", "train", f"/tmp/{data}", f"/vol/models/{run_name}", str(epochs)], check=True)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(kind: str, data: str, run_name: str, epochs: int):
    call = train.spawn(kind, data, run_name, epochs)
    print(f"Spawned {call.object_id}. Follow it on modal.com > Apps > umi-101-models.")
    print(f"Download when done: umi101 {kind}-train --fetch {run_name}")

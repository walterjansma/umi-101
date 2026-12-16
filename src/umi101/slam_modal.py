"""Mono DROID-W with a Depth Anything 3 depth prior, as one detached Modal job.

Started by `umi101 slam` (see cli.py), which uploads the prepared frames first:

    modal run --detach src/umi101/slam_modal.py --keys ep00-ab12cd34,ep04-...

Per episode, on the Volume "umi-101":

    in/<key>.tar         frames, mask.npy, job.json           (uploaded by the CLI)
    depth/<key>/*.npy    metric depth of every frame, metres  (step 1, DA3 image)
    out/<key>.json       camera poses and timing              (step 2, DROID-W image)
    out/<key>.log        DROID-W's own output, also when it fails

Two images because the two projects need different PyTorch versions. DROID-W is built on
CUDA 12.8 and PyTorch 2.8.0 with kernels compiled for the L4, with the patches in
droidw/patches applied: areas to ignore (the gripper is always in view), build fixes
for that CUDA and PyTorch, and speed changes.

Upstream: https://github.com/MoyangLi00/DROID-W (Apache-2.0)
          https://github.com/ByteDance-Seed/Depth-Anything-3 (Apache-2.0, DA3METRIC-LARGE weights Apache-2.0)
"""

import json
import os
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("umi-101-slam")
VOLUME = modal.Volume.from_name("umi-101", create_if_missing=True)
DROIDW_COMMIT = "c3414af6047d06bafc1a6645d09f23247f3b2cdc"
DA3_COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
DA3_WEIGHTS = "depth-anything/DA3METRIC-LARGE"
HERE = Path(__file__).parent

FAST = "/opt/umi"
CU128 = "https://download.pytorch.org/whl/cu128"
DROIDW_IMAGE = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04",
        setup_dockerfile_commands=["RUN apt-get update && apt-get install -y python3 python3-pip python3-dev python-is-python3"],
    )
    .apt_install("git", "build-essential", "ninja-build", "ffmpeg", "libgl1", "libegl1", "libglib2.0-0", "libgomp1", "libglfw3")
    .env({"TORCH_CUDA_ARCH_LIST": "8.9", "MAX_JOBS": "4"})
    .add_local_dir(HERE / "droidw/patches", f"{FAST}/patches", copy=True)
    .add_local_dir(HERE / "droidw/runtime", f"{FAST}/runtime", copy=True)
    .run_commands(
        f"git clone https://github.com/MoyangLi00/DROID-W.git /opt/droid-w && cd /opt/droid-w"
        f" && git checkout --detach {DROIDW_COMMIT} && git submodule update --init --recursive",
        # CUDA 12.8 no longer provides these through transitive headers.
        "sed -i '1i#include <cfloat>' /opt/droid-w/thirdparty/simple-knn/simple_knn.cu",
        "sed -i '1i#include <cstdint>' /opt/droid-w/thirdparty/diff-gaussian-rasterization-w-pose/cuda_rasterizer/rasterizer_impl.h",
        f"git -C /opt/droid-w/thirdparty/lietorch apply {FAST}/patches/lietorch-modern-torch.patch",
        # Upstream has stray end-of-line whitespace in the files the patches touch.
        "cd /opt/droid-w && sed -i 's/[[:space:]]\\+$//' setup.py src/depth_video.py src/factor_graph.py"
        " src/lib/altcorr_kernel.cu src/lib/correlation_kernels.cu src/motion_filter.py",
        f"cd /opt/droid-w && git apply {FAST}/patches/droidw.patch && git apply {FAST}/patches/droidw-speed.patch"
        f" && git apply {FAST}/patches/droidw-throughput.patch && git apply {FAST}/patches/droidw-195fps.patch"
        f" && cp {FAST}/runtime/*.py /opt/droid-w/",
        f"pip install --extra-index-url {CU128} torch==2.8.0+cu128 torchvision==0.23.0+cu128 'numpy<2' setuptools wheel",
        f"pip install --extra-index-url {CU128} --find-links https://data.pyg.org/whl/torch-2.8.0+cu128.html torch-scatter"
        " torch==2.8.0+cu128 torchvision==0.23.0+cu128 'numpy<2' colorama evo gdown imgviz kornia lpips mmcv-lite==2.2.0 mmengine"
        " munch open3d==0.19.0 'opencv-python-headless>=4.10' plyfile rich tensorboard timm==0.9.10 nvidia-cudss-cu12==0.8.0.10"
        " torchmetrics scipy scikit-learn matplotlib pyyaml tqdm imageio pillow glfw PyOpenGL PyGLM huggingface-hub==0.36.2",
        "cd /opt/droid-w && pip install --no-build-isolation thirdparty/lietorch"
        " thirdparty/diff-gaussian-rasterization-w-pose thirdparty/simple-knn .",
        "mkdir -p /opt/droid-w/pretrained && gdown 1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh -O /opt/droid-w/pretrained/droid.pth"
        " && test $(stat -c %s /opt/droid-w/pretrained/droid.pth) -gt 10000000",
        "python -c \"import torch; torch.hub.load('ywyue/FiT3D', 'dinov2_reg_small_fine')\"",
        "python -c \"import torch, lietorch, droid_backends, simple_knn, diff_gaussian_rasterization, torch_scatter;"
        " print('DROID-W extensions OK')\"",
    )
    .add_local_file(HERE / "droidw/track.py", "/opt/umi/track.py", copy=True)
)

# torch 2.15.0 is what the passing run of 2026-11-27 resolved to.
DA3_IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.15.0", "torchvision", "xformers", "pillow", "addict")
    .pip_install(f"git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@{DA3_COMMIT}")
    .run_commands(f"python -c \"from depth_anything_3.api import DepthAnything3; DepthAnything3.from_pretrained('{DA3_WEIGHTS}')\"")
)


def _unpack(key: str) -> tuple[Path, dict]:
    VOLUME.reload()
    work = Path("/tmp") / key
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-C", str(work), "-xf", f"/vol/in/{key}.tar"], check=True)
    return work, json.loads((work / "job.json").read_text())


@app.function(image=DA3_IMAGE, gpu="L4", cpu=4, memory=16384, timeout=3600, volumes={"/vol": VOLUME})
def depth(key: str) -> dict:
    """Metric depth of every prepared frame, saved at the frame's own size."""
    import cv2
    import numpy as np
    import torch
    from depth_anything_3.api import DepthAnything3

    work, job = _unpack(key)
    size, (top, rows) = job["resolution"], job["band"]
    model = DepthAnything3.from_pretrained(DA3_WEIGHTS).to("cuda")
    out = Path("/vol/depth") / key
    out.mkdir(parents=True, exist_ok=True)
    started, medians = time.time(), []
    for i in range(job["frames"]):
        frame = cv2.imread(str(work / f"frame{i:06d}.jpg"))
        # Only the picture band: the black padding above and below is not part of the scene.
        d = np.asarray(model.inference([cv2.cvtColor(frame[top : top + rows], cv2.COLOR_BGR2RGB)]).depth[0], dtype=np.float32)
        # DA3METRIC-LARGE's rule: metres = focal * output / 300, focal in pixels at the size the model resized to.
        metres = cv2.resize(job["focal"] * d.shape[1] / size * d / 300.0, (size, rows), interpolation=cv2.INTER_LINEAR)
        assert np.isfinite(metres).all() and (metres > 0).all(), f"frame {i}: depth is not positive"
        np.save(out / f"{i:05d}.npy", np.pad(metres, ((top, size - top - rows), (0, 0)), mode="edge"))
        medians.append(float(np.median(metres)))
    VOLUME.commit()
    return {"depth_seconds": time.time() - started, "depth_median_m": float(np.median(medians)), "da3_torch": str(torch.__version__)}  # a plain string: the caller has no torch


@app.function(image=DROIDW_IMAGE, gpu="L4", cpu=8, memory=32768, timeout=3600, volumes={"/vol": VOLUME})
def droidw(key: str, depth_info: dict) -> None:
    """DROID-W, tracking only (the Gaussian mapper stays off); saves the camera path."""
    import numpy as np

    work, job = _unpack(key)
    # shortcut: one keyframe slot per frame, capped at what fits a 24 GB GPU at 512 px
    # (about 1300 is the hard 32-bit limit); cut longer recordings before SLAM.
    assert job["frames"] <= 1024, f"{job['frames']} frames at 15 Hz is over a minute; split the recording"
    size = job["resolution"]
    config = {
        "inherit_from": "/opt/droid-w/configs/droid_w.yaml",
        "scene": "mono", "dataset": "youtube", "stride": 1, "max_frames": -1,
        "save_gt_poses": False, "gui": False, "droidvis": False, "debug": False,
        "data": {"input_folder": str(work), "output": str(work / "output")},
        "cam": {"H": size, "W": size, "fx": job["focal"], "fy": job["focal"], "cx": size / 2, "cy": size / 2,
                "png_depth_scale": 1.0, "H_edge": 0, "W_edge": 0, "H_out": size, "W_out": size},
        "mapping": {"enable": False},
        "tracking": {
            "buffer": 512,
            "force_keyframe_every_n_frames": 9,
            "uncertainty_params": {"activate": True, "visualize": False, "gamma_depth": 0.01},
            "frontend": {"enable_loop": True, "enable_online_ba": False, "enable_opt_dyn_mask": True},
            "backend": {"final_ba": True, "metric_depth_reg": True},
        },
        "mono_prior": {"depth": "da3_metric_large", "depth_dir": f"/vol/depth/{key}"},
    }
    # The ignored areas are read as one picture per frame (white = ignore).
    masks = work / "masks"
    masks.mkdir(exist_ok=True)
    for i in range(job["frames"]):
        if not (masks / f"{i:06d}.png").exists():
            os.link(work / "mask.png", masks / f"{i:06d}.png")
    config["tracking"] |= {"static_mask": {"enabled": False, "polygons": []},
                           "dynamic_mask": {"enabled": True, "directory": str(masks), "lowres_excluded_fraction": 0.15}}
    command = ["python", "/opt/umi/track.py", str(work / "config.yaml")]
    (work / "config.yaml").write_text(json.dumps(config))  # JSON is valid YAML
    out = Path("/vol/out")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with (out / f"{key}.log").open("w") as log:
        code = subprocess.run(command, cwd="/opt/droid-w", stdout=log, stderr=subprocess.STDOUT).returncode
    result = {**depth_info, "returncode": code, "slam_seconds": time.time() - started, "frames": job["frames"]}
    poses = work / "output/mono/traj/est_poses_full.txt"
    if code == 0 and poses.is_file():
        # Rows are `frame index, x y z, qx qy qz qw` (camera in the first frame's world).
        result["poses"] = np.loadtxt(poses).tolist()
    (out / f"{key}.json").write_text(json.dumps(result))
    VOLUME.commit()


@app.function(timeout=7200)
def run(key: str) -> None:
    droidw.remote(key, depth.remote(key))


@app.local_entrypoint()
def main(keys: str):
    # Spawned, so closing the laptop cannot cancel the run; results land in the Volume.
    for key in keys.split(","):
        print(f"spawned {key}: {run.spawn(key).object_id}")
    print("Follow it on modal.com > Apps > umi-101-slam. When done: umi101 slam --fetch <episode...>")

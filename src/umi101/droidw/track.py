"""Run one trajectory on the patched DROID-W build (see README.md).

    python track.py <config.yaml>      # cwd: the patched DROID-W checkout

It switches on the "fast runtime" part of the speed work:
cached intermediate results, a fused network step, no dense outputs, one process, and one
refinement round per frame. The solver shortcuts of the "195 fps" profile stay off: on the
SO-101 wrist camera they made tracks about 4x worse. Depth comes from the saved Depth
Anything 3 maps.
"""

import os
import sys

FLAGS = ("SINGLE_PROCESS_TRACKING", "LEAN_STARTUP", "INLINE_PRINTER", "LONG_AUTOCAST_CACHE", "FAST_AFFINE", "CACHE_ACCUM",
         "SKIP_DENSE_OUTPUT", "SKIP_DENSE_FILTER", "CPU_EDGE_SELECTION", "RETAIN_CUDA_CACHE", "TILED_DINO", "TRAJECTORY_ONLY_SAVE")
os.environ.update({f"DROIDW_{flag}": "1" for flag in FLAGS})  # before DROID-W is imported: some are read in C++
os.environ.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4")
sys.path.insert(0, os.getcwd())

import numpy as np
import torch
from fused_gru import FusedGRU
from run import setup_seed
from src import config, motion_filter
from src.frontend import Frontend
from src.slam import SLAM
from src.utils.datasets import get_dataset

FRONTEND_ITERS = (1, 1)  # upstream: 3 and 2


def saved_depth(model, idx, input_tensor, cfg, device, save_depth=True):
    depth = np.load(f"{cfg['mono_prior']['depth_dir']}/{int(idx):05d}.npy")
    assert depth.shape == tuple(input_tensor.shape[-2:]), (depth.shape, input_tensor.shape)
    return torch.from_numpy(depth).float().to(device)


def main(config_path: str) -> None:
    torch.multiprocessing.set_start_method("spawn", force=True)
    motion_filter.get_metric_depth_estimator = lambda cfg: None
    motion_filter.predict_metric_depth = saved_depth

    frontend_init = Frontend.__init__

    def reduced_frontend(self, *args, **kwargs):
        frontend_init(self, *args, **kwargs)
        self.iters1, self.iters2 = FRONTEND_ITERS
        self.max_consecutive_drop_of_keyframes = (self.cfg["tracking"]["max_age"] / self.iters1) // 3

    Frontend.__init__ = reduced_frontend
    load_pretrained = SLAM.load_pretrained

    def load_fused(self, cfg):
        load_pretrained(self, cfg)
        self.droid_net.update.gru = FusedGRU(self.droid_net.update.gru).eval()

    SLAM.load_pretrained = load_fused

    cfg = config.load_config(config_path)
    setup_seed(cfg["setup_seed"])
    os.makedirs(f"{cfg['data']['output']}/{cfg['scene']}", exist_ok=True)
    slam = SLAM(cfg, get_dataset(cfg))
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        slam.run()


if __name__ == "__main__":
    main(sys.argv[1])

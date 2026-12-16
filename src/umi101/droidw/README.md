# The DROID-W build

The speed work for DROID-W at commit `c3414af`:

- `patches/`: source patches (exclusion masks, build fixes for current CUDA and PyTorch,
  and the speed changes).
- `runtime/`: small modules those patches use at run time.

`umi101 slam` builds its DROID-W image with these applied (see `slam_modal.py`).

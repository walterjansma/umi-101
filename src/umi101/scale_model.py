"""Scale of a SLAM track from a learned motion model, without any tag. See docs/scale.md.

    umi101 scale <episode> --method model          scale from the model -> scale.json
    umi101 scale-data <episode...> --out data/s    frame pairs labelled by the arm's joints
    umi101 scale-train data/s                      train on Modal (detached); --local for a smoke test

Two wrist frames 0.33 s apart go in, the camera movement in cm comes out (ResNet-18, the
two frames stacked into one 6-channel image). Per take, the scale is the median over pairs
of predicted metres / distance in the SLAM track. The model never looks at SLAM or at a
depth model, so it works with any SLAM setup. It was only tested on the table and mat it
was trained on (5.8% median scale error there, the board 7.2%).

This file imports umi101 only inside the functions that run locally: the Modal training
job ships it alone.
"""

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

MODEL = Path("models/scale_model.pt")
GAP = 10  # frames; even, so both frames sit on a 15 Hz SLAM sample
LAG_S = 0.05  # a frame shows the arm 50 ms ago
TAG_MARGIN = 5  # frames either side of a tag detection that also count as "tag in view"
SIZE = (320, 180)
CM = 10.0  # the model outputs cm / 10, so typical targets are around 0 to 1
MIN_SLAM_QUANTILE = 0.5  # use the faster half of a take's pairs: a ratio of two near-zero moves is noise
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def motion_cm(positions: np.ndarray, gap: int = GAP) -> np.ndarray:
    """Distance in cm between frame i and frame i + gap, for every i that has a partner."""
    return np.linalg.norm(positions[gap:] - positions[:-gap], axis=1) * 100


def near_tag(tag: np.ndarray, margin: int = TAG_MARGIN) -> np.ndarray:
    return np.convolve(tag.astype(int), np.ones(2 * margin + 1, int), mode="same") > 0


def small_frames(episode: Path) -> tuple[list[np.ndarray], np.ndarray]:
    """Every video frame at 320x180 (BGR), and whether a tag is in view near it. Pairs with a
    tag are left out of training and of the scale, so the model cannot read size off a tag."""
    import pupil_apriltags

    detector = pupil_apriltags.Detector(families="tag36h11", quad_decimate=1.0, refine_edges=True)
    capture, frames, tag = cv2.VideoCapture(str(episode / "wrist.mp4")), [], []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        tag.append(len(detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))) > 0)
        frames.append(cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA))
    return frames, near_tag(np.array(tag))


def build_data(episodes: list[Path], out: Path) -> dict:
    """Frames and pairs.csv (episode, i, j, cm, tag, split) from takes recorded on the arm.
    The label is how far the wrist camera moved between the two frames, from forward
    kinematics on the joint readings."""
    from umi101 import frames as frame_times
    from umi101 import reference

    rows = []
    for k, episode in enumerate(sorted(episodes)):
        split = "test" if k % 5 == 0 else "val" if k % 5 == 3 else "train"
        images, tag = small_frames(episode)
        (out / "frames" / episode.name).mkdir(parents=True)
        for i, image in enumerate(images):
            cv2.imwrite(str(out / "frames" / episode.name / f"{i:05d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        joint_t, link = reference.joint_track(episode)
        t = np.clip(frame_times.frame_times(episode)[: len(images)] - LAG_S, joint_t[0], joint_t[-1])
        cm = motion_cm(reference.interpolate(joint_t, link, t)[:, :3, 3])
        rows += [[episode.name, i, i + GAP, round(float(cm[i]), 4), int(tag[i] or tag[i + GAP]), split] for i in range(len(images) - GAP)]
    with (out / "pairs.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["ep", "i", "j", "cm", "tag", "split"], *rows])
    return {split: sum(r[5] == split and not r[4] for r in rows) for split in ("train", "val", "test")}


def build_model(pretrained: bool = False):
    import torch
    from torch import nn
    from torchvision import models

    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    first = m.conv1.weight.data
    m.conv1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
    m.conv1.weight.data = torch.cat([first, first], dim=1) / 2  # both frames start from the ImageNet filters
    m.fc = nn.Sequential(nn.Dropout(0.1), nn.Linear(m.fc.in_features, 1))
    return m


def device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def pair_tensor(a_bgr: np.ndarray, b_bgr: np.ndarray):
    """Two 320x180 BGR frames -> the (2, 3, H, W) float tensor in 0..1, RGB."""
    import torch

    return torch.from_numpy(np.stack([a_bgr[..., ::-1], b_bgr[..., ::-1]]).transpose(0, 3, 1, 2).astype(np.float32) / 255)


def normalise(x):
    import torch

    mean, std = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)
    return ((x - mean) / std).reshape(6, *x.shape[-2:])


def predict_cm(model, pairs: list, dev: str) -> np.ndarray:
    """Normalised (6, H, W) tensors -> predicted camera movement in cm."""
    import torch

    model.eval()
    with torch.no_grad():
        out = [model(torch.stack(pairs[i : i + 128]).to(dev)).float().cpu() for i in range(0, len(pairs), 128)]
    return torch.cat(out).squeeze(1).numpy() * CM


def scale(episode: Path, track: str, model_path: Path = MODEL) -> dict:
    """Metres per SLAM unit for one take: median of predicted metres / SLAM distance."""
    import torch

    from umi101 import frames as frame_times
    from umi101 import reference

    if not model_path.exists():
        raise SystemExit(f"no scale model at {model_path}; train one (docs/scale.md) or copy model.pt there")
    model = build_model()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    dev = device()
    model.to(dev)
    images, tag = small_frames(episode)
    track_t, poses = reference.tum_track(np.loadtxt(episode / f"{track}.tum"))
    t = frame_times.frame_times(episode)[: len(images)]
    slam = np.full((len(images), 3), np.nan)
    inside = (t >= track_t[0]) & (t <= track_t[-1])
    slam[inside] = reference.interpolate(track_t, poses, t[inside])[:, :3, 3]
    slam_m = motion_cm(slam) / 100
    usable = [i for i in range(len(images) - GAP) if not (tag[i] or tag[i + GAP]) and np.isfinite(slam_m[i])]
    if len(usable) < 20:
        return {"track": track, "method": "model", "scale": None, "certified": False, "reason": f"only {len(usable)} tag-free frame pairs inside the SLAM track"}
    metres = predict_cm(model, [normalise(pair_tensor(images[i], images[i + GAP])) for i in usable], dev) / 100
    moved = slam_m[usable]
    moving = moved >= np.quantile(moved, MIN_SLAM_QUANTILE)
    ratios = metres[moving] / moved[moving]
    return {"track": track, "method": "model", "scale": float(np.median(ratios)), "pairs": int(moving.sum()),
            "ratio_spread": float(np.quantile(ratios, 0.75) - np.quantile(ratios, 0.25)),
            # Never certified: the model is only tested on the table it was trained on.
            "certified": False, "reason": "scale from the learned model, not from a tag of known size"}


def train(data: Path, out: Path, epochs: int = 12, batch: int = 64, lr: float = 3e-4, workers: int = 4, limit: int = 0) -> dict:
    """Trains on tag-free pairs of the train episodes, keeps the epoch with the lowest
    error on the val episodes. Writes out/model.pt and out/metrics.json."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from torchvision.transforms import v2

    with (data / "pairs.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["tag"] == "0"]
    jitter = v2.ColorJitter(0.4, 0.4, 0.3, 0.03)  # one draw for both frames of a pair

    class Pairs(Dataset):
        def __init__(self, rows, training):
            self.rows, self.training = rows, training

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, n):
            r = self.rows[n]
            x = pair_tensor(*[cv2.imread(str(data / "frames" / r["ep"] / f"{int(k):05d}.jpg")) for k in (r["i"], r["j"])])
            if self.training:
                x = jitter(x)
                # The distance is the same seen in a mirror or played backwards.
                if torch.rand(()) < 0.5:
                    x = x.flip(-1)
                if torch.rand(()) < 0.5:
                    x = x.flip(0)
            return normalise(x), torch.tensor(float(r["cm"]) / CM)

    def error(rows) -> float | None:
        if not rows:
            return None
        pairs = [x for batch_x, _ in DataLoader(Pairs(rows, False), batch_size=128, num_workers=workers) for x in batch_x]
        return float(np.mean(np.abs(predict_cm(model, pairs, dev) - np.array([float(r["cm"]) for r in rows]))))

    train_rows, val_rows, test_rows = ([r for r in rows if r["split"] == s] for s in ("train", "val", "test"))
    if limit:
        train_rows = train_rows[:: max(1, len(train_rows) // limit)]
    assert train_rows and val_rows, "need at least 4 episodes so that train and val are both non-empty"
    dev = device()
    print(f"{dev}: {len(train_rows)} train / {len(val_rows)} val / {len(test_rows)} test pairs", flush=True)
    model = build_model(pretrained=True).to(dev)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(Pairs(train_rows, True), batch_size=batch, shuffle=True, num_workers=workers, persistent_workers=workers > 0, drop_last=len(train_rows) > batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=lr, total_steps=epochs * len(loader), pct_start=0.15)
    out.mkdir(parents=True, exist_ok=True)
    best, history = None, []
    for epoch in range(epochs):
        model.train()
        started = time.time()
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            loss = F.smooth_l1_loss(model(x).squeeze(1), y, beta=0.05)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
        val = error(val_rows)
        history.append({"epoch": epoch + 1, "val_error_cm": val, "test_error_cm": error(test_rows)})
        print(f"epoch {epoch + 1}/{epochs}  val error {val:.2f} cm  ({time.time() - started:.0f}s)", flush=True)
        if best is None or val < best:  # saved every time it improves, so a killed run still leaves a model
            best = val
            torch.save(model.state_dict(), out / "model.pt")
        (out / "metrics.json").write_text(json.dumps({"best_val_error_cm": best, "history": history}, indent=2))
    return {"best_val_error_cm": best, "history": history}


if __name__ == "__main__":  # python scale_model.py train <data> <out> <epochs>
    assert sys.argv[1] == "train", sys.argv
    train(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), workers=6)

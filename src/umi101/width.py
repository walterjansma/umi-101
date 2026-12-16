"""Gripper opening from the wrist image. See docs/width.md.

    umi101 width <episode...>                      read the opening -> <episode>/width.csv
    umi101 width-data <episode...> --out data/w    training crops, labelled by the gripper servo
    umi101 width-train data/w                      train on Modal (detached); --local for a smoke test

A ResNet-18 looks at the fixed part of the image that holds the fingers and reads the
opening on the gripper servo's own 0-100 scale. Above 40 the moving jaw leaves the picture,
so the reading is capped there and a second output says "out of view".

This file has no umi101 imports on purpose: the Modal training job ships it alone.
"""

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

MODEL = Path("models/gripper_width.pt")
ROI = (0.2, 0.47, 1.0, 1.0)  # the fingers, as fractions x0 y0 x1 y1 of the frame
CROP = (384, 144)
EXIT_POS = 40.0  # the jaw leaves the frame above this
MAX_SPEED = 120.0  # servo units per second; faster frames are blurred and left out of training
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def crop(frame_bgr: np.ndarray) -> np.ndarray:
    """The finger region as a normalised (3, H, W) float array."""
    h, w = frame_bgr.shape[:2]
    part = frame_bgr[int(ROI[1] * h) : int(ROI[3] * h), int(ROI[0] * w) : int(ROI[2] * w)]
    rgb = cv2.cvtColor(cv2.resize(part, CROP, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def roi(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    part = frame_bgr[int(ROI[1] * h) : int(ROI[3] * h), int(ROI[0] * w) : int(ROI[2] * w)]
    return cv2.resize(part, CROP, interpolation=cv2.INTER_AREA)


def build_model(pretrained: bool = False):
    from torch import nn
    from torchvision import models

    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    net.fc = nn.Identity()
    return nn.Sequential(net, nn.Dropout(0.1), nn.Linear(512, 2))  # outputs: width, out-of-view


def device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def read(model, crops: np.ndarray, dev: str) -> tuple[np.ndarray, np.ndarray]:
    """Normalised crops (N, 3, H, W) -> width (capped) and out-of-view probability."""
    import torch

    model.eval()
    with torch.no_grad():
        out = torch.cat([model(torch.from_numpy(crops[i : i + 64]).to(dev)).float().cpu() for i in range(0, len(crops), 64)])
    out_of_view = torch.sigmoid(out[:, 1]).numpy()
    return np.where(out_of_view > 0.5, EXIT_POS, np.minimum(torch.sigmoid(out[:, 0]).numpy() * 100, EXIT_POS)), out_of_view


def run(episode: Path, model_path: Path = MODEL) -> np.ndarray:
    import torch

    if not model_path.exists():
        if model_path != MODEL:
            raise SystemExit(f"no width model at {model_path}")
        from huggingface_hub import hf_hub_download

        # The trained model for the standard gripper; for another gripper train your own (docs/width.md).
        model_path = Path(hf_hub_download("wlter/umi-101-gripper-width", "gripper_width.pt"))
    model = build_model()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    dev = device()
    model.to(dev)
    capture, crops = cv2.VideoCapture(str(episode / "wrist.mp4")), []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        crops.append(crop(frame))
    width, out_of_view = read(model, np.stack(crops), dev)
    with (episode / "width.csv").open("w", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["frame", "width", "out_of_view"])
        rows.writerows((i, round(float(w), 4), round(float(o), 4)) for i, (w, o) in enumerate(zip(width, out_of_view)))
    return width


def build_data(episodes: list[Path], out: Path) -> dict:
    """Finger crops of every frame of takes recorded on the arm, labelled with the gripper
    servo reading at that frame (joints.csv, column gripper_deg). Whole episodes go to one
    split: every fifth is test, every fifth val, so scores are on takes the model never saw."""
    (out / "crops").mkdir(parents=True)
    rows = []
    for k, episode in enumerate(sorted(episodes)):
        split = "test" if k % 5 == 0 else "val" if k % 5 == 3 else "train"
        header = (episode / "joints.csv").read_text().splitlines()[0].split(",")
        joints = np.loadtxt(episode / "joints.csv", delimiter=",", skiprows=1)
        frame_t = np.loadtxt(episode / "frames.csv", delimiter=",", skiprows=1, usecols=1)
        joint_t, pos = joints[:, header.index("t_monotonic")] - frame_t[0], joints[:, header.index("gripper_deg")]
        speed = np.abs(np.gradient(pos, joint_t))
        capture = cv2.VideoCapture(str(episode / "wrist.mp4"))
        for i, t in enumerate(frame_t - frame_t[0]):
            ok, frame = capture.read()
            if not ok or not joint_t[0] <= t <= joint_t[-1]:
                continue
            name = f"{episode.name}_{i:06d}.jpg"
            cv2.imwrite(str(out / "crops" / name), roi(frame), [cv2.IMWRITE_JPEG_QUALITY, 95])
            p = float(np.interp(t, joint_t, pos))
            rows.append([name, min(p, EXIT_POS), int(p > EXIT_POS), int(np.interp(t, joint_t, speed) > MAX_SPEED), split])
    with (out / "labels.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["crop", "target", "out_of_view", "fast", "split"], *rows])
    return {split: sum(r[4] == split for r in rows) for split in ("train", "val", "test")}


def train(data: Path, out: Path, epochs: int = 40, batch: int = 64, lr: float = 3e-4, workers: int = 4) -> dict:
    """Fine-tune from ImageNet weights; keep the epoch with the lowest error on the val
    episodes. Writes out/model.pt and out/metrics.json. Test is watched, never used to pick."""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    with (data / "labels.csv").open() as f:
        labels = list(csv.DictReader(f))
    split = lambda name: [r for r in labels if r["split"] == name]
    augment = transforms.Compose([
        transforms.ColorJitter(0.4, 0.4, 0.3, 0.03),
        transforms.RandomApply([transforms.GaussianBlur(7, (0.1, 2.5))], p=0.3),
        transforms.RandomAffine(degrees=2, translate=(0.02, 0.02)),  # small: the camera is rigid, position is the signal
        transforms.ToTensor(),
        transforms.Normalize(MEAN.tolist(), STD.tolist()),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.12)),
    ])
    plain = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN.tolist(), STD.tolist())])

    class Crops(Dataset):
        def __init__(self, rows, tf):
            self.rows, self.tf = rows, tf

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            r = self.rows[i]
            image = Image.open(data / "crops" / r["crop"]).convert("RGB")
            return self.tf(image), torch.tensor([float(r["target"]) / 100.0, float(r["out_of_view"])])

    def error(model, rows) -> float | None:
        if not rows:
            return None
        crops = np.concatenate([x.numpy() for x, _ in DataLoader(Crops(rows, plain), batch_size=128, num_workers=workers)])
        return float(np.mean(np.abs(read(model, crops, dev)[0] - np.array([float(r["target"]) for r in rows]))))

    train_rows, val_rows, test_rows = [r for r in split("train") if r["fast"] == "0"], split("val"), split("test")
    assert train_rows and val_rows, "need at least 4 episodes so that train and val are both non-empty"
    dev = device()
    print(f"{dev}: {len(train_rows)} train / {len(val_rows)} val / {len(test_rows)} test crops", flush=True)
    model = build_model(pretrained=True).to(dev)
    use_out_of_view = any(r["out_of_view"] == "1" for r in train_rows)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(Crops(train_rows, augment), batch_size=batch, shuffle=True, num_workers=workers, persistent_workers=workers > 0)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=lr, total_steps=epochs * len(loader), pct_start=0.15)
    out.mkdir(parents=True, exist_ok=True)
    best, history = None, []
    for epoch in range(epochs):
        model.train()
        started = time.time()
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            o = model(x)
            loss = F.smooth_l1_loss(torch.sigmoid(o[:, 0]), y[:, 0], beta=0.02)
            if use_out_of_view:
                loss = loss + 0.2 * F.binary_cross_entropy_with_logits(o[:, 1], y[:, 1])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
        val = error(model, val_rows)
        history.append({"epoch": epoch + 1, "val_error": val, "test_error": error(model, test_rows)})
        print(f"epoch {epoch + 1}/{epochs}  val error {val:.2f}  ({time.time() - started:.0f}s)", flush=True)
        if best is None or val < best:  # saved every time it improves, so a killed run still leaves a model
            best = val
            torch.save(model.state_dict(), out / "model.pt")
        (out / "metrics.json").write_text(json.dumps({"best_val_error": best, "history": history}, indent=2))
    return {"best_val_error": best, "history": history}


if __name__ == "__main__":  # python width.py train <data> <out> <epochs>
    assert sys.argv[1] == "train", sys.argv
    train(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), workers=6)
